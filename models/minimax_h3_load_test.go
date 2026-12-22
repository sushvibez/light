package models

import (
	"fmt"
	"github.com/sushvibez/light/internal/testfix"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/testtmp"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// h3FP8Copy writes the tiny transformer with its blocks' 2-D weights as
// weight-only FP8 (per-tensor weight_scale, amax → 448), as
// make_wan_fp8_real.py casts Wan's.
func h3FP8Copy(t *testing.T) string {
	t.Helper()
	src := h3TinyDir + "/transformer"
	hf, err := loadCheckpointTensors(src)
	if err != nil {
		t.Fatal(err)
	}
	out := map[string]*tensor.Tensor{}
	for k, v := range hf {
		if !strings.HasPrefix(k, "transformer_blocks.") || !strings.HasSuffix(k, ".weight") || v.Rank() != 2 {
			out[k] = v
			continue
		}
		w, err := ops.Cast(v, dtype.F32)
		if err != nil {
			t.Fatal(err)
		}
		amax := 0.0
		for _, x := range tensor.MustSlice[float32](w) {
			amax = math.Max(amax, math.Abs(float64(x)))
		}
		s := float32(max(amax, 1e-12) / 448)
		if w, err = ops.Affine(w, 1/float64(s), 0); err != nil {
			t.Fatal(err)
		}
		if out[k], err = ops.Cast(w, dtype.F8E4M3); err != nil {
			t.Fatal(err)
		}
		if out[strings.TrimSuffix(k, ".weight")+".weight_scale"], err = tensor.New([]float32{s}, []int{1}, device.CPU()); err != nil {
			t.Fatal(err)
		}
	}
	dir := filepath.Join(testtmp.Dir(t), "transformer")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	cfg, err := os.ReadFile(filepath.Join(src, "config.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "config.json"), cfg, 0o644); err != nil {
		t.Fatal(err)
	}
	f, err := os.Create(filepath.Join(dir, "diffusion_pytorch_model.safetensors"))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if err := safetensors.Write(f, out, nil); err != nil {
		t.Fatal(err)
	}
	return dir
}

// The low-memory loads of the tiny transformer give the resident path's
// velocities: AdaLN rows precomputed on the host for a two-step schedule,
// blocks streamed (none or one resident, one or two slots), both together,
// and an FP8 copy kept at 8 bits (alone, streamed, with host AdaLN) against
// the same copy widened at load. CPU and WebGPU.
func TestMiniMaxH3TransformerLowMemoryMatchesResident(t *testing.T) {
	testfix.Need(t)
	ref := h3Ref(t)
	fp8 := h3FP8Copy(t)
	for _, dev := range h3Devices() {
		t.Run(dev.String(), func(t *testing.T) {
			up := func(n string) *tensor.Tensor {
				x, err := ref[n].To(dev)
				if err != nil {
					t.Fatal(err)
				}
				return x
			}
			l := h3TinyLayout(t, ref)
			// A second step's timesteps: the schedule PrecomputeAdaLN sees.
			l2 := *l
			l2.Timesteps = []float32{0.25, 0.5, 1}
			run := func(dir string, o MiniMaxH3TransformerLoadOptions, lay *MiniMaxH3Layout) [2][]float32 {
				t.Helper()
				m, err := LoadMiniMaxH3TransformerOpts(dir, dev, o)
				if err != nil {
					t.Fatal(err)
				}
				if s, n := m.Streamed(); s != (o.Stream && o.Resident < m.Cfg.NumLayers) || (s && n != o.Resident) {
					t.Fatalf("streamed %v with %d resident, options %+v", s, n, o)
				}
				if o.HostAdaLN {
					for _, b := range m.Blocks {
						if b.AdaLN != nil {
							t.Fatal("HostAdaLN loaded an AdaLN projection")
						}
					}
					if _, _, err := m.Forward(up("dit_video"), up("dit_audio"), up("dit_text"), lay); err == nil {
						t.Fatal("Forward without precomputed AdaLN rows succeeded")
					}
					if err := m.PrecomputeAdaLN([][]float32{l.Timesteps, l2.Timesteps, l.Timesteps}); err != nil {
						t.Fatal(err)
					}
				}
				var out [2][]float32
				for range 2 { // twice: the streamed blocks come back
					v, a, err := m.Forward(up("dit_video"), up("dit_audio"), up("dit_text"), lay)
					if err != nil {
						t.Fatal(err)
					}
					out = [2][]float32{h3F32(t, v), h3F32(t, a)}
				}
				return out
			}
			same := func(name string, got, want [2][]float32, tol float64) {
				t.Helper()
				md := 0.0
				for j := range 2 {
					if len(got[j]) != len(want[j]) {
						t.Fatalf("%s: %d values, want %d", name, len(got[j]), len(want[j]))
					}
					for i := range got[j] {
						md = math.Max(md, math.Abs(float64(got[j][i]-want[j][i])))
					}
				}
				t.Logf("%s: max diff %.3g", name, md)
				if md > tol {
					t.Errorf("%s differs from the resident path by %.3g", name, md)
				}
			}
			dir := h3TinyDir + "/transformer"
			for _, lay := range []*MiniMaxH3Layout{l, &l2} {
				base := run(dir, MiniMaxH3TransformerLoadOptions{}, lay)
				for _, o := range []MiniMaxH3TransformerLoadOptions{
					{HostAdaLN: true},
					{Stream: true},
					{Stream: true, Resident: 1, Slots: 1},
					{Stream: true, Resident: 1, HostAdaLN: true},
				} {
					same(fmt.Sprintf("t=%v %+v", lay.Timesteps, o), run(dir, o, lay), base, 1e-6)
				}
				wide := run(fp8, MiniMaxH3TransformerLoadOptions{}, lay)
				for _, o := range []MiniMaxH3TransformerLoadOptions{
					{KeepFP8: true},
					{KeepFP8: true, Stream: true},
					{KeepFP8: true, Stream: true, HostAdaLN: true},
				} {
					same(fmt.Sprintf("fp8 t=%v %+v", lay.Timesteps, o), run(fp8, o, lay), wide, 1e-5)
				}
			}
		})
	}
}
