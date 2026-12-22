package models

import (
	"encoding/json"
	"fmt"
	"github.com/sushvibez/light/internal/testfix"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/tensor"
)

// scripts/verify/make_minimax_h3_fp8_real.py on the tiny transformer
// (sharded small: 3 shards + index; and with --fp8-adaln, 2 shards):
// the block linears are F8E4M3 with an F32 weight_scale each (AdaLN only
// with --fp8-adaln), everything else as stored; the Go loader reads the
// shards through the index, and the velocities with KeepFP8 (resident,
// streamed, host AdaLN) equal the folder widened at load and stay within
// FP8 error of the original weights. CPU and WebGPU.
func TestMiniMaxH3FP8ConverterRoundTrip(t *testing.T) {
	testfix.Need(t)
	src := h3TinyDir + "/transformer"
	orig, err := loadCheckpointTensors(src)
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range []struct {
		dir    string
		adaln  bool
		shards int
	}{{"../diffusion/testdata/minimax-h3-tiny-fp8", false, 3}, {"../diffusion/testdata/minimax-h3-tiny-fp8-adaln", true, 2}} {
		raw, err := os.ReadFile(filepath.Join(c.dir, "diffusion_pytorch_model.safetensors.index.json"))
		if err != nil {
			t.Fatal(err)
		}
		var idx struct {
			WeightMap map[string]string `json:"weight_map"`
		}
		if err := json.Unmarshal(raw, &idx); err != nil {
			t.Fatal(err)
		}
		files := map[string]bool{}
		for _, f := range idx.WeightMap {
			files[f] = true
		}
		if len(files) != c.shards {
			t.Errorf("%s: %d shards in the index, want %d", c.dir, len(files), c.shards)
		}
		hf, err := loadCheckpointTensors(c.dir)
		if err != nil {
			t.Fatal(err)
		}
		for k := range hf {
			if _, ok := idx.WeightMap[k]; !ok {
				t.Errorf("%s: %s is not in the index", c.dir, k)
			}
		}
		n8 := 0
		for k, v := range orig {
			got, ok := hf[k]
			if !ok {
				t.Fatalf("%s: missing %s", c.dir, k)
			}
			cast := strings.HasPrefix(k, "transformer_blocks.") && strings.HasSuffix(k, ".weight") && v.Rank() == 2 &&
				(c.adaln || !strings.Contains(k, ".adaln_proj."))
			sc, hasScale := hf[strings.TrimSuffix(k, ".weight")+".weight_scale"]
			switch {
			case cast && (got.DType() != dtype.F8E4M3 || !hasScale || sc.DType() != dtype.F32 || sc.NumElements() != 1):
				t.Errorf("%s: %s is %v (scale %v), want F8E4M3 with an F32 weight_scale", c.dir, k, got.DType(), hasScale)
			case !cast && (got.DType() != v.DType() || hasScale):
				t.Errorf("%s: %s is %v (scale %v), want %v as stored", c.dir, k, got.DType(), hasScale, v.DType())
			}
			if cast {
				n8++
			}
		}
		if want := len(orig) + n8; len(hf) != want {
			t.Errorf("%s: %d tensors, want %d (%d scales)", c.dir, len(hf), want, n8)
		}
		t.Logf("%s: %d FP8 weights", c.dir, n8)
	}

	ref := h3Ref(t)
	for _, dev := range h3Devices() {
		t.Run(dev.String(), func(t *testing.T) {
			lay := h3TinyLayout(t, ref)
			up := func(n string) *tensor.Tensor {
				x, err := ref[n].To(dev)
				if err != nil {
					t.Fatal(err)
				}
				return x
			}
			run := func(dir string, o MiniMaxH3TransformerLoadOptions) [2][]float32 {
				t.Helper()
				m, err := LoadMiniMaxH3TransformerOpts(dir, dev, o)
				if err != nil {
					t.Fatal(err)
				}
				if o.HostAdaLN {
					if err := m.PrecomputeAdaLN([][]float32{lay.Timesteps}); err != nil {
						t.Fatal(err)
					}
				}
				v, a, err := m.Forward(up("dit_video"), up("dit_audio"), up("dit_text"), lay)
				if err != nil {
					t.Fatal(err)
				}
				return [2][]float32{h3F32(t, v), h3F32(t, a)}
			}
			// max |got - want| and max |want|.
			diff := func(got, want [2][]float32) (float64, float64) {
				md, mx := 0.0, 0.0
				for j := range 2 {
					if len(got[j]) != len(want[j]) {
						t.Fatalf("%d values, want %d", len(got[j]), len(want[j]))
					}
					for i := range got[j] {
						md = math.Max(md, math.Abs(float64(got[j][i]-want[j][i])))
						mx = math.Max(mx, math.Abs(float64(want[j][i])))
					}
				}
				return md, mx
			}
			base := run(src, MiniMaxH3TransformerLoadOptions{})
			for _, dir := range []string{"../diffusion/testdata/minimax-h3-tiny-fp8", "../diffusion/testdata/minimax-h3-tiny-fp8-adaln"} {
				wide := run(dir, MiniMaxH3TransformerLoadOptions{})
				md, mx := diff(wide, base)
				t.Logf("%s widened vs the original weights: max diff %.3g (max |v| %.3g)", filepath.Base(dir), md, mx)
				if md > 0.02*mx {
					t.Errorf("%s: FP8 velocities differ from the original's by %.3g (max %.3g): more than FP8 rounding", dir, md, mx)
				}
				for _, o := range []MiniMaxH3TransformerLoadOptions{
					{KeepFP8: true},
					{KeepFP8: true, Stream: true, Resident: 1},
					{KeepFP8: true, Stream: true, HostAdaLN: true},
				} {
					md, _ := diff(run(dir, o), wide)
					name := fmt.Sprintf("%s %+v", filepath.Base(dir), o)
					t.Logf("%s vs widened at load: max diff %.3g", name, md)
					if md > 1e-5 {
						t.Errorf("%s differs from the folder widened at load by %.3g", name, md)
					}
				}
			}
		})
	}
}
