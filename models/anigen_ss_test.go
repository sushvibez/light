package models

import (
	"github.com/sushvibez/light/internal/testfix"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/internal/testtmp"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// AniGen stage 1 on tiny checkpoints in the release layout (.pt state
// dicts; scripts/verify/ref_anigen_ss.py, AniGen's own modules): one
// forward of the duet (linear adapters) and solo (skeleton cross-attends to
// the shape stream) flows, a 3-step CFG Euler run of each, and the
// two-branch decoder's logits of the duet samples. CPU and WebGPU.
func TestAniGenSSTinyMatchesReference(t *testing.T) {
	testfix.Need(t)
	ref, _, err := safetensors.LoadFiles([]string{"testdata/anigen-ss.safetensors"}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	for _, dev := range devs {
		t.Run(dev.String(), func(t *testing.T) {
			up := func(n string) *tensor.Tensor {
				x, err := ref[n].To(dev)
				if err != nil {
					t.Fatal(err)
				}
				return x
			}
			cmp := func(name string, got *tensor.Tensor, tol float64) {
				t.Helper()
				g, err := got.To(device.CPU())
				if err != nil {
					t.Fatal(err)
				}
				gv, wv := tensor.MustSlice[float32](g), tensor.MustSlice[float32](ref[name])
				if len(gv) != len(wv) {
					t.Fatalf("%s: %d values, want %d", name, len(gv), len(wv))
				}
				md, mx := 0.0, 0.0
				for i := range gv {
					md = math.Max(md, math.Abs(float64(gv[i]-wv[i])))
					mx = math.Max(mx, math.Abs(float64(wv[i])))
				}
				t.Logf("%s: max diff %.3g (max |ref| %.3g)", name, md, mx)
				if md > tol*math.Max(1, mx) { // relative to the values' scale
					t.Errorf("%s differs by %.3g", name, md)
				}
			}
			for _, v := range []string{"ss_flow_duet", "ss_flow_solo"} {
				m, err := LoadAniGenSSFlow(testfix.Path("testdata/anigen-tiny/")+v, dev)
				if err != nil {
					t.Fatal(err)
				}
				if (m.SSToSkl != nil) != (v == "ss_flow_duet") || m.Args.SklCrossFromSS != (v == "ss_flow_solo") {
					t.Fatalf("%s: adapters %v, cross from ss %v", v, m.SSToSkl != nil, m.Args.SklCrossFromSS)
				}
				vel, velSkl, err := m.Forward(up("x"), up("x_skl"), []float32{600}, up("cond"))
				if err != nil {
					t.Fatal(err)
				}
				cmp(v+".v", vel, 1e-5)
				cmp(v+".v_skl", velSkl, 1e-5)
				z, zs, err := AniGenSSSample(m, up("noise"), up("noise_skl"), up("cond"), nil, AniGenSSSampleOptions{Steps: 3})
				if err != nil {
					t.Fatal(err)
				}
				cmp(v+".z", z, 1e-4)
				cmp(v+".z_skl", zs, 1e-4)
			}
			dec, err := LoadAniGenSSDecoder(testfix.Path("testdata/anigen-tiny/ss_dae"), dev)
			if err != nil {
				t.Fatal(err)
			}
			lo, loSkl, err := dec.Forward(up("ss_flow_duet.z"), up("ss_flow_duet.z_skl"))
			if err != nil {
				t.Fatal(err)
			}
			cmp("dec.logits", lo, 1e-4)
			cmp("dec.logits_skl", loSkl, 1e-4)
			if c, err := TrellisCoords(lo); err != nil || len(c) == 0 {
				t.Errorf("no occupied voxels (%v)", err)
			}
		})
	}
}

// The release's config.json nests the entries under "models" (with
// "dataset" and "trainer" beside it); the loaders read both layouts.
func TestAniGenReleaseConfigLayout(t *testing.T) {
	testfix.Need(t)
	src := testfix.Path("testdata/anigen-tiny/ss_dae")
	raw, err := os.ReadFile(filepath.Join(src, "config.json"))
	if err != nil {
		t.Fatal(err)
	}
	dir := testtmp.Dir(t)
	wrapped := `{"models": ` + string(raw) + `, "dataset": {"name": "AniGenSparseStructure", "args": {}}}`
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(wrapped), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Mkdir(filepath.Join(dir, "ckpts"), 0o755); err != nil {
		t.Fatal(err)
	}
	pt, err := os.ReadFile(filepath.Join(src, "ckpts", "decoder_final.pt"))
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "ckpts", "decoder_final.pt"), pt, 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := LoadAniGenSSDecoder(dir, device.CPU()); err != nil {
		t.Fatal(err)
	}
}
