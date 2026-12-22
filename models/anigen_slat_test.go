package models

import (
	"github.com/sushvibez/light/internal/testfix"
	"math"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// anigenRefCmp loads a reference safetensors file and returns an uploader
// and a comparer (max |diff| ≤ tol · max(1, max |ref|)).
func anigenRefCmp(t *testing.T, path string, dev device.Device) (map[string]*tensor.Tensor, func(string) *tensor.Tensor, func(string, *tensor.Tensor, float64)) {
	t.Helper()
	ref, _, err := safetensors.LoadFiles([]string{path}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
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
		if err == nil {
			g, err = g.Contiguous()
		}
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
		if md > tol*math.Max(1, mx) || math.IsNaN(md) {
			t.Errorf("%s differs by %.3g", name, md)
		}
	}
	return ref, up, cmp
}

func anigenCoords(t *testing.T, x *tensor.Tensor) [][4]int32 {
	t.Helper()
	v := tensor.MustSlice[float32](x)
	c := make([][4]int32, x.Dim(0))
	for i := range c {
		c[i] = [4]int32{0, int32(v[3*i]), int32(v[3*i+1]), int32(v[3*i+2])}
	}
	return c
}

// AniGen stage 2 on a tiny AniGenElasticSLatFlowModel in the release
// layout (scripts/verify/ref_anigen_slat.py, AniGen's own modules on the
// plain-PyTorch spconv / xformers stand-ins): one forward with and without
// the joint count, a 3-step CFG run (joints 15 / 0) and its
// de-normalisation. CPU and WebGPU.
func TestAniGenSLatTinyMatchesReference(t *testing.T) {
	testfix.Need(t)
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	for _, dev := range devs {
		t.Run(dev.String(), func(t *testing.T) {
			ref, up, cmp := anigenRefCmp(t, "testdata/anigen-slat.safetensors", dev)
			m, err := LoadAniGenSLatFlow(testfix.Path("testdata/anigen-tiny/slat_flow"), dev)
			if err != nil {
				t.Fatal(err)
			}
			if m.Norm == nil || len(m.Norm.Mean) != 16 || len(m.Norm.StdSkl) != 4 {
				t.Fatalf("normalization %+v", m.Norm)
			}
			g, err := NewTrellisGrid(anigenCoords(t, ref["coords"]), dev)
			if err != nil {
				t.Fatal(err)
			}
			gs, err := NewTrellisGrid(anigenCoords(t, ref["coords_skl"]), dev)
			if err != nil {
				t.Fatal(err)
			}
			for _, c := range []struct {
				sfx    string
				joints int
			}{{"", 15}, {"_uncond", 0}} {
				v, vs, err := m.Forward(g, gs, up("x"), up("x_skl"), []float32{600}, up("cond"), c.joints)
				if err != nil {
					t.Fatal(err)
				}
				cmp("v"+c.sfx, v, 1e-4)
				cmp("v_skl"+c.sfx, vs, 1e-4)
			}
			z, zs, err := AniGenSLatSample(m, g, gs, up("noise"), up("noise_skl"), up("cond"), nil, AniGenSLatSampleOptions{Steps: 3, Joints: 15})
			if err != nil {
				t.Fatal(err)
			}
			cmp("z", z, 2e-4)
			cmp("z_skl", zs, 2e-4)
			s, ss, err := m.Unnormalize(z, zs)
			if err != nil {
				t.Fatal(err)
			}
			cmp("slat", s, 2e-4)
			cmp("slat_skl", ss, 2e-4)
		})
	}
}
