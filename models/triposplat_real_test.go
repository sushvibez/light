package models

import (
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/splat"
	"github.com/sushvibez/light/tensor"
)

// TestTripoSplatRealMatchesUpstream compares TripoSplat's flow model and
// decoders on the real VAST-AI/TripoSplat weights with upstream
// (scripts/colab/triposplat_check.py writes <LIGHT_TSPLAT_REF>/ref.safetensors;
// LIGHT_TSPLAT_DIR is the weights folder): one forward, the 20-step guided
// sample, the octree logits, the Gaussian decoder, as light triposplat runs
// them (FP16 weights, FP16 GEMMs / attention on CUDA). Each output is scored
// by its RMS error relative to upstream in F32 next to upstream's own FP16
// run against F32 (Light within 1.5x of it, 2x for the sample). The octree
// descent with rand fixed at 0.5 must place the same anchors, and Light's
// Gaussian assembly + PLY rows from upstream's F32 decoder outputs must
// match upstream's save_ply rows.
func TestTripoSplatRealMatchesUpstream(t *testing.T) {
	refDir, wDir := os.Getenv("LIGHT_TSPLAT_REF"), os.Getenv("LIGHT_TSPLAT_DIR")
	if refDir == "" || wDir == "" {
		t.Skip("LIGHT_TSPLAT_REF / LIGHT_TSPLAT_DIR not set")
	}
	ref, _, err := safetensors.LoadFiles([]string{filepath.Join(refDir, "ref.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	dev, err := device.CUDA(0)
	if err != nil {
		t.Skip("no CUDA device")
	}
	var m *Idol
	if err := nn.WithWeightStorage16Mixed(dtype.F16, func() (err error) {
		m, err = LoadTripoSplat(filepath.Join(wDir, "diffusion_models", "triposplat_fp16.safetensors"),
			filepath.Join(wDir, "vae", "triposplat_vae_decoder_fp16.safetensors"), TripoSplatConfig(), dev)
		return
	}); err != nil {
		t.Fatal(err)
	}
	host := func(x *tensor.Tensor) []float32 {
		t.Helper()
		x, err := x.To(device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		if x.DType() != dtype.F32 {
			if x, err = ops.Cast(x, dtype.F32); err != nil {
				t.Fatal(err)
			}
		}
		if x, err = x.Contiguous(); err != nil {
			t.Fatal(err)
		}
		return tensor.MustSlice[float32](x)
	}
	up := func(name string) *tensor.Tensor {
		t.Helper()
		x, err := ref[name].To(dev)
		if err != nil {
			t.Fatal(err)
		}
		return x
	}
	rel := func(got, want []float32) (rms, maxd float64) {
		var se, sw float64
		for i := range got {
			d := float64(got[i] - want[i])
			se += d * d
			sw += float64(want[i]) * float64(want[i])
			maxd = math.Max(maxd, math.Abs(d))
		}
		return math.Sqrt(se / math.Max(sw, 1e-30)), maxd
	}
	check := func(name string, got *tensor.Tensor, key string, factor float64) {
		t.Helper()
		g, f32, f16 := host(got), host(ref[key+"_f32"]), host(ref[key+"_f16"])
		if len(g) != len(f32) {
			t.Fatalf("%s: %d values, want %d", name, len(g), len(f32))
		}
		e32, m32 := rel(g, f32)
		e16, m16 := rel(g, f16)
		upe, _ := rel(f16, f32)
		t.Logf("%s: rms rel err vs upstream f32 %.3g (max %.3g), vs upstream f16 %.3g (max %.3g); upstream f16 vs f32 %.3g",
			name, e32, m32, e16, m16, upe)
		if e32 > factor*math.Max(upe, 1e-4) {
			t.Errorf("%s: error vs F32 %.3g exceeds %g x upstream's own FP16 error %.3g", name, e32, factor, upe)
		}
	}
	f1, f2 := up("feature1_f32"), up("feature2_f32")
	lat0, cam0 := up("latent0"), up("camera0")
	vl, vc, err := m.Denoiser.Forward(IdolInputs{Latent: lat0, Camera: cam0, T: []float32{700}, Feature1: f1, Feature2: f2})
	if err != nil {
		t.Fatal(err)
	}
	check("forward latent (t = 700)", vl, "fwd_latent", 1.5)
	check("forward camera (t = 700)", vc, "fwd_camera", 1.5)

	t0 := time.Now()
	sl, sc, err := IdolSample(m.Denoiser, lat0, cam0, f1, f2, IdolSampleOptions{Steps: 20, CFG: 2, Shift: 3})
	if err != nil {
		t.Fatal(err)
	}
	host(sc)
	t.Logf("sample: 20 steps in %.1f s", time.Since(t0).Seconds())
	check("sample latent (20 steps)", sl, "sample_latent", 2)
	check("sample camera (20 steps)", sc, "sample_camera", 2)

	lat := up("sample_latent_f32")
	logits, err := m.Octree.Forward(up("cells"), 64, lat)
	if err != nil {
		t.Fatal(err)
	}
	check("octree logits (res 64)", logits, "octree", 1.5)
	t0 = time.Now()
	anchors, err := IdolSampleAnchors(m.Octree, lat, 8192, 8, func() float32 { return 0.5 })
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("octree descent: 8 levels in %.1f s", time.Since(t0).Seconds())
	// One count moved between sibling cells shifts every later anchor, so
	// the leaf cells are compared as multisets (rand 0.5 puts each anchor at
	// its cell's centre); cells near a split boundary move with rounding,
	// so Light must agree with upstream F32 about as well as upstream's own
	// FP16 run does.
	overlap := func(a, b []float32) int {
		cells := map[[3]float32]int{}
		for i := 0; i < len(b); i += 3 {
			cells[[3]float32{b[i], b[i+1], b[i+2]}]++
		}
		same := 0
		for i := 0; i < len(a); i += 3 {
			if k := [3]float32{a[i], a[i+1], a[i+2]}; cells[k] > 0 {
				cells[k]--
				same++
			}
		}
		return same
	}
	a32, a16 := host(ref["anchors_half_f32"]), host(ref["anchors_half_f16"])
	same, upSame := overlap(anchors, a32), overlap(a16, a32)
	t.Logf("anchors (rand 0.5): %d / 8192 in the same leaf cells as upstream F32 (upstream FP16: %d)", same, upSame)
	if float64(same) < float64(upSame)-0.005*8192 {
		t.Errorf("anchors: %d / 8192 in the same cells, upstream FP16 %d", same, upSame)
	}

	gs, err := m.Gaussian.Forward(up("anchors"), lat)
	if err != nil {
		t.Fatal(err)
	}
	check("gaussian decoder", gs, "gs", 1.5)
	g, err := m.Gaussian.ToGaussians(host(ref["anchors"]), ref["gs_f32"])
	if err != nil {
		t.Fatal(err)
	}
	rows := splat.TripoSplatPLYRows(&splat.Gaussians{XYZ: g.XYZ, FeaturesDC: g.FeaturesDC, Scaling: g.Scaling, Rotation: g.Rotation, Opacity: g.Opacity})
	wr := host(ref["ply_rows"])
	if len(rows) != len(wr) {
		t.Fatalf("PLY rows: %d values, want %d", len(rows), len(wr))
	}
	// Per column group: positions, colours and log scales as stored;
	// opacities through the sigmoid (upstream writes an infinite logit where
	// sigmoid rounds to 1 in F32 and a saturated logit is rounding noise;
	// Light clamps to ±16.64); quaternions up to sign. Near a 180° rotation
	// (|w| < 0.02 on either side) _matrix_to_quat divides by 4w, so there its
	// output (sign included) is rounding noise: those rows are counted, not
	// compared.
	sig := func(x float32) float64 { return 1 / (1 + math.Exp(-float64(x))) }
	groups := []struct {
		name   string
		lo, hi int
	}{{"xyz", 0, 3}, {"f_dc", 6, 9}, {"opacity", 9, 10}, {"log scale", 10, 13}, {"rotation", 13, 17}}
	flips, nearPi := 0, 0
	for _, gr := range groups {
		var md float64
		for r := 0; r < len(rows); r += 17 {
			if gr.name == "rotation" && math.Min(math.Abs(float64(wr[r+13])), math.Abs(float64(rows[r+13]))) < 0.02 {
				nearPi++
				continue
			}
			var dp, dm float64
			for k := gr.lo; k < gr.hi; k++ {
				a, b := rows[r+k], wr[r+k]
				if gr.name == "opacity" {
					dp = math.Max(dp, math.Abs(sig(a)-sig(b)))
					continue
				}
				dp = math.Max(dp, math.Abs(float64(a-b)))
				dm = math.Max(dm, math.Abs(float64(a+b)))
			}
			if gr.name == "rotation" && dm < dp {
				flips++
				dp = dm
			}
			md = math.Max(md, dp)
		}
		t.Logf("PLY %s from upstream's F32 decoder outputs: max diff %.3g", gr.name, md)
		if md > 1e-4 {
			t.Errorf("PLY %s differs by %.3g", gr.name, md)
		}
	}
	t.Logf("PLY: %d quaternions of opposite sign, %d near 180° (|w| < 0.02) skipped", flips, nearPi)
	if nearPi > len(rows)/17/50 {
		t.Errorf("PLY: %d quaternions with |w| < 0.02", nearPi)
	}
}
