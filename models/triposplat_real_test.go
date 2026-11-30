package models

import (
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"

	"light/device"
	"light/dtype"
	"light/nn"
	"light/ops"
	"light/safetensors"
	"light/splat"
	"light/tensor"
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
	want := host(ref["anchors_half"])
	same := 0
	for i := 0; i < len(want); i += 3 {
		if anchors[i] == want[i] && anchors[i+1] == want[i+1] && anchors[i+2] == want[i+2] {
			same++
		}
	}
	t.Logf("anchors (rand 0.5): %d / %d identical", same, len(want)/3)
	if same < len(want)/3*99/100 {
		t.Errorf("anchors: only %d / %d identical", same, len(want)/3)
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
	var md float64
	for i := range rows {
		md = math.Max(md, math.Abs(float64(rows[i]-wr[i]))/math.Max(1, math.Abs(float64(wr[i]))))
	}
	t.Logf("PLY rows from upstream's F32 decoder outputs: max rel diff %.3g", md)
	if md > 1e-4 {
		t.Errorf("PLY rows differ by %.3g", md)
	}
}
