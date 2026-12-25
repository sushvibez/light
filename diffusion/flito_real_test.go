package diffusion

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// TestFLiToRealMatchesRelease compares Light's FLiTo with
// scripts/verify/ref_flito_real.py (the release's own classes on the real
// weights, F32), stage by stage, each stage fed the reference's input:
// the preprocessing of the same RGBA image, the image tokens, one generator
// step from the reference's noise, the voxel decoder, TRELLIS's structure
// decoder and its cells, and the Gaussians at the reference's cells.
//
// LIGHT_FLITO_REF is the reference's out dir; LIGHT_FLITO_IMAGE the image it
// read. Weights come from the Hub (apple/FLiTo, the DINOv2 and TRELLIS
// repos) unless LIGHT_FLITO_REPO, LIGHT_FLITO_DINOV2 or LIGHT_FLITO_TRELLIS
// name folders. Runs on CUDA when built with it (LIGHT_FLITO_CPU=1: CPU).
func TestFLiToRealMatchesRelease(t *testing.T) {
	dir := os.Getenv("LIGHT_FLITO_REF")
	if dir == "" {
		t.Skip("LIGHT_FLITO_REF not set")
	}
	cpu := device.CPU()
	ref, _, err := safetensors.LoadFiles([]string{filepath.Join(dir, "stages.safetensors")}, cpu)
	if err != nil {
		t.Fatal(err)
	}
	gs, _, err := safetensors.LoadFiles([]string{filepath.Join(dir, "gaussians.safetensors")}, cpu)
	if err != nil {
		t.Fatal(err)
	}
	var meta struct {
		Cells   int `json:"cells"`
		GSSaved int `json:"gs_saved"`
	}
	if raw, err := os.ReadFile(filepath.Join(dir, "ref.json")); err == nil {
		_ = json.Unmarshal(raw, &meta)
	}
	dev := cpu
	if os.Getenv("LIGHT_FLITO_CPU") != "1" {
		if g, err := device.CUDA(0); err == nil {
			dev = g
		}
	}
	repo := os.Getenv("LIGHT_FLITO_REPO")
	if repo == "" {
		repo = "apple/FLiTo"
	}
	p, err := LoadFLiToPipeline(repo, dev, FLiToLoadOptions{DINOv2: os.Getenv("LIGHT_FLITO_DINOV2"),
		Trellis: os.Getenv("LIGHT_FLITO_TRELLIS"), NoMatte: true})
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("device %v, %d reference cells", dev, meta.Cells)
	host := func(x *tensor.Tensor) []float32 {
		t.Helper()
		x, err := x.To(cpu)
		if err == nil {
			x, err = x.Contiguous()
		}
		if err != nil {
			t.Fatal(err)
		}
		return tensor.MustSlice[float32](x)
	}
	// cmp logs and checks the relative RMS error ‖got − want‖ / ‖want‖.
	cmp := func(name string, got, want []float32, bar float64) {
		t.Helper()
		if len(got) != len(want) {
			t.Fatalf("%s: %d values, want %d", name, len(got), len(want))
		}
		var d2, w2, mx float64
		for i := range want {
			d := float64(got[i]) - float64(want[i])
			d2 += d * d
			w2 += float64(want[i]) * float64(want[i])
			mx = math.Max(mx, math.Abs(d))
		}
		rel := math.Sqrt(d2 / math.Max(w2, 1e-30))
		t.Logf("%s: rel RMS %.2e, max |diff| %.2e", name, rel, mx)
		if rel > bar {
			t.Errorf("%s: rel RMS %.3g > %g", name, rel, bar)
		}
	}
	toDev := func(x *tensor.Tensor) *tensor.Tensor {
		t.Helper()
		y, err := x.To(dev)
		if err != nil {
			t.Fatal(err)
		}
		return y
	}

	// 1. preprocessing
	cr := host(ref["cond_rgba"]) // (S, S, 4) straight
	S := p.Size
	if img := os.Getenv("LIGHT_FLITO_IMAGE"); img != "" {
		rgb, alpha, _, err := p.Preprocess(trellisReadPNG(t, img))
		if err != nil {
			t.Fatal(err)
		}
		got, want := make([]float32, 4*S*S), make([]float32, 4*S*S)
		var mx float64
		for i := range S * S {
			for c := range 3 {
				got[i*4+c], want[i*4+c] = rgb[c*S*S+i]*alpha[i], cr[i*4+c]*cr[i*4+3]
			}
			got[i*4+3], want[i*4+3] = alpha[i], cr[i*4+3]
			for c := range 4 {
				mx = math.Max(mx, math.Abs(float64(got[i*4+c]-want[i*4+c])))
			}
		}
		cmp("preprocess (premultiplied RGBA)", got, want, 1e-5)
		if mx > 1e-4 {
			t.Errorf("preprocess: max |diff| %.3g", mx)
		}
	}

	// 2. image tokens from the reference's conditioning image
	rgbP, aP := make([]float32, 3*S*S), make([]float32, S*S)
	for i := range S * S {
		for c := range 3 {
			rgbP[c*S*S+i] = cr[i*4+c]
		}
		aP[i] = cr[i*4+3]
	}
	rt, _ := tensor.New(rgbP, []int{1, 3, S, S}, dev)
	at, _ := tensor.New(aP, []int{1, 1, S, S}, dev)
	cond, err := p.Model.Encoder.Encode(rt, at)
	if err != nil {
		t.Fatal(err)
	}
	cmp("image tokens", host(cond), host(ref["cond"]), 2e-3)

	// 3. one generator step from the reference's noise and tokens
	lat, err := p.Model.Generator.Sample(toDev(ref["noise"]), toDev(ref["cond"]), 1)
	if err != nil {
		t.Fatal(err)
	}
	cmp("latents", host(lat), host(ref["latents"]), 2e-3)

	// 4. voxel decoder, structure decoder, cells
	ss, err := p.Model.Voxel.Forward(toDev(ref["latents"]))
	if err != nil {
		t.Fatal(err)
	}
	cmp("structure latent", host(ss), host(ref["ss_latent"]), 2e-3)
	logits, err := p.SSDec.Forward(toDev(ref["ss_latent"]))
	if err != nil {
		t.Fatal(err)
	}
	cmp("occupancy logits", host(logits), host(ref["logits"]), 2e-3)
	want := host(ref["cells"])
	same, err := models.FLiToOccupied(ref["logits"])
	if err != nil {
		t.Fatal(err)
	}
	if len(same)*3 != len(want) {
		t.Fatalf("cells from the reference's logits: %d, want %d", len(same), len(want)/3)
	}
	for i, c := range same {
		for d := range 3 {
			if c[d] != want[3*i+d] {
				t.Fatalf("cell %d: %v, want %v", i, c, want[3*i:3*i+3])
			}
		}
	}
	mine, err := models.FLiToOccupied(logits)
	if err != nil {
		t.Fatal(err)
	}
	refSet := map[[3]float32]bool{}
	for _, c := range same {
		refSet[c] = true
	}
	common := 0
	for _, c := range mine {
		if refSet[c] {
			common++
		}
	}
	t.Logf("cells: Light's logits give %d, the reference %d, %d in common", len(mine), len(same), common)
	if f := float64(common) / float64(max(len(mine), len(same))); f < 0.995 {
		t.Errorf("cells: only %.4f in common", f)
	}

	// 5. Gaussians at the reference's cells
	g, err := p.Model.GS.Decode(toDev(ref["latents"]), same)
	if err != nil {
		t.Fatal(err)
	}
	n := meta.GSSaved
	if n == 0 {
		n = gs["xyz_w"].Dim(0)
	}
	K := len(g.Opacity) / len(same)
	nsh := (g.SHDegree + 1) * (g.SHDegree + 1)
	cmp("gaussian xyz", g.XYZ[:n*K*3], host(gs["xyz_w"]), 2e-3)
	cmp("gaussian rotation", g.Rotation[:n*K*4], host(gs["quaternion"]), 5e-3)
	cmp("gaussian scaling", g.Scaling[:n*K*3], host(gs["scaling"]), 5e-3)
	cmp("gaussian opacity", g.Opacity[:n*K], host(gs["opacity"]), 5e-3)
	cmp("gaussian SH", g.SH[:n*K*nsh*3], host(gs["rgb_sh"]), 5e-3)
}
