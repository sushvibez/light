package diffusion

import (
	"os"
	"testing"

	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/tensor"
)

// TestLeffaRealMatchesReference replays scripts/verify/ref_leffa_real.py
// (Leffa's own LeffaModel and LeffaPipeline on franciszzj/Leffa's
// virtual_tryon.pth, F32 on CUDA by default) with Light on CUDA from the
// reference's person, garment, mask and DensePose map (PNGs at the output
// size), its starting latents and its DDPM variance noise: the masked
// person and garment latents (posterior means), the latents after every
// step, the image, time per step and peak memory. REF_ONCE runs of the
// reference (ref_once in ref.json) are replayed with RefOnce.
//
// Bars (relative RMS): F32 reference and Light at F32 (the default):
// latents of the inputs 1e-3, step 1 3e-3, last step and image 2e-2;
// LIGHT_LEFFA_BF16=1 or a DTYPE=f16 reference: 2e-2, 3e-2, 8e-2, 8e-2.
// LIGHT_PORT_TOL_SCALE scales them.
//
//	LIGHT_LEFFA_REF=<out>/leffa [LIGHT_LEFFA_PIPE=<folder or repo>] \
//	  go test ./diffusion -run TestLeffaRealMatchesReference -v -timeout 60m
func TestLeffaRealMatchesReference(t *testing.T) {
	r := newImageReal(t, "leffa", "LIGHT_LEFFA_REF", "LIGHT_LEFFA_PIPE")
	wdt, f32 := dtype.F32, r.RawString("dtype") != "f16"
	if os.Getenv("LIGHT_LEFFA_BF16") != "" {
		wdt, f32 = dtype.BF16, false
	}
	tolE, tol1, tolN, tolI := tryonBars(f32)
	l, err := models.LoadLeffa(models.LeffaLoadOptions{Repo: r.repo, Weights: r.RawString("weights"), DType: wdt}, r.dev)
	if err != nil {
		t.Fatal(err)
	}
	r.Loaded()
	refOnce, _ := r.raw["ref_once"].(bool)
	res, err := l.Generate(models.LeffaOptions{Person: r.tryonPNG("person"), Garment: r.tryonPNG("garment"),
		Mask: r.tryonMask(), DensePose: r.tryonPNG("densepose"), Width: r.meta.Width, Height: r.meta.Height,
		Steps: r.meta.Steps, Guidance: float32(r.meta.Guidance), RefOnce: refOnce, Init: r.Noise("noise"),
		Noises: r.tryonNoises(), OnLatents: func(i int, x *tensor.Tensor) { r.Step(i, x) }})
	if err != nil {
		t.Fatal(err)
	}
	r.Generated()
	t.Logf("densepose: %s", r.RawString("densepose_source"))
	r.Compare("masked person latent", res.MaskedLatent, "masked_latent", tolE)
	r.Compare("garment latent", res.Garment, "ref_latent", tolE)
	r.CompareStepsTol(tol1, tolN)
	img, err := tryonNCHW(res.Image)
	if err != nil {
		t.Fatal(err)
	}
	r.Compare("image", img, "image", tolI)
	r.Finish(img)
}
