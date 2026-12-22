package diffusion

import (
	"os"
	"strings"
	"testing"

	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/tensor"
)

// TestCatVTONRealMatchesReference replays scripts/verify/ref_catvton_real.py
// (CatVTONPipeline on SD 1.5 inpainting's FP16 UNet + zhengchong/CatVTON's
// attention + sd-vae-ft-mse, F32 on CUDA) with Light on CUDA from the
// reference's person, garment and mask (PNGs at the output size: the mask
// is CatVTON's own AutoMasker's for tops, blurred and binarized as its app
// does, when the reference could run it; mask_source says), its starting
// latents and its DDIM (eta 1) variance noise: the masked person and
// garment latents (posterior means), the stacked latents after every step,
// the image, time per step and peak memory.
//
// Bars (relative RMS): Light at F32 (the default) against the F32
// reference: input latents 1e-3, step 1 3e-3, last step and image 2e-2;
// LIGHT_CATVTON_BF16=1: 2e-2, 3e-2, 8e-2, 8e-2. LIGHT_PORT_TOL_SCALE
// scales them.
//
//	LIGHT_CATVTON_REF=<out>/catvton [LIGHT_CATVTON_PIPE=<base repo or folder>] \
//	  go test ./diffusion -run TestCatVTONRealMatchesReference -v -timeout 60m
func TestCatVTONRealMatchesReference(t *testing.T) {
	r := newImageReal(t, "catvton", "LIGHT_CATVTON_REF", "LIGHT_CATVTON_PIPE")
	wdt, f32 := dtype.F32, true
	if os.Getenv("LIGHT_CATVTON_BF16") != "" {
		wdt, f32 = dtype.BF16, false
	}
	tolE, tol1, tolN, tolI := tryonBars(f32)
	if !strings.HasPrefix(r.RawString("mask_source"), "CatVTON AutoMasker") {
		t.Logf("the reference's mask is %q, not CatVTON's AutoMasker's", r.RawString("mask_source"))
	}
	c, err := models.LoadCatVTON(models.CatVTONLoadOptions{Base: r.repo, Attention: r.RawString("attention"),
		Version: r.RawString("version"), VAE: r.RawString("vae"), DType: wdt}, r.dev)
	if err != nil {
		t.Fatal(err)
	}
	r.Loaded()
	res, err := c.Generate(models.CatVTONOptions{Person: r.tryonPNG("person"), Garment: r.tryonPNG("garment"),
		Mask: r.tryonMask(), Width: r.meta.Width, Height: r.meta.Height, Steps: r.meta.Steps,
		Guidance: float32(r.meta.Guidance), Eta: r.RawFloat("eta", 1), Init: r.Noise("noise"), Noises: r.tryonNoises(),
		OnLatents: func(i int, x *tensor.Tensor) { r.Step(i, x) }})
	if err != nil {
		t.Fatal(err)
	}
	r.Generated()
	r.Compare("masked person latent", res.MaskedLatent, "masked_latent", tolE)
	r.Compare("garment latent", res.Garment, "condition_latent", tolE)
	r.CompareStepsTol(tol1, tolN)
	img, err := tryonNCHW(res.Image)
	if err != nil {
		t.Fatal(err)
	}
	r.Compare("image", img, "image", tolI)
	r.Finish(img)
}
