package diffusion

import (
	"os"
	"testing"

	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/tensor"
)

// TestIDMVTONRealMatchesReference replays scripts/verify/ref_idm_vton_real.py
// (IDM-VTON's own pipeline on yisol/IDM-VTON, F32 on CUDA by default) with
// Light on CUDA from the reference's person, garment, mask and pose map
// (PNGs at the output size), its starting latents and its DDPM variance
// noise: the masked person, pose and garment latents (posterior means),
// CLIP's penultimate garment states and the Resampler's tokens, the
// latents after every step, the image, time per step and peak memory
// (image_real_check_test.go).
//
// Bars (relative RMS): with an F32 reference and Light's F32 UNets (the
// default), conditioning 1e-3, step 1 3e-3, last step and image 2e-2; with
// LIGHT_IDM_VTON_BF16=1 (BF16 UNets) or a DTYPE=f16 reference, the image
// checks' BF16 bars (2e-2, 3e-2, 8e-2, 8e-2). LIGHT_PORT_TOL_SCALE scales
// them all.
//
//	LIGHT_IDM_VTON_REF=<out>/idm_vton [LIGHT_IDM_VTON_PIPE=<folder or repo>] \
//	  go test ./diffusion -run TestIDMVTONRealMatchesReference -v -timeout 60m
func TestIDMVTONRealMatchesReference(t *testing.T) {
	r := newImageReal(t, "idm_vton", "LIGHT_IDM_VTON_REF", "LIGHT_IDM_VTON_PIPE")
	wdt, f32 := dtype.F32, r.RawString("dtype") != "f16"
	if os.Getenv("LIGHT_IDM_VTON_BF16") != "" {
		wdt, f32 = dtype.BF16, false
	}
	tolE, tol1, tolN, tolI := tryonBars(f32)
	m, err := models.LoadIDMVTON(models.IDMVTONLoadOptions{Repo: r.repo, DType: wdt}, r.dev)
	if err != nil {
		t.Fatal(err)
	}
	r.Loaded()
	res, err := m.Generate(models.IDMVTONOptions{Person: r.tryonPNG("person"), Garment: r.tryonPNG("garment"),
		Pose: r.tryonPNG("pose"), Mask: r.tryonMask(), Description: r.meta.Prompt, Negative: r.RawString("negative"),
		Width: r.meta.Width, Height: r.meta.Height, Steps: r.meta.Steps, Guidance: float32(r.meta.Guidance),
		Init: r.Noise("noise"), Noises: r.tryonNoises(), OnLatents: func(i int, x *tensor.Tensor) { r.Step(i, x) }})
	if err != nil {
		t.Fatal(err)
	}
	r.Generated()
	r.Compare("masked person latent", res.MaskedLatent, "masked_latent", tolE)
	r.Compare("pose latent", res.PoseLatent, "pose_latent", tolE)
	r.Compare("garment latent", res.GarmentLatent, "garment_latent", tolE)
	r.Compare("CLIP penultimate states", res.ImageHidden, "image_hidden", tolE)
	r.Compare("IP-Adapter tokens", res.IPTokens, "ip_tokens", tolE)
	r.CompareStepsTol(tol1, tolN)
	img, err := tryonNCHW(res.Image)
	if err != nil {
		t.Fatal(err)
	}
	r.Compare("image", img, "image", tolI)
	r.Finish(img)
}
