package diffusion

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/models"
)

// TestStableVITONRealMatchesReference replays
// scripts/verify/ref_stableviton_real.py (StableVITON's own ControlLDM with
// VITONHD.ckpt, F32 on CUDA, inference.py's PLMS at guidance 1) with Light
// on CUDA at F32 on the same VITON-HD inputs (person, agnostic, mask,
// DensePose map, garment, copied into the folder) and the reference's
// q_sample noise: the garment's CLIP image context, the first-stage
// conditions (agnostic latent, mask, DensePose latent), the person latent,
// x_T, the final latent and the image. Light reports no per-step latents
// here; the steps are timed.
//
// Bars (relative RMS, F32 against F32): context and conditions 1e-3
// (portTolF32Embeds), x_T 3e-3 (portTolF32Step1), final latent and image
// 2e-2 (portTolF32Latents / Image); LIGHT_PORT_TOL_SCALE scales them.
// LIGHT_STABLEVITON_CKPT names VITONHD.ckpt (default: the Hub's, from the
// HF cache the reference filled).
//
//	LIGHT_STABLEVITON_REF=<out>/stableviton go test ./diffusion -run TestStableVITONRealMatchesReference -v -timeout 60m
func TestStableVITONRealMatchesReference(t *testing.T) {
	r := newImageReal(t, "stableviton", "LIGHT_STABLEVITON_REF", "LIGHT_STABLEVITON_PIPE")
	m, err := models.LoadStableVITON(models.StableVITONLoadOptions{Path: os.Getenv("LIGHT_STABLEVITON_CKPT"), DType: dtype.F32}, r.dev)
	if err != nil {
		t.Fatal(err)
	}
	r.Loaded()
	in := func(name string) string {
		m, _ := filepath.Glob(filepath.Join(r.dir, name+".*"))
		if len(m) == 0 {
			t.Fatalf("no %s.* in %s", name, r.dir)
		}
		return filepath.Base(m[0])
	}
	noise := trellis2RealF32(t, r, "noise")
	res, err := m.Generate(models.StableVITONOptions{
		Person: ootdRealImage(t, r.dir, in("person")), Agnostic: ootdRealImage(t, r.dir, in("agnostic")),
		Mask: ootdRealMask(t, r.dir, in("mask")), DensePose: ootdRealImage(t, r.dir, in("densepose")),
		Garment: ootdRealImage(t, r.dir, in("garment")), Width: r.meta.Width, Height: r.meta.Height, Steps: r.meta.Steps,
		Guidance: 1, Noise: noise, OnStep: func(i, n int) { r.Step(i, nil) }})
	if err != nil {
		t.Fatal(err)
	}
	r.Generated()
	r.Compare("garment context", res.Context, "context", portTol(portTolF32Embeds))
	r.Compare("first-stage conditions", res.FirstStageCond, "first_stage_cond", portTol(portTolF32Embeds))
	r.Compare("person latent", res.PersonLatent, "person_latent", portTol(portTolF32Embeds))
	r.Compare("x_T", res.Start, "start", portTol(portTolF32Step1))
	r.Compare("final latent", res.Latent, "latents", portTol(portTolF32Latents))
	img := ootdRealNCHW(t, res.Image)
	r.Compare("image", img, "image", portTol(portTolF32Image))
	r.Finish(img)
}
