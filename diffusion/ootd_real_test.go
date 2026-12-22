package diffusion

import (
	"image"
	_ "image/jpeg"
	_ "image/png"
	"os"
	"path/filepath"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/tensor"
)

// TestOOTDRealMatchesReference replays scripts/verify/ref_ootd_real.py
// (OOTDiffusion's own OotdPipeline on levihsu/OOTDiffusion, CUDA, by
// default F32 as the UNets are stored) with Light on CUDA in the
// reference's dtype, for each model folder it wrote (<ref>/hd, <ref>/dc):
// the same person, garment and mask (OpenPose + the ATR / LIP parsers in
// the reference; Light reads its mask.png), the reference's starting
// latents, then the prompt conditioning (CLIP text states with the
// garment's image embedding), the latents after every UniPC step and mask
// blend, and the image.
//
// Bars (relative RMS): an F32 reference gets the portTolF32 bars (prompt
// 1e-3, first step 3e-3, last step 2e-2, image 2e-2); an F16 one
// (OOTD_DTYPE=f16, inference_ootd_*.py's dtype) the BF16 harness's
// (2e-2, 3e-2, 8e-2, 8e-2). LIGHT_PORT_TOL_SCALE scales them.
//
//	LIGHT_OOTD_REF=<out>/ootd go test ./diffusion -run TestOOTDRealMatchesReference -v -timeout 60m
func TestOOTDRealMatchesReference(t *testing.T) {
	base := os.Getenv("LIGHT_OOTD_REF")
	if base == "" {
		t.Skip("set LIGHT_OOTD_REF to the folder of scripts/verify/ref_ootd_real.py")
	}
	for _, variant := range []string{"hd", "dc"} {
		t.Run(variant, func(t *testing.T) {
			dir := filepath.Join(base, variant)
			if _, err := os.Stat(filepath.Join(dir, "ref.json")); err != nil {
				t.Skipf("no %s reference in %s", variant, base)
			}
			t.Setenv("LIGHT_OOTD_VARIANT_REF", dir)
			r := newImageReal(t, "ootd-"+variant, "LIGHT_OOTD_VARIANT_REF", "LIGHT_OOTD_PIPE")
			f32 := r.RawString("dtype") != "f16"
			dt := dtype.F32
			tolP, tol1, tolN, tolI := portTolF32Embeds, portTolF32Step1, portTolF32Latents, portTolF32Image
			// The prompt rows hold the garment's CLIP image embedding, which
			// moves a lot with the resize's uint8 rounding: on the release's
			// example garment transformers 4.36's processor (the reference's)
			// and 5.x's differ by one level in a few pixels, and their
			// embeddings by 0.6 %. Light lands 0.24 % from the reference.
			tolP = 1e-2
			if !f32 {
				dt = dtype.F16
				tolP, tol1, tolN, tolI = realTolEmbeds, realTolStep1, realTolLatents, realTolImage
			}
			m, err := models.LoadOOTD(models.OOTDLoadOptions{Repo: r.repo, Model: variant, DType: dt}, r.dev)
			if err != nil {
				t.Fatal(err)
			}
			r.Loaded()
			person, garment := ootdRealImage(t, dir, "person.png"), ootdRealImage(t, dir, "garment.png")
			mask := ootdRealMask(t, dir, "mask.png")
			var prompt *tensor.Tensor
			img, err := m.Generate(models.OOTDOptions{Person: person, Garment: garment, Mask: mask, Category: r.RawString("category"),
				Width: r.meta.Width, Height: r.meta.Height, Steps: r.meta.Steps, Guidance: float32(r.meta.Guidance), Init: r.Noise("noise"),
				OnPrompt:  func(p *tensor.Tensor) { prompt = p },
				OnLatents: func(i int, l *tensor.Tensor) { r.Step(i, l) }})
			if err != nil {
				t.Fatal(err)
			}
			r.Generated()
			r.Compare("prompt conditioning", prompt, "prompt_embeds", portTol(tolP))
			r.CompareStepsTol(portTol(tol1), portTol(tolN))
			nchw := ootdRealNCHW(t, img)
			r.Compare("image", nchw, "image", portTol(tolI))
			r.Finish(nchw)
		})
	}
}

// ootdRealImage decodes a PNG / JPEG of a reference folder.
func ootdRealImage(t *testing.T, dir, name string) image.Image {
	t.Helper()
	f, err := os.Open(filepath.Join(dir, name))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	im, _, err := image.Decode(f)
	if err != nil {
		t.Fatalf("%s: %v", name, err)
	}
	return im
}

// ootdRealMask reads a mask image: true where its red channel is >= 127.
func ootdRealMask(t *testing.T, dir, name string) []bool {
	t.Helper()
	im := ootdRealImage(t, dir, name)
	b := im.Bounds()
	mask := make([]bool, b.Dx()*b.Dy())
	for y := range b.Dy() {
		for x := range b.Dx() {
			v, _, _, _ := im.At(b.Min.X+x, b.Min.Y+y).RGBA()
			mask[y*b.Dx()+x] = v>>8 >= 127
		}
	}
	return mask
}

// ootdRealNCHW turns an (H, W, 3) image into (1, 3, H, W) on the CPU.
func ootdRealNCHW(t *testing.T, img *tensor.Tensor) *tensor.Tensor {
	t.Helper()
	v, err := hostF32(img)
	if err != nil {
		t.Fatal(err)
	}
	H, W := img.Dim(0), img.Dim(1)
	out := make([]float32, len(v))
	for ch := range 3 {
		for i := range H * W {
			out[ch*H*W+i] = v[3*i+ch]
		}
	}
	x, err := tensor.New(out, []int{1, 3, H, W}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	return x
}
