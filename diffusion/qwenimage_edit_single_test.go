package diffusion

import (
	"encoding/json"
	"github.com/sushvibez/light/internal/testfix"
	"github.com/sushvibez/light/internal/testtmp"
	"image"
	_ "image/png"
	"io/fs"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/tensor"
)

// The first Qwen-Image-Edit's prompt (diffusers' QwenImageEditPipeline)
// holds its one image's tokens unlabelled; 2509 / 2511 label each image.
func TestQwenEditPictures(t *testing.T) {
	const tok = "<|vision_start|><|image_pad|><|vision_end|>"
	if got := qwenEditPictures(1, true); got != tok {
		t.Errorf("single: %q", got)
	}
	if got, want := qwenEditPictures(2, false), "Picture 1: "+tok+"Picture 2: "+tok; got != want {
		t.Errorf("plus: %q, want %q", got, want)
	}
}

// TestQwenImageEditSingleTinyMatchesReference runs the tiny pipeline as the
// first Qwen-Image-Edit (model_index QwenImageEditPipeline: one image, no
// "Picture 1:" label, the vision tower reading the image at the VAE's area)
// against diffusers' QwenImageEditPipeline
// (scripts/verify/ref_qwenimage_edit_single.py): both prompt states with
// the image's vision tokens, the sigmas, the latents after every step and
// the decoded image, at true CFG 2.5 for 3 steps.
func TestQwenImageEditSingleTinyMatchesReference(t *testing.T) {
	testfix.Need(t)
	raw, err := os.ReadFile("testdata/qwenimage-edit-tiny-single.json")
	if err != nil {
		t.Fatal(err)
	}
	var ref struct {
		Prompt, Negative     string
		Width, Height, Steps int
		TrueCFG              float32 `json:"true_cfg"`
		VAEArea              int     `json:"vae_area"`
		Grid                 []int
		ImgShapes            [][]int   `json:"img_shapes"`
		Latents              []float32 `json:"latents"`
		LatentsShape         []int     `json:"latents_shape"`
		Embeds               []float32 `json:"embeds"`
		EmbedsShape          []int     `json:"embeds_shape"`
		NegEmbeds            []float32 `json:"neg_embeds"`
		NegShape             []int     `json:"neg_embeds_shape"`
		Sigmas               []float32
		StepLatents          [][]float32 `json:"step_latents"`
		Image                []float32
		ImageShape           []int `json:"image_shape"`
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	tj, err := hub.Download("Qwen/Qwen-Image-Edit-2509", "main", "processor/tokenizer.json")
	if err != nil {
		t.Skipf("tokenizer: %v", err)
	}
	// The tiny 2509 pipeline's components under a QwenImageEditPipeline index.
	dir := testtmp.Dir(t)
	src := testfix.Path("testdata/qwenimage-edit-tiny-pipe")
	src = testfix.Real(src)
	if err := filepath.WalkDir(src, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		rel, _ := filepath.Rel(src, path)
		dst := filepath.Join(dir, rel)
		if d.IsDir() {
			return os.MkdirAll(dst, 0o755)
		}
		b, err := os.ReadFile(path)
		if err != nil {
			return err
		}
		if rel == "model_index.json" {
			b = []byte(strings.Replace(string(b), `"QwenImageEditPlusPipeline"`, `"QwenImageEditPipeline"`, 1))
		}
		return os.WriteFile(dst, b, 0o644)
	}); err != nil {
		t.Fatal(err)
	}
	f, err := os.Open("testdata/edit-a.png")
	if err != nil {
		t.Fatal(err)
	}
	img, _, err := image.Decode(f)
	f.Close()
	if err != nil {
		t.Fatal(err)
	}
	if n := ref.Grid[0] * ref.Grid[1] * ref.Grid[2] / 4; ref.EmbedsShape[0] <= n {
		t.Fatalf("reference prompt states %v hold no %d vision tokens", ref.EmbedsShape, n)
	}
	for _, dev := range testDevices() {
		t.Run(dev.String(), func(t *testing.T) {
			p, err := LoadQwenImageEdit(dir, dev, QwenImageEditLoadOptions{TokenizerJSON: tj})
			if err != nil {
				t.Fatal(err)
			}
			if !p.Single {
				t.Fatal("a QwenImageEditPipeline index did not load as Single")
			}
			if _, err := p.Generate(QwenImageEditOptions{Prompt: ref.Prompt, Images: []image.Image{img, img}}); err == nil {
				t.Error("two images accepted by the single-image pipeline")
			}
			lat, err := tensor.New(ref.Latents, ref.LatentsShape, dev)
			if err != nil {
				t.Fatal(err)
			}
			cpu := func(x *tensor.Tensor) []float32 {
				t.Helper()
				c, err := x.To(device.CPU())
				if err != nil {
					t.Fatal(err)
				}
				return tensor.MustSlice[float32](c)
			}
			steps := make([][]float32, ref.Steps)
			res, err := p.Generate(QwenImageEditOptions{Prompt: ref.Prompt, Negative: ref.Negative, Images: []image.Image{img},
				TrueCFG: ref.TrueCFG, Steps: ref.Steps, Width: ref.Width, Height: ref.Height, Latents: lat,
				VAEArea: ref.VAEArea, // the vision area follows it
				OnStep:  func(step int, x, v *tensor.Tensor) { steps[step] = cpu(x) }})
			if err != nil {
				t.Fatal(err)
			}
			check := func(name string, got, want []float32, shape []int, tol float64) {
				t.Helper()
				if len(got) != len(want) {
					t.Fatalf("%s: %d values, want %d (%v)", name, len(got), len(want), shape)
				}
				w, s := maxDiff(got, want)
				t.Logf("%s: max |diff| %.2g of values up to %.3g", name, w, s)
				if w > tol*math.Max(s, 1) {
					t.Errorf("%s: max |diff| %g", name, w)
				}
			}
			if !equalInts(res.Embeds.Shape().Dims()[1:], ref.EmbedsShape) {
				t.Fatalf("prompt states %v, want (1, %v)", res.Embeds.Shape(), ref.EmbedsShape)
			}
			check("prompt states", cpu(res.Embeds), ref.Embeds, ref.EmbedsShape, 1e-4)
			check("negative states", cpu(res.NegEmb), ref.NegEmbeds, ref.NegShape, 1e-4)
			for i, sg := range ref.Sigmas {
				if got := res.Sigmas[i]; math.Abs(float64(got-sg)) > 1e-6 {
					t.Errorf("sigma %d: %g, want %g", i, got, sg)
				}
			}
			for i, want := range ref.StepLatents {
				check("latents after step "+string(rune('0'+i)), steps[i], want, ref.LatentsShape, 1e-4)
			}
			check("image", cpu(res.Image), ref.Image, ref.ImageShape, 1e-4)
		})
	}
}

func equalInts(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}
