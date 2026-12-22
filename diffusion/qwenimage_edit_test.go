package diffusion

import (
	"encoding/json"
	"github.com/sushvibez/light/internal/testfix"
	"image"
	_ "image/png"
	"math"
	"os"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/tensor"
)

// qwenEditRef is scripts/verify/ref_qwenimage_edit_pipe.py's output.
type qwenEditRef struct {
	Prompt, Negative     string
	Width, Height, Steps int
	TrueCFG              float32 `json:"true_cfg"`
	CondArea             int     `json:"condition_area"`
	VAEArea              int     `json:"vae_area"`
	Latents              []float32
	LatentsShape         []int     `json:"latents_shape"`
	Embeds               []float32 `json:"embeds"`
	EmbedsShape          []int     `json:"embeds_shape"`
	NegEmbeds            []float32 `json:"neg_embeds"`
	NegShape             []int     `json:"neg_embeds_shape"`
	Sigmas               []float32
	VCond0F              []float32 `json:"v_cond0"`
	VNeg0F               []float32 `json:"v_neg0"`
	Image                []float32
	ImageShape           []int `json:"image_shape"`
}

func maxDiff(got, want []float32) (worst, scale float64) {
	for i := range want {
		worst = math.Max(worst, math.Abs(float64(got[i]-want[i])))
		scale = math.Max(scale, math.Abs(float64(want[i])))
	}
	return
}

// TestQwenImageEditTinyMatchesReference runs a tiny Qwen-Image-Edit-2509
// pipeline (two condition images, true CFG, 3 steps) against diffusers:
// the vision tower and Qwen2.5-VL text encoder's prompt states, the first
// step's conditional and negative velocities, and the decoded image.
func TestQwenImageEditTinyMatchesReference(t *testing.T) {
	testfix.Need(t)
	raw, err := os.ReadFile("testdata/qwenimage-edit-tiny.json")
	if err != nil {
		t.Fatal(err)
	}
	var ref qwenEditRef
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	tj, err := hub.Download("Qwen/Qwen-Image-Edit-2509", "main", "processor/tokenizer.json")
	if err != nil {
		t.Skipf("tokenizer: %v", err)
	}
	var imgs []image.Image
	for _, n := range []string{"testdata/edit-a.png", "testdata/edit-b.png"} {
		f, err := os.Open(n)
		if err != nil {
			t.Fatal(err)
		}
		img, _, err := image.Decode(f)
		f.Close()
		if err != nil {
			t.Fatal(err)
		}
		imgs = append(imgs, img)
	}
	for _, dev := range testDevices() {
		t.Run(dev.String(), func(t *testing.T) {
			p, err := LoadQwenImageEdit(testfix.Path("testdata/qwenimage-edit-tiny-pipe"), dev, QwenImageEditLoadOptions{TokenizerJSON: tj})
			if err != nil {
				t.Fatal(err)
			}
			lat, err := tensor.New(ref.Latents, ref.LatentsShape, dev)
			if err != nil {
				t.Fatal(err)
			}
			var v0 []float32
			res, err := p.Generate(QwenImageEditOptions{Prompt: ref.Prompt, Negative: ref.Negative, Images: imgs,
				TrueCFG: ref.TrueCFG, Steps: ref.Steps, Width: ref.Width, Height: ref.Height, Latents: lat,
				ConditionArea: ref.CondArea, VAEArea: ref.VAEArea,
				OnStep: func(step int, x, v *tensor.Tensor) {
					if step == 0 {
						c, _ := v.To(device.CPU())
						v0 = tensor.MustSlice[float32](c)
					}
				}})
			if err != nil {
				t.Fatal(err)
			}
			check := func(name string, x *tensor.Tensor, want []float32, shape []int, tol float64) {
				t.Helper()
				c, err := x.To(device.CPU())
				if err != nil {
					t.Fatal(err)
				}
				got := tensor.MustSlice[float32](c)
				if len(got) != len(want) {
					t.Fatalf("%s: shape %v, want %v", name, x.Shape(), shape)
				}
				w, s := maxDiff(got, want)
				t.Logf("%s: max |diff| %.2g of values up to %.3g", name, w, s)
				if w > tol*math.Max(s, 1) {
					t.Errorf("%s: max |diff| %g", name, w)
				}
			}
			check("prompt states", res.Embeds, ref.Embeds, ref.EmbedsShape, 1e-4)
			check("negative states", res.NegEmb, ref.NegEmbeds, ref.NegShape, 1e-4)
			for i, sg := range ref.Sigmas {
				if got := res.Sigmas[i]; math.Abs(float64(got-sg)) > 1e-6 {
					t.Errorf("sigma %d: %g, want %g", i, got, sg)
				}
			}
			// The guided first-step velocity from the reference's two.
			want := make([]float32, len(ref.VCond0F))
			for i := range want {
				want[i] = ref.VNeg0F[i] + ref.TrueCFG*(ref.VCond0F[i]-ref.VNeg0F[i])
			}
			C := ref.LatentsShape[2]
			for tok := 0; tok < len(want)/C; tok++ {
				var nc, ng float64
				for j := range C {
					nc += float64(ref.VCond0F[tok*C+j]) * float64(ref.VCond0F[tok*C+j])
					ng += float64(want[tok*C+j]) * float64(want[tok*C+j])
				}
				r := float32(math.Sqrt(nc / ng))
				for j := range C {
					want[tok*C+j] *= r
				}
			}
			w, s := maxDiff(v0, want)
			t.Logf("guided velocity: max |diff| %.2g of values up to %.3g", w, s)
			if w > 1e-4*math.Max(s, 1) {
				t.Errorf("guided velocity: max |diff| %g", w)
			}
			check("image", res.Image, ref.Image, ref.ImageShape, 2e-4)
		})
	}
}

// TestQwenImageEditLoRATinyMatchesReference runs the tiny pipeline with a
// few-step LoRA in Lightning's layout (every block linear, img_mod / txt_mod
// included) on Lightning's schedule (shift 3, no terminal stretch, true CFG
// 1, 2 steps) against diffusers' load_lora_weights
// (scripts/verify/ref_qwenimage_edit_lora.py).
func TestQwenImageEditLoRATinyMatchesReference(t *testing.T) {
	testfix.Need(t)
	raw, err := os.ReadFile("testdata/qwenimage-edit-tiny-lora.json")
	if err != nil {
		t.Fatal(err)
	}
	var ref struct {
		Prompt               string
		Width, Height, Steps int
		Shift                float64
		CondArea             int `json:"condition_area"`
		VAEArea              int `json:"vae_area"`
		Latents              []float32
		LatentsShape         []int `json:"latents_shape"`
		Sigmas               []float32
		V0                   []float32 `json:"v0"`
		Image                []float32
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	tj, err := hub.Download("Qwen/Qwen-Image-Edit-2509", "main", "processor/tokenizer.json")
	if err != nil {
		t.Skipf("tokenizer: %v", err)
	}
	var imgs []image.Image
	for _, n := range []string{"testdata/edit-a.png", "testdata/edit-b.png"} {
		f, err := os.Open(n)
		if err != nil {
			t.Fatal(err)
		}
		img, _, err := image.Decode(f)
		f.Close()
		if err != nil {
			t.Fatal(err)
		}
		imgs = append(imgs, img)
	}
	for _, dev := range testDevices() {
		t.Run(dev.String(), func(t *testing.T) {
			p, err := LoadQwenImageEdit(testfix.Path("testdata/qwenimage-edit-tiny-pipe"), dev, QwenImageEditLoadOptions{TokenizerJSON: tj,
				Loras: []FluxLoRA{{Path: "testdata/qwenimage-edit-tiny-lora.safetensors", Scale: 1}}})
			if err != nil {
				t.Fatal(err)
			}
			lat, err := tensor.New(ref.Latents, ref.LatentsShape, dev)
			if err != nil {
				t.Fatal(err)
			}
			var v0 []float32
			res, err := p.Generate(QwenImageEditOptions{Prompt: ref.Prompt, Images: imgs, TrueCFG: 1, Steps: ref.Steps,
				Width: ref.Width, Height: ref.Height, Latents: lat, ConditionArea: ref.CondArea, VAEArea: ref.VAEArea,
				Shift: ref.Shift, NoShiftTerminal: true,
				OnStep: func(step int, x, v *tensor.Tensor) {
					if step == 0 {
						c, _ := v.To(device.CPU())
						v0 = tensor.MustSlice[float32](c)
					}
				}})
			if err != nil {
				t.Fatal(err)
			}
			if res.NegEmb != nil {
				t.Error("true CFG 1 encoded a negative prompt")
			}
			for i, sg := range ref.Sigmas {
				if got := res.Sigmas[i]; math.Abs(float64(got-sg)) > 1e-6 {
					t.Errorf("sigma %d: %g, want %g", i, got, sg)
				}
			}
			w, s := maxDiff(v0, ref.V0)
			t.Logf("velocity with the LoRA: max |diff| %.2g of values up to %.3g", w, s)
			if w > 1e-4*math.Max(s, 1) {
				t.Errorf("velocity: max |diff| %g", w)
			}
			c, err := res.Image.To(device.CPU())
			if err != nil {
				t.Fatal(err)
			}
			w, s = maxDiff(tensor.MustSlice[float32](c), ref.Image)
			t.Logf("image: max |diff| %.2g of values up to %.3g", w, s)
			if w > 2e-4*math.Max(s, 1) {
				t.Errorf("image: max |diff| %g", w)
			}
		})
	}
}
