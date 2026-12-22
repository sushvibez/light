package models

import (
	"encoding/json"
	"fmt"
	"github.com/sushvibez/light/internal/testfix"
	"image"
	_ "image/png"
	"math"
	"os"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

var ootdTiny = testfix.Path("../diffusion/testdata/ootd-tiny/")

// ootdRefInfo is ref.json: the run's settings and the scheduler's schedule.
type ootdRefInfo struct {
	Width, Height, Steps, Features int
	ImageGuidance                  float32 `json:"image_guidance"`
	Timesteps                      []int64
	Sigmas                         []float64
}

func ootdRef(t *testing.T) (map[string]*tensor.Tensor, ootdRefInfo) {
	t.Helper()
	var info ootdRefInfo
	raw, err := os.ReadFile(ootdTiny + "ref.json")
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &info); err != nil {
		t.Fatal(err)
	}
	f, err := os.Open(ootdTiny + "ref.safetensors")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	ref, _, err := safetensors.Load(f, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	return ref, info
}

// TestOOTDUniPCSchedule checks the Karras UniPC schedule OOTDiffusion
// builds (UniPCMultistepScheduler.from_config of its DPM-Solver config).
func TestOOTDUniPCSchedule(t *testing.T) {
	testfix.Need(t)
	_, info := ootdRef(t)
	s, err := newOOTDUniPC(info.Steps)
	if err != nil {
		t.Fatal(err)
	}
	if fmt.Sprint(s.Timesteps) != fmt.Sprint(info.Timesteps) {
		t.Errorf("timesteps %v, want %v", s.Timesteps, info.Timesteps)
	}
	for i, want := range info.Sigmas {
		if math.Abs(s.Sigmas[i]-want) > 1e-7*want {
			t.Errorf("sigma %d: %g, want %g", i, s.Sigmas[i], want)
		}
	}
}

// TestOOTDTinyMatchesReference runs OOTDiffusion with tiny random UNets,
// VAE, CLIP text and vision encoders against its own pipeline
// (scripts/verify/ref_ootd.py): hd and dc prompts, the outfitting UNet's
// features, the first vton output, the latents after each UniPC step and
// mask blend (4 steps, image guidance 2) and the image. CPU and WebGPU.
func TestOOTDTinyMatchesReference(t *testing.T) {
	testfix.Need(t)
	ref, info := ootdRef(t)
	load := func(n string) image.Image {
		f, err := os.Open(ootdTiny + n)
		if err != nil {
			t.Fatal(err)
		}
		defer f.Close()
		im, _, err := image.Decode(f)
		if err != nil {
			t.Fatal(err)
		}
		return im
	}
	person, garment, mimg := load("person.png"), load("garment.png"), load("mask.png")
	b := mimg.Bounds()
	mask := make([]bool, b.Dx()*b.Dy())
	for y := range b.Dy() {
		for x := range b.Dx() {
			r, _, _, _ := mimg.At(b.Min.X+x, b.Min.Y+y).RGBA()
			mask[y*b.Dx()+x] = r>>8 >= 127
		}
	}
	cmp := func(t *testing.T, name string, x *tensor.Tensor, want *tensor.Tensor, tol float64) {
		t.Helper()
		if x == nil {
			t.Fatalf("%s: not produced", name)
		}
		c, err := x.To(device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		if c, err = c.Contiguous(); err != nil {
			t.Fatal(err)
		}
		got, w := tensor.MustSlice[float32](c), tensor.MustSlice[float32](want)
		if len(got) != len(w) {
			t.Fatalf("%s: %d values (%v), want %d (%v)", name, len(got), x.Shape(), len(w), want.Shape())
		}
		var worst, scale float64
		for i := range w {
			worst = math.Max(worst, math.Abs(float64(got[i]-w[i])))
			scale = math.Max(scale, math.Abs(float64(w[i])))
		}
		t.Logf("%s: max |diff| %.2g of values up to %.3g", name, worst, scale)
		if worst > tol*math.Max(scale, 1) {
			t.Errorf("%s: max |diff| %g", name, worst)
		}
	}
	for _, dev := range testDevices() {
		for _, model := range []string{"hd", "dc"} {
			t.Run(dev.String()+"/"+model, func(t *testing.T) {
				o := OOTDLoadOptions{Repo: ootdTiny, Model: model, ImageEncoder: ootdTiny + "clip"}
				if model == "dc" { // the tiny repo has hd UNets only; dc differs in the prompt
					o.UNets = ootdTiny + "checkpoints/ootd/ootd_hd/checkpoint-36000"
				}
				m, err := LoadOOTD(o, dev)
				if err != nil {
					t.Fatal(err)
				}
				init, err := ref["init"].To(dev)
				if err != nil {
					t.Fatal(err)
				}
				var prompt, vton0 *tensor.Tensor
				var feats []*tensor.Tensor
				lats := map[int]*tensor.Tensor{}
				img, err := m.Generate(OOTDOptions{Person: person, Garment: garment, Mask: mask, Category: "upperbody",
					Width: info.Width, Height: info.Height, Steps: info.Steps, Guidance: info.ImageGuidance, Init: init,
					OnPrompt:   func(p *tensor.Tensor) { prompt = p },
					OnFeatures: func(f []*tensor.Tensor) { feats = f },
					OnVton:     func(v *tensor.Tensor) { vton0 = v },
					OnLatents:  func(i int, l *tensor.Tensor) { lats[i] = l }})
				if err != nil {
					t.Fatal(err)
				}
				cmp(t, "prompt", prompt, ref[model+"_prompt"], 1e-4)
				if model == "hd" {
					if len(feats) != info.Features {
						t.Fatalf("%d outfitting features, want %d", len(feats), info.Features)
					}
					for i, f := range feats {
						cmp(t, fmt.Sprintf("feature %d", i), f, ref[fmt.Sprintf("feature%d", i)], 1e-4)
					}
					cmp(t, "first vton output", vton0, ref["vton_out0"], 1e-4)
				}
				for i := range info.Steps {
					cmp(t, fmt.Sprintf("latents after step %d", i), lats[i], ref[fmt.Sprintf("%s_latents%d", model, i)], 1e-4)
				}
				// The reference image is (3, H, W); Light's (H, W, 3).
				want := ref[model+"_image"]
				H, W := want.Dim(1), want.Dim(2)
				wv := tensor.MustSlice[float32](want)
				hwc := make([]float32, len(wv))
				for ch := range 3 {
					for i := range H * W {
						hwc[3*i+ch] = wv[ch*H*W+i]
					}
				}
				wt, err := tensor.New(hwc, []int{H, W, 3}, device.CPU())
				if err != nil {
					t.Fatal(err)
				}
				cmp(t, "image", img, wt, 2e-4)
			})
		}
	}
}
