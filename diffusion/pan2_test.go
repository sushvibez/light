package diffusion

import (
	"encoding/json"
	"image/png"
	"math"
	"os"
	"strings"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/internal/testfix"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/npy"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/tokenizer"
)

var pan2Tiny = testfix.Path("../models/testdata/pan2-tiny")

type pan2Case struct {
	Steps      int     `json:"steps"`
	Guidance   float32 `json:"guidance"`
	Shift      float32 `json:"shift"`
	Template   string  `json:"template"`
	Prompt     string  `json:"prompt"`
	PromptIDs  []int64 `json:"prompt_ids"`
	PromptCrop int     `json:"prompt_crop"`
}

func readPAN2Case(t *testing.T) pan2Case {
	t.Helper()
	raw, err := os.ReadFile(pan2Tiny + "/case.json")
	if err != nil {
		t.Fatal(err)
	}
	var c pan2Case
	if err := json.Unmarshal(raw, &c); err != nil {
		t.Fatal(err)
	}
	return c
}

func pan2TinyNpy(t *testing.T, name string) *tensor.Tensor {
	t.Helper()
	x, err := npy.ReadFile(pan2Tiny+"/"+name+".npy", device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	return x
}

// TestPAN2DenoiseTinyMatchesDiffusers runs three guided Euler steps with
// the first latent frame given (image to video) against PAN2's denoise loop
// with diffusers' FlowMatchEulerDiscreteScheduler (scripts/verify/ref_pan2.py).
func TestPAN2DenoiseTinyMatchesDiffusers(t *testing.T) {
	c := readPAN2Case(t)
	tr, err := models.LoadPAN2Transformer(pan2Tiny+"/transformer", device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	got, err := PAN2Denoise(tr, pan2TinyNpy(t, "noise"), pan2TinyNpy(t, "cond"), pan2TinyNpy(t, "pos"), pan2TinyNpy(t, "neg"),
		PAN2Sigmas(c.Steps, c.Shift), c.Guidance, 1, nil)
	if err != nil {
		t.Fatal(err)
	}
	g, w := tensor.MustSlice[float32](got), tensor.MustSlice[float32](pan2TinyNpy(t, "latents"))
	var num, den float64
	for i := range w {
		d := float64(g[i] - w[i])
		num += d * d
		den += float64(w[i]) * float64(w[i])
	}
	rel := math.Sqrt(num / den)
	t.Logf("latents after %d steps: relative L2 %.2e", c.Steps, rel)
	if rel > 1e-5 {
		t.Fatalf("latents off by %.2e", rel)
	}
}

// TestPAN2PromptTemplate checks the chat-template text against
// transformers' apply_chat_template with the release's template, and, with
// IFM/PAN2's tokenizer in the HF cache, the token ids and the crop.
func TestPAN2PromptTemplate(t *testing.T) {
	c := readPAN2Case(t)
	if got := PAN2Template(c.Prompt); got != c.Template {
		t.Fatalf("template\n%q\nwant\n%q", got, c.Template)
	}
	if n := PAN2NegativePrompt(121, 24); !strings.Contains(n, `"time_range_sec":"0 to 5"`) || strings.Contains(n, "@@") {
		t.Fatalf("negative prompt spans: %.200s", n)
	}
	if n := PAN2NegativePrompt(81, 24); !strings.Contains(n, `"0 to 3.33333"`) {
		t.Fatal("negative prompt: (81 - 1) / 24 not written as Python's :g")
	}
	path, err := hub.Download("IFM/PAN2", "main", "tokenizer/tokenizer.json")
	if err != nil {
		t.Skip("IFM/PAN2's tokenizer not in the HF cache")
	}
	tok, err := tokenizer.Load(path)
	if err != nil {
		t.Fatal(err)
	}
	ids, crop, err := PAN2PromptIDs(tok, c.Prompt, 1536)
	if err != nil {
		t.Fatal(err)
	}
	if crop != c.PromptCrop || len(ids) != len(c.PromptIDs) {
		t.Fatalf("crop %d of %d ids, want %d of %d", crop, len(ids), c.PromptCrop, len(c.PromptIDs))
	}
	for i := range ids {
		if ids[i] != c.PromptIDs[i] {
			t.Fatalf("id %d: %d, want %d", i, ids[i], c.PromptIDs[i])
		}
	}
}

// TestPAN2GenerateTinyImageToVideo runs the whole pipeline but the text
// encoder on tiny weights (the tiny transformer, a tiny Wan 2.2 VAE) from a
// first frame: the conditioning holds the frame's normalised latents and
// the mask in latent frame 0 only, and the clip has the asked shape in [0, 1].
func TestPAN2GenerateTinyImageToVideo(t *testing.T) {
	vaeDir := testfix.Path("../models/testdata/wan-vae-tiny/wan22")
	if _, err := os.Stat(vaeDir + "/config.json"); err != nil {
		t.Skip("the tiny Wan 2.2 VAE needs testdata/full")
	}
	vae, err := models.LoadWanVAE(vaeDir, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	tr, err := models.LoadPAN2Transformer(pan2Tiny+"/transformer", device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	if z := vae.Cfg.ZDim; tr.Cfg.InChannels != 2*z+1 || tr.Cfg.OutChannels != z {
		t.Fatalf("tiny transformer %d -> %d channels, VAE z %d", tr.Cfg.InChannels, tr.Cfg.OutChannels, z)
	}
	fimg, err := os.Open(testfix.Path("testdata/wan22-tiny-image.png"))
	if err != nil {
		t.Fatal(err)
	}
	img, err := png.Decode(fimg)
	fimg.Close()
	if err != nil {
		t.Fatal(err)
	}
	p := &PAN2{Dev: device.CPU(), VAE: vae, Transformer: tr, Shift: 9}
	ss := vae.SpatialScale()
	W, H, frames := 3*2*ss, 2*2*ss, 5
	cond, n, err := p.condition(img, vae.Cfg.ZDim, 2, H/ss, W/ss, W, H)
	if err != nil {
		t.Fatal(err)
	}
	c := tensor.MustSlice[float32](cond)
	hw, F, z := (H/ss)*(W/ss), 2, vae.Cfg.ZDim
	for f := range F {
		var mask, lat float64
		for i := range hw {
			mask += float64(c[(z*F+f)*hw+i])
			for ch := range z {
				lat += math.Abs(float64(c[(ch*F+f)*hw+i]))
			}
		}
		if f == 0 && (n != 1 || mask != float64(hw) || lat == 0) || f > 0 && (mask != 0 || lat != 0) {
			t.Fatalf("latent frame %d: mask sum %v, |latents| %v (given frames %d)", f, mask, lat, n)
		}
	}
	r, err := p.Generate(PAN2Options{Prompt: "x", Image: img, Width: W, Height: H, Frames: frames, Steps: 2,
		PromptStates: pan2TinyNpy(t, "pos"), NegativeStates: pan2TinyNpy(t, "neg")})
	if err != nil {
		t.Fatal(err)
	}
	if s := r.Video.Shape().Dims(); len(s) != 5 || s[1] != 3 || s[2] != frames || s[3] != H || s[4] != W {
		t.Fatalf("video %v, want (1, 3, %d, %d, %d)", s, frames, H, W)
	}
	for _, v := range tensor.MustSlice[float32](r.Video) {
		if v < 0 || v > 1 || math.IsNaN(float64(v)) {
			t.Fatalf("pixel %v outside [0, 1]", v)
		}
	}
}
