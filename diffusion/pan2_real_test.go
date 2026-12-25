package diffusion

import (
	"encoding/json"
	"image"
	_ "image/jpeg"
	_ "image/png"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/npy"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/video"
)

// PAN 2 on real weights against the release's diffusers code (scripts/
// verify/ref_pan2_real.py <IFM/PAN2 folder> <out>): the token ids, the
// prompt states at BF16 (bar: twice diffusers' own BF16 error from F32),
// one transformer call at BF16 (3% from diffusers' BF16), and the whole run
// from the same noise and text states (latents within 0.4, frames within
// 0.04 of their range on average; both sides round BF16 differently and
// the drift grows over the steps). Runs when LIGHT_PAN2_REF names <out>;
// writes <out>/pan2_light.mp4.
func TestPAN2RealMatchesDiffusers(t *testing.T) {
	dir := os.Getenv("LIGHT_PAN2_REF")
	if dir == "" {
		t.Skip("LIGHT_PAN2_REF not set")
	}
	raw, err := os.ReadFile(filepath.Join(dir, "pan2.ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	var meta struct {
		Pipe, Prompt, Negative, Image string
		Width, Height, Frames, Steps  int
		FPS, Guidance                 float64
		Crop                          int
		NegCrop                       int `json:"neg_crop"`
	}
	if err := json.Unmarshal(raw, &meta); err != nil {
		t.Fatal(err)
	}
	ref, _, err := safetensors.LoadFiles([]string{filepath.Join(dir, "pan2.ref.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	dev, err := device.CUDA(0)
	if err != nil {
		t.Skip("needs CUDA")
	}
	p, err := LoadPAN2(meta.Pipe, dev)
	if err != nil {
		t.Fatal(err)
	}
	relRMS := func(name string, got *tensor.Tensor, want []float32) float64 {
		t.Helper()
		c, err := toF32Dev(got, device.CPU())
		if err == nil {
			c, err = c.Contiguous()
		}
		if err != nil {
			t.Fatal(err)
		}
		g := tensor.MustSlice[float32](c)
		if len(g) != len(want) {
			t.Fatalf("%s: %d values, want %d", name, len(g), len(want))
		}
		var d, s float64
		for i, w := range want {
			e := float64(g[i] - w)
			d += e * e
			s += float64(w) * float64(w)
		}
		return math.Sqrt(d / s)
	}
	f32 := func(k string) []float32 { return tensor.MustSlice[float32](ref[k]) }
	on := func(k string) *tensor.Tensor {
		x, err := ref[k].To(dev)
		if err != nil {
			t.Fatal(err)
		}
		return x
	}

	ids, crop, err := PAN2PromptIDs(p.Tok, meta.Prompt, 1536)
	if err != nil {
		t.Fatal(err)
	}
	nids, ncrop, err := PAN2PromptIDs(p.Tok, PAN2NegativePrompt(meta.Frames, meta.FPS), 1536)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(ids, tensor.MustSlice[int64](ref["ids"])) || crop != meta.Crop {
		t.Errorf("prompt ids differ (crop %d, want %d)", crop, meta.Crop)
	}
	if !slices.Equal(nids, tensor.MustSlice[int64](ref["neg_ids"])) || ncrop != meta.NegCrop {
		t.Errorf("negative prompt ids differ (%d ids, want %d)", len(nids), ref["neg_ids"].NumElements())
	}

	enc, err := models.LoadQwen35FromHF(filepath.Join(p.Dir, "text_encoder"), dev, p.Act)
	if err != nil {
		t.Fatal(err)
	}
	pos, err := PAN2EncodeIDs(enc, ids, crop, dev)
	if err != nil {
		t.Fatal(err)
	}
	theirs := relRMS("diffusers' BF16 states", ref["pos_bf16"], f32("pos_f32"))
	own := relRMS("prompt states", pos, f32("pos_f32"))
	t.Logf("prompt states: %.4g from F32 (diffusers' BF16: %.4g), %.4g from diffusers' BF16", own, theirs, relRMS("states", pos, f32("pos_bf16")))
	if !(own <= 2*theirs+1e-3) {
		t.Errorf("prompt states %.4g from F32, diffusers' BF16 %.4g", own, theirs)
	}
	enc = nil
	releaseMemory()

	start := time.Now()
	if err := nn.WithWeightStorage16Mixed(dtype.BF16, func() (err error) {
		p.Transformer, err = models.LoadPAN2Transformer(filepath.Join(p.Dir, "transformer"), dev)
		return err
	}); err != nil {
		t.Fatal(err)
	}
	t.Logf("transformer loaded in %.0f s", time.Since(start).Seconds())
	noise := on("noise")
	F, h, w := noise.Dim(2), noise.Dim(3), noise.Dim(4)
	cond, err := tensor.Zeros(dtype.F32, []int{1, noise.Dim(1) + 1, F, h, w}, dev)
	if err != nil {
		t.Fatal(err)
	}
	var first image.Image
	if meta.Image != "" { // image to video: Light's own conditioning against the release's
		fi, err := os.Open(meta.Image)
		if err != nil {
			t.Fatal(err)
		}
		first, _, err = image.Decode(fi)
		fi.Close()
		if err != nil {
			t.Fatal(err)
		}
		c, n, err := p.condition(first, noise.Dim(1), F, h, w, meta.Width, meta.Height)
		if err != nil {
			t.Fatal(err)
		}
		d := relRMS("cond", c, f32("cond"))
		t.Logf("first-frame conditioning (%d latent frame) within %.4g of diffusers'", n, d)
		if !(d <= 0.02) {
			t.Errorf("first-frame conditioning %.4g off, bar 0.02", d)
		}
		cond = on("cond")
	}
	x, err := ops.Concat([]*tensor.Tensor{noise, cond}, 1)
	if err != nil {
		t.Fatal(err)
	}
	v, err := p.Transformer.Forward(x, f32("call1_t")[0], on("pos_bf16"))
	if err != nil {
		t.Fatal(err)
	}
	if d := relRMS("call1", v, f32("call1_bf16")); !(d <= 0.03) {
		t.Errorf("transformer call %.4g from diffusers' BF16, bar 0.03", d)
	} else {
		t.Logf("transformer call within %.4g of diffusers' BF16", d)
	}

	gen := time.Now()
	r, err := p.Generate(PAN2Options{Prompt: meta.Prompt, Width: meta.Width, Height: meta.Height, Frames: meta.Frames,
		FPS: meta.FPS, Steps: meta.Steps, Guidance: float32(meta.Guidance), Latents: noise, Image: first,
		PromptStates: on("pos_bf16"), NegativeStates: on("neg_bf16")})
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("%d steps and the decode in %.0f s", meta.Steps, time.Since(gen).Seconds())
	if d := relRMS("latents", r.Latents, f32("latents")); !(d <= 0.4) {
		t.Errorf("final latents %.4g off, bar 0.4", d)
	} else {
		t.Logf("final latents within %.4g", d)
	}
	out := filepath.Join(dir, "pan2_light.mp4")
	if !video.HaveFFmpeg() {
		out = filepath.Join(dir, "pan2_light.avi")
	}
	if err := SaveWanVideo(out, r.Video, meta.FPS); err != nil {
		t.Fatal(err)
	}
	want, err := npy.ReadFile(filepath.Join(dir, "frames.npy"), device.CPU()) // (F, H, W, 3)
	if err != nil {
		t.Fatal(err)
	}
	vid, err := r.Video.To(device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	Fr, H, W := want.Dim(0), want.Dim(1), want.Dim(2)
	if vid.Dim(2) != Fr || vid.Dim(3) != H || vid.Dim(4) != W {
		t.Fatalf("video %v, want %v", vid.Shape(), want.Shape())
	}
	g, wv := tensor.MustSlice[float32](vid), tensor.MustSlice[float32](want)
	sum := 0.0
	for c := range 3 {
		for f := range Fr {
			for i := range H * W {
				sum += math.Abs(float64(g[(c*Fr+f)*H*W+i] - wv[(f*H*W+i)*3+c]))
			}
		}
	}
	mean := sum / float64(len(g))
	t.Logf("frames within %.4f on average", mean)
	if !(mean <= 0.04) {
		t.Errorf("frames %.4f off on average, bar 0.04", mean)
	}
}
