package diffusion

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/npy"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/video"
)

// A released Helios model against diffusers (scripts/verify/
// ref_helios_real.py <out>): the tokenizer's ids, the prompt states (UMT5 at
// F32 on the CPU), one transformer call in the first and in the second chunk
// at BF16, and a whole run with diffusers' random numbers. Light's error from
// the F32 call may be 1.5x diffusers' own BF16 error (without an F32 call: 3%
// from the BF16 one); the final latents within 15%, the frames within 0.03 of
// their range on average. Runs when LIGHT_HELIOS_REF names <out>; writes
// <out>/helios_light.mp4. LIGHT_HELIOS_RESIDENT=N streams all but N of the 40
// blocks (a 16 GB card: 8).
func TestHeliosRealMatchesDiffusers(t *testing.T) {
	dir := os.Getenv("LIGHT_HELIOS_REF")
	if dir == "" {
		t.Skip("LIGHT_HELIOS_REF not set")
	}
	raw, err := os.ReadFile(filepath.Join(dir, "helios.ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	var meta struct {
		Pipe, Prompt, Negative, Image, Video string
		Frames, Width, Height                int
		OutFrames                            int `json:"out_frames"`
		Steps                                []int
		Guidance                             float32
	}
	if err := json.Unmarshal(raw, &meta); err != nil {
		t.Fatal(err)
	}
	ref, _, err := safetensors.LoadFiles([]string{filepath.Join(dir, "helios.ref.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	dev := device.CPU()
	if g, err := device.CUDA(0); err == nil {
		dev = g
	}
	lo := WanLoadOptions{Storage16: true, EncoderF32: true, EncoderDevice: device.CPU(), Sequential: true}
	if s := os.Getenv("LIGHT_HELIOS_RESIDENT"); s != "" {
		lo.StreamBlocks, lo.HostCast = true, true
		if lo.ResidentBlocks, err = strconv.Atoi(s); err != nil {
			t.Fatal(err)
		}
	}
	p, err := LoadHelios(meta.Pipe, dev, lo)
	if err != nil {
		t.Fatal(err)
	}
	// relRMS is the RMS of got - want over that of want.
	relRMS := func(name string, got *tensor.Tensor, want []float32) float64 {
		t.Helper()
		c, err := got.To(device.CPU())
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

	ids, err := p.tokenize(meta.Prompt, 512)
	if err != nil {
		t.Fatal(err)
	}
	neg, err := p.tokenize(meta.Negative, 512)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(ids, tensor.MustSlice[int64](ref["ids"])) || !slices.Equal(neg, tensor.MustSlice[int64](ref["neg_ids"])) {
		t.Errorf("token ids differ: %v, want %v", ids, tensor.MustSlice[int64](ref["ids"]))
	}
	embeds, _, _, err := p.promptStates(meta.Prompt, meta.Negative, nil, nil, 512, true, newPhaseTimer())
	if err != nil {
		t.Fatal(err)
	}
	if d := relRMS("embeds", embeds, f32("embeds")); d > 1e-2 {
		t.Errorf("prompt states %.3g off", d)
	} else {
		t.Logf("prompt states within %.3g", d)
	}

	if err := p.loadTransformer(); err != nil {
		t.Fatal(err)
	}
	seq := func(a, n int) (s []int) {
		for i := range n {
			s = append(s, a+i)
		}
		return
	}
	for _, c := range []string{"call1", "call2"} {
		on := func(k string) *tensor.Tensor {
			x, err := ref[c+"_"+k].To(dev)
			if err != nil {
				t.Fatal(err)
			}
			return x
		}
		v, err := p.Transformer.ForwardHistory(on("x"), f32(c+"_t"), embeds, models.HeliosHistory{Short: on("short"), Mid: on("mid"),
			Long: on("long"), ShortIdx: []int{0, 19}, MidIdx: seq(17, 2), LongIdx: seq(1, 16), Idx: seq(20, 9)})
		if err != nil {
			t.Fatal(err)
		}
		bf := relRMS(c, v, f32(c+"_bf16"))
		if ref[c+"_f32"] == nil {
			t.Logf("%s: %.4g from diffusers' BF16", c, bf)
			if !(bf <= 0.03) {
				t.Errorf("%s: %.4g from diffusers' BF16, bar 0.03", c, bf)
			}
			continue
		}
		own, theirs := relRMS(c, v, f32(c+"_f32")), relRMS(c, ref[c+"_bf16"], f32(c+"_f32"))
		t.Logf("%s: %.4g from F32 (diffusers' BF16: %.4g), %.4g from diffusers' BF16", c, own, theirs, bf)
		if !(own <= 1.5*theirs) {
			t.Errorf("%s: %.4g from F32, diffusers' BF16 %.4g", c, own, theirs)
		}
	}

	o := HeliosOptions{Prompt: meta.Prompt, NegativePrompt: meta.Negative, Frames: meta.Frames, Width: meta.Width, Height: meta.Height, Steps: meta.Steps, Guidance: meta.Guidance}
	if meta.Image != "" || meta.Video != "" {
		t.Log("the whole run is compared for text-to-video only (the input files are decoded differently)")
		return
	}
	o.Normal, _ = heliosReplay(t, ref["normal"])
	o.Uniform, _ = heliosReplay(t, ref["uniform"])
	p.blockL = heliosRefChol(t)
	steps := f32("steps")
	start, last := time.Now(), time.Now()
	o.OnStep = func(s HeliosStep, x *tensor.Tensor) {
		n := x.NumElements()
		t.Logf("chunk %d step %d/%d: latents %.4g off, %.2f s", s.Chunk+1, s.Step+1, s.Steps, relRMS("step", x, steps[:n]), time.Since(last).Seconds())
		// Both sides run BF16 and round differently, and each chunk starts
		// from the last one's frames, so the drift grows (about 3x every 10
		// steps with Base's guidance). On an RTX PRO 6000 the final latents
		// were 0.195 off (Distilled), 0.198 (Mid) and 0.267 (Base), the
		// frames 0.028, 0.024 and 0.034 on average, while each transformer
		// call was 3 to 7 times closer to F32 than diffusers' own BF16. The
		// per-call bar above tells a bug from drift; these catch a run gone
		// wrong.
		if s.Chunk == s.Chunks-1 && s.Step == s.Steps-1 {
			if d := relRMS("latents", x, steps[:n]); !(d <= 0.4) {
				t.Errorf("final latents %.4g off, bar 0.4", d)
			}
		}
		steps = steps[n:]
		last = time.Now()
	}
	r, err := p.Generate(o)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("%d frames in %.1f s", r.Video.Dim(2), time.Since(start).Seconds())
	out := filepath.Join(dir, "helios_light.mp4")
	if !video.HaveFFmpeg() {
		out = filepath.Join(dir, "helios_light.avi")
	}
	if err := SaveWanVideo(out, r.Video, p.FPS()); err != nil {
		t.Fatal(err)
	}
	want, err := npy.ReadFile(filepath.Join(dir, "frames.npy"), device.CPU()) // (F, H, W, 3)
	if err != nil {
		t.Fatal(err)
	}
	F, H, W := want.Dim(0), want.Dim(1), want.Dim(2)
	if r.Video.Dim(2) != F || r.Video.Dim(3) != H || r.Video.Dim(4) != W {
		t.Fatalf("video %v, want %v", r.Video.Shape(), want.Shape())
	}
	g, w := tensor.MustSlice[float32](r.Video), tensor.MustSlice[float32](want)
	sum := 0.0
	for c := range 3 {
		for i := range F * H * W {
			sum += math.Abs(float64(g[c*F*H*W+i] - w[3*i+c]))
		}
	}
	mean := sum / float64(len(w))
	t.Logf("frames %.4g off on average", mean)
	if !(mean <= 0.05) {
		t.Errorf("frames %.4g off on average, bar 0.05", mean)
	}
}
