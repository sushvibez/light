package diffusion

import (
	"encoding/json"
	"image"
	_ "image/png"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"light/device"
	"light/dtype"
	"light/internal/cudart"
	"light/safetensors"
	"light/tensor"
)

// Wan2.2-TI2V-5B against diffusers (scripts/colab/wan22_check.py writes
// <dir>/pipe, wan22.ref.* and wan22_image.png), stage by stage on CUDA:
// the token ids, the UMT5 embeddings (CPU, F32), the DiT forward with one
// timestep and with the first latent frame at 0, text-to-video and
// image-to-video from the reference's noise (latents and decoded clip), and
// the image's conditioning latent. LIGHT_WAN_STORAGE16=1 runs the DiT with
// BF16 weights and compute and also compares with diffusers' BF16 run
// (wan22_bf16.ref.safetensors; WAN_DTYPE=bf16): the forward error relative
// to diffusers F32 is held to 1.5x diffusers BF16's. LIGHT_WAN_VAE16=1
// decodes with BF16 convolutions. Writes <dir>/wan22_{t2v,i2v}_light*.mp4.
// Runs when LIGHT_WAN22_REF names that folder.
func TestWan22RealMatchesDiffusers(t *testing.T) {
	dir := os.Getenv("LIGHT_WAN22_REF")
	if dir == "" {
		t.Skip("LIGHT_WAN22_REF not set")
	}
	var meta struct {
		Prompt         string
		Frames, Height int
		Width, Steps   int
		Guidance       float32
		FwdTimestep    float32 `json:"fwd_timestep"`
		MaxSeqLength   int     `json:"max_sequence_length"`
		Negative       string  `json:"negative_prompt"`
	}
	raw, err := os.ReadFile(filepath.Join(dir, "wan22.ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &meta); err != nil {
		t.Fatal(err)
	}
	ref, _, err := safetensors.LoadFiles([]string{filepath.Join(dir, "wan22.ref.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	dev, err := device.CUDA(0)
	if err != nil {
		t.Skip("no CUDA device")
	}
	s16 := os.Getenv("LIGHT_WAN_STORAGE16") == "1"
	var ref16 map[string]*tensor.Tensor
	if s16 {
		if ref16, _, err = safetensors.LoadFiles([]string{filepath.Join(dir, "wan22_bf16.ref.safetensors")}, device.CPU()); err != nil {
			t.Logf("no diffusers BF16 reference (%v)", err)
		}
	}
	t0 := time.Now()
	p, err := LoadWan(filepath.Join(dir, "pipe"), dev, WanLoadOptions{Storage16: s16, EncoderF32: true,
		EncoderDevice: device.CPU(), Sequential: true, VAEConv16: os.Getenv("LIGHT_WAN_VAE16") == "1"})
	if err != nil {
		t.Fatal(err)
	}
	if !p.ExpandTimesteps {
		t.Fatal("expand_timesteps not detected")
	}
	t.Logf("loaded (VAE, tokenizer) in %v", time.Since(t0))
	compare := func(name string, got, want *tensor.Tensor) (mean, max float64) {
		t.Helper()
		c, err := got.To(device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(c.Shape().Dims(), want.Shape().Dims()) {
			t.Fatalf("%s: %v, want %v", name, c.Shape(), want.Shape())
		}
		g, w := tensor.MustSlice[float32](c), tensor.MustSlice[float32](want)
		for i := range w {
			d := math.Abs(float64(g[i] - w[i]))
			mean += d
			max = math.Max(max, d)
		}
		mean /= float64(len(w))
		t.Logf("%s %v: mean |diff| %.3g, max %.3g", name, c.Shape(), mean, max)
		return
	}
	ids, neg := tensor.MustSlice[int64](ref["ids"]), tensor.MustSlice[int64](ref["neg_ids"])
	for _, c := range []struct {
		text string
		want []int64
	}{{meta.Prompt, ids}, {meta.Negative, neg}} {
		got, err := p.tokenize(c.text, meta.MaxSeqLength)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(got, c.want) {
			t.Errorf("token ids for %q:\n got %v\nwant %v", c.text, got, c.want)
		}
	}
	if err := p.loadEncoder(); err != nil {
		t.Fatal(err)
	}
	t0 = time.Now()
	emb, err := p.EncodeIDs(ids, meta.MaxSeqLength)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("encode %d tokens on the CPU in %v", len(ids), time.Since(t0))
	if m, _ := compare("prompt embeds", emb, ref["embeds"]); m > 1e-3 {
		t.Errorf("prompt embeds differ")
	}
	p.TextEncoder = nil
	releaseMemory()

	// The DiT: one timestep for all frames, then frame 0 at 0 (image-to-video).
	t0 = time.Now()
	if err := p.loadTransformer(); err != nil {
		t.Fatal(err)
	}
	t.Logf("transformer loaded in %v", time.Since(t0))
	on := func(name string) *tensor.Tensor {
		x, err := ref[name].To(dev)
		if err != nil {
			t.Fatal(err)
		}
		return x
	}
	x, re := on("fwd_latents"), on("embeds")
	F := x.Dim(2)
	frameTS := make([]float32, F)
	for f := 1; f < F; f++ {
		frameTS[f] = meta.FwdTimestep
	}
	for _, c := range []struct {
		name string
		ts   []float32
		key  string
	}{{"forward", []float32{meta.FwdTimestep}, "fwd_out"}, {"forward, frame 0 at t = 0", frameTS, "fwd_i2v_out"}} {
		t0 = time.Now()
		v, err := p.Transformer.Forward(x, c.ts, re)
		if err != nil {
			t.Fatal(err)
		}
		_ = cudart.DeviceSynchronize()
		t.Logf("%s in %v", c.name, time.Since(t0))
		m, _ := compare(c.name, v, ref[c.key])
		switch {
		case !s16 && m > 1e-3:
			t.Errorf("%s differs", c.name)
		case s16 && ref16 != nil:
			m16, _ := compare("  diffusers BF16 vs F32 (its own error)", ref16[c.key], ref[c.key])
			compare("  vs diffusers BF16", v, ref16[c.key])
			if m > 1.5*m16 {
				t.Errorf("%s: BF16 error %.3g > 1.5x diffusers BF16's %.3g", c.name, m, m16)
			}
		}
	}

	f, err := os.Open(filepath.Join(dir, "wan22_image.png"))
	if err != nil {
		t.Fatal(err)
	}
	img, _, err := image.Decode(f)
	f.Close()
	if err != nil {
		t.Fatal(err)
	}
	cond, err := p.imageLatent(img, meta.Width, meta.Height)
	if err != nil {
		t.Fatal(err)
	}
	compare("i2v conditioning latent", cond, ref["i2v_cond"])

	for _, mode := range []string{"t2v", "i2v"} {
		if p.Transformer == nil {
			if err := p.loadTransformer(); err != nil {
				t.Fatal(err)
			}
		}
		o := WanOptions{PromptIDs: ids, NegativeIDs: neg, Width: meta.Width, Height: meta.Height, Frames: meta.Frames,
			Steps: meta.Steps, Guidance: meta.Guidance, MaxSequenceLength: meta.MaxSeqLength, Latents: on(mode + "_init")}
		if mode == "i2v" {
			o.Image = img
		}
		var stepAt []time.Time
		o.OnStep = func(int, *tensor.Tensor) {
			_ = cudart.DeviceSynchronize()
			stepAt = append(stepAt, time.Now())
		}
		t0 := time.Now()
		res, err := p.Generate(o)
		if err != nil {
			t.Fatal(err)
		}
		end := time.Now()
		if n := len(stepAt); n > 1 {
			t.Logf("%s timing: encode both prompts (CPU) + first step %v, steps 2..%d %v / step, VAE decode + to CPU %v",
				mode, stepAt[0].Sub(t0), n, stepAt[n-1].Sub(stepAt[0])/time.Duration(n-1), end.Sub(stepAt[n-1]))
		}
		compare(mode+" latents", res.Latents, ref[mode+"_latents"])
		if m, _ := compare(mode+" video", res.Video, ref[mode+"_video"]); m > 0.02 && !s16 {
			t.Errorf("%s video differs: mean %.3g of the [0, 1] range", mode, m)
		}
		if ref16 != nil {
			compare("  diffusers BF16 "+mode+" video vs F32", ref16[mode+"_video"], ref[mode+"_video"])
			compare("  "+mode+" video vs diffusers BF16", res.Video, ref16[mode+"_video"])
		}
		name := "wan22_" + mode + "_light"
		if s16 {
			name += "_bf16"
		}
		out := filepath.Join(dir, name+".mp4")
		if err := SaveWanVideo(out, res.Video, p.FPS()); err != nil {
			out = filepath.Join(dir, name+".avi")
			if err := SaveWanVideo(out, res.Video, p.FPS()); err != nil {
				t.Fatal(err)
			}
		}
		t.Logf("wrote %s", out)
	}

	// The VAE alone on diffusers' text-to-video latents, F32 and BF16 convolutions.
	refLat := on("t2v_latents")
	for _, dt := range []dtype.DType{dtype.F32, dtype.BF16} {
		p.VAE.SetConv16(dt)
		t0 := time.Now()
		z, err := p.VAE.DenormalizeLatents(refLat)
		if err != nil {
			t.Fatal(err)
		}
		vid, err := p.VAE.Decode(z)
		if err != nil {
			t.Fatal(err)
		}
		if vid, err = toUnitRange(vid); err != nil {
			t.Fatal(err)
		}
		if vid, err = vid.To(device.CPU()); err != nil {
			t.Fatal(err)
		}
		el := time.Since(t0)
		m, _ := compare("video from the reference latents, "+dt.String()+" convolutions", vid, ref["t2v_video"])
		t.Logf("  decode in %v", el)
		if m > 0.01 {
			t.Errorf("decode of the reference latents (%v convolutions) differs: mean %.3g", dt, m)
		}
	}
	p.VAE.SetConv16(dtype.F32)
}
