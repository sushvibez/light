package diffusion

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/cudart"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// Wan2.1-T2V-1.3B against diffusers at F32 (scripts/colab/wan_t2v_check.py
// writes <dir>/pipe, wan21.ref.safetensors and wan21.ref.json): the
// tokenizer's ids, the UMT5 embeddings, one transformer forward and a
// guided text-to-video run from the same noise (latents and decoded clip),
// on CUDA when present, else the CPU (the text encoder on the CPU).
// LIGHT_WAN_STORAGE16=1 runs the DiT with BF16 weights and compute (the
// encoder stays F32) and also compares against diffusers' BF16 run
// (scripts/colab/wan_t2v_bf16.py: wan21_bf16.ref.safetensors): Light's
// forward error relative to diffusers F32 is held to 1.5x diffusers BF16's.
// Runs when LIGHT_WAN_REF names that folder; writes <dir>/wan21_light.mp4
// (or .avi without ffmpeg).
func TestWanRealMatchesDiffusers(t *testing.T) {
	dir := os.Getenv("LIGHT_WAN_REF")
	if dir == "" {
		t.Skip("LIGHT_WAN_REF not set")
	}
	var meta struct {
		Prompt       string  `json:"prompt"`
		Negative     string  `json:"negative_prompt"`
		Frames       int     `json:"frames"`
		Height       int     `json:"height"`
		Width        int     `json:"width"`
		Steps        int     `json:"steps"`
		Guidance     float32 `json:"guidance"`
		FwdTimestep  float32 `json:"fwd_timestep"`
		MaxSeqLength int     `json:"max_sequence_length"`
	}
	raw, err := os.ReadFile(filepath.Join(dir, "wan21.ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &meta); err != nil {
		t.Fatal(err)
	}
	ref, _, err := safetensors.LoadFiles([]string{filepath.Join(dir, "wan21.ref.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	dev := device.CPU()
	if g, err := device.CUDA(0); err == nil {
		dev = g
	}
	t0 := time.Now()
	s16 := os.Getenv("LIGHT_WAN_STORAGE16") == "1"
	var ref16 map[string]*tensor.Tensor
	if s16 {
		if ref16, _, err = safetensors.LoadFiles([]string{filepath.Join(dir, "wan21_bf16.ref.safetensors")}, device.CPU()); err != nil {
			t.Logf("no diffusers BF16 reference (%v)", err)
		}
	}
	p, err := LoadWan(filepath.Join(dir, "pipe"), dev, WanLoadOptions{Storage16: s16, EncoderF32: true,
		EncoderDevice: device.CPU(), VAEConv16: os.Getenv("LIGHT_WAN_VAE16") == "1"})
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("loaded on %v in %v", dev, time.Since(t0))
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
	t0 = time.Now()
	emb, err := p.EncodeIDs(ids, meta.MaxSeqLength)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("encode %d tokens on %v in %v", len(ids), p.encDev, time.Since(t0))
	if m, _ := compare("prompt embeds", emb, ref["embeds"]); m > 1e-3 {
		t.Errorf("prompt embeds differ")
	}
	x, err := ref["fwd_latents"].To(dev)
	if err != nil {
		t.Fatal(err)
	}
	re, err := ref["embeds"].To(dev)
	if err != nil {
		t.Fatal(err)
	}
	t0 = time.Now()
	v, err := p.Transformer.Forward(x, []float32{meta.FwdTimestep}, re)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("forward in %v", time.Since(t0))
	m, _ := compare("forward", v, ref["fwd_out"])
	switch {
	case !s16 && m > 1e-3:
		t.Errorf("forward differs")
	case s16 && ref16 != nil:
		m16, _ := compare("diffusers BF16 forward vs F32 (its own error)", ref16["fwd_out"], ref["fwd_out"])
		compare("forward vs diffusers BF16", v, ref16["fwd_out"])
		if m > 1.5*m16 {
			t.Errorf("BF16 forward error %.3g > 1.5x diffusers BF16's %.3g", m, m16)
		}
	}
	init, err := ref["init"].To(dev)
	if err != nil {
		t.Fatal(err)
	}
	t0 = time.Now()
	var stepAt []time.Time
	res, err := p.Generate(WanOptions{PromptIDs: ids, NegativeIDs: neg, Width: meta.Width, Height: meta.Height,
		Frames: meta.Frames, Steps: meta.Steps, Guidance: meta.Guidance, MaxSequenceLength: meta.MaxSeqLength,
		Latents: init, SeparateCFG: os.Getenv("LIGHT_WAN_SEPARATE_CFG") == "1", OnStep: func(int, *tensor.Tensor) {
			_ = cudart.DeviceSynchronize() // per-step times, not launch times (an error on the CPU)
			stepAt = append(stepAt, time.Now())
		}})
	if err != nil {
		t.Fatal(err)
	}
	end := time.Now()
	t.Logf("text-to-video (%d steps + decode) in %v", meta.Steps, end.Sub(t0))
	if n := len(stepAt); n > 1 {
		t.Logf("timing: encode both prompts + first step %v, steps 2..%d %v / step, VAE decode + to CPU %v",
			stepAt[0].Sub(t0), n, stepAt[n-1].Sub(stepAt[0])/time.Duration(n-1), end.Sub(stepAt[n-1]))
	}
	compare("latents", res.Latents, ref["latents"])
	if m, _ := compare("video", res.Video, ref["video"]); m > 0.02 && !s16 {
		t.Errorf("video differs: mean %.3g of the [0, 1] range", m)
	}
	if ref16 != nil {
		compare("diffusers BF16 latents vs F32", ref16["latents"], ref["latents"])
		compare("diffusers BF16 video vs F32", ref16["video"], ref["video"])
		compare("latents vs diffusers BF16", res.Latents, ref16["latents"])
		compare("video vs diffusers BF16", res.Video, ref16["video"])
	}
	name := "wan21_light"
	if s16 {
		name += "_bf16"
	}
	out := filepath.Join(dir, name+".mp4")
	if err := SaveWanVideo(out, res.Video, 16); err != nil {
		out = filepath.Join(dir, name+".avi")
		if err := SaveWanVideo(out, res.Video, 16); err != nil {
			t.Fatal(err)
		}
	}
	t.Logf("wrote %s", out)

	// The VAE alone: diffusers' denoised latents through Light's decoder,
	// with F32 and with BF16 convolutions (WanVAE.SetConv16).
	refLat, err := ref["latents"].To(dev)
	if err != nil {
		t.Fatal(err)
	}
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
		m, _ := compare("video from the reference latents, "+dt.String()+" convolutions", vid, ref["video"])
		t.Logf("  decode in %v", el)
		if m > 0.01 {
			t.Errorf("decode of the reference latents (%v convolutions) differs: mean %.3g", dt, m)
		}
	}
	p.VAE.SetConv16(dtype.F32)
}

// TestWanRealStepTimes times guided DiT steps on the real Wan2.1 DiT at
// the reference's size (LIGHT_WAN_REF, as above; LIGHT_WAN_BENCH=1):
// batched and separate CFG, F32 or LIGHT_WAN_STORAGE16=1, steps 2..n
// synchronized (LIGHT_WAN_BENCH_STEPS, default 4). The text encoder is
// not loaded: the reference's embeddings are used. LIGHT_PROFILE_GPU=1
// prints the per-kernel trace of the second batched step.
func TestWanRealStepTimes(t *testing.T) {
	dir := os.Getenv("LIGHT_WAN_REF")
	if dir == "" || os.Getenv("LIGHT_WAN_BENCH") == "" {
		t.Skip("LIGHT_WAN_REF / LIGHT_WAN_BENCH not set")
	}
	dev, err := device.CUDA(0)
	if err != nil {
		t.Skip("no CUDA device")
	}
	ref, _, err := safetensors.LoadFiles([]string{filepath.Join(dir, "wan21.ref.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	p, err := LoadWan(filepath.Join(dir, "pipe"), dev, WanLoadOptions{Storage16: os.Getenv("LIGHT_WAN_STORAGE16") == "1",
		Sequential: true})
	if err != nil {
		t.Fatal(err)
	}
	if err := p.loadTransformer(); err != nil {
		t.Fatal(err)
	}
	on := func(name string) *tensor.Tensor {
		x, err := ref[name].To(dev)
		if err != nil {
			t.Fatal(err)
		}
		return x
	}
	cond, uncond, x := on("embeds"), on("neg_embeds"), on("init")
	both, err := ops.Concat([]*tensor.Tensor{cond, uncond}, 0)
	if err != nil {
		t.Fatal(err)
	}
	n := 4
	if s := os.Getenv("LIGHT_WAN_BENCH_STEPS"); s != "" {
		fmt.Sscan(s, &n)
	}
	p.Scheduler.SetTimesteps(20)
	// Fused block kernels (CUDA default) with batched / separate CFG, and
	// the unfused ops as before them (LIGHT_WAN_UNFUSED=1).
	modes := []struct {
		name    string
		unfused bool
		batched bool
	}{{"fused, batched CFG", false, true}, {"fused, separate CFG", false, false}, {"unfused, separate CFG", true, false}}
	if os.Getenv("LIGHT_WAN_BENCH_ALL") == "" {
		modes = modes[:1]
	}
	var outs []*tensor.Tensor
	for _, md := range modes {
		if md.unfused {
			t.Setenv("LIGHT_WAN_UNFUSED", "1")
		} else {
			t.Setenv("LIGHT_WAN_UNFUSED", "0")
		}
		b := both
		if !md.batched {
			b = nil
		}
		var at []time.Time
		var v *tensor.Tensor
		for i := range n {
			end := stepProfile(i, dev)
			if v, err = guidedWan(p.Transformer, x, []float32{float32(p.Scheduler.Timesteps[i])}, cond, uncond, b, 5); err != nil {
				t.Fatal(err)
			}
			if err := cudart.DeviceSynchronize(); err != nil {
				t.Fatal(err)
			}
			end()
			at = append(at, time.Now())
		}
		c, err := v.To(device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		outs = append(outs, c)
		t.Logf("%s: %v / guided step (steps 2..%d, 7800 tokens a pass)", md.name, at[n-1].Sub(at[0])/time.Duration(n-1), n)
	}
	for i := 1; i < len(outs); i++ {
		ga, gb := tensor.MustSlice[float32](outs[0]), tensor.MustSlice[float32](outs[i])
		var mx, mean float64
		for j := range ga {
			d := math.Abs(float64(ga[j] - gb[j]))
			mx, mean = math.Max(mx, d), mean+d
		}
		t.Logf("%s vs %s: velocity mean |diff| %.3g, max %.3g", modes[0].name, modes[i].name, mean/float64(len(ga)), mx)
	}
}
