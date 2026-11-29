package diffusion

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"light/device"
	"light/safetensors"
	"light/tensor"
)

// Wan2.1-T2V-1.3B against diffusers at F32 (scripts/colab/wan_t2v_check.py
// writes <dir>/pipe, wan21.ref.safetensors and wan21.ref.json): the
// tokenizer's ids, the UMT5 embeddings, one transformer forward and a
// guided text-to-video run from the same noise (latents and decoded clip),
// on CUDA when present, else the CPU (the text encoder on the CPU).
// LIGHT_WAN_STORAGE16=1 loads the encoder and DiT with BF16 weights.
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
	p, err := LoadWan(filepath.Join(dir, "pipe"), dev, WanLoadOptions{Storage16: os.Getenv("LIGHT_WAN_STORAGE16") == "1",
		EncoderDevice: device.CPU()})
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
	emb, err := p.EncodeIDs(ids, meta.MaxSeqLength)
	if err != nil {
		t.Fatal(err)
	}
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
	if m, _ := compare("forward", v, ref["fwd_out"]); m > 1e-3 {
		t.Errorf("forward differs")
	}
	init, err := ref["init"].To(dev)
	if err != nil {
		t.Fatal(err)
	}
	t0 = time.Now()
	res, err := p.Generate(WanOptions{PromptIDs: ids, NegativeIDs: neg, Width: meta.Width, Height: meta.Height,
		Frames: meta.Frames, Steps: meta.Steps, Guidance: meta.Guidance, MaxSequenceLength: meta.MaxSeqLength,
		Latents: init})
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("text-to-video (%d steps + decode) in %v", meta.Steps, time.Since(t0))
	compare("latents", res.Latents, ref["latents"])
	if m, _ := compare("video", res.Video, ref["video"]); m > 0.02 {
		t.Errorf("video differs: mean %.3g of the [0, 1] range", m)
	}
	out := filepath.Join(dir, "wan21_light.mp4")
	if err := SaveWanVideo(out, res.Video, 16); err != nil {
		out = filepath.Join(dir, "wan21_light.avi")
		if err := SaveWanVideo(out, res.Video, 16); err != nil {
			t.Fatal(err)
		}
	}
	t.Logf("wrote %s", out)
}
