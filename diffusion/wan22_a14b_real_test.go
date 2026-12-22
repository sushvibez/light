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

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/internal/cudart"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// Wan2.2 A14B (T2V or I2V) against diffusers' full pipeline
// (scripts/colab/wan22_a14b_check.py writes <dir>/pipe and a14b.ref.*; the
// i2v run reads ../a14b_image.png): the token ids and UMT5 embeddings
// (CPU, F32), then the guided two-expert run with BF16 experts from the
// reference's noise (latents, video, which expert each step ran, s / step).
// Writes <dir>/a14b_light.mp4. Runs when LIGHT_WAN_A14B_REF names <dir>.
func TestWanA14BRealMatchesDiffusers(t *testing.T) {
	dir := os.Getenv("LIGHT_WAN_A14B_REF")
	if dir == "" {
		t.Skip("LIGHT_WAN_A14B_REF not set")
	}
	var meta struct {
		Mode, Prompt   string
		Negative       string `json:"negative_prompt"`
		Frames, Height int
		Width, Steps   int
		Guidance       float32
		Guidance2      float32
		MaxSeqLength   int `json:"max_sequence_length"`
		Experts        []int
	}
	raw, err := os.ReadFile(filepath.Join(dir, "a14b.ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &meta); err != nil {
		t.Fatal(err)
	}
	ref, _, err := safetensors.LoadFiles([]string{filepath.Join(dir, "a14b.ref.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	dev, err := device.CUDA(0)
	if err != nil {
		t.Skip("no CUDA device")
	}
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

	t0 := time.Now()
	p, err := LoadWan(filepath.Join(dir, "pipe"), dev, WanLoadOptions{Storage16: true, EncoderF32: true,
		EncoderDevice: device.CPU(), Sequential: true, VAEConv16: os.Getenv("LIGHT_WAN_VAE16") == "1"})
	if err != nil {
		t.Fatal(err)
	}
	if p.Boundary == 0 || p.ImageConcat != (meta.Mode == "i2v") {
		t.Fatalf("boundary %v, image concat %v for %s", p.Boundary, p.ImageConcat, meta.Mode)
	}
	t.Logf("loaded (VAE, tokenizer) in %v", time.Since(t0))
	// The experts stream their blocks when one does not fit (an L4), as
	// light video's -stream auto plans it.
	size, err := WanExpertFootprint(p.ExpertDir(1), true, false)
	if err != nil {
		t.Fatal(err)
	}
	cfg, err := models.ReadWanConfig(p.ExpertDir(1))
	if err != nil {
		t.Fatal(err)
	}
	free, _, err := device.CUDAMemInfo(0)
	if err != nil {
		t.Fatal(err)
	}
	lo := p.opts
	lo.StreamSlots = 2
	act := WanActivationBytes(cfg, meta.Width, meta.Height, meta.Frames, 2)
	if r := WanResidentBlocks(size, int64(free), act, 2); r < size.Blocks {
		lo.StreamBlocks, lo.ResidentBlocks = true, r
		t.Logf("streaming: %d of %d blocks resident (%.2f GiB each)", r, size.Blocks, float64(size.PerBlock)/(1<<30))
	}
	if err := p.SetLoadOptions(lo); err != nil {
		t.Fatal(err)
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

	init, err := ref["init"].To(dev)
	if err != nil {
		t.Fatal(err)
	}
	o := WanOptions{PromptIDs: ids, NegativeIDs: neg, Width: meta.Width, Height: meta.Height, Frames: meta.Frames,
		Steps: meta.Steps, Guidance: meta.Guidance, Guidance2: meta.Guidance2, MaxSequenceLength: meta.MaxSeqLength,
		Latents: init}
	if meta.Mode == "i2v" {
		f, err := os.Open(filepath.Join(dir, "..", "a14b_image.png"))
		if err != nil {
			t.Fatal(err)
		}
		o.Image, _, err = image.Decode(f)
		f.Close()
		if err != nil {
			t.Fatal(err)
		}
	}
	var stepAt []time.Time
	o.OnStep = func(int, *tensor.Tensor) {
		_ = cudart.DeviceSynchronize()
		stepAt = append(stepAt, time.Now())
	}
	t0 = time.Now()
	res, err := p.Generate(o)
	if err != nil {
		t.Fatal(err)
	}
	end := time.Now()
	if !slices.Equal(res.Experts, meta.Experts) {
		t.Errorf("experts per step %v, diffusers %v", res.Experts, meta.Experts)
	}
	// Steady steps: not the first, nor the one that loads the second expert.
	sw := slices.Index(res.Experts, 2)
	var sum time.Duration
	n := 0
	for i := 1; i < len(stepAt); i++ {
		if i != sw {
			sum += stepAt[i].Sub(stepAt[i-1])
			n++
		}
	}
	if n > 0 {
		t.Logf("timing: load expert 1 + encode + first step %v, %v / guided step, switch step (loads expert 2) %v, VAE decode + to CPU %v",
			stepAt[0].Sub(t0), sum/time.Duration(n), stepAt[sw].Sub(stepAt[sw-1]), end.Sub(stepAt[len(stepAt)-1]))
	}
	compare("latents", res.Latents, ref["latents"])
	if m, _ := compare("video (BF16 experts)", res.Video, ref["video"]); m > 0.06 {
		t.Errorf("video differs: mean %.3g of the [0, 1] range", m)
	}
	out := filepath.Join(dir, "a14b_light.mp4")
	if err := SaveWanVideo(out, res.Video, p.FPS()); err != nil {
		out = filepath.Join(dir, "a14b_light.avi")
		if err := SaveWanVideo(out, res.Video, p.FPS()); err != nil {
			t.Fatal(err)
		}
	}
	t.Logf("wrote %s", out)
}
