package diffusion

import (
	"encoding/json"
	"fmt"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// Wan2.2-T2V-A14B with lightx2v's Lightning LoRAs against
// scripts/colab/wan22_lightning_check.py (diffusers' LoRA loader, the
// Lightning repo's Euler sampling): token ids, embeddings, the latents after
// each of the 4 steps, which expert ran, and the video. BF16 experts.
// Runs when LIGHT_WAN_LIGHTNING_REF names the script's <out_dir>.
func TestWanLightningRealMatchesReference(t *testing.T) {
	dir := os.Getenv("LIGHT_WAN_LIGHTNING_REF")
	if dir == "" {
		t.Skip("LIGHT_WAN_LIGHTNING_REF not set")
	}
	var meta struct {
		Prompt         string
		Frames, Height int
		Width, Steps   int
		Shift          float64
		MaxSeqLength   int `json:"max_sequence_length"`
		Experts        []int
		LoRAFolder     string    `json:"lora_folder"`
		StepSeconds    []float64 `json:"step_seconds"`
	}
	raw, err := os.ReadFile(filepath.Join(dir, "lightning.ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &meta); err != nil {
		t.Fatal(err)
	}
	ref, _, err := safetensors.LoadFiles([]string{filepath.Join(dir, "lightning.ref.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	dev, err := device.CUDA(0)
	if err != nil {
		t.Skip("no CUDA device")
	}
	rel := func(name string, got, want *tensor.Tensor) float64 {
		t.Helper()
		c, err := got.To(device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		if c, err = c.Contiguous(); err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(c.Shape().Dims(), want.Shape().Dims()) {
			t.Fatalf("%s: %v, want %v", name, c.Shape(), want.Shape())
		}
		g, w := tensor.MustSlice[float32](c), tensor.MustSlice[float32](want)
		var d2, w2, mean float64
		for i := range w {
			d := float64(g[i] - w[i])
			d2 += d * d
			w2 += float64(w[i]) * float64(w[i])
			mean += math.Abs(d)
		}
		r := math.Sqrt(d2 / max(w2, 1e-30))
		t.Logf("%s %v: relative RMS %.3g, mean |diff| %.3g", name, c.Shape(), r, mean/float64(len(w)))
		return r
	}
	high, err := hub.Download("lightx2v/Wan2.2-Lightning", "main", meta.LoRAFolder+"/high_noise_model.safetensors")
	if err != nil {
		t.Fatal(err)
	}
	low, err := hub.Download("lightx2v/Wan2.2-Lightning", "main", meta.LoRAFolder+"/low_noise_model.safetensors")
	if err != nil {
		t.Fatal(err)
	}
	// LIGHT_WAN_LIGHTNING_NOLORA=1 loads the experts without the LoRAs and
	// checks only the first step against the reference's x0_nolora.
	noLoRA := os.Getenv("LIGHT_WAN_LIGHTNING_NOLORA") == "1"
	lo := WanLoadOptions{Storage16: true, EncoderF32: true, EncoderDevice: device.CPU(), Sequential: true,
		LoRAs: []models.WanLoRA{{Path: high}}, LoRAs2: []models.WanLoRA{{Path: low}}}
	if noLoRA {
		lo.LoRAs, lo.LoRAs2 = nil, nil
	}
	p, err := LoadWan(filepath.Join(dir, "pipe"), dev, lo)
	if err != nil {
		t.Fatal(err)
	}
	ids := tensor.MustSlice[int64](ref["ids"])
	got, err := p.tokenize(meta.Prompt, meta.MaxSeqLength)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(got, ids) {
		t.Errorf("token ids\n got %v\nwant %v", got, ids)
	}
	sig := WanEulerSigmas(meta.Steps, meta.Shift)
	st, err := tensor.New(sig, []int{len(sig)}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	if r := rel("sigmas", st, ref["sigmas"]); r > 1e-6 {
		t.Errorf("sigmas differ")
	}
	init, err := ref["init"].To(dev)
	if err != nil {
		t.Fatal(err)
	}
	// The residual stream after the blocks the reference hooked, in the first
	// forward (step 1, with the LoRAs unless LIGHT_WAN_LIGHTNING_NOLORA).
	blocks := map[int]*tensor.Tensor{}
	forwards := 0
	models.WanBlockHook = func(i int, x *tensor.Tensor) {
		if i == 0 {
			forwards++
		}
		if _, ok := ref[fmt.Sprintf("blk%d", i)]; ok && forwards == 1 {
			if c, err := x.To(device.CPU()); err == nil {
				if c, err = ops.Cast(c, dtype.F32); err == nil {
					blocks[i] = c
				}
			}
		}
	}
	defer func() { models.WanBlockHook = nil }()
	var steps []*tensor.Tensor
	t0 := time.Now()
	res, err := p.Generate(WanOptions{PromptIDs: ids, Width: meta.Width, Height: meta.Height, Frames: meta.Frames,
		Steps: meta.Steps, Guidance: 1, Guidance2: 1, MaxSequenceLength: meta.MaxSeqLength, Latents: init,
		EulerShift: meta.Shift,
		OnStep: func(_ int, x *tensor.Tensor) {
			c, err := x.To(device.CPU())
			if err == nil {
				steps = append(steps, c)
			}
		}})
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("generate (loads, encode, %d steps, decode) %v; reference step seconds %v", meta.Steps, time.Since(t0), meta.StepSeconds)
	if !noLoRA {
		for i := range 40 {
			if c, ok := blocks[i]; ok {
				want := ref[fmt.Sprintf("blk%d", i)]
				if c.Rank() == 2 && want.Rank() == 3 {
					c, _ = c.Reshape(want.Shape().Dims()...)
				}
				rel(fmt.Sprintf("step 1, after block %d", i), c, want)
			}
		}
	}
	if noLoRA {
		if want, ok := ref["x0_nolora"]; !ok {
			t.Fatal("the reference has no x0_nolora")
		} else if r := rel("latents after step 1 without LoRAs", steps[0], want); r > 0.002 {
			t.Errorf("step 1 without LoRAs differs (relative RMS %.3g)", r)
		}
		return
	}
	if !slices.Equal(res.Experts, meta.Experts) {
		t.Errorf("experts %v, reference %v", res.Experts, meta.Experts)
	}
	for i, x := range steps {
		if r := rel(fmt.Sprintf("latents after step %d", i+1), x, ref[fmt.Sprintf("x%d", i)]); r > 0.05 {
			t.Errorf("step %d latents differ (relative RMS %.3g)", i+1, r)
		}
	}
	if r := rel("video", res.Video, ref["video"]); r > 0.05 {
		t.Errorf("video differs (relative RMS %.3g)", r)
	}
	out := filepath.Join(dir, "lightning_light.mp4")
	if err := SaveWanVideo(out, res.Video, p.FPS()); err != nil {
		t.Logf("save: %v", err)
	}
}
