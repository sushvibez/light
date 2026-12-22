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
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/cudart"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// Wan2.2-TI2V-5B against diffusers (scripts/colab/wan22_check.py writes
// <dir>/pipe, wan22.ref.* and wan22_image.png; sized for an L4), stage by
// stage on CUDA: the DiT forward with one timestep and with the first
// latent frame at 0, at F32 (the DiT alone: 20 GB) against diffusers F32
// and with BF16 weights and compute, whose error relative to diffusers F32
// is held to 1.5x diffusers BF16's; the token ids and UMT5 embeddings (CPU,
// F32); the image's conditioning latent (F32 VAE); text-to-video and
// image-to-video with the BF16 DiT from the reference's noise against
// diffusers' BF16-DiT runs (latents, video); and the VAE alone on
// diffusers' latents at F32 / BF16 convolutions. LIGHT_WAN_VAE16=1 decodes
// the pipelines with BF16 convolutions. Writes <dir>/wan22_{t2v,i2v}_light
// .mp4. Runs when LIGHT_WAN22_REF names that folder.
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
	on := func(name string) *tensor.Tensor {
		x, err := ref[name].To(dev)
		if err != nil {
			t.Fatal(err)
		}
		return x
	}
	pipeDir := filepath.Join(dir, "pipe")

	// The DiT: one timestep for all frames, then frame 0 at 0 (image-to-video),
	// F32 first (before the VAE takes its 2.8 GB), then BF16.
	x, re := on("fwd_latents"), on("embeds")
	F := x.Dim(2)
	frameTS := make([]float32, F)
	for f := 1; f < F; f++ {
		frameTS[f] = meta.FwdTimestep
	}
	for _, s16 := range []bool{false, true} {
		t0 := time.Now()
		var m *models.WanTransformer
		load := func() (err error) {
			m, err = models.LoadWanTransformer(filepath.Join(pipeDir, "transformer"), dev)
			return
		}
		if s16 {
			err = nn.WithWeightStorage16Mixed(dtype.BF16, load)
		} else {
			err = load()
		}
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("transformer (BF16 %v) loaded in %v", s16, time.Since(t0))
		releaseMemory() // the load's cached blocks: cuBLAS needs the room beside 18.6 GiB of F32 weights
		for _, c := range []struct {
			name string
			ts   []float32
			key  string
		}{{"forward", []float32{meta.FwdTimestep}, "fwd_out"}, {"forward, frame 0 at t = 0", frameTS, "fwd_i2v_out"}} {
			t0 = time.Now()
			v, err := m.Forward(x, c.ts, re)
			if err != nil && !s16 {
				// The 18.6 GiB F32 DiT leaves an L4 too little room (cuBLAS
				// status 14); the BF16 forward below is still held to F32.
				free, total, _ := cudart.MemInfo()
				t.Logf("F32 forward failed (%v; device free %.1f / %.1f GB): skipped", err, float64(free)/1e9, float64(total)/1e9)
				break
			}
			if err != nil {
				t.Fatal(err)
			}
			_ = cudart.DeviceSynchronize()
			name := c.name
			if s16 {
				name += " (BF16)"
			}
			t.Logf("%s in %v", name, time.Since(t0))
			e, _ := compare(name+" vs diffusers F32", v, ref[c.key])
			if !s16 {
				if e > 1e-3 {
					t.Errorf("%s differs", name)
				}
				continue
			}
			e16, _ := compare("  diffusers BF16 vs F32 (its own error)", ref[c.key+"_bf16"], ref[c.key])
			compare("  vs diffusers BF16", v, ref[c.key+"_bf16"])
			if e > 1.5*e16 {
				t.Errorf("%s: error %.3g > 1.5x diffusers BF16's %.3g", name, e, e16)
			}
		}
		m = nil
		releaseMemory()
	}

	t0 := time.Now()
	p, err := LoadWan(pipeDir, dev, WanLoadOptions{Storage16: true, EncoderF32: true, EncoderDevice: device.CPU(),
		Sequential: true, VAEConv16: os.Getenv("LIGHT_WAN_VAE16") == "1"})
	if err != nil {
		t.Fatal(err)
	}
	if !p.ExpandTimesteps {
		t.Fatal("expand_timesteps not detected")
	}
	t.Logf("loaded (VAE, tokenizer) in %v", time.Since(t0))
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
		// Both BF16 DiTs: on Wan2.1 Light BF16 and diffusers BF16 were 0.023 apart.
		if m, _ := compare(mode+" video (BF16 DiTs)", res.Video, ref[mode+"_video"]); m > 0.06 {
			t.Errorf("%s video differs: mean %.3g of the [0, 1] range", mode, m)
		}
		name := "wan22_" + mode + "_light_bf16"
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
