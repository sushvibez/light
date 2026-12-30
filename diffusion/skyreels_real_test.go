package diffusion

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/internal/cudart"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// SkyReels-V2 DF on real weights against diffusers at F32
// (scripts/verify/ref_skyreels_real.py writes <dir>/ref.safetensors and
// ref.json; LIGHT_SKYREELS_PIPE is the Diffusers snapshot): the token ids,
// the UMT5 embeddings (CPU), the DiT teacher-forced on the reference's
// inputs at the first, middle and last steps (against diffusers' BF16 on
// the same inputs as the yardstick), the DF scheduling teacher-forced (the
// reference's guided predictions through Light's per-frame UniPC), then
// Light's own runs from the reference's draws: the short clip and the
// extended one (three overlapping windows, noised history). On CUDA.
// LIGHT_SKYREELS_STORAGE16=1 runs the DiT at BF16 and holds its forward
// error to 1.5x diffusers BF16's. LIGHT_SKYREELS_RUNS (short, long or
// both) picks the free runs. Runs when LIGHT_SKYREELS_REF is set;
// writes <dir>/skyreels_{short,long}_light.mp4.
func TestSkyReelsRealMatchesDiffusers(t *testing.T) {
	dir := os.Getenv("LIGHT_SKYREELS_REF")
	if dir == "" {
		t.Skip("LIGHT_SKYREELS_REF not set")
	}
	dev, err := device.CUDA(0)
	if err != nil {
		t.Skip("no CUDA device")
	}
	type run struct {
		Frames  int       `json:"num_frames"`
		Base    int       `json:"base_num_frames"`
		Steps   int       `json:"num_inference_steps"`
		Overlap int       `json:"overlap_history"`
		Noise   float64   `json:"addnoise_condition"`
		Draws   int       `json:"draws"`
		Calls   int       `json:"calls"`
		Secs    []float64 `json:"step_seconds"`
	}
	var meta struct {
		Prompt   string  `json:"prompt"`
		Negative string  `json:"negative_prompt"`
		Width    int     `json:"width"`
		Height   int     `json:"height"`
		Guidance float32 `json:"guidance"`
		Shift    float64 `json:"shift"`
		FPS      int     `json:"fps"`
		MaxLen   int     `json:"max_sequence_length"`
		Short    run     `json:"short"`
		Long     run     `json:"long"`
		BF16     []int   `json:"bf16_calls"`
	}
	raw, err := os.ReadFile(filepath.Join(dir, "ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &meta); err != nil {
		t.Fatal(err)
	}
	ref, _, err := safetensors.LoadFiles([]string{filepath.Join(dir, "ref.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	s16 := os.Getenv("LIGHT_SKYREELS_STORAGE16") == "1"
	t0 := time.Now()
	p, err := LoadSkyReels(os.Getenv("LIGHT_SKYREELS_PIPE"), dev, WanLoadOptions{Storage16: s16, EncoderF32: true,
		EncoderDevice: device.CPU(), Sequential: true})
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("loaded in %v", time.Since(t0))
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
		var ref float64
		for i := range w {
			d := math.Abs(float64(g[i] - w[i]))
			mean += d
			ref += math.Abs(float64(w[i]))
			max = math.Max(max, d)
		}
		t.Logf("%s %v: mean |diff| %.3g (%.3g of the mean |value|), max %.3g", name, c.Shape(), mean/float64(len(w)), mean/ref, max)
		return mean / float64(len(w)), max
	}
	on := func(name string) *tensor.Tensor {
		x, err := ref[name].To(dev)
		if err != nil {
			t.Fatal(err)
		}
		return x
	}
	ids, neg := tensor.MustSlice[int64](ref["ids"]), tensor.MustSlice[int64](ref["neg_ids"])
	for _, c := range []struct {
		text string
		want []int64
	}{{meta.Prompt, ids}, {meta.Negative, neg}} {
		got, err := p.tokenize(c.text, meta.MaxLen)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(got, c.want) {
			t.Errorf("token ids for %q:\n got %v\nwant %v", c.text, got, c.want)
		}
	}
	if os.Getenv("LIGHT_SKYREELS_SKIP_ENCODER") == "" {
		if err := p.loadEncoder(); err != nil {
			t.Fatal(err)
		}
		t0 = time.Now()
		emb, err := p.EncodeIDs(ids, meta.MaxLen)
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("encode on the CPU in %v", time.Since(t0))
		if m, _ := compare("prompt embeds", emb, ref["embeds"]); m > 1e-3 {
			t.Errorf("prompt embeds differ")
		}
		p.TextEncoder = nil
		releaseMemory()
	}

	// The DiT, teacher-forced.
	tr, err := p.expert(1)
	if err != nil {
		t.Fatal(err)
	}
	tr.SampleFPS = meta.FPS
	emb, negEmb := on("embeds"), on("neg_embeds")
	for _, k := range meta.BF16 {
		x := on(fmt.Sprintf("short_in_%d", k))
		var ts []float32
		for _, v := range tensor.MustSlice[int64](ref[fmt.Sprintf("short_t_%d", k)]) {
			ts = append(ts, float32(v))
		}
		e := emb
		if k%2 == 1 {
			e = negEmb
		}
		t0 = time.Now()
		v, err := tr.Forward(x, ts, e)
		if err != nil {
			t.Fatal(err)
		}
		_ = cudart.DeviceSynchronize()
		t.Logf("call %d (t %v): forward in %v", k, ts[0], time.Since(t0))
		want := ref[fmt.Sprintf("short_out_%d", k)]
		m, _ := compare(fmt.Sprintf("  forward %d", k), v, want)
		m16, _ := compare(fmt.Sprintf("  diffusers BF16 forward %d vs F32 (its own error)", k), ref[fmt.Sprintf("bf16_out_%d", k)], want)
		switch {
		case !s16 && m > 1e-3:
			t.Errorf("forward %d differs: mean %.3g", k, m)
		case s16 && m > 1.5*m16:
			t.Errorf("BF16 forward %d error %.3g > 1.5x diffusers BF16's %.3g", k, m, m16)
		}
	}

	opts := func(r run) SkyReelsOptions {
		n := 0
		name := "short"
		if r.Overlap > 0 {
			name = "long"
		}
		return SkyReelsOptions{PromptIDs: ids, NegativeIDs: neg, Width: meta.Width, Height: meta.Height, Frames: r.Frames,
			BaseFrames: r.Base, OverlapHistory: r.Overlap, AddNoiseCondition: r.Noise, FPS: meta.FPS, Steps: r.Steps,
			Guidance: meta.Guidance, Shift: meta.Shift, MaxSequenceLength: meta.MaxLen,
			Draw: func(shape []int) (*tensor.Tensor, error) {
				d, ok := ref[fmt.Sprintf("%s_draw_%d", name, n)]
				n++
				if !ok || !slices.Equal(d.Shape().Dims(), shape) {
					return nil, fmt.Errorf("draw %d: %v, reference %v", n-1, shape, d)
				}
				return d.To(dev)
			}}
	}
	// The DF scheduling, teacher-forced: the reference's guided predictions.
	o := opts(meta.Short)
	o.Velocity = func(_, i int, in *tensor.Tensor, ts []float32) (*tensor.Tensor, error) {
		c, u := on(fmt.Sprintf("short_out_%d", 2*i)), on(fmt.Sprintf("short_out_%d", 2*i+1))
		if i == 0 || i == meta.Short.Steps-1 {
			compare(fmt.Sprintf("  step %d input", i), in, ref[fmt.Sprintf("short_in_%d", 2*i)])
		}
		d, err := ops.Sub(c, u)
		if err != nil {
			return nil, err
		}
		return axpy(u, meta.Guidance, d)
	}
	o.OnFrames = func(*tensor.Tensor) error { return nil }
	res, err := p.Generate(o)
	if err != nil {
		t.Fatal(err)
	}
	if m, _ := compare("teacher-forced scheduling: latents", res.Latents, ref["short_latents"]); m > 1e-4 {
		t.Errorf("teacher-forced latents differ: mean %.3g", m)
	}

	// Light's own runs.
	// (from the reference's embeddings: the encoder was checked above)
	p.prompt = promptCache{key: fmt.Sprint(ids, "|", neg, "|", meta.MaxLen), embeds: emb, neg: negEmb, ids: ids}
	for _, c := range []struct {
		name string
		r    run
	}{{"short", meta.Short}, {"long", meta.Long}, {"pixel", meta.Long}} {
		r := os.Getenv("LIGHT_SKYREELS_RUNS")
		if (r != "" && !strings.Contains(r, c.name)) || (r == "" && c.name == "pixel") {
			continue
		}
		o := opts(c.r)
		if c.name == "pixel" { // the release's extension: no reference here, the clip is written to look at
			o.PixelHistory = true
			o.Draw = nil
			o.Seed = 42
		}
		var at []time.Time
		o.OnStep = func(SkyReelsStep) {
			_ = cudart.DeviceSynchronize()
			at = append(at, time.Now())
		}
		t0 := time.Now()
		res, err := p.Generate(o)
		if err != nil {
			t.Fatal(err)
		}
		end := time.Now()
		if n := len(at); n > 1 {
			var ds float64
			for _, s := range c.r.Secs[1:] {
				ds += s
			}
			t.Logf("%s: %d steps, %.2f s a step after the first (diffusers %.2f s), decode %v, total %v", c.name, n,
				at[n-1].Sub(at[0]).Seconds()/float64(n-1), ds/float64(len(c.r.Secs)-1), end.Sub(at[n-1]), end.Sub(t0))
		}
		if c.name == "pixel" {
			out := filepath.Join(dir, "skyreels_pixel_history_light.mp4")
			if err := SaveWanVideo(out, res.Video, float64(meta.FPS)); err != nil {
				t.Fatal(err)
			}
			t.Logf("wrote %s (%d frames)", out, res.Video.Dim(2))
			continue
		}
		compare(c.name+" latents", res.Latents, ref[c.name+"_latents"])
		if lat, err := res.Latents.To(device.CPU()); err == nil { // per latent frame: where the runs drift apart
			g, w := tensor.MustSlice[float32](lat), tensor.MustSlice[float32](ref[c.name+"_latents"])
			F, hw := lat.Dim(2), lat.Dim(3)*lat.Dim(4)
			per := make([]string, F)
			for f := range F {
				var d float64
				for ch := range lat.Dim(1) {
					for i := range hw {
						k := (ch*F+f)*hw + i
						d += math.Abs(float64(g[k] - w[k]))
					}
				}
				per[f] = fmt.Sprintf("%.2g", d/float64(lat.Dim(1)*hw))
			}
			t.Logf("  %s latents, mean |diff| per frame: %s", c.name, strings.Join(per, " "))
		}
		if m, _ := compare(c.name+" video", res.Video, ref[c.name+"_video"]); m > 0.02 && !s16 {
			t.Errorf("%s video differs: mean %.3g of the [0, 1] range", c.name, m)
		}
		suffix := ""
		if s16 {
			suffix = "_bf16"
		}
		out := filepath.Join(dir, "skyreels_"+c.name+"_light"+suffix+".mp4")
		if err := SaveWanVideo(out, res.Video, float64(meta.FPS)); err != nil {
			t.Fatal(err)
		}
		t.Logf("wrote %s", out)
	}
}
