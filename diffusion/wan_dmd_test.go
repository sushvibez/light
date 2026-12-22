package diffusion

import (
	"github.com/sushvibez/light/internal/testfix"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// FastVideo's 3-step DMD sampler (WanDMDPipeline, as FastWan2.2 runs it)
// on the tiny Wan2.2-TI2V pipeline against scripts/verify/ref_wan_dmd_pipe.py:
// text-to-video at 96 x 64, 9 frames, no guidance, timesteps 1000, 757,
// 522, from saved noise; the latents and the video. On the CPU, WebGPU and
// CUDA when present.
func TestWanDMDTinyMatchesReference(t *testing.T) {
	testfix.Need(t)
	for k, want := range map[int64]float64{1000: 1, 757: 0.756757, 522: 0.521739} {
		if s := wanDMDSigma(k); math.Abs(s-want) > 1e-6 {
			t.Errorf("sigma(%d) = %.6f, want %.6f", k, s, want)
		}
	}
	ref, _, err := safetensors.LoadFiles([]string{testfix.Path("testdata/wan-dmd-tiny.ref.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	// The tiny Wan2.2 pipeline, as a WanDMDPipeline.
	pipe := wan22TinyPipe(t)
	idx := filepath.Join(pipe, "model_index.json")
	b, err := os.ReadFile(idx)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(idx, []byte(strings.Replace(string(b), `"WanPipeline"`, `"WanDMDPipeline"`, 1)), 0o644); err != nil {
		t.Fatal(err)
	}
	diff := func(got, want *tensor.Tensor) float64 {
		c, err := got.To(device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		if !c.Shape().Equal(want.Shape()) {
			t.Fatalf("shape %v, want %v", c.Shape(), want.Shape())
		}
		g, w := tensor.MustSlice[float32](c), tensor.MustSlice[float32](want)
		md := 0.0
		for i := range w {
			md = math.Max(md, math.Abs(float64(g[i]-w[i])))
		}
		return md
	}
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	if g, err := device.CUDA(0); err == nil {
		devs = append(devs, g)
	}
	for _, dev := range devs {
		t.Run(dev.String(), func(t *testing.T) {
			p, err := LoadWan(pipe, dev, WanLoadOptions{})
			if err != nil {
				t.Fatal(err)
			}
			if p.DefaultSteps() != 3 {
				t.Fatal("steps", p.DefaultSteps())
			}
			on := func(name string) *tensor.Tensor {
				x, err := ref[name].To(dev)
				if err != nil {
					t.Fatal(err)
				}
				return x
			}
			o := WanOptions{PromptIDs: tensor.MustSlice[int64](ref["ids"]), Width: 96, Height: 64, Frames: 9,
				MaxSequenceLength: 16, Latents: on("init"), Renoise: []*tensor.Tensor{on("noise1"), on("noise2")}}
			res, err := p.Generate(o)
			if err != nil {
				t.Fatal(err)
			}
			lmax, vmax := diff(res.Latents, ref["latents"]), diff(res.Video, ref["video"])
			t.Logf("latents max diff %.3g, video %.3g", lmax, vmax)
			if lmax > 1e-4 || vmax > 1e-4 {
				t.Error("differs from the reference")
			}
			o.Guidance = 5
			if _, err := p.Generate(o); err == nil {
				t.Error("guidance accepted")
			}
		})
	}
}
