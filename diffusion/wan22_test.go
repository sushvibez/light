package diffusion

import (
	"github.com/sushvibez/light/internal/testfix"
	"image"
	_ "image/png"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/internal/testtmp"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// wan22TinyPipe assembles the tiny Wan2.2-TI2V pipeline folder
// (scripts/verify/ref_wan22_pipe.py): testdata/wan22-tiny-pipe's
// model_index.json (expand_timesteps) and scheduler (shift 5) with the
// tiny UMT5, DiT and Wan2.2 VAE fixtures of models/testdata.
func wan22TinyPipe(t *testing.T) string {
	t.Helper()
	dir := testtmp.Dir(t)
	md := testfix.Path(filepath.Join("..", "models", "testdata"))
	copies := map[string]string{
		"model_index.json":                                "testdata/wan22-tiny-pipe/model_index.json",
		"scheduler/scheduler_config.json":                 "testdata/wan22-tiny-pipe/scheduler/scheduler_config.json",
		"text_encoder/config.json":                        filepath.Join(md, "umt5-tiny", "config.json"),
		"text_encoder/model.safetensors":                  filepath.Join(md, "umt5-tiny", "model.safetensors"),
		"transformer/config.json":                         filepath.Join(md, "wan-tiny", "transformer", "config.json"),
		"transformer/diffusion_pytorch_model.safetensors": filepath.Join(md, "wan-tiny", "transformer", "diffusion_pytorch_model.safetensors"),
		"vae/config.json":                                 filepath.Join(md, "wan-vae-tiny", "wan22", "config.json"),
		"vae/diffusion_pytorch_model.safetensors":         filepath.Join(md, "wan-vae-tiny", "wan22", "diffusion_pytorch_model.safetensors"),
	}
	for dst, src := range copies {
		b, err := os.ReadFile(src)
		if err != nil {
			t.Fatal(err)
		}
		p := filepath.Join(dir, dst)
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, b, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	return dir
}

// The tiny Wan2.2-TI2V pipeline against diffusers: text-to-video
// (WanPipeline with expand_timesteps) and image-to-video
// (WanImageToVideoPipeline: the image's latent as the first frame at
// timestep 0) at 96 x 64, 9 frames, 4 steps, guidance 5, from saved noise
// and fixed prompt ids; and the Lanczos resize of the image processor. On
// the CPU, WebGPU and CUDA when present.
func TestWan22PipelineTinyMatchesDiffusers(t *testing.T) {
	testfix.Need(t)
	ref, _, err := safetensors.LoadFiles([]string{testfix.Path("testdata/wan22-tiny.ref.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	f, err := os.Open("testdata/wan22-tiny-image.png")
	if err != nil {
		t.Fatal(err)
	}
	img, _, err := image.Decode(f)
	f.Close()
	if err != nil {
		t.Fatal(err)
	}
	diff := func(got, want *tensor.Tensor) (mean, max float64) {
		c, err := got.To(device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		if !c.Shape().Equal(want.Shape()) {
			t.Fatalf("shape %v, want %v", c.Shape(), want.Shape())
		}
		g, w := tensor.MustSlice[float32](c), tensor.MustSlice[float32](want)
		for i := range w {
			d := math.Abs(float64(g[i] - w[i]))
			mean, max = mean+d, math.Max(max, d)
		}
		return mean / float64(len(w)), max
	}

	// Pillow's Lanczos on 8 bits (96 x 64 -> 128 x 80), in [-1, 1].
	px, err := wanImagePixels(img, 128, 80, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	if m, md := diff(px, ref["resize"]); md > 1e-6 {
		t.Errorf("resized image differs: mean %.3g, max %.3g", m, md)
	} else {
		t.Logf("resize: max diff %.3g", md)
	}

	ids := func(name string) []int64 { return tensor.MustSlice[int64](ref[name]) }
	pipe := wan22TinyPipe(t)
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
			if !p.ExpandTimesteps || p.VAE.SpatialScale() != 16 || p.Scheduler.FlowShift != 5 {
				t.Fatalf("expand_timesteps %v, spatial scale %d, shift %v", p.ExpandTimesteps, p.VAE.SpatialScale(), p.Scheduler.FlowShift)
			}
			for _, mode := range []string{"t2v", "i2v"} {
				init, err := ref["init"].To(dev)
				if err != nil {
					t.Fatal(err)
				}
				o := WanOptions{PromptIDs: ids("ids"), NegativeIDs: ids("neg_ids"), Width: 96, Height: 64, Frames: 9,
					Steps: 4, Guidance: 5, MaxSequenceLength: 16, Latents: init}
				if mode == "i2v" {
					o.Image = img
				}
				res, err := p.Generate(o)
				if err != nil {
					t.Fatal(err)
				}
				lm, lmax := diff(res.Latents, ref[mode+"_latents"])
				vm, vmax := diff(res.Video, ref[mode+"_video"])
				t.Logf("%s: latents mean %.3g max %.3g; video mean %.3g max %.3g", mode, lm, lmax, vm, vmax)
				if lmax > 1e-4 || vmax > 1e-4 {
					t.Errorf("%s differs from diffusers", mode)
				}
			}
		})
	}
}
