package diffusion

import (
	"github.com/sushvibez/light/internal/testfix"
	"image"
	_ "image/png"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/testtmp"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// wan22A14BTinyPipe assembles a tiny two-expert pipeline folder
// (scripts/verify/ref_wan22_a14b_pipe.py): testdata/<name> (model_index,
// scheduler, both experts and their FP8 casts) with the tiny UMT5 and
// Wan2.1 VAE fixtures of models/testdata.
func wan22A14BTinyPipe(t *testing.T, name string) string {
	t.Helper()
	dir := testtmp.Dir(t)
	src := testfix.Path(filepath.Join("testdata", name))
	md := testfix.Path(filepath.Join("..", "models", "testdata"))
	copies := map[string]string{
		"text_encoder/config.json":                filepath.Join(md, "umt5-tiny", "config.json"),
		"text_encoder/model.safetensors":          filepath.Join(md, "umt5-tiny", "model.safetensors"),
		"vae/config.json":                         filepath.Join(md, "wan-vae-tiny", "wan21", "config.json"),
		"vae/diffusion_pytorch_model.safetensors": filepath.Join(md, "wan-vae-tiny", "wan21", "diffusion_pytorch_model.safetensors"),
	}
	src = testfix.Real(src)
	err := filepath.WalkDir(src, func(p string, d os.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return err
		}
		rel, err := filepath.Rel(src, p)
		copies[filepath.ToSlash(rel)] = p
		return err
	})
	if err != nil {
		t.Fatal(err)
	}
	for dst, from := range copies {
		b, err := os.ReadFile(from)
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

func wanTinyDevices() []device.Device {
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	if g, err := device.CUDA(0); err == nil {
		devs = append(devs, g)
	}
	return devs
}

func meanMaxDiff(t *testing.T, got, want *tensor.Tensor) (mean, max float64) {
	t.Helper()
	c, err := got.To(device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	if c, err = c.Contiguous(); err != nil {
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

// The tiny two-expert Wan2.2 A14B pipelines against diffusers: text-to-
// video (WanPipeline, boundary_ratio 0.875) and image-to-video
// (WanImageToVideoPipeline, boundary 0.9: [latents, first-frame mask,
// latent of the image and black frames] in 12 channels) at 96 x 64, 9
// frames, 4 steps (t = 999, 900 on `transformer`, 750, 500 on
// `transformer_2`), guidance 5 / guidance_2 3, from saved noise: the
// latents after every step (the expert switch included), the result and
// the video; the experts loaded together and in turn. On the CPU, WebGPU
// and CUDA when present.
func TestWan22A14BTinyMatchesDiffusers(t *testing.T) {
	testfix.Need(t)
	ref, _, err := safetensors.LoadFiles([]string{testfix.Path("testdata/wan22-a14b-tiny.ref.safetensors")}, device.CPU())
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
	ids := func(name string) []int64 { return tensor.MustSlice[int64](ref[name]) }
	pipes := map[string]string{"t2v": wan22A14BTinyPipe(t, "wan22-a14b-tiny-pipe"), "i2v": wan22A14BTinyPipe(t, "wan22-a14b-i2v-tiny-pipe")}
	for _, dev := range wanTinyDevices() {
		t.Run(dev.String(), func(t *testing.T) {
			for _, mode := range []string{"t2v", "i2v"} {
				for _, seq := range []bool{false, true} {
					if seq && !dev.SameAs(device.CPU()) {
						continue
					}
					p, err := LoadWan(pipes[mode], dev, WanLoadOptions{Sequential: seq})
					if err != nil {
						t.Fatal(err)
					}
					wantB := map[string]float64{"t2v": 0.875, "i2v": 0.9}[mode]
					if p.Boundary != wantB || p.ImageConcat != (mode == "i2v") || p.DefaultSteps() != 40 {
						t.Fatalf("%s: boundary %v, image concat %v, steps %d", mode, p.Boundary, p.ImageConcat, p.DefaultSteps())
					}
					if mode == "i2v" && !seq {
						c, err := p.concatCondition(img, nil, 96, 64, 9)
						if err != nil {
							t.Fatal(err)
						}
						if m, mx := meanMaxDiff(t, c, ref["i2v_condition"]); mx > 1e-5 {
							t.Errorf("i2v condition: mean %.3g max %.3g", m, mx)
						}
					}
					init, err := ref["init"].To(dev)
					if err != nil {
						t.Fatal(err)
					}
					var steps []*tensor.Tensor
					o := WanOptions{PromptIDs: ids("ids"), NegativeIDs: ids("neg_ids"), Width: 96, Height: 64, Frames: 9,
						Steps: 4, Guidance: 5, Guidance2: 3, MaxSequenceLength: 16, Latents: init,
						OnStep: func(i int, x *tensor.Tensor) { steps = append(steps, x) }}
					if mode == "i2v" {
						o.Image = img
					}
					res, err := p.Generate(o)
					if err != nil {
						t.Fatal(err)
					}
					want := tensor.MustSlice[int64](ref["experts_"+mode])
					if !slices.Equal(intsToInt64(res.Experts), want) {
						t.Errorf("%s: experts %v, want %v", mode, res.Experts, want)
					}
					for i, x := range steps {
						if m, mx := meanMaxDiff(t, x, ref[mode+"_step"+string(rune('0'+i))]); mx > 1e-4 {
							t.Errorf("%s step %d (expert %d): mean %.3g max %.3g", mode, i, res.Experts[i], m, mx)
						}
					}
					lm, lmax := meanMaxDiff(t, res.Latents, ref[mode+"_latents"])
					vm, vmax := meanMaxDiff(t, res.Video, ref[mode+"_video"])
					t.Logf("%s (in turn %v): latents mean %.3g max %.3g; video mean %.3g max %.3g", mode, seq, lm, lmax, vm, vmax)
					if lmax > 1e-4 || vmax > 1e-4 {
						t.Errorf("%s differs from diffusers", mode)
					}
				}
			}
		})
	}
}

func intsToInt64(v []int) []int64 {
	out := make([]int64, len(v))
	for i, x := range v {
		out[i] = int64(x)
	}
	return out
}

// The tiny experts cast to FP8 by make_wan_fp8_real.py, kept at 8 bits
// (Transformer / Transformer2 overrides, KeepFP8): resident, and streamed
// with one block resident and with none, against diffusers on the
// dequantized weights (F32 compute); streamed runs equal the resident one.
func TestWan22A14BTinyFP8Streamed(t *testing.T) {
	testfix.Need(t)
	ref, _, err := safetensors.LoadFiles([]string{testfix.Path("testdata/wan22-a14b-tiny.ref.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	ids := func(name string) []int64 { return tensor.MustSlice[int64](ref[name]) }
	pipe := wan22A14BTinyPipe(t, "wan22-a14b-tiny-pipe")
	fp8 := func(s string) string { return filepath.Join(pipe, "fp8", s) }
	for _, dev := range wanTinyDevices() {
		t.Run(dev.String(), func(t *testing.T) {
			var base *tensor.Tensor
			for _, c := range []struct {
				name string
				o    WanLoadOptions
			}{
				{"resident", WanLoadOptions{}},
				{"streamed-1", WanLoadOptions{StreamBlocks: true, ResidentBlocks: 1, StreamSlots: 1}},
				{"streamed-0", WanLoadOptions{StreamBlocks: true, Sequential: true}},
			} {
				o := c.o
				o.Transformer, o.Transformer2, o.KeepFP8 = fp8("transformer"), fp8("transformer_2"), true
				p, err := LoadWan(pipe, dev, o)
				if err != nil {
					t.Fatal(err)
				}
				for _, tr := range []*models.WanTransformer{p.Transformer, p.Transformer2} {
					if tr == nil {
						continue
					}
					if len(tr.Blocks) > 0 && tr.Blocks[0].FF1.W.DType() != dtype.F8E4M3 {
						t.Fatalf("%s: weights %v, want F8E4M3", c.name, tr.Blocks[0].FF1.W.DType())
					}
					if s, r := tr.Streamed(); s != o.StreamBlocks || (s && r != o.ResidentBlocks) {
						t.Fatalf("%s: streamed %v with %d resident", c.name, s, r)
					}
				}
				init, err := ref["init"].To(dev)
				if err != nil {
					t.Fatal(err)
				}
				res, err := p.Generate(WanOptions{PromptIDs: ids("ids"), NegativeIDs: ids("neg_ids"), Width: 96, Height: 64, Frames: 9,
					Steps: 4, Guidance: 5, Guidance2: 3, MaxSequenceLength: 16, Latents: init})
				if err != nil {
					t.Fatal(err)
				}
				m, mx := meanMaxDiff(t, res.Latents, ref["t2v_fp8_latents"])
				t.Logf("%s: latents vs diffusers on the dequantized weights: mean %.3g max %.3g", c.name, m, mx)
				if mx > 1e-4 {
					t.Errorf("%s differs", c.name)
				}
				if base == nil {
					base = res.Latents
				} else if m, mx := meanMaxDiff(t, res.Latents, mustCPU(t, base)); mx > 1e-6 {
					t.Errorf("%s differs from resident: mean %.3g max %.3g", c.name, m, mx)
				}
			}
		})
	}
}

func mustCPU(t *testing.T, x *tensor.Tensor) *tensor.Tensor {
	t.Helper()
	c, err := x.To(device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	if c, err = c.Contiguous(); err != nil {
		t.Fatal(err)
	}
	return c
}

// First + last frame on the tiny two-expert I2V pipeline
// (scripts/verify/ref_wan22_flf.py: WanImageToVideoPipeline's last_image):
// the conditioning ([mask with the last pixel frame, latent of image, black
// frames, last image]), the latents after every step, the result and the
// video, on the CPU, WebGPU and CUDA when present.
func TestWan22A14BFirstLastTinyMatchesDiffusers(t *testing.T) {
	testfix.Need(t)
	ref, _, err := safetensors.LoadFiles([]string{testfix.Path("testdata/wan22-a14b-tiny.ref.safetensors"),
		testfix.Path("testdata/wan22-a14b-flf.ref.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	load := func(name string) image.Image {
		f, err := os.Open(name)
		if err != nil {
			t.Fatal(err)
		}
		defer f.Close()
		img, _, err := image.Decode(f)
		if err != nil {
			t.Fatal(err)
		}
		return img
	}
	first, last := load("testdata/wan22-tiny-image.png"), load("testdata/wan22-tiny-last.png")
	ids := func(name string) []int64 { return tensor.MustSlice[int64](ref[name]) }
	dir := wan22A14BTinyPipe(t, "wan22-a14b-i2v-tiny-pipe")
	for _, dev := range wanTinyDevices() {
		t.Run(dev.String(), func(t *testing.T) {
			p, err := LoadWan(dir, dev, WanLoadOptions{})
			if err != nil {
				t.Fatal(err)
			}
			c, err := p.concatCondition(first, last, 96, 64, 9)
			if err != nil {
				t.Fatal(err)
			}
			if m, mx := meanMaxDiff(t, c, ref["flf_condition"]); mx > 1e-5 {
				t.Errorf("condition: mean %.3g max %.3g", m, mx)
			} else {
				t.Logf("condition: mean %.3g max %.3g", m, mx)
			}
			init, err := ref["init"].To(dev)
			if err != nil {
				t.Fatal(err)
			}
			var steps []*tensor.Tensor
			res, err := p.Generate(WanOptions{PromptIDs: ids("ids"), NegativeIDs: ids("neg_ids"), Width: 96, Height: 64,
				Frames: 9, Steps: 4, Guidance: 5, Guidance2: 3, MaxSequenceLength: 16, Latents: init, Image: first,
				LastImage: last, OnStep: func(i int, x *tensor.Tensor) { steps = append(steps, x) }})
			if err != nil {
				t.Fatal(err)
			}
			for i, x := range steps {
				if m, mx := meanMaxDiff(t, x, ref["flf_step"+string(rune('0'+i))]); mx > 1e-4 {
					t.Errorf("step %d: mean %.3g max %.3g", i, m, mx)
				}
			}
			lm, lmax := meanMaxDiff(t, res.Latents, ref["flf_latents"])
			vm, vmax := meanMaxDiff(t, res.Video, ref["flf_video"])
			t.Logf("latents mean %.3g max %.3g; video mean %.3g max %.3g", lm, lmax, vm, vmax)
			if lmax > 1e-4 || vmax > 1e-4 {
				t.Errorf("first + last frame differs from diffusers")
			}
		})
	}
}
