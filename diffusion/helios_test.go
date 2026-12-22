package diffusion

import (
	"encoding/json"
	"fmt"
	"github.com/sushvibez/light/internal/testfix"
	"image"
	"image/color"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/internal/testtmp"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// heliosTinyPipe puts a tiny pipeline together: the model_index.json and
// scheduler of testdata/helios-tiny/<kind>, with the tiny Helios DiT, UMT5
// and Wan2.1 VAE of models/testdata.
func heliosTinyPipe(t *testing.T, kind string) string {
	t.Helper()
	dir, md := testtmp.Dir(t), "../models/testdata"
	for dst, src := range map[string]string{
		"model_index.json":                                testfix.Path("testdata/helios-tiny/") + kind + "/model_index.json",
		"scheduler/scheduler_config.json":                 testfix.Path("testdata/helios-tiny/") + kind + "/scheduler/scheduler_config.json",
		"text_encoder/config.json":                        md + "/umt5-tiny/config.json",
		"text_encoder/model.safetensors":                  md + "/umt5-tiny/model.safetensors",
		"transformer/config.json":                         md + "/helios-tiny/transformer/config.json",
		"transformer/diffusion_pytorch_model.safetensors": md + "/helios-tiny/transformer/diffusion_pytorch_model.safetensors",
		"vae/config.json":                                 md + "/wan-vae-tiny/wan21/config.json",
		"vae/diffusion_pytorch_model.safetensors":         md + "/wan-vae-tiny/wan21/diffusion_pytorch_model.safetensors",
	} {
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

// heliosPicture is ref_helios.py's picture.
func heliosPicture(f, w, h int) image.Image {
	m := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := range h {
		for x := range w {
			m.SetRGBA(x, y, color.RGBA{uint8(x*3 + f*5), uint8(y*4 + f*3), uint8(x + y + f*2), 255})
		}
	}
	return m
}

func heliosMaxDiff(t *testing.T, name string, got, want []float32) float64 {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: %d values, want %d", name, len(got), len(want))
	}
	md := 0.0
	for i := range want {
		if d := math.Abs(float64(got[i] - want[i])); !(d <= md) {
			md = d
		}
	}
	return md
}

// heliosReplay hands out the random numbers a reference run drew; the second
// result is what is left of them.
func heliosReplay(t *testing.T, drawn *tensor.Tensor) (func(int) []float32, *[]float32) {
	var left []float32
	if drawn != nil {
		left = append(left, tensor.MustSlice[float32](drawn)...)
	}
	return func(n int) []float32 {
		if n > len(left) {
			t.Fatalf("%d more random numbers wanted, %d left of the reference's", n, len(left))
		}
		v := left[:n:n]
		left = left[n:]
		return v
	}, &left
}

// Every Helios scheduler (UniPC and Euler with one stage, UniPC with three,
// the distilled model's) against diffusers (scripts/verify/ref_helios.py):
// timesteps, sigmas and the samples after each step.
func TestHeliosSchedulersMatchDiffusers(t *testing.T) {
	testfix.Need(t)
	raw, err := os.ReadFile(testfix.Path("testdata/helios-tiny/sched.json"))
	if err != nil {
		t.Fatal(err)
	}
	var runs []struct {
		Name                   string
		Stage, Steps           int
		Mu                     float64
		Amplify                bool
		Timesteps, Sigmas, Ori []float64
		X0                     []float32
		V, X                   [][]float32
	}
	if err := json.Unmarshal(raw, &runs); err != nil {
		t.Fatal(err)
	}
	seen := map[string]int{}
	worst := 0.0
	for _, r := range runs {
		name := fmt.Sprintf("%s stage %d steps %d amplify %v", r.Name, r.Stage, r.Steps, r.Amplify)
		s, err := LoadHeliosScheduler(testfix.Path("testdata/helios-tiny/") + r.Name + "/scheduler")
		if err != nil {
			t.Fatal(err)
		}
		if err := s.SetTimesteps(r.Steps, r.Stage, r.Mu, r.Amplify); err != nil {
			t.Fatal(err)
		}
		for _, c := range []struct {
			what      string
			got, want []float64
			tol       float64
		}{{"timesteps", s.Timesteps, r.Timesteps, 1e-9}, {"sigmas", s.Sigmas, r.Sigmas, 1e-12}, {"start sigmas", s.OriStart, r.Ori, 1e-12}} {
			if len(c.got) != len(c.want) {
				t.Fatalf("%s: %s %v, want %v", name, c.what, c.got, c.want)
			}
			for i := range c.want {
				if math.Abs(c.got[i]-c.want[i]) > c.tol {
					t.Errorf("%s: %s %v, want %v", name, c.what, c.got, c.want)
					break
				}
			}
		}
		ten := func(v []float32) *tensor.Tensor {
			x, err := tensor.New(v, []int{1, 2, 1, 2, 2}, device.CPU())
			if err != nil {
				t.Fatal(err)
			}
			return x
		}
		x := ten(r.X0)
		for i := range r.V {
			if x, err = s.Step(ten(r.V[i]), x, ten(r.X0)); err != nil {
				t.Fatal(err)
			}
			d := heliosMaxDiff(t, name, tensor.MustSlice[float32](x), r.X[i])
			if worst = max(worst, d); d > 2e-6 {
				t.Errorf("%s: step %d differs by %.3g", name, i, d)
			}
		}
		seen[r.Name]++
	}
	if len(seen) != 4 {
		t.Errorf("schedulers %v", seen)
	}
	t.Logf("%d schedules, samples within %.3g", len(runs), worst)
	want, got := heliosRefChol(t), heliosBlockChol(1.0/3)
	for i := range 4 { // the last pivot is rounding only (5e-4 in torch)
		for j := range 4 {
			if d := math.Abs(float64(got[i][j] - want[i][j])); d > 1e-3 || (i+j < 6 && d > 1e-6) {
				t.Errorf("block noise factor [%d][%d] = %g, want %g", i, j, got[i][j], want[i][j])
			}
		}
	}
	t.Logf("block noise factor: last pivot %.3g, torch %.3g", got[3][3], want[3][3])
}

// heliosRefChol is torch's factor of the block noise covariance.
func heliosRefChol(t *testing.T) (L [4][4]float32) {
	t.Helper()
	raw, err := os.ReadFile(testfix.Path("testdata/helios-tiny/block_cholesky.json"))
	if err != nil {
		t.Fatal(err)
	}
	var v []float32
	if err := json.Unmarshal(raw, &v); err != nil || len(v) != 16 {
		t.Fatalf("block_cholesky.json: %d values, %v", len(v), err)
	}
	for i, e := range v {
		L[i/4][i%4] = e
	}
	return L
}

// Whole tiny Helios pipelines against diffusers, replaying its random
// numbers: text-to-video with all three models, image-to-video and video
// continuation with Base and Distilled, over two to four chunks: the latents
// after every step, the final latents and some decoded frames, on the CPU,
// WebGPU and CUDA.
func TestHeliosPipelineTinyMatchesDiffusers(t *testing.T) {
	testfix.Need(t)
	ids, neg := []int64{917, 35, 402, 88, 610, 7, 253, 999, 1}, []int64{5, 77, 1}
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	if g, err := device.CUDA(0); err == nil {
		devs = append(devs, g)
	}
	video := func(n int) (v []image.Image) {
		for f := range n {
			v = append(v, heliosPicture(f, 128, 64))
		}
		return
	}
	for _, c := range []struct {
		kind, mode string
		o          HeliosOptions
		load       WanLoadOptions
	}{
		{"base", "t2v", HeliosOptions{Steps: []int{3}}, WanLoadOptions{}},
		{"base", "i2v", HeliosOptions{Steps: []int{3}, Image: heliosPicture(0, 100, 80), SeparateCFG: true}, WanLoadOptions{}},
		{"base", "v2v", HeliosOptions{Steps: []int{3}, Video: video(37)}, WanLoadOptions{Sequential: true, StreamBlocks: true, ResidentBlocks: 1}},
		{"mid", "t2v", HeliosOptions{Steps: []int{3, 2, 2}}, WanLoadOptions{}},
		{"distilled", "t2v", HeliosOptions{}, WanLoadOptions{}},
		{"distilled", "i2v", HeliosOptions{Image: heliosPicture(0, 100, 80), SecondChunkFrame: true}, WanLoadOptions{}},
		{"distilled", "v2v", HeliosOptions{Video: video(69)}, WanLoadOptions{}},
	} {
		ref, _, err := safetensors.LoadFiles([]string{testfix.Path("testdata/helios-tiny/") + c.kind + "_" + c.mode + ".safetensors"}, device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		info := tensor.MustSlice[int64](ref["info"])
		dir := heliosTinyPipe(t, c.kind)
		for _, dev := range devs {
			t.Run(c.kind+"-"+c.mode+"-"+dev.String(), func(t *testing.T) {
				p, err := LoadHelios(dir, dev, c.load)
				if err != nil {
					t.Fatal(err)
				}
				p.blockL = heliosRefChol(t) // its last pivot is torch's rounding error
				o := c.o
				var left [2]*[]float32
				o.Normal, left[0] = heliosReplay(t, ref["normal"])
				o.Uniform, left[1] = heliosReplay(t, ref["uniform"])
				o.PromptIDs, o.NegativeIDs, o.MaxSequenceLength = ids, neg, 16
				o.Width, o.Height, o.Frames = 128, 64, int(info[0])
				steps := tensor.MustSlice[float32](ref["steps"])
				n, worst := 0, 0.0
				o.OnStep = func(s HeliosStep, x *tensor.Tensor) {
					c, err := x.To(device.CPU())
					if err != nil {
						t.Fatal(err)
					}
					if c, err = c.Contiguous(); err != nil {
						t.Fatal(err)
					}
					v := tensor.MustSlice[float32](c)
					d := heliosMaxDiff(t, "step", v, steps[:len(v)])
					if worst = max(worst, d); !(d <= 1e-4) {
						t.Errorf("chunk %d step %d/%d: latents differ by %.3g", s.Chunk, s.Step+1, s.Steps, d)
					}
					steps = steps[len(v):]
					n++
				}
				r, err := p.Generate(o)
				if err != nil {
					t.Fatal(err)
				}
				if n != int(info[2]) || len(steps) != 0 || len(*left[0])+len(*left[1]) != 0 {
					t.Errorf("%d steps, want %d; %d latents, %d and %d random numbers left", n, info[2], len(steps), len(*left[0]), len(*left[1]))
				}
				ld := heliosMaxDiff(t, "latents", tensor.MustSlice[float32](r.Latents), tensor.MustSlice[float32](ref["latents"]))
				if r.Video.Dim(2) != int(info[1]) || p.OutFrames(o.Frames) != int(info[1]) {
					t.Fatalf("%d frames, want %d", r.Video.Dim(2), info[1])
				}
				var fd float64
				want := tensor.MustSlice[float32](ref["frames"])
				keep := tensor.MustSlice[int64](ref["keep"])
				hw := 64 * 128
				vid := tensor.MustSlice[float32](r.Video)
				for ch := range 3 {
					for i, f := range keep {
						at, to := (ch*int(info[1])+int(f))*hw, (ch*len(keep)+i)*hw
						fd = max(fd, heliosMaxDiff(t, "frames", vid[at:at+hw], want[to:to+hw]))
					}
				}
				t.Logf("%d steps within %.3g, latents %.3g, frames %.3g", n, worst, ld, fd)
				if !(ld <= 1e-4 && fd <= 1e-4) {
					t.Errorf("latents differ by %.3g, frames by %.3g", ld, fd)
				}
			})
		}
	}
}

// What Helios does not take: guidance with the distilled model, sizes its
// stages cannot halve, a video shorter than a chunk.
func TestHeliosOptionErrors(t *testing.T) {
	testfix.Need(t)
	p, err := LoadHelios(heliosTinyPipe(t, "distilled"), device.CPU(), WanLoadOptions{Sequential: true})
	if err != nil {
		t.Fatal(err)
	}
	for name, o := range map[string]HeliosOptions{
		"guidance": {Guidance: 3},
		"size":     {Width: 96, Height: 64},
		"video":    {Video: []image.Image{heliosPicture(0, 64, 64)}},
		"steps":    {Steps: []int{2, 2}},
	} {
		if o.PromptIDs = []int64{1}; o.Width == 0 {
			o.Width, o.Height = 64, 64
		}
		if _, err := p.Generate(o); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
	if n := p.OutFrames(240); n != 261 || p.Chunks(240) != 8 {
		t.Errorf("240 frames: %d in %d chunks", n, p.Chunks(240))
	}
	if _, err := LoadWan(heliosTinyPipe(t, "base"), device.CPU(), WanLoadOptions{Sequential: true}); err == nil {
		t.Error("LoadWan took a Helios pipeline")
	}
}
