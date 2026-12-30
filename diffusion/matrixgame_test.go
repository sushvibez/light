package diffusion

import (
	"fmt"
	"math"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// matrixGameTinyConfig is ref_matrixgame.py's tiny CausalWanModel.
func matrixGameTinyConfig() models.WanConfig {
	qk := "rms_norm_across_heads"
	return models.WanConfig{PatchSize: []int{1, 2, 2}, NumHeads: 2, HeadDim: 16, InChannels: 13, OutChannels: 4,
		TextDim: 8, FreqDim: 16, FFNDim: 64, NumLayers: 2, CrossAttnNorm: true, QKNorm: &qk, Eps: 1e-6}
}

// Matrix-Game 4.0's streaming DiT on a tiny causal Wan against the
// release's own code (scripts/verify/ref_matrixgame.py), from its
// model.-prefixed safetensors and the recorded noise: every denoising
// step's input, timestep and x0, and every chunk's latent. "fixed" is a
// shooter scene (kv_only sink at position 0, sink keys rotated to p − W
// once the 4-frame window is full, 4 first steps then 2), "racing" the
// racing one (the sink latent is chunk 0, sink keys rotated to p + 11).
func TestMatrixGameTinyMatchesReference(t *testing.T) {
	dir := "testdata/matrixgame-tiny/"
	ref, _, err := safetensors.LoadFiles([]string{dir + "ref.safetensors"}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	get := func(name string) *tensor.Tensor {
		x, ok := ref[name]
		if !ok {
			t.Fatalf("reference has no %s", name)
		}
		return x
	}
	// lat is a reference latent (1, 1, C, h, w), the release's [B, F, C,
	// h, w], as Light's (1, C, 1, h, w): the same memory for one frame.
	lat := func(name string) *tensor.Tensor {
		x := get(name)
		r, err := x.Reshape(1, x.Dim(2), 1, x.Dim(3), x.Dim(4))
		if err != nil {
			t.Fatal(err)
		}
		return r
	}
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	if g, err := device.CUDA(0); err == nil {
		devs = append(devs, g)
	}
	runs := []struct {
		name   string
		scene  MatrixGameScene
		first  []int
		chunks int
	}{
		{"fixed", MatrixGameScene{Name: "castle", SinkRoPE: "fixed"}, []int{1000, 750, 500, 250}, 9},
		{"racing", MatrixGameScene{Name: "racing", SinkRoPE: "future", FirstFrameSink: true}, []int{1000}, 8},
	}
	cfg := matrixGameTinyConfig()
	for _, dev := range devs {
		t.Run(dev.String(), func(t *testing.T) {
			tr, err := models.LoadWanTransformerOpts(dir+"model.safetensors", dev, models.WanTransformerLoadOptions{Config: &cfg})
			if err != nil {
				t.Fatal(err)
			}
			for _, run := range runs {
				t.Run(run.name, func(t *testing.T) {
					noise := get(run.name + ".noise")
					drawn := 0
					c := MatrixGameDefaults()
					c.Window, c.TextLen, c.FirstSteps = 4, 6, run.first
					p := &MatrixGame{Transformer: tr, Scene: run.scene, Cfg: c, Dev: dev,
						Noise: func(shape []int) (*tensor.Tensor, error) {
							row, err := noise.Narrow(0, drawn, 1)
							if err != nil {
								return nil, err
							}
							drawn++
							if row, err = row.Contiguous(); err != nil {
								return nil, err
							}
							return row.Reshape(shape...)
						}}
					s, err := p.Start(get("prompt"), lat("sink"))
					if err != nil {
						t.Fatal(err)
					}
					worst := 0.0
					s.StepHook = func(chunk, step int, ts float32, x, x0 *tensor.Tensor) {
						key := fmt.Sprintf("%s.c%d.s%d.", run.name, chunk, step)
						if want := tensor.MustSlice[float32](get(key + "t"))[0]; math.Abs(float64(ts-want)) > 1e-3 {
							t.Errorf("%s: timestep %v, want %v", key, ts, want)
						}
						worst = max(worst, mgRelMax(t, key+"x", x, get(key+"x")))
						worst = max(worst, mgRelMax(t, key+"x0", x0, get(key+"x0")))
					}
					for i := range run.chunks {
						pred, err := s.Step(lat(fmt.Sprintf("%s.c%d.control", run.name, i)))
						if err != nil {
							t.Fatal(err)
						}
						worst = max(worst, mgRelMax(t, fmt.Sprintf("chunk %d", i), pred, get(fmt.Sprintf("%s.c%d.pred", run.name, i))))
					}
					if drawn != noise.Dim(0) {
						t.Errorf("%d noise draws, the reference made %d", drawn, noise.Dim(0))
					}
					t.Logf("%s: %d chunks, worst max abs error / max abs %.2e", run.name, run.chunks, worst)
					if worst > 2e-4 {
						t.Errorf("worst relative error %.2e > 2e-4", worst)
					}
				})
			}
		})
	}
}

// mgRelMax is max |a − b| / max |b| (both read to the host).
func mgRelMax(t *testing.T, name string, a, b *tensor.Tensor) float64 {
	t.Helper()
	av := mgHost(t, a)
	bv := mgHost(t, b)
	if len(av) != len(bv) {
		t.Fatalf("%s: %d values, want %d", name, len(av), len(bv))
	}
	var d, m float64
	for i := range av {
		d = max(d, math.Abs(float64(av[i]-bv[i])))
		m = max(m, math.Abs(float64(bv[i])))
	}
	return d / max(m, 1e-12)
}

func mgHost(t *testing.T, x *tensor.Tensor) []float32 {
	t.Helper()
	h, err := x.To(device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	if h, err = h.Contiguous(); err != nil {
		t.Fatal(err)
	}
	return tensor.MustSlice[float32](h)
}
