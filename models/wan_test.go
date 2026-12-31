package models

import (
	"encoding/json"
	"math"
	"os"
	"slices"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/devtest"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/tensor"
)

// A tiny WanTransformer3DModel (scripts/verify/ref_wan.py) against
// diffusers: a batch of two 5 x 8 x 8 latents at different timesteps with
// 16 text tokens (one prompt zero-padded), on the CPU and WebGPU, and with
// BF16 weight storage (the same weights, rounded) as a loose check.
func TestWanTransformerTinyMatchesDiffusers(t *testing.T) {
	raw, err := os.ReadFile("testdata/wan-tiny/ref.json")
	if err != nil {
		t.Fatal(err)
	}
	var ref struct {
		Shape              []int
		L                  int
		TextDim            int `json:"text_dim"`
		Timesteps          []float32
		Latents, Text, Out []float32
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	if g, err := device.CUDA(0); err == nil {
		devs = append(devs, g)
	}
	devs = devtest.AddMetal(devs)
	run := func(t *testing.T, dev device.Device, storage16 bool) float64 {
		devtest.TraceFallbacks(t, dev)
		var m *WanTransformer
		load := func() (err error) {
			m, err = LoadWanTransformer("testdata/wan-tiny/transformer", dev)
			return
		}
		if storage16 {
			err = nn.WithWeightStorage16(dtype.BF16, load)
		} else {
			err = load()
		}
		if err != nil {
			t.Fatal(err)
		}
		x, _ := tensor.New(ref.Latents, ref.Shape, dev)
		txt, _ := tensor.New(ref.Text, []int{ref.Shape[0], ref.L, ref.TextDim}, dev)
		out, err := m.Forward(x, ref.Timesteps, txt)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(out.Shape().Dims(), ref.Shape) {
			t.Fatalf("out %v, want %v", out.Shape(), ref.Shape)
		}
		if out, err = out.To(device.CPU()); err != nil {
			t.Fatal(err)
		}
		got := tensor.MustSlice[float32](out)
		md := 0.0
		for i := range ref.Out {
			md = math.Max(md, math.Abs(float64(got[i]-ref.Out[i])))
		}
		t.Logf("velocity: max diff %.3g over %d values", md, len(got))
		return md
	}
	for _, dev := range devs {
		t.Run(dev.String(), func(t *testing.T) {
			// 3e-5: the unfused CUDA path is at 1.9e-5, the fused one 2.0e-5 (cuBLAS sums).
			if md := run(t, dev, false); md > 3e-5 {
				t.Errorf("velocity differs by %.3g", md)
			}
		})
	}
	t.Run("cpu-bf16-weights", func(t *testing.T) {
		if md := run(t, device.CPU(), true); md > 0.1 {
			t.Errorf("velocity differs by %.3g", md)
		}
	})
	if g := devtest.Metal(); g != nil {
		// The 16-bit weight path (matmul_w16) on Metal, same loose bar.
		t.Run("metal-bf16-weights", func(t *testing.T) {
			if md := run(t, g, true); md > 0.1 {
				t.Errorf("velocity differs by %.3g", md)
			}
		})
	}
}

// The tiny DiT with a timestep per latent frame (scripts/verify/
// ref_wan22_pipe.py): Wan2.2 TI2V's expand_timesteps, diffusers' per-token
// timesteps as its pipelines set them (frame 0 at 0, the rest at 937 /
// 250), on the CPU, WebGPU and CUDA (the fused kernels' per-frame
// modulation rows).
func TestWanTransformerTinyFrameTimesteps(t *testing.T) {
	raw, err := os.ReadFile("testdata/wan-tiny/ref_frames.json")
	if err != nil {
		t.Fatal(err)
	}
	var ref struct {
		Shape              []int
		L                  int
		TextDim            int       `json:"text_dim"`
		FrameTimesteps     []float32 `json:"frame_timesteps"`
		Latents, Text, Out []float32
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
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
			m, err := LoadWanTransformer("testdata/wan-tiny/transformer", dev)
			if err != nil {
				t.Fatal(err)
			}
			x, _ := tensor.New(ref.Latents, ref.Shape, dev)
			txt, _ := tensor.New(ref.Text, []int{ref.Shape[0], ref.L, ref.TextDim}, dev)
			out, err := m.Forward(x, ref.FrameTimesteps, txt)
			if err != nil {
				t.Fatal(err)
			}
			if out, err = out.To(device.CPU()); err != nil {
				t.Fatal(err)
			}
			got := tensor.MustSlice[float32](out)
			md := 0.0
			for i := range ref.Out {
				md = math.Max(md, math.Abs(float64(got[i]-ref.Out[i])))
			}
			t.Logf("velocity: max diff %.3g over %d values", md, len(got))
			if md > 3e-5 {
				t.Errorf("velocity differs by %.3g", md)
			}
		})
	}
}
