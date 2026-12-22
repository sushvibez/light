package models

import (
	"fmt"
	"github.com/sushvibez/light/internal/testfix"
	"math"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// A tiny HeliosTransformer3DModel (scripts/verify/ref_helios.py) against
// diffusers: two prompts at different timesteps after a memory of 20 latent
// frames whose grid the coarse patches do not divide, the noisy latents at
// the memory's size and at about half of it: every block's output and the
// velocity, on the CPU, WebGPU and CUDA, resident and with streamed blocks;
// BF16 weight storage as a loose check.
func TestHeliosTransformerTinyMatchesDiffusers(t *testing.T) {
	testfix.Need(t)
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	if g, err := device.CUDA(0); err == nil {
		devs = append(devs, g)
	}
	seq := func(a, n int) []int { return seqFrom(a, a+n) }
	run := func(t *testing.T, dev device.Device, o WanTransformerLoadOptions, tol float64) {
		ref, _, err := safetensors.LoadFiles([]string{testfix.Path("testdata/helios-tiny/ref.safetensors")}, device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		m, err := LoadWanTransformerOpts(testfix.Path("testdata/helios-tiny/transformer"), dev, o)
		if err != nil {
			t.Fatal(err)
		}
		on := func(k string) *tensor.Tensor {
			x, err := ref[k].To(dev)
			if err != nil {
				t.Fatal(err)
			}
			return x
		}
		diff := func(name string, got *tensor.Tensor) float64 {
			c, err := got.To(device.CPU())
			if err == nil {
				c, err = c.Contiguous()
			}
			if err != nil {
				t.Fatal(err)
			}
			if !c.Shape().Equal(ref[name].Shape()) {
				t.Fatalf("%s: %v, want %v", name, c.Shape(), ref[name].Shape())
			}
			g, w := tensor.MustSlice[float32](c), tensor.MustSlice[float32](ref[name])
			md := 0.0
			for i := range w {
				md = math.Max(md, math.Abs(float64(g[i]-w[i])))
			}
			return md
		}
		hist := HeliosHistory{Short: on("hist_short"), Mid: on("hist_mid"), Long: on("hist_long"),
			ShortIdx: []int{0, 19}, MidIdx: seq(17, 2), LongIdx: seq(1, 16), Idx: seq(20, 9)}
		for _, c := range []string{"full", "small"} {
			blocks := 0.0
			WanBlockHook = func(i int, x *tensor.Tensor) { blocks = max(blocks, diff(fmt.Sprintf("%s_block%d", c, i), x)) }
			y, err := m.ForwardHistory(on(c+"_x"), tensor.MustSlice[float32](ref[c+"_ts"]), on("text"), hist)
			WanBlockHook = nil
			if err != nil {
				t.Fatal(err)
			}
			md := diff(c+"_out", y)
			t.Logf("%s: blocks within %.3g, velocity within %.3g", c, blocks, md)
			if !(md <= tol && blocks <= 4*tol) {
				t.Errorf("%s: blocks differ by %.3g, velocity by %.3g (bar %g)", c, blocks, md, tol)
			}
		}
	}
	for _, dev := range devs {
		t.Run(dev.String(), func(t *testing.T) { run(t, dev, WanTransformerLoadOptions{}, 3e-5) })
		t.Run(dev.String()+"-streamed", func(t *testing.T) {
			run(t, dev, WanTransformerLoadOptions{Stream: true, Slots: 1}, 3e-5)
		})
	}
	t.Run("cpu-bf16-weights", func(t *testing.T) {
		if err := nn.WithWeightStorage16(dtype.BF16, func() error {
			run(t, device.CPU(), WanTransformerLoadOptions{}, 0.1)
			return nil
		}); err != nil {
			t.Fatal(err)
		}
	})
}
