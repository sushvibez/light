package diffusion

import (
	"fmt"
	"math"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// TestKandinsky6SRTinyPipeline runs the tiny bundle from
// scripts/verify/ref_kandinsky6_sr_tiny.py (random weights, NABLA window
// (3, 1, 1) so the top-cdf selection matters) against diffusers'
// Kandinsky6SRPipeline stage by stage (the x2.25 pre-upscale, K-VAE encode
// and decode, both latent upscalers, the transformer and its NABLA block
// masks, the PiFlow steps) and whole (x2.25, 4 tiles, diffusers' noise).
// CPU and WebGPU.
func TestKandinsky6SRTinyPipeline(t *testing.T) {
	const dir = "testdata/kandinsky6-sr-tiny-pipe"
	ref, _, err := safetensors.LoadFiles([]string{dir + "/ref.safetensors"}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	if !IsKandinsky6SR(dir) {
		t.Fatal("IsKandinsky6SR: false")
	}
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	for _, dev := range devs {
		t.Run(dev.String(), func(t *testing.T) { kandinsky6SRTiny(t, dir, ref, dev) })
	}
}

func kandinsky6SRTiny(t *testing.T, dir string, ref map[string]*tensor.Tensor, dev device.Device) {
	p, err := LoadKandinsky6SR(dir, dev, Kandinsky6SRLoadOptions{})
	if err != nil {
		t.Fatal(err)
	}
	host := func(x *tensor.Tensor) []float32 {
		t.Helper()
		c, err := toF32(x)
		if err == nil {
			c, err = c.To(device.CPU())
		}
		if err == nil {
			c, err = c.Contiguous()
		}
		if err != nil {
			t.Fatal(err)
		}
		return tensor.MustSlice[float32](c)
	}
	get := func(n string) *tensor.Tensor {
		t.Helper()
		x, ok := ref[n]
		if !ok {
			t.Fatalf("no %s in the reference", n)
		}
		c, err := toF32(x)
		if err == nil {
			c, err = c.To(dev)
		}
		if err != nil {
			t.Fatal(err)
		}
		return c
	}
	check := func(name string, g, w []float32, tol float64) {
		t.Helper()
		if len(g) != len(w) {
			t.Fatalf("%s: %d values, want %d", name, len(g), len(w))
		}
		worst, scale := 0.0, 0.0
		for i := range w {
			worst = math.Max(worst, math.Abs(float64(g[i]-w[i])))
			scale = math.Max(scale, math.Abs(float64(w[i])))
		}
		t.Logf("%s: max |diff| %.3g (max |ref| %.3g)", name, worst, scale)
		if worst > tol {
			t.Errorf("%s differs by %.3g", name, worst)
		}
	}

	pre, err := PreUpscale(get("video"), 80, 88)
	if err != nil {
		t.Fatal(err)
	}
	check("pre-upscale", host(pre), host(get("pre")), 1e-5)
	lat, err := p.EncodeVideo(get("pre"))
	if err != nil {
		t.Fatal(err)
	}
	check("encode", host(lat), host(get("lat")), 1e-4)
	dec, err := p.DecodeLatents(get("lat"))
	if err != nil {
		t.Fatal(err)
	}
	check("decode", host(dec), host(get("dec_lat")), 1e-4)
	crop := func(z *tensor.Tensor, top, left, h, w int) *tensor.Tensor {
		t.Helper()
		c, err := z.Narrow(3, top, h)
		if err == nil {
			c, err = c.Narrow(4, left, w)
		}
		if err == nil {
			c, err = c.Contiguous()
		}
		if err != nil {
			t.Fatal(err)
		}
		return c
	}
	u4, err := p.UpscaleLatents(crop(get("lat"), 0, 0, 4, 4), 4)
	if err != nil {
		t.Fatal(err)
	}
	check("upscaler x4", host(u4), host(get("up4")), 1e-4)
	pl, err := p.Plan(72, 80, 2.25, 0.2)
	if err != nil {
		t.Fatal(err)
	}
	if pl.Height != 80 || pl.Width != 88 || pl.BaseH != 128 || pl.BaseW != 128 || fmt.Sprint(pl.Tops, pl.Lefts) != "[0 16] [0 24]" {
		t.Fatalf("plan %+v", pl)
	}
	n := 0
	for _, top := range pl.Tops {
		for _, left := range pl.Lefts {
			u, err := p.UpscaleLatents(crop(get("lat"), top/8, left/8, 8, 8), 2)
			if err != nil {
				t.Fatal(err)
			}
			check(fmt.Sprintf("upscaler x2 tile %d", n), host(u), host(get(fmt.Sprintf("lq_%d", n))), 1e-4)
			n++
		}
	}

	// Transformer and NABLA masks, teacher-forced at step 0 and 1.
	var masks [][]bool
	p.Transformer.OnMask = func(layer, heads, nb int, keep []bool) {
		masks = append(masks, append([]bool(nil), keep...))
	}
	for s := range 2 {
		masks = nil
		got, err := p.TransformerOutput(host(get(fmt.Sprintf("t0_in_%d", s))), 2, 16, 16, p.Sched.Timesteps[s])
		if err != nil {
			t.Fatal(err)
		}
		check(fmt.Sprintf("transformer step %d", s), got, host(get(fmt.Sprintf("t0_out_%d", s))), 1e-4)
		if s == 0 {
			for b := range 2 {
				want := host(get(fmt.Sprintf("mask_%d", b)))
				diff := 0
				for i, k := range masks[b] {
					if k != (want[i] != 0) {
						diff++
					}
				}
				kept := 0
				for _, k := range masks[b] {
					if k {
						kept++
					}
				}
				t.Logf("block %d NABLA mask: %d of %d blocks kept, %d differ", b, kept, len(masks[b]), diff)
				if diff != 0 {
					t.Errorf("block %d NABLA mask: %d entries differ", b, diff)
				}
			}
		}
	}
	p.Transformer.OnMask = nil
	x, err := p.Denoise(get("lq_0"), host(get("noise_0")), 2, 0.7, func(i int, in, out []float32) {
		check(fmt.Sprintf("step %d input", i), in, host(get(fmt.Sprintf("t0_in_%d", i))), 1e-5)
		check(fmt.Sprintf("step %d latent", i), out, host(get(fmt.Sprintf("t0_x_%d", i))), 1e-4)
	})
	if err != nil {
		t.Fatal(err)
	}
	d0, err := p.DecodeLatents(x)
	if err != nil {
		t.Fatal(err)
	}
	check("tile 0 decode", host(d0), host(get("t0_dec")), 5e-4)

	out, err := p.Upscale(get("video"), Kandinsky6SROptions{Scale: 2.25, Noise: func(tile, n int) ([]float32, error) {
		return host(get(fmt.Sprintf("noise_%d", tile))), nil
	}})
	if err != nil {
		t.Fatal(err)
	}
	if fmt.Sprint(out.Shape().Dims()) != "[1 3 5 160 176]" {
		t.Fatalf("output %v", out.Shape())
	}
	// diffusers' frames are (1, F, 3, H, W) in [0, 1].
	g := host(out)
	w := host(get("out"))
	F, H, W := 5, 160, 176
	re := make([]float32, len(g))
	for c := range 3 {
		for f := range F {
			for i := range H * W {
				re[(c*F+f)*H*W+i] = min(max(g[(c*F+f)*H*W+i]/2+0.5, 0), 1)
				_ = w
			}
		}
	}
	wr := make([]float32, len(w))
	for f := range F {
		for c := range 3 {
			copy(wr[(c*F+f)*H*W:][:H*W], w[(f*3+c)*H*W:][:H*W])
		}
	}
	check("whole x2.25", re, wr, 5e-4)
}
