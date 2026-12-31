package models

import (
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/cudart"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// randTensor is a CPU F32 tensor of N(mean, std) values.
func randTensor(rng *rand.Rand, mean, std float64, shape ...int) *tensor.Tensor {
	n := 1
	for _, d := range shape {
		n *= d
	}
	v := make([]float32, n)
	for i := range v {
		v[i] = float32(mean + std*rng.NormFloat64())
	}
	t, err := tensor.New(v, shape, device.CPU())
	if err != nil {
		panic(err)
	}
	return t
}

// wan21RandomWeights is a Wan2.1 VAE decoder's state dict (diffusers
// names) with random values: weights N(0, 1/fan_in), biases small, RMS
// norm gains near 1.
func wan21RandomWeights(rng *rand.Rand) (WanVAEConfig, map[string]*tensor.Tensor) {
	cfg := WanVAEConfig{BaseDim: 96, ZDim: 16, DimMult: []int{1, 2, 4, 4}, NumResBlocks: 2,
		TemperalDownsample: []bool{false, true, true}, InChannels: 3, OutChannels: 3}
	w := map[string]*tensor.Tensor{}
	conv := func(name string, in, out int, k ...int) {
		fan := in
		for _, v := range k {
			fan *= v
		}
		w[name+".weight"] = randTensor(rng, 0, 1/math.Sqrt(float64(fan)), append([]int{out, in}, k...)...)
		w[name+".bias"] = randTensor(rng, 0, 0.02, out)
	}
	gamma := func(name string, n int) { w[name] = randTensor(rng, 1, 0.05, n, 1, 1, 1) }
	res := func(p string, in, out int) {
		gamma(p+"norm1.gamma", in)
		conv(p+"conv1", in, out, 3, 3, 3)
		gamma(p+"norm2.gamma", out)
		conv(p+"conv2", out, out, 3, 3, 3)
		if in != out {
			conv(p+"conv_shortcut", in, out, 1, 1, 1)
		}
	}
	conv("post_quant_conv", 16, 16, 1, 1, 1)
	conv("decoder.conv_in", 16, 384, 3, 3, 3)
	res("decoder.mid_block.resnets.0.", 384, 384)
	res("decoder.mid_block.resnets.1.", 384, 384)
	gamma("decoder.mid_block.attentions.0.norm.gamma", 384)
	conv("decoder.mid_block.attentions.0.to_qkv", 384, 3*384, 1, 1)
	conv("decoder.mid_block.attentions.0.proj", 384, 384, 1, 1)
	dims := []int{384, 384, 384, 192, 96}
	for i := range 4 {
		in, out := dims[i], dims[i+1]
		if i > 0 {
			in /= 2
		}
		p := fmt.Sprintf("decoder.up_blocks.%d.", i)
		cur := in
		for j := range 3 {
			res(fmt.Sprintf("%sresnets.%d.", p, j), cur, out)
			cur = out
		}
		if i != 3 {
			conv(p+"upsamplers.0.resample.1", out, out/2, 3, 3)
			if i < 2 { // the temporal upsamplers
				conv(p+"upsamplers.0.time_conv", out, 2*out, 3, 1, 1)
			}
		}
	}
	gamma("decoder.norm_out.gamma", 96)
	conv("decoder.conv_out", 96, 3, 3, 3, 3)
	return cfg, w
}

// TestVAE16DecodeBench times VAE decodes with random weights on CUDA, F32
// convolutions against 16-bit ones: the Wan2.1 VAE (3 latent frames -> 9
// frames at 480 x 832, BF16 convolutions) and the SD / Flux VAE decoder
// at 1024 x 1024 (F16 mixed precision: 16-bit convolutions, F32 streams).
// LIGHT_VAE16_BENCH=1 (LIGHT_CONV_IMPL=cudnn: cuDNN's convolutions).
func TestVAE16DecodeBench(t *testing.T) {
	if os.Getenv("LIGHT_VAE16_BENCH") != "1" {
		t.Skip("LIGHT_VAE16_BENCH=1 to run")
	}
	dev, err := device.CUDA(0)
	if err != nil {
		t.Skip("no CUDA device")
	}
	rng := rand.New(rand.NewPCG(3, 4))
	timeIt := func(name string, f func() (*tensor.Tensor, error)) *tensor.Tensor {
		var best time.Duration
		var y *tensor.Tensor
		for i := range 3 {
			if err := cudart.DeviceSynchronize(); err != nil {
				t.Fatal(err)
			}
			t0 := time.Now()
			if y, err = f(); err != nil {
				t.Fatalf("%s: %v", name, err)
			}
			if err := cudart.DeviceSynchronize(); err != nil {
				t.Fatal(err)
			}
			if el := time.Since(t0); i > 0 && (best == 0 || el < best) {
				best = el
			}
		}
		t.Logf("%-40s %8.1f ms (best of 2 after a warm-up)", name, best.Seconds()*1e3)
		return y
	}
	relDiff := func(a, b *tensor.Tensor) float64 {
		ac, err := ops.Cast(a, dtype.F32)
		if err == nil {
			ac, err = ac.To(device.CPU())
		}
		bc, err2 := ops.Cast(b, dtype.F32)
		if err2 == nil {
			bc, err2 = bc.To(device.CPU())
		}
		if err != nil || err2 != nil {
			t.Fatal(err, err2)
		}
		x, y := tensor.MustSlice[float32](ac), tensor.MustSlice[float32](bc)
		var d, m float64
		for i := range x {
			d, m = max(d, math.Abs(float64(x[i]-y[i]))), max(m, math.Abs(float64(x[i])))
		}
		return d / m
	}

	t.Run("wan21", func(t *testing.T) {
		cfg, w := wan21RandomWeights(rng)
		v, err := buildWanVAE(cfg, w, dev, false)
		if err != nil {
			t.Fatal(err)
		}
		z, err := randTensor(rng, 0, 1, 1, 16, 3, 60, 104).To(dev)
		if err != nil {
			t.Fatal(err)
		}
		v.SetConv16(dtype.F32)
		y32 := timeIt("wan21 decode 3 -> 9 frames 480x832 F32", func() (*tensor.Tensor, error) { return v.Decode(z) })
		v.SetConv16(dtype.BF16)
		y16 := timeIt("wan21 decode 3 -> 9 frames 480x832 BF16", func() (*tensor.Tensor, error) { return v.Decode(z) })
		v.SetConv16(dtype.F32)
		t.Logf("BF16 video %v: rel max diff to F32 %.3g", y16.Shape(), relDiff(y32, y16))
	})

	for _, kind := range []string{"sd", "flux"} {
		t.Run(kind, func(t *testing.T) {
			cfg := VAEDecoderSD15()
			if kind == "flux" {
				cfg.LatentChannels, cfg.PostQuantConv = 16, false
			}
			var outs []*tensor.Tensor
			z, err := randTensor(rng, 0, 1, 1, cfg.LatentChannels, 128, 128).To(dev)
			if err != nil {
				t.Fatal(err)
			}
			for _, wdt := range []dtype.DType{dtype.F32, dtype.F16} {
				v, err := NewVAEDecoderWith(cfg, sdBuildDType(wdt, dev), dev)
				if err != nil {
					t.Fatal(err)
				}
				if wdt == dtype.F16 {
					if !sdMixed(wdt, dev) {
						t.Skip("no F16 mixed precision on this device")
					}
					if err := v.f32Streams(wdt, dev); err != nil {
						t.Fatal(err)
					}
				}
				prng := rand.New(rand.NewPCG(9, 9)) // the same weights for both
				for _, p := range v.Parameters() {
					var r *tensor.Tensor
					if p.Rank() >= 2 { // conv and linear weights
						r = randTensor(prng, 0, 1/math.Sqrt(float64(p.NumElements()/p.Dim(0))), p.Shape().Dims()...)
					} else {
						r = randTensor(prng, 1, 0.05, p.Shape().Dims()...)
					}
					g, err := r.To(dev)
					if err == nil && p.DType() != dtype.F32 {
						g, err = ops.Cast(g, p.DType())
					}
					if err == nil {
						err = p.CopyFrom(g)
					}
					if err != nil {
						t.Fatal(err)
					}
				}
				outs = append(outs, timeIt(fmt.Sprintf("%s vae decode 1024x1024 %v", kind, wdt),
					func() (*tensor.Tensor, error) { return v.Decode(z) }))
			}
			t.Logf("F16 image %v: rel max diff to F32 %.3g", outs[1].Shape(), relDiff(outs[0], outs[1]))
		})
	}
}
