package cpu

import (
	"math"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/parallel"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/tensor"
)

// The CPU side of ops/native_fp.go: the arithmetic of
// kernels/cuda/src/native_fp.cu, so both devices round activations to the
// same codes, and the GEMMs of those codes in F32.
func init() {
	for _, dt := range []dtype.DType{dtype.F32, dtype.BF16} {
		registry.Register(registry.Key{Op: "quant_act_f8", Dev: device.KindCPU, DType: dt}, quantActF8CPU)
		registry.Register(registry.Key{Op: "quant_act_nvfp4", Dev: device.KindCPU, DType: dt}, quantActNVFP4CPU)
		registry.Register(registry.Key{Op: "nvfp4_dequant", Dev: device.KindCPU, DType: dt}, nvfp4DequantCPU)
	}
	registry.Register(registry.Key{Op: "matmul_f8_act", Dev: device.KindCPU, DType: dtype.F32}, matmulF8ActCPU)
	registry.Register(registry.Key{Op: "matmul_nvfp4_act", Dev: device.KindCPU, DType: dtype.F32}, matmulNVFP4ActCPU)
}

func abs32(v float32) float32 { return math.Float32frombits(math.Float32bits(v) &^ (1 << 31)) }

// e4m3Code is a >= 0 as the nearest E4M3 code, ties to even, at most 448.
func e4m3Code(a float32) uint8 {
	if a < 0.015625 {
		return uint8(math.RoundToEven(float64(a * 512)))
	}
	u := math.Float32bits(min(a, 448))
	return uint8((u+0x7FFFF+(u>>20)&1)>>20 - 960)
}

func e4m3Signed(v float32) uint8 {
	return e4m3Code(abs32(v)) | uint8(math.Float32bits(v)>>24)&0x80
}

// e2m1Code is v as the nearest E2M1 code, ties to the even code, at most 6.
func e2m1Code(v float32) uint8 {
	a := abs32(v)
	var c uint8
	for _, t := range [...]bool{a > 0.25, a >= 0.75, a > 1.25, a >= 1.75, a > 2.5, a >= 3.5, a > 5} {
		if t {
			c++
		}
	}
	return c | uint8(math.Float32bits(v)>>28)&8
}

// nfValues are a float tensor's values from its offset on, in F32.
func nfValues(t *tensor.Tensor) []float32 {
	n, o := t.NumElements(), t.Offset()
	if t.DType() == dtype.F32 {
		return asSlice[float32](t)[o : o+n]
	}
	s := asSlice[uint16](t)[o : o+n]
	out := make([]float32, n)
	parallel.For(n, 1<<14, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			out[i] = dtype.BFloat16(s[i]).ToF32()
		}
	})
	return out
}

func nfAmax(x []float32, mul float32) float32 {
	var m float32
	for _, v := range x {
		m = max(m, abs32(v))
	}
	if m > 0 {
		return m * mul
	}
	return 1
}

func quantActF8CPU(ctx *registry.Context) error {
	x := nfValues(ctx.Inputs[0])
	s := nfAmax(x, 1.0/448)
	asSlice[float32](ctx.Inputs[1])[ctx.Inputs[1].Offset()] = s
	out := asSlice[uint8](ctx.Output)[ctx.Output.Offset():]
	inv := 1 / s
	parallel.For(len(x), 1<<14, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			out[i] = e4m3Signed(x[i] * inv)
		}
	})
	return nil
}

func quantActNVFP4CPU(ctx *registry.Context) error {
	x := nfValues(ctx.Inputs[0])
	g := nfAmax(x, 1.0/(6*448))
	asSlice[float32](ctx.Inputs[1])[ctx.Inputs[1].Offset()] = g
	scales := asSlice[uint8](ctx.Inputs[2])[ctx.Inputs[2].Offset():]
	codes := asSlice[uint8](ctx.Output)[ctx.Output.Offset():]
	ginv := 1 / g
	parallel.For(len(x)/16, 1<<10, func(lo, hi int) {
		for j := lo; j < hi; j++ {
			v, c := x[16*j:16*j+16], codes[8*j:8*j+8]
			var m float32
			for _, a := range v {
				m = max(m, abs32(a))
			}
			m *= 0.16666667
			s := e4m3Code(m * ginv)
			scales[j] = s
			if s == 0 {
				clear(c)
				continue
			}
			f := nvfp4Scales[s] * g
			inv := 1 / f
			for i := range c {
				c[i] = e2m1Code(v[2*i]*inv) | e2m1Code(v[2*i+1]*inv)<<4
			}
		}
	})
	return nil
}

// nfWidenFP4 writes the n values of NVFP4 codes and scales times global.
func nfWidenFP4(codes, scales *tensor.Tensor, global float32, n int, store func(i int, v float32)) {
	cs, ss := asSlice[uint8](codes)[codes.Offset():], asSlice[uint8](scales)[scales.Offset():]
	parallel.For(n/16, 1<<10, func(lo, hi int) {
		for j := lo; j < hi; j++ {
			s := nvfp4Scales[ss[j]] * global
			for i, c := range cs[8*j : 8*j+8] {
				store(16*j+2*i, nvfp4Values[c&15]*s)
				store(16*j+2*i+1, nvfp4Values[c>>4]*s)
			}
		}
	})
}

func nvfp4DequantCPU(ctx *registry.Context) error {
	out := ctx.Output
	st, o := f32Writer(out), out.Offset()
	nfWidenFP4(ctx.Inputs[0], ctx.Inputs[1], ctx.Attrs["global"].(float32), out.NumElements(), func(i int, v float32) { st(o+i, v) })
	return nil
}

// nfMatMul is out (M, N) F32 = scale · x (M, K) @ w (N, K)ᵀ.
func nfMatMul(x, w []float32, scale float32, out *tensor.Tensor) {
	M, N := out.Dim(0), out.Dim(1)
	K := len(x) / max(M, 1)
	o := asSlice[float32](out)[out.Offset():]
	parallel.For(M*N, max(1, 8192/(K+1)), func(lo, hi int) {
		for i := lo; i < hi; i++ {
			m, n := i/N, i%N
			xr, wr := x[m*K:(m+1)*K], w[n*K:(n+1)*K]
			var acc float32
			for k, v := range xr {
				acc += v * wr[k]
			}
			o[i] = acc * scale
		}
	})
}

func nfWidenF8(t *tensor.Tensor) []float32 {
	s := asSlice[uint8](t)[t.Offset():][:t.NumElements()]
	out := make([]float32, len(s))
	for i, c := range s {
		out[i] = nvfp4Scales[c]
	}
	return out
}

func matmulF8ActCPU(ctx *registry.Context) error {
	x, xs, w := ctx.Inputs[0], ctx.Inputs[1], ctx.Inputs[2]
	nfMatMul(nfWidenF8(x), nfWidenF8(w), asSlice[float32](xs)[xs.Offset()]*ctx.Attrs["w_scale"].(float32), ctx.Output)
	return nil
}

func matmulNVFP4ActCPU(ctx *registry.Context) error {
	x, xg, xs, w, ws := ctx.Inputs[0], ctx.Inputs[1], ctx.Inputs[2], ctx.Inputs[3], ctx.Inputs[4]
	wide := func(c, s *tensor.Tensor) []float32 {
		v := make([]float32, 2*c.NumElements())
		nfWidenFP4(c, s, 1, len(v), func(i int, f float32) { v[i] = f })
		return v
	}
	nfMatMul(wide(x, xs), wide(w, ws), asSlice[float32](xg)[xg.Offset()]*ctx.Attrs["w_global"].(float32), ctx.Output)
	return nil
}
