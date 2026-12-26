package cpu

import (
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/parallel"
	"github.com/sushvibez/light/internal/registry"
)

func init() {
	registry.Register(registry.Key{Op: "conv1d", Dev: device.KindCPU, DType: dtype.F32}, conv1dF32)
	registry.Register(registry.Key{Op: "conv1d", Dev: device.KindCPU, DType: dtype.F64}, conv1dKernel[float64])
	registry.Register(registry.Key{Op: "upsample_nearest", Dev: device.KindCPU, DType: dtype.F32}, upsampleNearestKernel[float32])
	registry.Register(registry.Key{Op: "upsample_nearest", Dev: device.KindCPU, DType: dtype.F64}, upsampleNearestKernel[float64])
}

// conv1dF32 runs convolutions with enough work as one matrix product per
// batch item, W (Cout, Cin·k) times the unfolded input (Cin·k, Lout), on the
// parallel SIMD matmul (Mimi's SEANet encoder: about 25x faster than the
// direct loop on 8 threads); small ones take the direct loop.
func conv1dF32(ctx *registry.Context) error {
	in, w, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Output
	inDims, wDims, outDims := in.Shape().Dims(), w.Shape().Dims(), out.Shape().Dims()
	N, Cin, L := inDims[0], inDims[1], inDims[2]
	Cout, kL, Lout := wDims[0], wDims[2], outDims[2]
	K := Cin * kL
	if Cout*Lout*K < 1<<16 {
		return conv1dKernel[float32](ctx)
	}
	stride := ctx.Attrs["stride"].(int)
	pad := ctx.Attrs["padding"].(int)
	inS, wS, outS := asSlice[float32](in), asSlice[float32](w), asSlice[float32](out)
	var biasS []float32
	if len(ctx.Inputs) > 2 && ctx.Inputs[2] != nil {
		biasS = asSlice[float32](ctx.Inputs[2])
	}
	// colT[o, ci·k + j] = x[ci, o·stride − pad + j] (0 outside): row o is
	// the receptive field of output o, so out = W · colTᵀ is the
	// "x · Wᵀ" layout matmulF32Fast runs with A = W.
	colT := make([]float32, Lout*K)
	for n := range N {
		x := inS[n*Cin*L : (n+1)*Cin*L]
		parallel.For(Lout, max(1, 4096/K), func(lo, hi int) {
			for o := lo; o < hi; o++ {
				row := colT[o*K : (o+1)*K]
				base := o*stride - pad
				for ci := range Cin {
					xr := x[ci*L : (ci+1)*L]
					r := row[ci*kL : (ci+1)*kL]
					if base >= 0 && base+kL <= L {
						copy(r, xr[base:base+kL])
						continue
					}
					for j := range kL {
						if p := base + j; p >= 0 && p < L {
							r[j] = xr[p]
						} else {
							r[j] = 0
						}
					}
				}
			}
		})
		o := outS[n*Cout*Lout : (n+1)*Cout*Lout]
		if !matmulF32Fast(wS, 0, []int{K, 1}, colT, 0, []int{1, K}, o, Cout, K, Lout) {
			return conv1dKernel[float32](ctx)
		}
		if biasS != nil {
			for co := range Cout {
				b := biasS[co]
				r := o[co*Lout : (co+1)*Lout]
				for i := range r {
					r[i] += b
				}
			}
		}
	}
	return nil
}

// conv1dKernel implements naive 1-D convolution:
//
//	input:  (N, Cin, L)
//	weight: (Cout, Cin, kL)
//	bias:   (Cout,) or nil
//	output: (N, Cout, Lout), Lout = (L + 2p - k)/s + 1
func conv1dKernel[T dtype.Numeric](ctx *registry.Context) error {
	in := ctx.Inputs[0]
	w := ctx.Inputs[1]
	hasBias := len(ctx.Inputs) > 2 && ctx.Inputs[2] != nil
	var biasS []T
	if hasBias {
		biasS = asSlice[T](ctx.Inputs[2])
	}
	out := ctx.Output
	stride := ctx.Attrs["stride"].(int)
	pad := ctx.Attrs["padding"].(int)

	inDims := in.Shape().Dims()
	N := inDims[0]
	Cin := inDims[1]
	L := inDims[2]
	wDims := w.Shape().Dims()
	Cout := wDims[0]
	kL := wDims[2]
	outDims := out.Shape().Dims()
	Lout := outDims[2]

	inS := asSlice[T](in)
	wS := asSlice[T](w)
	outS := asSlice[T](out)

	for n := range N {
		for co := range Cout {
			var bv T
			if hasBias {
				bv = biasS[co]
			}
			for o := range Lout {
				acc := bv
				for ci := range Cin {
					for k := range kL {
						pos := o*stride - pad + k
						if pos < 0 || pos >= L {
							continue
						}
						acc += inS[n*Cin*L+ci*L+pos] * wS[co*Cin*kL+ci*kL+k]
					}
				}
				outS[n*Cout*Lout+co*Lout+o] = acc
			}
		}
	}
	return nil
}

// upsampleNearestKernel applies nearest-neighbor upsampling on the trailing
// two dims of a (N, C, H, W) tensor by integer scale factors.
func upsampleNearestKernel[T dtype.Numeric](ctx *registry.Context) error {
	in := ctx.Inputs[0]
	out := ctx.Output
	scale := ctx.Attrs["scale"].([2]int)
	sH, sW := scale[0], scale[1]
	inDims := in.Shape().Dims()
	N := inDims[0]
	C := inDims[1]
	H := inDims[2]
	W := inDims[3]
	Hout := H * sH
	Wout := W * sW

	inS := asSlice[T](in)
	outS := asSlice[T](out)
	for n := range N {
		for c := range C {
			for h := range Hout {
				for x := range Wout {
					srcH := h / sH
					srcW := x / sW
					outS[n*C*Hout*Wout+c*Hout*Wout+h*Wout+x] =
						inS[n*C*H*W+c*H*W+srcH*W+srcW]
				}
			}
		}
	}
	return nil
}
