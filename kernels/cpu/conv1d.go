package cpu

import (
	"fmt"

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
	if N > 1 && Lout < conv1dBatchLen {
		return conv1dBatched(inS, wS, biasS, outS, N, Cin, L, Cout, kL, Lout, stride, pad)
	}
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

// conv1dBatchLen is the output length below which conv1dF32 unfolds several
// batch items into one matrix product: one short item alone gives the
// parallel matmul too few columns (DeFormer's gated convolutions run over
// some 50 frames on hundreds of frequency rows).
const conv1dBatchLen = 512

// conv1dBatched is conv1dF32's matmul path over groups of batch items: the
// unfolded inputs of a group side by side (one (Lout, K) block per item),
// W times all of them at once, then each item's (Cout, Lout) block copied
// out with the bias added. Every output is the same MatTB dot product of
// its W row and receptive field as item by item, so the bits are the same.
func conv1dBatched(inS, wS, biasS, outS []float32, N, Cin, L, Cout, kL, Lout, stride, pad int) error {
	K := Cin * kL
	group := max(1, min(N, (8<<20)/(Lout*max(K, Cout))))
	colT := make([]float32, group*Lout*K)
	tmp := make([]float32, Cout*group*Lout)
	for n0 := 0; n0 < N; n0 += group {
		g := min(group, N-n0)
		cols := g * Lout
		parallel.For(cols, max(1, 4096/K), func(lo, hi int) {
			for c := lo; c < hi; c++ {
				n, o := n0+c/Lout, c%Lout
				x := inS[n*Cin*L : (n+1)*Cin*L]
				row := colT[c*K : (c+1)*K]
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
		if !matmulF32Fast(wS, 0, []int{K, 1}, colT, 0, []int{1, K}, tmp, Cout, K, cols) {
			return fmt.Errorf("conv1d: unexpected matmul layout")
		}
		parallel.For(g*Cout, max(1, parallel.Grain/(Lout+1)), func(lo, hi int) {
			for q := lo; q < hi; q++ {
				i, co := q/Cout, q%Cout
				src := tmp[co*cols+i*Lout : co*cols+(i+1)*Lout]
				dst := outS[((n0+i)*Cout+co)*Lout : ((n0+i)*Cout+co+1)*Lout]
				if biasS == nil {
					copy(dst, src)
					continue
				}
				b := biasS[co]
				for o, v := range src {
					dst[o] = v + b
				}
			}
		})
	}
	return nil
}
