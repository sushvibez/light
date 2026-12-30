package cpu

import (
	"math"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/parallel"
	"github.com/sushvibez/light/internal/registry"
)

func init() {
	reg := func(op string, dt dtype.DType, k registry.Kernel) {
		registry.Register(registry.Key{Op: op, Dev: device.KindCPU, DType: dt}, k)
	}
	reg("conv_transpose2d", dtype.F32, convTranspose2dKernel[float32])
	reg("conv_transpose2d", dtype.F64, convTranspose2dKernel[float64])
	reg("upsample_bilinear2d", dtype.F32, upsampleBilinear2dKernel[float32])
	reg("upsample_bilinear2d", dtype.F64, upsampleBilinear2dKernel[float64])
}

// convTranspose2dKernel gathers, per output pixel, every (input pixel,
// kernel tap) pair that maps onto it:
//
//	oh = ih·sH - pH + ky·dH  ⇔  ih = (oh + pH - ky·dH) / sH when divisible
//
// weight is (Cin, Cout/g, kH, kW); output channel co belongs to group
// g = co / (Cout/g) and reads input channels [g·Cin/g, (g+1)·Cin/g).
func convTranspose2dKernel[T dtype.Numeric](ctx *registry.Context) error {
	in, w, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Output
	var biasS []T
	if len(ctx.Inputs) > 2 && ctx.Inputs[2] != nil {
		biasS = asSlice[T](ctx.Inputs[2])
	}
	stride := ctx.Attrs["stride"].([2]int)
	pad := ctx.Attrs["padding"].([2]int)
	dil := ctx.Attrs["dilation"].([2]int)
	groups := ctx.Attrs["groups"].(int)
	inD, wD, outD := in.Shape().Dims(), w.Shape().Dims(), out.Shape().Dims()
	N, Cin, H, W := inD[0], inD[1], inD[2], inD[3]
	CoutG, kH, kW := wD[1], wD[2], wD[3]
	Cout, Hout, Wout := outD[1], outD[2], outD[3]
	CinG := Cin / groups
	inS, wS, outS := asSlice[T](in), asSlice[T](w), asSlice[T](out)
	if H == 1 && kH == 1 && Hout == 1 {
		if o32, ok := any(outS).([]float32); ok {
			b32, _ := any(biasS).([]float32)
			convTranspose1dF32(any(inS).([]float32), any(wS).([]float32), b32, o32, N, Cin, W, CoutG, kW, Wout, stride[1], pad[1], dil[1], groups)
			return nil
		}
	}
	for n := range N {
		for co := range Cout {
			g := co / CoutG
			cog := co % CoutG
			var bv T
			if biasS != nil {
				bv = biasS[co]
			}
			for oh := range Hout {
				for ow := range Wout {
					acc := bv
					for ky := range kH {
						num := oh + pad[0] - ky*dil[0]
						if num < 0 || num%stride[0] != 0 {
							continue
						}
						ih := num / stride[0]
						if ih >= H {
							continue
						}
						for kx := range kW {
							numw := ow + pad[1] - kx*dil[1]
							if numw < 0 || numw%stride[1] != 0 {
								continue
							}
							iw := numw / stride[1]
							if iw >= W {
								continue
							}
							for cig := range CinG {
								ci := g*CinG + cig
								acc += inS[((n*Cin+ci)*H+ih)*W+iw] * wS[((ci*CoutG+cog)*kH+ky)*kW+kx]
							}
						}
					}
					outS[((n*Cout+co)*Hout+oh)*Wout+ow] = acc
				}
			}
		}
	}
	return nil
}

// bilinearSource returns the two source indices and the interpolation
// weight for destination index d (PyTorch semantics).
func bilinearSource(d, in, out int, alignCorners bool) (i0, i1 int, lambda float64) {
	var src float64
	if alignCorners {
		if out > 1 {
			src = float64(d) * float64(in-1) / float64(out-1)
		}
	} else {
		src = (float64(d)+0.5)*float64(in)/float64(out) - 0.5
		if src < 0 {
			src = 0
		}
	}
	i0 = int(math.Floor(src))
	if i0 > in-1 {
		i0 = in - 1
	}
	i1 = min(i0+1, in-1)
	return i0, i1, src - float64(i0)
}

func upsampleBilinear2dKernel[T dtype.Numeric](ctx *registry.Context) error {
	in, out := ctx.Inputs[0], ctx.Output
	align := ctx.Attrs["align_corners"].(bool)
	inD, outD := in.Shape().Dims(), out.Shape().Dims()
	N, C, H, W := inD[0], inD[1], inD[2], inD[3]
	Hout, Wout := outD[2], outD[3]
	inS, outS := asSlice[T](in), asSlice[T](out)
	w0s, w1s, lws := make([]int, Wout), make([]int, Wout), make([]float64, Wout)
	for ow := range Wout {
		w0s[ow], w1s[ow], lws[ow] = bilinearSource(ow, W, Wout, align)
	}
	// One output row (plane nc, row oh) per work item.
	parallel.For(N*C*Hout, max(1, 4096/max(1, Wout)), func(lo, hi int) {
		for r := lo; r < hi; r++ {
			nc, oh := r/Hout, r%Hout
			h0, h1, lh := bilinearSource(oh, H, Hout, align)
			base := nc * H * W
			row0, row1 := inS[base+h0*W:base+h0*W+W], inS[base+h1*W:base+h1*W+W]
			dst := outS[nc*Hout*Wout+oh*Wout : nc*Hout*Wout+oh*Wout+Wout]
			for ow := range Wout {
				w0, w1, lw := w0s[ow], w1s[ow], lws[ow]
				v := (1-lh)*((1-lw)*float64(row0[w0])+lw*float64(row0[w1])) +
					lh*((1-lw)*float64(row1[w0])+lw*float64(row1[w1]))
				dst[ow] = T(v)
			}
		}
	})
	return nil
}

// convTranspose1dF32 is the 1-D transposed convolution as one GEMM per batch
// item and group, cols (W, CoutG·k) = xᵀ (W, CinG) · w_g (CinG, CoutG·k),
// then the overlap-add of each column onto ow = iw·s − p + kx·d. The
// gather loop above walks the input with a stride of the whole length per
// channel; codec decoders (Mimi's upsampling stack) spent seconds there.
func convTranspose1dF32(inS, wS, biasS, outS []float32, N, Cin, W, CoutG, kW, Wout, s, p, d, groups int) {
	CinG := Cin / groups
	Cout := CoutG * groups
	ncol := CoutG * kW
	xt := make([]float32, W*CinG)
	cols := make([]float32, W*ncol)
	for n := range N {
		for g := range groups {
			for cig := range CinG {
				row := inS[(n*Cin+g*CinG+cig)*W:][:W]
				for iw, v := range row {
					xt[iw*CinG+cig] = v
				}
			}
			wg := wS[g*CinG*ncol:][:CinG*ncol]
			if !matmulF32Fast(xt, 0, []int{CinG, 1}, wg, 0, []int{ncol, 1}, cols, W, CinG, ncol) {
				panic("convTranspose1dF32: matmul layout")
			}
			parallel.For(CoutG, max(1, 4096/(W*kW+1)), func(lo, hi int) {
				for cog := lo; cog < hi; cog++ {
					co := g*CoutG + cog
					o := outS[(n*Cout+co)*Wout:][:Wout]
					var bv float32
					if biasS != nil {
						bv = biasS[co]
					}
					for i := range o {
						o[i] = bv
					}
					for iw := range W {
						c := cols[iw*ncol+cog*kW:][:kW]
						base := iw*s - p
						for kx, v := range c {
							if ow := base + kx*d; ow >= 0 && ow < Wout {
								o[ow] += v
							}
						}
					}
				}
			})
		}
	}
}
