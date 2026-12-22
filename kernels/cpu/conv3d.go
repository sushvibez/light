package cpu

import (
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/parallel"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/internal/simd"
	"github.com/sushvibez/light/tensor"
)

func init() {
	registry.Register(registry.Key{Op: "conv3d", Dev: device.KindCPU, DType: dtype.F32}, conv3dF32)
	registry.Register(registry.Key{Op: "conv3d", Dev: device.KindCPU, DType: dtype.F64}, conv3dKernel[float64])
	registry.Register(registry.Key{Op: "conv3d", Dev: device.KindCPU, DType: dtype.BF16}, conv3dHalf(dtype.BF16))
	registry.Register(registry.Key{Op: "conv3d", Dev: device.KindCPU, DType: dtype.F16}, conv3dHalf(dtype.F16))
}

// conv3dF32 is conv2dF32 with a depth axis: blocked im2col of
// Cin · kD · kH · kW patch rows (zero padding included) against the weight
// rows through the AVX2 x · Wᵀ tiles, tiles of convBlock output voxels by
// convCoBlock channels spread across cores. Same products as
// conv3dKernel, different summation order.
func conv3dF32(ctx *registry.Context) error {
	const convBlock, convCoBlock = 48, 64
	in, w, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Output
	stride := ctx.Attrs["stride"].([3]int)
	pad := ctx.Attrs["padding"].([3]int)
	N, Cin, D, H, W := in.Dim(0), in.Dim(1), in.Dim(2), in.Dim(3), in.Dim(4)
	Cout, kD, kH, kW := w.Dim(0), w.Dim(2), w.Dim(3), w.Dim(4)
	Dout, Hout, Wout := out.Dim(2), out.Dim(3), out.Dim(4)
	K, P := Cin*kD*kH*kW, Dout*Hout*Wout
	inS, wS, outS := asSlice[float32](in), asSlice[float32](w), asSlice[float32](out)
	var bias []float32
	if len(ctx.Inputs) > 2 && ctx.Inputs[2] != nil {
		bias = asSlice[float32](ctx.Inputs[2])
	}
	plane := D * H * W
	nP := (P + convBlock - 1) / convBlock
	nC := (Cout + convCoBlock - 1) / convCoBlock
	for n := range N {
		src := inS[n*Cin*plane:]
		dst := outS[n*Cout*P : (n+1)*Cout*P]
		parallel.For(nP*nC, 1, func(lo, hi int) {
			col := make([]float32, convBlock*K)
			built := -1
			for id := lo; id < hi; id++ {
				pb, cb := id/nC, id%nC
				p0 := pb * convBlock
				pc := min(convBlock, P-p0)
				if pb != built {
					for r := range pc {
						p := p0 + r
						od, oh, ow := p/(Hout*Wout), (p/Wout)%Hout, p%Wout
						row := col[r*K : (r+1)*K]
						i := 0
						for ci := range Cin {
							vol := src[ci*plane:]
							for kd := range kD {
								iz := od*stride[0] - pad[0] + kd
								for ky := range kH {
									ih := oh*stride[1] - pad[1] + ky
									for kx := range kW {
										iw := ow*stride[2] - pad[2] + kx
										if iz < 0 || iz >= D || ih < 0 || ih >= H || iw < 0 || iw >= W {
											row[i] = 0
										} else {
											row[i] = vol[(iz*H+ih)*W+iw]
										}
										i++
									}
								}
							}
						}
					}
					built = pb
				}
				c0 := cb * convCoBlock
				cc := min(convCoBlock, Cout-c0)
				simd.MatTB(wS[c0*K:], K, col, K, dst[c0*P+p0:], P, cc, pc, K)
				if bias != nil {
					for co := c0; co < c0+cc; co++ {
						o := dst[co*P+p0 : co*P+p0+pc]
						for j := range o {
							o[j] += bias[co]
						}
					}
				}
			}
		})
	}
	return nil
}

// conv3dHalf runs a BF16 / F16 Conv3d through conv3dF32: input, weight and
// bias widened to F32 (exact), F32 accumulation, one rounding of the output
// back to dt — PyTorch's CPU half convolutions accumulate in F32 too.
func conv3dHalf(dt dtype.DType) registry.Kernel {
	widen := func(t []uint16) []float32 {
		o := make([]float32, len(t))
		parallel.For(len(t), 1<<14, func(lo, hi int) {
			for i := lo; i < hi; i++ {
				if dt == dtype.BF16 {
					o[i] = dtype.BFloat16(t[i]).ToF32()
				} else {
					o[i] = dtype.Half(t[i]).ToF32()
				}
			}
		})
		return o
	}
	return func(ctx *registry.Context) error {
		c := &registry.Context{Attrs: ctx.Attrs}
		for _, t := range ctx.Inputs {
			if t == nil {
				continue
			}
			f, err := tensor.New(widen(asSlice[uint16](t)[:t.NumElements()]), t.Shape().Dims(), device.CPU())
			if err != nil {
				return err
			}
			c.Inputs = append(c.Inputs, f)
		}
		var err error
		if c.Output, err = tensor.Zeros(dtype.F32, ctx.Output.Shape().Dims(), device.CPU()); err != nil {
			return err
		}
		if err := conv3dF32(c); err != nil {
			return err
		}
		src, dst := asSlice[float32](c.Output), asSlice[uint16](ctx.Output)
		parallel.For(len(src), 1<<14, func(lo, hi int) {
			for i := lo; i < hi; i++ {
				if dt == dtype.BF16 {
					dst[i] = uint16(dtype.BF16FromF32(src[i]))
				} else {
					dst[i] = uint16(dtype.HalfFromF32(src[i]))
				}
			}
		})
		return nil
	}
}

// conv3dKernel implements naive 3-D convolution (cross-correlation):
//
//	input:  (N, Cin, D, H, W)
//	weight: (Cout, Cin, kD, kH, kW)
//	bias:   (Cout,) or absent (Inputs[2] missing)
//	output: (N, Cout, Dout, Hout, Wout)
//
// Attrs: stride = [sD, sH, sW], padding = [pD, pH, pW].
func conv3dKernel[T dtype.Numeric](ctx *registry.Context) error {
	in := ctx.Inputs[0]
	w := ctx.Inputs[1]
	out := ctx.Output
	var biasS []T
	if len(ctx.Inputs) > 2 && ctx.Inputs[2] != nil {
		biasS = asSlice[T](ctx.Inputs[2])
	}
	stride := ctx.Attrs["stride"].([3]int)
	pad := ctx.Attrs["padding"].([3]int)

	inDims := in.Shape().Dims()
	N, Cin, D, H, W := inDims[0], inDims[1], inDims[2], inDims[3], inDims[4]
	wDims := w.Shape().Dims()
	Cout, kD, kH, kW := wDims[0], wDims[2], wDims[3], wDims[4]
	outDims := out.Shape().Dims()
	Dout, Hout, Wout := outDims[2], outDims[3], outDims[4]

	inS := asSlice[T](in)
	wS := asSlice[T](w)
	outS := asSlice[T](out)

	for n := range N {
		for co := range Cout {
			var bv T
			if biasS != nil {
				bv = biasS[co]
			}
			for od := range Dout {
				for oh := range Hout {
					for ow := range Wout {
						acc := bv
						for ci := range Cin {
							inBase := (n*Cin + ci) * D * H * W
							wBase := (co*Cin + ci) * kD * kH * kW
							for kd := range kD {
								id := od*stride[0] - pad[0] + kd
								if id < 0 || id >= D {
									continue
								}
								for kh := range kH {
									ih := oh*stride[1] - pad[1] + kh
									if ih < 0 || ih >= H {
										continue
									}
									for kw := range kW {
										iw := ow*stride[2] - pad[2] + kw
										if iw < 0 || iw >= W {
											continue
										}
										acc += inS[inBase+(id*H+ih)*W+iw] * wS[wBase+(kd*kH+kh)*kW+kw]
									}
								}
							}
						}
						outS[(((n*Cout+co)*Dout+od)*Hout+oh)*Wout+ow] = acc
					}
				}
			}
		}
	}
	return nil
}
