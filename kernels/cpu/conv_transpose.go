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

// transposeF32 sets dst (cols, rows) to the transpose of src (rows, cols)
// in 8 × 8 tiles, blocks of dst rows in parallel (so no two workers write
// the same cache line). A column-at-a-time loop with a power-of-two row
// length (512 channels, a 4096-column weight) kept evicting its own lines.
func transposeF32(dst, src []float32, rows, cols int) {
	parallel.For((cols+7)/8, max(1, 8192/(8*rows+1)), func(lo, hi int) {
		j0, j1 := lo*8, min(cols, hi*8)
		transposeTiles(dst[j0*rows:], rows, src[j0:], cols, rows, j1-j0)
	})
}

// transposeTiles sets dst[j·ldd + i] = src[i·lds + j] for i < rows,
// j < cols, in 8 × 8 tiles.
func transposeTiles(dst []float32, ldd int, src []float32, lds, rows, cols int) {
	transposeTilesInc(dst, ldd, 1, src, lds, rows, cols)
}

// transposeTilesInc is transposeTiles into dst[j·ldd + i·inc] (one tap of
// conv1dUnfold's rows). Eight dst rows at a time are written whole, the
// src columns read in 32-byte runs.
func transposeTilesInc(dst []float32, ldd, inc int, src []float32, lds, rows, cols int) {
	for j0 := 0; j0 < cols; j0 += 8 {
		j1 := min(j0+8, cols)
		for i0 := 0; i0 < rows; i0 += 8 {
			i1 := min(i0+8, rows)
			for i := i0; i < i1; i++ {
				s := src[i*lds+j0 : i*lds+j1]
				d := dst[j0*ldd+i*inc:]
				for j, v := range s {
					d[j*ldd] = v
				}
			}
		}
	}
}

// convTranspose1dGather finishes convTranspose1dF32 at dilation 1: output
// ow of channel cog gathers cols[iw, cog·k + kx] over ow + p = iw·s + kx,
// iw ascending after the bias (the overlap-add's order, so the same bits),
// in blocks of output positions, each reading a few neighbouring cols rows
// for every channel. The overlap-add walked all of cols once per channel
// with a row stride of CoutG·k floats, a new page per input position.
// out is the group's first channel row; Wout may stop short of the full
// length (ConvTranspose1dCrop).
func convTranspose1dGather(cols, biasS, out []float32, co0, W, CoutG, kW, Wout, s, p int) {
	ncol := CoutG * kW
	// Output ow = q·s + r − p (0 ≤ r < s) takes kx = r + j·s from input
	// row iw = q − j, j = jmax[r] … 0 (iw ascending).
	jmax := make([]int, s)
	for r := range jmax {
		jmax[r] = (kW - 1 - r) / s
		if r >= kW {
			jmax[r] = -1
		}
	}
	qLo, qHi := p/s, (Wout-1+p)/s+1
	const qb = 16 // input rows per block
	nb := (qHi - qLo + qb - 1) / qb
	parallel.For(nb, max(1, 65536/(qb*ncol+1)), func(lo, hi int) {
		for b := lo; b < hi; b++ {
			q0, q1 := qLo+b*qb, min(qHi, qLo+(b+1)*qb)
			for cog := range CoutG {
				var bv float32
				if biasS != nil {
					bv = biasS[co0+cog]
				}
				o := out[cog*Wout:][:Wout]
				c := cols[cog*kW:]
				if kW == 2*s && p == 0 {
					// Two taps per output (Mimi, EnCodec): (bias + the
					// previous row's upper half) + this row's lower half.
					for q := q0; q < q1; q++ {
						seg := o[q*s : min(Wout, q*s+s)]
						switch {
						case q > 0 && q < W:
							prev, cur := c[(q-1)*ncol+s:][:len(seg)], c[q*ncol:][:len(seg)]
							for r := range seg {
								seg[r] = bv + prev[r] + cur[r]
							}
						case q == 0:
							cur := c[:len(seg)]
							for r := range seg {
								seg[r] = bv + cur[r]
							}
						default: // q == W
							prev := c[(q-1)*ncol+s:][:len(seg)]
							for r := range seg {
								seg[r] = bv + prev[r]
							}
						}
					}
					continue
				}
				for q := q0; q < q1; q++ {
					for r := range s {
						ow := q*s + r - p
						if ow < 0 || ow >= Wout {
							continue
						}
						acc := bv
						for j := jmax[r]; j >= 0; j-- {
							if iw := q - j; iw >= 0 && iw < W {
								acc += c[iw*ncol+r+j*s]
							}
						}
						o[ow] = acc
					}
				}
			}
		}
	})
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
	if CinG == 1 && CoutG == 1 && d == 1 {
		// Depthwise (Mimi's 512-group upsample): the gather straight from
		// the input, channels in parallel, not a one-column GEMM per group.
		parallel.For(N*Cout, max(1, 16384/(Wout*kW+1)), func(lo, hi int) {
			for nc := lo; nc < hi; nc++ {
				co := nc % Cout
				x := inS[nc*W:][:W]
				w := wS[co*kW:][:kW]
				var bv float32
				if biasS != nil {
					bv = biasS[co]
				}
				o := outS[nc*Wout:][:Wout]
				for ow := range o {
					t := ow + p
					iwHi := min(t/s, W-1)
					iwLo := 0
					if t >= kW {
						iwLo = (t - kW + s) / s
					}
					acc := bv
					for iw := iwLo; iw <= iwHi; iw++ {
						acc += x[iw] * w[t-iw*s]
					}
					o[ow] = acc
				}
			}
		})
		return
	}
	xt := make([]float32, W*CinG)
	cols := make([]float32, W*ncol)
	// With W ≥ transposeRows matmulF32Fast would transpose the row-major
	// weight itself (its column loop crawls at power-of-two widths); do it
	// here in tiles. With AVX2 or NEON the product is the same MatTB
	// either way (and the Axpy rows it runs for short inputs sum in
	// MatTB's order). The transposes are cached across calls
	// (convTransposedWeight checks the weight's bits before reuse).
	var wtAll []float32
	if W >= transposeRows {
		wtAll = convTransposedWeight(wS, CinG, ncol, groups)
	}
	for n := range N {
		for g := range groups {
			transposeF32(xt, inS[(n*Cin+g*CinG)*W:][:CinG*W], CinG, W)
			wg := wS[g*CinG*ncol:][:CinG*ncol]
			ok := false
			if wtAll != nil {
				wt := wtAll[g*CinG*ncol:][:CinG*ncol]
				ok = matmulF32Fast(xt, 0, []int{CinG, 1}, wt, 0, []int{1, CinG}, cols, W, CinG, ncol)
			} else {
				ok = matmulF32Fast(xt, 0, []int{CinG, 1}, wg, 0, []int{ncol, 1}, cols, W, CinG, ncol)
			}
			if !ok {
				panic("convTranspose1dF32: matmul layout")
			}
			if d == 1 {
				convTranspose1dGather(cols, biasS, outS[(n*Cout+g*CoutG)*Wout:], g*CoutG, W, CoutG, kW, Wout, s, p)
				continue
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
