package cpu

import (
	"fmt"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/parallel"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/internal/simd"
)

func init() {
	registry.Register(registry.Key{Op: "conv1d", Dev: device.KindCPU, DType: dtype.F32}, conv1dF32)
	registry.Register(registry.Key{Op: "conv1d", Dev: device.KindCPU, DType: dtype.F64}, conv1dKernel[float64])
	registry.Register(registry.Key{Op: "upsample_nearest", Dev: device.KindCPU, DType: dtype.F32}, upsampleNearestKernel[float32])
	registry.Register(registry.Key{Op: "upsample_nearest", Dev: device.KindCPU, DType: dtype.F64}, upsampleNearestKernel[float64])
	// BF16: a copy of the 16-bit values.
	registry.Register(registry.Key{Op: "upsample_nearest", Dev: device.KindCPU, DType: dtype.BF16}, upsampleNearestKernel[uint16])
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
	batched := N > 1 && Lout < conv1dBatchLen
	tiled := !batched && Lout*K > conv1dTileMin && Cout*K <= conv1dTileMaxW
	if K < 8 && stride == 1 && simd.Accelerated() {
		// The paths below would run MatTB's scalar Dot per output (k < 8);
		// conv1dWindows sums the taps tap-major, the others ci-major.
		conv1dSmallK(inS, wS, biasS, outS, N, Cin, L, Cout, kL, Lout, pad, tiled && kL > 1)
		return nil
	}
	if batched {
		return conv1dBatched(inS, wS, biasS, outS, N, Cin, L, Cout, kL, Lout, stride, pad)
	}
	if tiled {
		conv1dTiled(inS, wS, biasS, outS, N, Cin, L, Cout, kL, Lout, stride, pad)
		return nil
	}
	colT := make([]float32, Lout*K)
	for n := range N {
		x := inS[n*Cin*L : (n+1)*Cin*L]
		parallel.For(Lout, max(1, 4096/K), func(lo, hi int) {
			conv1dUnfold(colT[lo*K:], x, Cin, L, kL, stride, pad, lo, hi)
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

// conv1dTiled is conv1dF32 for long sequences and small weights (codec
// decoders' last stages: 64 channels at 96k samples unfold to 74 MB): each
// worker unfolds a block of outputs into a buffer that stays in cache, runs
// MatTB of W against it in tileRows chunks as matmulF32Fast does, and adds
// the bias while the block is hot. MatTB's outputs do not depend on the
// tiling, so the bits are those of the whole-sequence unfold.
const (
	conv1dTileMin  = 1 << 21 // Lout·K floats above which blocks pay off
	conv1dTileMaxW = 1 << 18 // Cout·K floats: W re-read from cache per block
)

func conv1dTiled(inS, wS, biasS, outS []float32, N, Cin, L, Cout, kL, Lout, stride, pad int) {
	K := Cin * kL
	if stride == 1 && kL > 1 {
		conv1dWindows(inS, wS, biasS, outS, N, Cin, L, Cout, kL, Lout, pad)
		return
	}
	nb := min(1024, max(tileRows, 32768/K/tileRows*tileRows))
	blocks := (Lout + nb - 1) / nb
	parallel.For(N*blocks, 1, func(lo, hi int) {
		colT := make([]float32, nb*K)
		for q := lo; q < hi; q++ {
			n, o0 := q/blocks, q%blocks*nb
			o1 := min(Lout, o0+nb)
			conv1dUnfold(colT, inS[n*Cin*L:(n+1)*Cin*L], Cin, L, kL, stride, pad, o0, o1)
			o := outS[n*Cout*Lout:][:Cout*Lout]
			for j0 := o0; j0 < o1; j0 += tileRows {
				j1 := min(j0+tileRows, o1)
				simd.MatTB(wS, K, colT[(j0-o0)*K:], K, o[j0:], Lout, Cout, j1-j0, K)
			}
			if biasS != nil {
				for co, b := range biasS[:Cout] {
					r := o[co*Lout+o0 : co*Lout+o1]
					for i := range r {
						r[i] += b
					}
				}
			}
		}
	})
}

// conv1dWindows is conv1dTiled at stride 1 without an unfold: with x
// transposed to rows xT[r] = x[:, r − pad] (zero rows outside) and W's taps
// reordered to W'[co, j·Cin + ci] = W[co, ci, j], output o is W'_co · the
// kL·Cin floats from xT[o] on, so MatTB reads the receptive fields as
// overlapping rows of xT (row stride Cin). That writes Cin·L floats where
// the unfold wrote kL times as many (the stores dominated the last stages
// on several threads). The terms are summed tap-major, so the bits differ
// from the unfold's (ci-major) by rounding.
func conv1dWindows(inS, wS, biasS, outS []float32, N, Cin, L, Cout, kL, Lout, pad int) {
	K := Cin * kL
	wr := make([]float32, Cout*K)
	for co := range Cout {
		for ci := range Cin {
			for j := range kL {
				wr[co*K+j*Cin+ci] = wS[co*K+ci*kL+j]
			}
		}
	}
	R := Lout - 1 + kL // xT rows
	xT := make([]float32, R*Cin)
	rA, rB := min(pad, R), min(pad+L, R) // rows holding input columns
	nb := min(1024, max(tileRows, 32768/K/tileRows*tileRows))
	blocks := (Lout + nb - 1) / nb
	for n := range N {
		x := inS[n*Cin*L : (n+1)*Cin*L]
		if rB > rA {
			parallel.For((rB-rA+7)/8, max(1, 8192/(8*Cin+1)), func(lo, hi int) {
				r0, r1 := rA+lo*8, min(rB, rA+hi*8)
				transposeTiles(xT[r0*Cin:], Cin, x[r0-pad:], L, Cin, r1-r0)
			})
		}
		o := outS[n*Cout*Lout:][:Cout*Lout]
		parallel.For(blocks, 1, func(lo, hi int) {
			for q := lo; q < hi; q++ {
				o0, o1 := q*nb, min(Lout, (q+1)*nb)
				for j0 := o0; j0 < o1; j0 += tileRows {
					j1 := min(j0+tileRows, o1)
					simd.MatTB(wr, K, xT[j0*Cin:], Cin, o[j0:], Lout, Cout, j1-j0, K)
				}
				if biasS != nil {
					for co, b := range biasS[:Cout] {
						r := o[co*Lout+o0 : co*Lout+o1]
						for i := range r {
							r[i] += b
						}
					}
				}
			}
		})
	}
}

// conv1dSmallK is conv1dF32 at stride 1 with K = Cin·kL < 8 on AVX2
// (Mimi's and EnCodec's first conv: one input channel, 7 taps). MatTB
// runs such dot products through Dot's scalar tail, one call per output:
// an FMA chain from +0 over the K terms in order. Here each output row is
// the same chain along the sequence: the row cleared, then one Axpy (FMA)
// per term over a zero-padded copy of x shifted by the tap, in blocks of
// outputs that stay in L1, then the bias. Terms go ci-major (the unfold's
// order) or tap-major (conv1dWindows'), so every output has the bits of
// the path conv1dF32 took before.
func conv1dSmallK(inS, wS, biasS, outS []float32, N, Cin, L, Cout, kL, Lout, pad int, tapMajor bool) {
	K := Cin * kL
	Lp := Lout - 1 + kL // padded row length: xp[r] = x[r − pad]
	xp := make([]float32, N*Cin*Lp)
	rA, rB := min(pad, Lp), min(pad+L, Lp)
	if rB > rA {
		for nc := range N * Cin {
			copy(xp[nc*Lp+rA:nc*Lp+rB], inS[nc*L+rA-pad:])
		}
	}
	terms := make([]int, 0, K) // ci·kL + j in summation order
	if tapMajor {
		for j := range kL {
			for ci := range Cin {
				terms = append(terms, ci*kL+j)
			}
		}
	} else {
		for t := range K {
			terms = append(terms, t)
		}
	}
	const ob = 2048 // outputs per block
	blocks := (Lout + ob - 1) / ob
	parallel.For(N*Cout*blocks, max(1, 16384/(ob*K)), func(lo, hi int) {
		for q := lo; q < hi; q++ {
			nco, o0 := q/blocks, q%blocks*ob
			n, co := nco/Cout, nco%Cout
			o := outS[nco*Lout+o0 : nco*Lout+min(Lout, o0+ob)]
			clear(o)
			for _, t := range terms {
				ci, j := t/kL, t%kL
				simd.Axpy(wS[co*K+t], xp[(n*Cin+ci)*Lp+o0+j:][:len(o)], o)
			}
			if biasS != nil {
				b := biasS[co]
				for i := range o {
					o[i] += b
				}
			}
		}
	})
}

// conv1dUnfold writes the receptive fields of outputs o0 ≤ o < o1 of one
// batch item x (Cin, L) as consecutive rows of dst (Cin·kL each, zeros
// outside the input): row o holds x[ci, o·stride − pad + j] at ci·kL + j.
// Stride 1 runs as kL tiled transposes (no memmove call or kL-float loop
// per output and channel); other strides and the padded edges go in blocks
// of 32 outputs channel by channel.
func conv1dUnfold(dst, x []float32, Cin, L, kL, stride, pad, o0, o1 int) {
	K := Cin * kL
	if stride == 1 {
		// Tap j of the outputs whose fields lie inside the input is a
		// tiled transpose of x shifted by j − pad into column ci·kL + j;
		// the edges take the loop below.
		iLo, iHi := max(o0, pad), min(o1, L-kL+pad+1)
		if iHi-iLo >= 8 {
			for j := range kL {
				transposeTilesInc(dst[(iLo-o0)*K+j:], K, kL, x[iLo-pad+j:], L, Cin, iHi-iLo)
			}
			if o0 < iLo {
				conv1dUnfoldLoop(dst, x, Cin, L, kL, stride, pad, o0, iLo, o0)
			}
			if iHi < o1 {
				conv1dUnfoldLoop(dst[(iHi-o0)*K:], x, Cin, L, kL, stride, pad, iHi, o1, iHi)
			}
			return
		}
	}
	conv1dUnfoldLoop(dst, x, Cin, L, kL, stride, pad, o0, o1, o0)
}

// conv1dUnfoldLoop is conv1dUnfold for outputs o0 ≤ o < o1 element by
// element, row o at dst[(o − d0)·K].
func conv1dUnfoldLoop(dst, x []float32, Cin, L, kL, stride, pad, o0, o1, d0 int) {
	K := Cin * kL
	for b0 := o0; b0 < o1; b0 += 32 {
		b1 := min(b0+32, o1)
		for ci := range Cin {
			xr := x[ci*L : (ci+1)*L]
			for o := b0; o < b1; o++ {
				r := dst[(o-d0)*K+ci*kL:][:kL]
				base := o*stride - pad
				if base >= 0 && base+kL <= L {
					src := xr[base : base+kL]
					for j := range r {
						r[j] = src[j]
					}
					continue
				}
				for j := range r {
					if p := base + j; p >= 0 && p < L {
						r[j] = xr[p]
					} else {
						r[j] = 0
					}
				}
			}
		}
	}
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
			for c := lo; c < hi; {
				n, o := n0+c/Lout, c%Lout
				o1 := min(Lout, o+hi-c)
				conv1dUnfold(colT[c*K:], inS[n*Cin*L:(n+1)*Cin*L], Cin, L, kL, stride, pad, o, o1)
				c += o1 - o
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
