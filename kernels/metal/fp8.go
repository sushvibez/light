//go:build darwin && arm64 && !nometal

package metal

import (
	"fmt"

	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/metaldev"
	"github.com/sushvibez/light/internal/registry"
)

// F8E4M3 kernels (fp8.metal): the block-scaled dequantize, the FP8-weight
// matmul and decode GEMV of ops.MatMulF8W, the FP8-activation GEMM of
// ops.QuantAct, and the widening cast.

func init() {
	for _, dt := range []dtype.DType{dtype.F32, dtype.BF16, dtype.F16} {
		registry.Register(key("fp8_block_dequant", dt), fp8BlockDequant)
	}
	registry.Register(key("matmul_w8", dtype.F8E4M3), matmulW8("matmul_w8", true))
	for _, dt := range []dtype.DType{dtype.F32, dtype.BF16} {
		registry.Register(key("fp8_block_gemv", dt), matmulW8("fp8_block_gemv", false))
	}
	registry.Register(key("cast", dtype.F8E4M3), castF8)
	registry.Register(key("matmul_f8_act", dtype.F32), matmulF8Act)
}

// matmulF8Act: ops.QuantAct.MatMulF8Into, as the CPU's matmulF8ActCPU: the
// E4M3 activation and weight codes widened in the shader, F32 sums, times
// the activations' scale and w_scale.
//
//	Inputs: x (M, K) F8E4M3, x scale F32 (1), w (N, K) F8E4M3; Attr w_scale
//	Output: (M, N) F32, contiguous
func matmulF8Act(ctx *registry.Context) error {
	x, xs, w, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Inputs[2], ctx.Output
	ws, okS := ctx.Attrs["w_scale"].(float32)
	if !okS || x.DType() != dtype.F8E4M3 || w.DType() != dtype.F8E4M3 || xs.DType() != dtype.F32 || out.DType() != dtype.F32 ||
		x.Rank() != 2 || w.Rank() != 2 || out.Rank() != 2 || !out.IsContiguous() {
		return onCPUAs("matmul_f8_act", dtype.F32, ctx)
	}
	ts, err := contigAll(x, xs, w)
	if err != nil {
		return err
	}
	x, xs, w = ts[0], ts[1], ts[2]
	M, K, N := x.Dim(0), x.Dim(1), w.Dim(0)
	if w.Dim(1) != K || out.Dim(0) != M || out.Dim(1) != N || xs.NumElements() < 1 {
		return fmt.Errorf("metal matmul_f8_act: x %v, w %v, out %v", x.Shape(), w.Shape(), out.Shape())
	}
	if M == 0 || N == 0 {
		return nil
	}
	if err := checkU32("matmul_f8_act", M*K, N*K, M*N); err != nil {
		return err
	}
	d, err := dev()
	if err != nil {
		return err
	}
	return d.Run("fp8", source("fp8"), "mm8a", []metaldev.Arg{arg(x), arg(xs), arg(w), arg(out),
		words(uint32(M), uint32(N), uint32(K), f32w(ws))}, [3]int{ceilDiv(N, tile), ceilDiv(M, tile), 1}, [3]int{tile, tile, 1})
}

// fp8Blocks reads and checks the "block_r" / "block_c" attributes for an
// (R, C) weight.
func fp8Blocks(op string, ctx *registry.Context, R, C int) (bR, bC int, err error) {
	bR, _ = ctx.Attrs["block_r"].(int)
	bC, _ = ctx.Attrs["block_c"].(int)
	if bR <= 0 || bC <= 0 || R%bR != 0 || C%bC != 0 {
		return 0, 0, fmt.Errorf("metal %s: (%d, %d) not a multiple of block (%d, %d)", op, R, C, bR, bC)
	}
	return bR, bC, nil
}

// fp8BlockDequant: ops.DequantizeF8Block, out[r, c] = f32(w[r, c]) ·
// scale[r/bR, c/bC] rounded once to the output dtype.
//
//	Inputs: w (R, C) F8E4M3, scale (R/bR, C/bC) F32
//	Output: (R, C) F32, BF16 or F16, contiguous
func fp8BlockDequant(ctx *registry.Context) error {
	out := ctx.Output
	cc, ok := dcode(out.DType())
	if !ok || ctx.Inputs[0].DType() != dtype.F8E4M3 || ctx.Inputs[1].DType() != dtype.F32 || !out.IsContiguous() {
		return onCPUAs("fp8_block_dequant", out.DType(), ctx)
	}
	ts, err := contigAll(ctx.Inputs[0], ctx.Inputs[1])
	if err != nil {
		return err
	}
	w, s := ts[0], ts[1]
	R, C := w.Dim(0), w.Dim(1)
	bR, bC, err := fp8Blocks("fp8_block_dequant", ctx, R, C)
	if err != nil {
		return err
	}
	n := R * C
	if n == 0 {
		return nil
	}
	if err := checkU32("fp8_block_dequant", n); err != nil {
		return err
	}
	d, err := dev()
	if err != nil {
		return err
	}
	return run1D(d, "fp8", "fp8_dequant", []metaldev.Arg{arg(w), arg(s), arg(out),
		words(uint32(n), uint32(C), uint32(bR), uint32(bC), uint32(C/bC), cc, 0, 0)}, n)
}

// matmulW8: ops.MatMulF8W's kernels, y = x · Wᵀ with W[n, k] =
// f32(w[n, k]) · scale[n/bR, k/bC] formed in F32 as DequantizeF8Block does,
// F32 accumulation, y at x's dtype. matmul_w8 is keyed by the weight's
// dtype (F32 x), fp8_block_gemv by x's (F32 or BF16, M <= 8).
//
//	Inputs: x (M, K), w (N, K) F8E4M3, scale (N/bR, K/bC) F32
func matmulW8(op string, byWeight bool) registry.Kernel {
	return func(ctx *registry.Context) error {
		x, w, s, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Inputs[2], ctx.Output
		ca, okX := dcode(x.DType())
		cc, okO := dcode(out.DType())
		if !okX || !okO || w.DType() != dtype.F8E4M3 || s.DType() != dtype.F32 || !out.IsContiguous() {
			if byWeight {
				return onCPUAs(op, w.DType(), ctx)
			}
			return onCPU(op, ctx)
		}
		ts, err := contigAll(x, w, s)
		if err != nil {
			return err
		}
		x, w, s = ts[0], ts[1], ts[2]
		M, K, N := x.Dim(0), x.Dim(1), w.Dim(0)
		bR, bC, err := fp8Blocks(op, ctx, N, K)
		if err != nil {
			return err
		}
		if M == 0 || N == 0 {
			return nil
		}
		if err := checkU32(op, M*K, N*K, M*N); err != nil {
			return err
		}
		d, err := dev()
		if err != nil {
			return err
		}
		args := []metaldev.Arg{arg(x), arg(w), arg(s), arg(out),
			words(uint32(M), uint32(N), uint32(K), uint32(bR), uint32(bC), uint32(K/bC), ca, cc)}
		if M <= gemvMaxM {
			return d.Run("fp8", source("fp8"), "gemv8", args, [3]int{N, 1, 1}, [3]int{wg, 1, 1})
		}
		return d.Run("fp8", source("fp8"), "mm8", args, [3]int{ceilDiv(N, tile), ceilDiv(M, tile), 1}, [3]int{tile, tile, 1})
	}
}

// castF8: F8E4M3 to F32 / BF16 / F16 (exact); other targets on the CPU.
func castF8(ctx *registry.Context) error {
	a, out := ctx.Inputs[0], ctx.Output
	n := a.NumElements()
	if n == 0 {
		return nil
	}
	d, err := dev()
	if err != nil {
		return err
	}
	if a, err = contig(a); err != nil {
		return err
	}
	if out.DType() == dtype.F8E4M3 {
		return copyBytes(d, out, a, n)
	}
	cc, ok := dcode(out.DType())
	if !ok || !out.IsContiguous() {
		return onCPU("cast", ctx)
	}
	if err := checkU32("cast", n); err != nil {
		return err
	}
	return run1D(d, "fp8", "cast_f8", []metaldev.Arg{arg(a), arg(out), words(uint32(n), cc, 0, 0)}, n)
}
