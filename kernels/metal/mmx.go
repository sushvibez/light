//go:build darwin && arm64 && !nometal

package metal

import (
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/metaldev"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/tensor"
)

// BF16 / F16 matmuls and ops.MatMulMixed (mmx.metal): operands of any of
// F32 / BF16 / F16, F32 accumulation, the result rounded once.

func init() {
	for _, dt := range halfTypes {
		registry.Register(key("matmul", dt), matmulX("matmul"))
		registry.Register(key("matmul_batched", dt), matmulBatchedX)
	}
	// matmul_mixed is keyed by the output dtype (F32 for an F32 or 16-bit
	// A times a 16-bit B into F32).
	for _, dt := range []dtype.DType{dtype.F32, dtype.BF16, dtype.F16} {
		registry.Register(key("matmul_mixed", dt), matmulX("matmul_mixed"))
	}
}

// mmxCodes returns the dtype codes of a, b, out and A's rounding code
// (matmul_mixed rounds an F32 A to a 16-bit B's precision).
func mmxCodes(a, b, out *tensor.Tensor) (ca, cb, cc, ra uint32, ok bool) {
	ca, okA := dcode(a.DType())
	cb, okB := dcode(b.DType())
	cc, okC := dcode(out.DType())
	if ca == 0 && cb != 0 {
		ra = cb
	}
	return ca, cb, cc, ra, okA && okB && okC
}

// matmulX: (M, K) x (K, N), B read in place when it is nn.Linear's
// transposed (N, K) weight view, as matmulF32.
func matmulX(op string) registry.Kernel {
	return func(ctx *registry.Context) error {
		a, b, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Output
		ca, cb, cc, ra, ok := mmxCodes(a, b, out)
		if !ok || a.Rank() != 2 || b.Rank() != 2 || !out.IsContiguous() {
			return onCPUAs(op, out.DType(), ctx)
		}
		a, err := contig(a)
		if err != nil {
			return err
		}
		m, k, n := a.Dim(0), a.Dim(1), b.Dim(1)
		transB := uint32(0)
		if b.Strides().Get(0) == 1 && b.Strides().Get(1) == k && !(k == 1 && n == 1) {
			transB = 1
		} else if b, err = contig(b); err != nil {
			return err
		}
		if m == 0 || n == 0 {
			return nil
		}
		if err := checkU32(op, m*k, k*n, m*n); err != nil {
			return err
		}
		d, err := dev()
		if err != nil {
			return err
		}
		args := []metaldev.Arg{arg(a), arg(b), arg(out), words(uint32(m), uint32(n), uint32(k), transB, ca, cb, cc, ra)}
		if transB == 1 && m <= gemvMaxM {
			return d.Run("mmx", source("mmx"), "gemvx", args, [3]int{n, 1, 1}, [3]int{wg, 1, 1})
		}
		return d.Run("mmx", source("mmx"), "mmx", args, [3]int{ceilDiv(n, tile), ceilDiv(m, tile), 1}, [3]int{tile, tile, 1})
	}
}

// matmulBatchedX: (B, M, K) x (B, K, N), both made contiguous.
func matmulBatchedX(ctx *registry.Context) error {
	ts, err := contigAll(ctx.Inputs[0], ctx.Inputs[1])
	if err != nil {
		return err
	}
	a, b, out := ts[0], ts[1], ctx.Output
	ca, cb, cc, ra, ok := mmxCodes(a, b, out)
	if !ok || a.Rank() != 3 || b.Rank() != 3 || !out.IsContiguous() {
		return onCPUAs("matmul_batched", out.DType(), ctx)
	}
	batch, m, k, n := a.Dim(0), a.Dim(1), a.Dim(2), b.Dim(2)
	if batch == 0 || m == 0 || n == 0 {
		return nil
	}
	if err := checkU32("matmul_batched", batch*m*k, batch*k*n, batch*m*n); err != nil {
		return err
	}
	d, err := dev()
	if err != nil {
		return err
	}
	return d.Run("mmx", source("mmx"), "mmx",
		[]metaldev.Arg{arg(a), arg(b), arg(out), words(uint32(m), uint32(n), uint32(k), 0, ca, cb, cc, ra)},
		[3]int{ceilDiv(n, tile), ceilDiv(m, tile), batch}, [3]int{tile, tile, 1})
}
