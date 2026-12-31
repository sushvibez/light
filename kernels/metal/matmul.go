//go:build darwin && arm64 && !nometal

package metal

import (
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/metaldev"
	"github.com/sushvibez/light/internal/registry"
)

func init() {
	registry.Register(key("matmul", dtype.F32), matmulF32)
	registry.Register(key("matmul_batched", dtype.F32), matmulBatchedF32)
	for _, dt := range []dtype.DType{dtype.BF16, dtype.F16} {
		registry.Register(key("matmul_w16", dt), matmulW16)
	}
}

// tile is TILE in matmul.metal / conv.metal; gemvMaxM is MAXM.
const (
	tile     = 16
	gemvMaxM = 8
)

func ceilDiv(a, b int) int { return (a + b - 1) / b }

// matmulF32: (M, K) x (K, N). nn.Linear passes W^T as a transpose view of
// the row-major (N, K) weight (strides (1, K)); it is read in place (the
// transB flag) instead of being copied every forward.
func matmulF32(ctx *registry.Context) error {
	a, b, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Output
	if a.Rank() != 2 || b.Rank() != 2 {
		return onCPU("matmul", ctx)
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
	if err := checkU32("matmul", m*k, k*n, m*n); err != nil {
		return err
	}
	d, err := dev()
	if err != nil {
		return err
	}
	args := []metaldev.Arg{arg(a), arg(b), arg(out), words(uint32(m), uint32(n), uint32(k), transB)}
	if transB == 1 && m <= gemvMaxM {
		return d.Run("matmul", source("matmul"), "gemv", args, [3]int{n, 1, 1}, [3]int{wg, 1, 1})
	}
	return d.Run("matmul", source("matmul"), "matmul", args, [3]int{ceilDiv(n, tile), ceilDiv(m, tile), 1}, [3]int{tile, tile, 1})
}

// matmulBatchedF32: (B, M, K) x (B, K, N), both made contiguous.
func matmulBatchedF32(ctx *registry.Context) error {
	ts, err := contigAll(ctx.Inputs[0], ctx.Inputs[1])
	if err != nil {
		return err
	}
	a, b, out := ts[0], ts[1], ctx.Output
	if a.Rank() != 3 || b.Rank() != 3 {
		return onCPU("matmul_batched", ctx)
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
	return d.Run("matmul", source("matmul"), "matmul_batched",
		[]metaldev.Arg{arg(a), arg(b), arg(out), words(uint32(m), uint32(n), uint32(k), 0)},
		[3]int{ceilDiv(n, tile), ceilDiv(m, tile), batch}, [3]int{tile, tile, 1})
}

// matmulW16: ops.MatMulW16, x (M, K) F32 times a 16-bit weight (N, K)
// transposed, F32 out; the weight is widened on load. Decode (M <= 8) runs
// the GEMV.
func matmulW16(ctx *registry.Context) error {
	ts, err := contigAll(ctx.Inputs[0], ctx.Inputs[1])
	if err != nil {
		return err
	}
	x, w, out := ts[0], ts[1], ctx.Output
	if x.DType() != dtype.F32 {
		return onCPUAs("matmul_w16", w.DType(), ctx)
	}
	M, K, N := x.Dim(0), x.Dim(1), w.Dim(0)
	if M == 0 || N == 0 {
		return nil
	}
	if err := checkU32("matmul_w16", M*K, N*K, M*N); err != nil {
		return err
	}
	mode := uint32(0)
	if w.DType() == dtype.F16 {
		mode = 1
	}
	d, err := dev()
	if err != nil {
		return err
	}
	args := []metaldev.Arg{arg(x), arg(w), arg(out), words(uint32(M), uint32(N), uint32(K), mode)}
	if M <= gemvMaxM {
		return d.Run("matmul", source("matmul"), "gemv_w16", args, [3]int{N, 1, 1}, [3]int{wg, 1, 1})
	}
	return d.Run("matmul", source("matmul"), "matmul_w16", args, [3]int{ceilDiv(N, tile), ceilDiv(M, tile), 1}, [3]int{tile, tile, 1})
}
