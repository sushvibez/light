//go:build !nowebgpu

package webgpu

import (
	"fmt"
	"math"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/internal/wgpudev"
	"github.com/sushvibez/light/tensor"
)

func init() {
	reg := func(op string, k registry.Kernel) {
		registry.Register(registry.Key{Op: op, Dev: device.KindWebGPU, DType: dtype.F32}, k)
	}
	reg("matmul_mixed", matmulMixedWebGPU)
	reg("matmul_f8", matmulF8WebGPU)
	reg("matmul_int8", matmulInt8WebGPU)
	reg("moe_gemm", moeGemmWebGPU)
	reg("einsum", einsumWebGPU)
}

// anyMode is matmul_any.wgsl's storage code for a dtype.
func anyMode(dt dtype.DType) (uint32, error) {
	switch dt {
	case dtype.F32:
		return 0, nil
	case dtype.BF16:
		return 1, nil
	case dtype.F16:
		return 2, nil
	case dtype.F8E4M3:
		return 3, nil
	case dtype.I8:
		return 4, nil
	}
	return 0, fmt.Errorf("webgpu matmul: operand dtype %v", dt)
}

// matmulAny runs out (M, N) F32 = scale * a (M, K) . b (K, N) [* colScale],
// a and b rank-2 views of any stride.
func matmulAny(a, b, colScale, out *tensor.Tensor, scale float32) error {
	M, K, N := a.Dim(0), a.Dim(1), b.Dim(1)
	if M == 0 || N == 0 {
		return nil
	}
	am, err := anyMode(a.DType())
	if err != nil {
		return err
	}
	bm, err := anyMode(b.DType())
	if err != nil {
		return err
	}
	as, bs := a.Strides().Slice(), b.Strides().Slice()
	for _, s := range append(append([]int{}, as...), bs...) {
		if s < 0 {
			return fmt.Errorf("webgpu matmul: negative stride")
		}
	}
	d, err := dev()
	if err != nil {
		return err
	}
	var round uint32 // an f32 activation rounded to a 16-bit weight's type
	if a.DType() == dtype.F32 {
		switch b.DType() {
		case dtype.BF16:
			round = 1
		case dtype.F16:
			round = 2
		}
	}
	use := uint32(0)
	var cs wgpudev.Binding
	if colScale != nil {
		if colScale, err = contig(colScale); err != nil {
			return err
		}
		use, cs = 1, rd(raw(colScale))
	} else {
		dummy, err := d.StorageTemp(make([]byte, 16))
		if err != nil {
			return err
		}
		defer dummy.Release()
		cs = rdp(dummy)
	}
	params, err := d.Uniform(uint32(M), uint32(N), uint32(K), math.Float32bits(scale),
		am, uint32(a.Offset()), uint32(as[0]), uint32(as[1]),
		bm, uint32(b.Offset()), uint32(bs[0]), uint32(bs[1]),
		use, round, 0, 0)
	if err != nil {
		return err
	}
	defer params.Release()
	return d.Run("matmul_any", shader("matmul_any"), []wgpudev.Binding{rd(raw(a)), rd(raw(b)), cs, rw(raw(out)), uni(params)},
		uint32((M+matmulTile-1)/matmulTile), uint32((N+matmulTile-1)/matmulTile), 1)
}

// matmulMixedWebGPU: ops.MatMulMixed / MatMulMixedF32Out with an F32
// output — a F32, BF16 or F16 and b BF16 or F16, F32 accumulation.
func matmulMixedWebGPU(ctx *registry.Context) error {
	return matmulAny(ctx.Inputs[0], ctx.Inputs[1], nil, ctx.Output, 1)
}

// matmulF8WebGPU: ops.MatMulF8 with an F32 output — E4M3 codes,
// aScale * bScale * (a @ b).
func matmulF8WebGPU(ctx *registry.Context) error {
	s := ctx.Attrs["a_scale"].(float64) * ctx.Attrs["b_scale"].(float64)
	return matmulAny(ctx.Inputs[0], ctx.Inputs[1], nil, ctx.Output, float32(s))
}

// matmulInt8WebGPU: ops.MatMulInt8 — x F32 (M, K), wq I8 (K, N), per-column
// F32 scales.
func matmulInt8WebGPU(ctx *registry.Context) error {
	return matmulAny(ctx.Inputs[0], ctx.Inputs[1], ctx.Inputs[2], ctx.Output, 1)
}

// moeGemmWebGPU: ops.MoEGemm for F32 input and weights (Inputs: input,
// weights, sorted pairs, sorted experts, counts, offsets[, topk weights]).
func moeGemmWebGPU(ctx *registry.Context) error {
	in, w, pairs, experts, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Inputs[2], ctx.Inputs[3], ctx.Output
	if in.DType() != dtype.F32 || w.DType() != dtype.F32 {
		return fmt.Errorf("webgpu moe_gemm: F32 only, got %v / %v", in.DType(), w.DType())
	}
	topk := ctx.Attrs["topk"].(int)
	perPair := uint32(0)
	if ctx.Attrs["row_per_pair"].(bool) {
		perPair = 1
	}
	N, K := w.Dim(1), w.Dim(2)
	n := pairs.Dim(0) * N
	if n == 0 {
		return nil
	}
	d, err := dev()
	if err != nil {
		return err
	}
	useW := uint32(0)
	var tw wgpudev.Binding
	if len(ctx.Inputs) > 6 && ctx.Inputs[6] != nil {
		useW, tw = 1, rd(raw(ctx.Inputs[6]))
	} else {
		dummy, err := d.StorageTemp(make([]byte, 16))
		if err != nil {
			return err
		}
		defer dummy.Release()
		tw = rdp(dummy)
	}
	params, err := d.Uniform(uint32(n), uint32(N), uint32(K), uint32(out.Dim(0)), uint32(topk), perPair, useW, 0)
	if err != nil {
		return err
	}
	defer params.Release()
	return run1D(d, "moe_gemm", []wgpudev.Binding{rd(raw(in)), rd(raw(w)), rd(raw(pairs)), rd(raw(experts)), tw, rw(raw(out)), uni(params)}, n)
}

// einsumMaxOps is the operand count einsum.wgsl binds.
const einsumMaxOps = 4

// einsumWebGPU: ops.Einsum's resolved plan (Attrs "subs", "out", "sum",
// "sizes") on up to four contiguous F32 operands, one thread per output.
func einsumWebGPU(ctx *registry.Context) error {
	subs := ctx.Attrs["subs"].([][]int)
	outIdx := ctx.Attrs["out"].([]int)
	sumIdx := ctx.Attrs["sum"].([]int)
	sizes := ctx.Attrs["sizes"].([]int)
	nOps := len(ctx.Inputs)
	if nOps > einsumMaxOps {
		return fmt.Errorf("webgpu einsum: %d operands, at most %d", nOps, einsumMaxOps)
	}
	outN := ctx.Output.NumElements()
	if outN == 0 {
		return nil
	}
	nL := len(sizes)
	strides := make([]int, nOps*nL)
	for op, sub := range subs {
		dims := ctx.Inputs[op].Shape().Dims()
		s := 1
		for ax := len(sub) - 1; ax >= 0; ax-- {
			strides[op*nL+sub[ax]] += s
			s *= dims[ax]
		}
	}
	sumTotal := 1
	for _, l := range sumIdx {
		sumTotal *= sizes[l]
	}
	d, err := dev()
	if err != nil {
		return err
	}
	meta, err := d.StorageTemp(i32Bytes(sizes, outIdx, sumIdx, strides))
	if err != nil {
		return err
	}
	defer meta.Release()
	params, err := d.Uniform(uint32(outN), uint32(nOps), uint32(len(outIdx)), uint32(len(sumIdx)), uint32(sumTotal), uint32(nL), 0, 0)
	if err != nil {
		return err
	}
	defer params.Release()
	binds := make([]wgpudev.Binding, 0, 7)
	for i := range einsumMaxOps {
		x := ctx.Inputs[min(i, nOps-1)]
		if x, err = contig(x); err != nil {
			return err
		}
		binds = append(binds, rd(raw(x)))
	}
	binds = append(binds, rw(raw(ctx.Output)), rdp(meta), uni(params))
	return run1D(d, "einsum", binds, outN)
}
