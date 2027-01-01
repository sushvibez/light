package ops

import (
	"errors"
	"fmt"
	"os"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/quant"
	"github.com/sushvibez/light/tensor"
)

// MatMulQ multiplies F32 activations by a GGUF block-quantized weight held
// in Linear layout, dequantizing on the fly:
//
//	out[m, n] = Σ_k x[m, k] * dequant(w)[n, k]
//
//	x:   F32 (M, K)
//	w:   quantized (N, K) — Q4_0 / Q5_0 / Q8_0 / Q4_K / Q5_K / Q6_K have fused
//	     CUDA kernels, and every GGUF type plus FV5 / FV5B fused CPU ones
//	     (rows decoded to quant.Dequantize's floats); the rest fall back
//	     to quant.Dequantize + MatMul, which costs a full F32 copy of w.
//	     From 2 rows those six run on tensor cores near F32 on compute
//	     capability 8.0+ GPUs (QuantPrefillNearF32), or at F16 with
//	     QuantPrefillF16 (opt-in, approximate).
//	returns F32 (M, N)
//
// K must be a multiple of the format's block size (32 or 256), which GGUF
// guarantees for the weight's inner dimension.
func MatMulQ(x, w *tensor.Tensor) (*tensor.Tensor, error) {
	if x.Rank() != 2 || w.Rank() != 2 {
		return nil, fmt.Errorf("MatMulQ: want x (M,K) and w (N,K); got %v, %v", x.Shape(), w.Shape())
	}
	if x.DType() != dtype.F32 {
		return nil, fmt.Errorf("MatMulQ: x must be F32, got %v", x.DType())
	}
	if !w.DType().IsQuantized() {
		return nil, fmt.Errorf("MatMulQ: w must be a quantized dtype, got %v", w.DType())
	}
	if !x.Device().SameAs(w.Device()) {
		return nil, fmt.Errorf("MatMulQ: x on %v, w on %v", x.Device(), w.Device())
	}
	M, K := x.Dim(0), x.Dim(1)
	N := w.Dim(0)
	if w.Dim(1) != K {
		return nil, fmt.Errorf("MatMulQ: inner dim mismatch (x K=%d, w K=%d)", K, w.Dim(1))
	}
	if K%w.DType().BlockElems() != 0 {
		return nil, fmt.Errorf("MatMulQ: K=%d not a multiple of %v block size %d", K, w.DType(), w.DType().BlockElems())
	}
	xC, err := ensureContig(x)
	if err != nil {
		return nil, err
	}
	if device.IsCUDA(x.Device()) && M >= MatMulQTCMinRows && QuantPrefillF16 {
		// F16 tensor cores (see QuantPrefillF16).
		if y, ok, err := matMulQTC(xC, w, dtype.F16); ok || err != nil {
			return y, err
		}
	}
	if device.IsCUDA(x.Device()) && quantPrefillNearF32Rows(M) {
		// Near-F32 tensor cores (see QuantPrefillNearF32).
		if y, ok, err := matMulQTC(xC, w, dtype.F32); ok || err != nil {
			return y, err
		}
	}
	if device.IsCUDA(x.Device()) && M >= MatMulQDequantMinRows {
		// Prefill: the fused CUDA kernels decode each weight block once per
		// 4-row tile of x with one lane per block, which is bandwidth-cheap
		// for decode but compute-bound for a prompt (a 46-token Llama-3.2-1B
		// Q4_K_M prefill took 0.83 s on the RTX 5060 Ti). Materialising the
		// F32 weight and running cuBLAS costs ~8 bytes per weight of traffic
		// once per matmul, amortised over the rows.
		return matMulQFallback(xC, w)
	}
	k, err := registry.Lookup(registry.Key{Op: "matmul_q", Dev: x.Device().Kind(), DType: w.DType()})
	if err != nil {
		if !errors.Is(err, registry.ErrKernelNotFound) {
			return nil, err
		}
		return matMulQFallback(xC, w)
	}
	out, err := tensor.Empty(dtype.F32, []int{M, N}, x.Device())
	if err != nil {
		return nil, err
	}
	if err := k(&registry.Context{Inputs: []*tensor.Tensor{xC, w}, Output: out}); err != nil {
		return nil, err
	}
	return out, nil
}

// matMulQFallback dequantizes w to F32 and runs the ordinary matmul. Exact
// up to summation order; used on CPU and for formats without a fused kernel.
// MatMulQDequantMinRows is the row count from which the CUDA path
// dequantizes the weight and runs a cuBLAS GEMM instead of the fused
// quantized kernels (see MatMulQ).
var MatMulQDequantMinRows = 8

// MatMulQTCMinRows is the row count from which CUDA GPUs of compute
// capability 8.0 and newer run the quantized matmuls on Light's
// tensor-core kernels (kernels/cuda/src/matmul_q_tc.cu): MatMulQMixed and
// MatMulInt4 on BF16 activations past its 8-row GEMV at BF16, MatMulQ and
// F32 MatMulInt4 near F32 (QuantPrefillNearF32, its own row bounds) or at
// F16 with QuantPrefillF16. The weight decodes tile by
// tile into shared memory as 16-bit values, so it is never expanded in
// device memory, and the products accumulate in F32. One row keeps the
// decode GEMV kernels. On an RTX 5060 Ti a Q4_K 11008 x 4096 weight takes
// 0.33 ms from 2 to 64 rows (the fused F32 kernels 1.1 to 2 ms, the
// dequantize + cuBLAS F32 route 1.5 to 1.9 ms) and 3.0 ms at 1024 rows
// (7.9 ms dequantize + cuBLAS F32, 3.8 ms dequantize + cuBLAS BF16).
var MatMulQTCMinRows = 2

// MatMulQTCMaxRowsBF16 caps the rows MatMulQMixed sends to the BF16
// tensor-core kernel: past about 1024 rows the expanded BF16 weight's
// cuBLAS GEMM, faster per row, repays the expansion.
var MatMulQTCMaxRowsBF16 = 1024

// QuantPrefillF16 lets MatMulQ and MatMulInt4 with F32 activations take
// the tensor-core kernels (see MatMulQTCMinRows), computing in F16: each x
// row is scaled by a power of two so its largest value stays below 2^14
// (no overflow, exact to undo), x and the dequantized weight round to F16
// (11 significant bits), and the products accumulate in F32. Approximate
// against the F32 GEMM it replaces, within the 16-bit matmuls' bars: on
// random weights and N(0, 1) activations with outlier rows, 2.3e-4
// relative RMS and 3.9e-4 max difference over the output's max
// (TestCUDAMatMulQTensorCores; BF16's bars are 5e-3 and 2e-2). Opt-in
// (LIGHT_QUANT_TC=1), ahead of QuantPrefillNearF32: the F32 routes agree
// with the dequantized F32 matmul to 2e-4 and tests hold them to that
// (TestCUDAMatMulQParity, TestFluxGGUFMatchesDequantized), which F16
// inputs miss. About 1.8x faster than near-F32 from 256 rows, 1.2 to 1.6x
// below.
var QuantPrefillF16 = os.Getenv("LIGHT_QUANT_TC") == "1"

// QuantPrefillNearF32 lets MatMulQ and MatMulInt4 with F32 activations
// take the near-F32 tensor-core kernels from QuantPrefillNearF32MinRows to
// QuantPrefillNearF32MaxRows rows: the weight's integer codes go to the
// tensor cores in F16, which holds them exactly, each x value (after the
// F16 row scale) as two F16 parts carrying about 22 bits, two mma per
// step, and the weight's scales and mins are applied in F32. The result is
// the F32 product up to F32 rounding: 3e-7 relative RMS, 5e-7 max over the
// output's max on random weights (TestCUDAMatMulQTensorCores), where the
// F32 routes are held to 2e-4. On an RTX 5060 Ti (TestMatMulQNearF32Bench)
// it is faster than those routes for all six GGUF formats and 4-bit from 2
// to 4096 rows: Q4_K 11008 x 4096 0.47 ms from 2 to 64 rows (1.1 to 2.0 ms),
// 5.5 ms at 1024 (7.9), 21.8 at 4096 (27.6); Q6_K and Q8_0 gain least at
// 4096 rows (4 and 6 %). LIGHT_QUANT_TC=0 turns it off.
var QuantPrefillNearF32 = os.Getenv("LIGHT_QUANT_TC") != "0"

// QuantPrefillNearF32MinRows and QuantPrefillNearF32MaxRows bound the rows
// that take the near-F32 kernels (see QuantPrefillNearF32); one row keeps
// the decode GEMV kernels (0.09 ms for Q4_K 11008 x 4096 against 0.47).
var QuantPrefillNearF32MinRows, QuantPrefillNearF32MaxRows = 2, 1 << 30

func quantPrefillNearF32Rows(M int) bool {
	return QuantPrefillNearF32 && M >= QuantPrefillNearF32MinRows && M <= QuantPrefillNearF32MaxRows
}

// matMulQTC runs x · dequant(w)ᵀ on the tensor-core kernel computing at
// half (F16 or BF16); ok is false where there is none for w's format or
// this GPU.
func matMulQTC(x, w *tensor.Tensor, half dtype.DType) (*tensor.Tensor, bool, error) {
	k, err := registry.Lookup(registry.Key{Op: "matmul_q_tc", Dev: x.Device().Kind(), DType: w.DType()})
	if err != nil {
		return nil, false, nil
	}
	out, err := tensor.Empty(dtype.F32, []int{x.Dim(0), w.Dim(0)}, x.Device())
	if err != nil {
		return nil, false, err
	}
	err = k(&registry.Context{Inputs: []*tensor.Tensor{x, w}, Output: out, Attrs: map[string]any{"half": half}})
	if errors.Is(err, registry.ErrUnsupported) {
		return nil, false, nil
	}
	if err != nil {
		return nil, false, err
	}
	return out, true, nil
}

func matMulQFallback(x, w *tensor.Tensor) (*tensor.Tensor, error) {
	wf, err := quant.Dequantize(w)
	if err != nil {
		return nil, err
	}
	wT, err := wf.Transpose(0, 1)
	if err != nil {
		return nil, err
	}
	return MatMul(x, wT)
}

// MatMulQMixed is MatMulQ at 16-bit compute on CUDA: the weight
// dequantizes, rounds to BF16 and meets the F32 activations (rounded to
// BF16 inside) in a tensor-core GEMM with F32 accumulation and output, as
// MatMulMixed does for BF16 weights. A 4- or 8-bit weight carries less
// than BF16's 8 mantissa bits of its own, so the rounding costs it
// nothing; the activations take BF16 precision, which is what Mixed16
// layers accept. Fewer than MatMulQDequantMinRows rows, or another
// device, run MatMulQ.
func MatMulQMixed(x, w *tensor.Tensor) (*tensor.Tensor, error) {
	if !device.IsCUDA(x.Device()) || x.Rank() != 2 || x.Dim(0) < MatMulQDequantMinRows {
		return MatMulQ(x, w)
	}
	if w.Rank() != 2 || !w.DType().IsQuantized() || x.DType() != dtype.F32 || w.Dim(1) != x.Dim(1) {
		return MatMulQ(x, w) // reports the mismatch
	}
	xC, err := ensureContig(x)
	if err != nil {
		return nil, err
	}
	if x.Dim(0) >= MatMulQTCMinRows && x.Dim(0) <= MatMulQTCMaxRowsBF16 {
		// The same rounding (w and x to BF16, F32 accumulation) on the
		// tensor-core kernel, without the expanded weight.
		if y, ok, err := matMulQTC(xC, w, dtype.BF16); ok || err != nil {
			return y, err
		}
	}
	wf, err := quant.Dequantize(w)
	if err != nil {
		return nil, err
	}
	wb, err := Cast(wf, dtype.BF16)
	if err != nil {
		return nil, err
	}
	wT, err := wb.Transpose(0, 1) // the transposed view MatMulMixed takes
	if err != nil {
		return nil, err
	}
	return MatMulMixed(xC, wT)
}

// MatMulQFused reports whether a fused dequant-matmul kernel exists on CUDA
// for the format, i.e. whether a weight in that format can stay quantized
// at no per-call dequantization cost.
func MatMulQFused(dt dtype.DType) bool { return MatMulQFusedOn(device.KindCUDA, dt) }

// MatMulQFusedOn is MatMulQFused for any device kind (CUDA, WebGPU).
func MatMulQFusedOn(kind device.Kind, dt dtype.DType) bool {
	_, err := registry.Lookup(registry.Key{Op: "matmul_q", Dev: kind, DType: dt})
	return err == nil
}
