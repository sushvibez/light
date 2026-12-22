package ops

import (
	"fmt"
	"sync"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/tensor"
)

// DequantizeF8Block expands a block-scaled F8E4M3 matrix — the "fp8"
// fine-grained format of Qwen3.5 / Qwen3 / DeepSeek-V3 FP8 checkpoints — to
// outDT:
//
//	out[i, j] = float(w[i, j]) · scale[i / blockR, j / blockC]
//
// w is (R, C) F8E4M3, scale is (R / blockR, C / blockC) F32 (the
// checkpoint's `weight_scale_inv`, a multiplier despite the name).
// R and C must be multiples of the block (true of every published
// checkpoint; transformers' own dequantizer requires the same). The product
// is formed in F32 and rounded once to outDT, as transformers does.
func DequantizeF8Block(w, scale *tensor.Tensor, blockR, blockC int, outDT dtype.DType) (*tensor.Tensor, error) {
	if w.DType() != dtype.F8E4M3 || w.Rank() != 2 {
		return nil, fmt.Errorf("ops.DequantizeF8Block: want a rank-2 F8E4M3 weight, got %v %v", w.DType(), w.Shape())
	}
	R, C := w.Dim(0), w.Dim(1)
	if blockR <= 0 || blockC <= 0 || R%blockR != 0 || C%blockC != 0 {
		return nil, fmt.Errorf("ops.DequantizeF8Block: weight (%d, %d) not a multiple of block (%d, %d)", R, C, blockR, blockC)
	}
	gr, gc := R/blockR, C/blockC
	if scale.DType() != dtype.F32 || scale.Rank() != 2 || scale.Dim(0) != gr || scale.Dim(1) != gc {
		return nil, fmt.Errorf("ops.DequantizeF8Block: scale %v %v, want F32 (%d, %d)", scale.DType(), scale.Shape(), gr, gc)
	}
	if !w.Device().SameAs(scale.Device()) {
		return nil, fmt.Errorf("ops.DequantizeF8Block: weight on %v, scale on %v", w.Device(), scale.Device())
	}
	// Fused kernel (one pass, CUDA) when there is one for outDT.
	if k := fusedDequantKernel(w, blockC, outDT); k != nil {
		out, err := tensor.Zeros(outDT, []int{R, C}, w.Device())
		if err != nil {
			return nil, err
		}
		if err := dequantizeF8BlockInto(k, w, scale, blockR, blockC, out); err != nil {
			return nil, err
		}
		return out, nil
	}
	w32, err := Cast(w, dtype.F32)
	if err != nil {
		return nil, err
	}
	if w32, err = w32.Reshape(gr, blockR, gc, blockC); err != nil {
		return nil, err
	}
	s, err := scale.Contiguous()
	if err != nil {
		return nil, err
	}
	if s, err = s.Reshape(gr, 1, gc, 1); err != nil {
		return nil, err
	}
	out, err := Mul(w32, s)
	if err != nil {
		return nil, err
	}
	if out, err = out.Reshape(R, C); err != nil {
		return nil, err
	}
	if outDT == dtype.F32 {
		return out, nil
	}
	return Cast(out, outDT)
}

// fusedDequantKernel returns the one-pass dequantize kernel for w's device
// and outDT, or nil when there is none (CPU) or the shape does not suit it.
func fusedDequantKernel(w *tensor.Tensor, blockC int, outDT dtype.DType) registry.Kernel {
	if w.Dim(1)%4 != 0 || blockC%4 != 0 {
		return nil
	}
	k, err := registry.Lookup(registry.Key{Op: "fp8_block_dequant", Dev: w.Device().Kind(), DType: outDT})
	if err != nil {
		return nil
	}
	return k
}

// dequantizeF8BlockInto runs the fused kernel into out, an offset-0
// contiguous (R, C) tensor.
func dequantizeF8BlockInto(k registry.Kernel, w, scale *tensor.Tensor, blockR, blockC int, out *tensor.Tensor) error {
	wc, err := w.Contiguous()
	if err != nil {
		return err
	}
	sc, err := scale.Contiguous()
	if err != nil {
		return err
	}
	return k(&registry.Context{Inputs: []*tensor.Tensor{wc, sc}, Output: out,
		Attrs: map[string]any{"block_r": blockR, "block_c": blockC}})
}

// fp8Scratch holds, per device and dtype, one buffer that MatMulF8Block
// expands weights into for the GEMM path. A fresh (R, C) tensor per call
// would leave a weight-sized buffer per matmul for the garbage collector to
// find: GPU tensors are freed by runtime cleanups, and the collector paces
// itself on the Go heap, not on device memory, so a 27B prefill piled up
// ~50 GB of them and ran out of memory. Reusing one buffer is safe because
// all work runs in order on one stream: the next dequantize is queued after
// the GEMM that reads the current contents. fp8ScratchMu keeps each
// dequantize + GEMM pair adjacent in that order.
var (
	fp8ScratchMu sync.Mutex
	fp8Scratch   = map[fp8ScratchKey]*tensor.Tensor{}
)

type fp8ScratchKey struct {
	dev  string
	dt   dtype.DType
	slot int // several buffers can be live at once (MoE: gate-up and down stacks)
}

// fp8ScratchView returns an (R, C) view at offset 0 of the scratch buffer
// for (w's device, dt), growing it when needed. Callers hold fp8ScratchMu.
func fp8ScratchView(w *tensor.Tensor, dt dtype.DType) (*tensor.Tensor, error) {
	return weightScratch(w.Device(), dt, w.Dim(0), w.Dim(1))
}

// weightScratch returns an (R, C) view at offset 0 of the per-(device,
// dtype) buffer that quantized weights (FP8, 4-bit) are expanded into before
// a GEMM; see fp8Scratch. Callers hold fp8ScratchMu.
func weightScratch(dev device.Device, dt dtype.DType, R, C int) (*tensor.Tensor, error) {
	return weightScratchSlot(dev, dt, 0, R, C)
}

// weightScratchSlot is weightScratch for buffer `slot`.
func weightScratchSlot(dev device.Device, dt dtype.DType, slot, R, C int) (*tensor.Tensor, error) {
	key := fp8ScratchKey{dev.String(), dt, slot}
	buf := fp8Scratch[key]
	if buf == nil || buf.NumElements() < R*C {
		var err error
		if buf, err = tensor.Zeros(dt, []int{R * C}, dev); err != nil {
			return nil, err
		}
		fp8Scratch[key] = buf
	}
	v, err := buf.Narrow(0, 0, R*C)
	if err != nil {
		return nil, err
	}
	return v.Reshape(R, C)
}

// fp8GEMVMaxM is the largest row count the fused FP8 GEMV kernel takes
// (FP8_GEMV_MAXM in kernels/cuda/src/fp8_block.cu).
const fp8GEMVMaxM = 8

// MatMulF8Block computes x · Wᵀ for a block-scaled F8E4M3 weight w (N, K)
// with scale (N / blockR, K / blockC): x is (M, K) F32 or BF16, the result
// (M, N) at x's dtype. See MatMulF8W.
func MatMulF8Block(x, w, scale *tensor.Tensor, blockR, blockC int) (*tensor.Tensor, error) {
	return MatMulF8W(x, w, scale, blockR, blockC, false)
}

// MatMulF8PerTensor is MatMulF8W for a per-tensor scale (0 means 1): the
// weight-only FP8 format of ComfyUI-style checkpoints, W = w · wScale.
func MatMulF8PerTensor(x, w *tensor.Tensor, wScale float32, mixed16 bool) (*tensor.Tensor, error) {
	if w.Rank() != 2 {
		return nil, fmt.Errorf("ops.MatMulF8PerTensor: weight %v", w.Shape())
	}
	if wScale == 0 {
		wScale = 1
	}
	s, err := f8ScaleTensor(w.Device(), wScale)
	if err != nil {
		return nil, err
	}
	return MatMulF8W(x, w, s, w.Dim(0), w.Dim(1), mixed16)
}

// MatMulF8PerTensorMixedF32Out is x (M, K) BF16 times the weight-only FP8
// weight w (N, K) · wScale, transposed, into an F32 (M, N): the weight is
// widened to BF16 in the shared scratch buffer and multiplied with F32
// accumulation and output (MatMulMixedF32Out; CUDA), for callers that add
// the bias and more in a fused kernel after the GEMM.
func MatMulF8PerTensorMixedF32Out(x, w *tensor.Tensor, wScale float32) (*tensor.Tensor, error) {
	if x.Rank() != 2 || w.Rank() != 2 {
		return nil, fmt.Errorf("ops.MatMulF8PerTensorMixedF32Out: x %v, w %v", x.Shape(), w.Shape())
	}
	out, err := tensor.Empty(dtype.F32, []int{x.Dim(0), w.Dim(0)}, x.Device())
	if err != nil {
		return nil, err
	}
	return out, MatMulF8PerTensorMixedF32OutInto(out, x, w, wScale)
}

// MatMulF8PerTensorMixedF32OutInto is MatMulF8PerTensorMixedF32Out into out
// (M, N) F32, under MatMulMixedF32OutInto's rules for slices.
func MatMulF8PerTensorMixedF32OutInto(out, x, w *tensor.Tensor, wScale float32) error {
	if x.Rank() != 2 || w.Rank() != 2 || x.Dim(1) != w.Dim(1) || w.DType() != dtype.F8E4M3 || x.DType() != dtype.BF16 {
		return fmt.Errorf("ops.MatMulF8PerTensorMixedF32Out: x %v %v, w %v %v", x.DType(), x.Shape(), w.DType(), w.Shape())
	}
	if wScale == 0 {
		wScale = 1
	}
	s, err := f8ScaleTensor(w.Device(), wScale)
	if err != nil {
		return err
	}
	N, K := w.Dim(0), w.Dim(1)
	gemm := func(dq *tensor.Tensor) error {
		wT, err := dq.Transpose(0, 1)
		if err != nil {
			return err
		}
		return MatMulMixedF32OutInto(out, x, wT)
	}
	if k := fusedDequantKernel(w, K, dtype.BF16); k != nil {
		fp8ScratchMu.Lock()
		defer fp8ScratchMu.Unlock()
		dq, err := fp8ScratchView(w, dtype.BF16)
		if err != nil {
			return err
		}
		if err := dequantizeF8BlockInto(k, w, s, N, K, dq); err != nil {
			return err
		}
		return gemm(dq)
	}
	dq, err := DequantizeF8Block(w, s, N, K, dtype.BF16)
	if err != nil {
		return err
	}
	return gemm(dq)
}

// f8Scales caches the (1, 1) scale tensors of per-tensor FP8 weights, one
// per device and value (a checkpoint has few distinct scales; most are 1).
var (
	f8ScalesMu sync.Mutex
	f8Scales   = map[f8ScaleKey]*tensor.Tensor{}
)

type f8ScaleKey struct {
	dev string
	v   float32
}

func f8ScaleTensor(dev device.Device, v float32) (*tensor.Tensor, error) {
	f8ScalesMu.Lock()
	defer f8ScalesMu.Unlock()
	k := f8ScaleKey{dev.String(), v}
	if t := f8Scales[k]; t != nil {
		return t, nil
	}
	t, err := tensor.New([]float32{v}, []int{1, 1}, dev)
	if err != nil {
		return nil, err
	}
	if len(f8Scales) < 1024 {
		f8Scales[k] = t
	}
	return t, nil
}

// MatMulF8W computes x · Wᵀ for an F8E4M3 weight w (N, K) whose value is
// W[n, k] = f32(w[n, k]) · scale[n / blockR, k / blockC] (scale F32
// (N / blockR, K / blockC); a per-tensor scale is (1, 1) with the block
// (N, K)). x is (M, K) F32 or BF16, the result (M, N) at x's dtype. The
// weight is never expanded whole when a device can avoid it:
//
//   - M ≤ 8 on CUDA: the fused GEMV reads the 1-byte codes.
//   - F32 x on devices with a "matmul_w8" kernel (CPU, WebGPU): each weight
//     row (CPU) or tile (WebGPU) is widened to F32 inside the matmul, exactly
//     the F32 values DequantizeF8Block forms.
//   - Otherwise (CUDA prefill) the weight is expanded into a reused
//     per-device scratch buffer, at BF16 when mixed16 (F32 x then rounds to
//     BF16 for the tensor-core GEMM, as nn.Linear.Mixed16 asks) else at x's
//     dtype, and multiplied by the regular GEMM.
func MatMulF8W(x, w, scale *tensor.Tensor, blockR, blockC int, mixed16 bool) (*tensor.Tensor, error) {
	if x.Rank() != 2 || w.Rank() != 2 || x.Dim(1) != w.Dim(1) {
		return nil, fmt.Errorf("ops.MatMulF8W: x %v, w %v", x.Shape(), w.Shape())
	}
	M, K, N := x.Dim(0), x.Dim(1), w.Dim(0)
	if w.DType() != dtype.F8E4M3 {
		return nil, fmt.Errorf("ops.MatMulF8W: weight dtype %v, want F8E4M3", w.DType())
	}
	if blockR <= 0 || blockC <= 0 || N%blockR != 0 || K%blockC != 0 {
		return nil, fmt.Errorf("ops.MatMulF8W: weight (%d, %d) not a multiple of block (%d, %d)", N, K, blockR, blockC)
	}
	if scale.DType() != dtype.F32 || scale.Rank() != 2 || scale.Dim(0) != N/blockR || scale.Dim(1) != K/blockC {
		return nil, fmt.Errorf("ops.MatMulF8W: scale %v %v, want F32 (%d, %d)", scale.DType(), scale.Shape(), N/blockR, K/blockC)
	}
	if x.DType() != dtype.F32 && x.DType() != dtype.BF16 {
		return nil, fmt.Errorf("ops.MatMulF8W: activations %v, want F32 or BF16", x.DType())
	}
	if !x.Device().SameAs(w.Device()) || !x.Device().SameAs(scale.Device()) {
		return nil, fmt.Errorf("ops.MatMulF8W: x on %v, w on %v, scale on %v", x.Device(), w.Device(), scale.Device())
	}
	run := func(k registry.Kernel) (*tensor.Tensor, error) {
		xc, err := x.Contiguous()
		if err != nil {
			return nil, err
		}
		wc, err := w.Contiguous()
		if err != nil {
			return nil, err
		}
		sc, err := scale.Contiguous()
		if err != nil {
			return nil, err
		}
		out, err := tensor.Zeros(x.DType(), []int{M, N}, x.Device())
		if err != nil {
			return nil, err
		}
		if err := k(&registry.Context{Inputs: []*tensor.Tensor{xc, wc, sc}, Output: out,
			Attrs: map[string]any{"block_r": blockR, "block_c": blockC}}); err != nil {
			return nil, err
		}
		return out, nil
	}
	if M <= fp8GEMVMaxM && K%16 == 0 && blockC%16 == 0 {
		if k, err := registry.Lookup(registry.Key{Op: "fp8_block_gemv", Dev: x.Device().Kind(), DType: x.DType()}); err == nil {
			return run(k)
		}
	}
	if x.DType() == dtype.F32 {
		if k, err := registry.Lookup(registry.Key{Op: "matmul_w8", Dev: x.Device().Kind(), DType: dtype.F8E4M3}); err == nil {
			return run(k)
		}
	}
	xc, err := x.Contiguous()
	if err != nil {
		return nil, err
	}
	dt := x.DType()
	if mixed16 && device.IsCUDA(x.Device()) {
		dt = dtype.BF16
	}
	gemm := func(dq *tensor.Tensor) (*tensor.Tensor, error) {
		wT, err := dq.Transpose(0, 1)
		if err != nil {
			return nil, err
		}
		if dt == dtype.BF16 || dt == dtype.F16 {
			return MatMulMixed(xc, wT)
		}
		return MatMul(xc, wT)
	}
	if k := fusedDequantKernel(w, blockC, dt); k != nil {
		// Expand into the shared scratch buffer, then GEMM (see fp8Scratch).
		fp8ScratchMu.Lock()
		defer fp8ScratchMu.Unlock()
		dq, err := fp8ScratchView(w, dt)
		if err != nil {
			return nil, err
		}
		if err := dequantizeF8BlockInto(k, w, scale, blockR, blockC, dq); err != nil {
			return nil, err
		}
		return gemm(dq)
	}
	dq, err := DequantizeF8Block(w, scale, blockR, blockC, dt)
	if err != nil {
		return nil, err
	}
	return gemm(dq)
}
