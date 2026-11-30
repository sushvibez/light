//go:build !nocuda && cgo

package cudart

/*
#cgo LDFLAGS: -lcublas

#include <cublas_v2.h>
#include <stdlib.h>
*/
import "C"

import (
	"fmt"
	"sync"
	"unsafe"
)

// BlasHandle wraps a cublasHandle_t. Handles are per-device; use GetBlasHandle.
type BlasHandle struct {
	handle C.cublasHandle_t
	stream uintptr // the stream the handle was last pointed at
	ws     uintptr // blasWorkspace bytes of device memory (0 = cuBLAS's own)
}

// blasWorkspace is the workspace each handle owns. Without one cuBLAS
// cudaMallocs its own on first use of an algorithm that needs it, outside
// the caching pool's OOM retry: with the pool holding most of the device
// (dead activations not yet collected) that malloc fails and the GEMM
// returns CUBLAS_STATUS_INTERNAL_ERROR (14), as SD 1.5's and Wan's first
// F32 GEMMs did on an L4.
const blasWorkspace = 32 << 20

var blasHandleMu sync.Mutex
var blasHandleByOrd = map[int]*BlasHandle{}

// GetBlasHandle returns a cached cuBLAS handle for the given device ordinal.
// Creates one on first use; the handle lives for the process lifetime.
func GetBlasHandle(ordinal int) (*BlasHandle, error) {
	blasHandleMu.Lock()
	defer blasHandleMu.Unlock()
	if bh, ok := blasHandleByOrd[ordinal]; ok {
		return bh, bh.useStream(current.Load())
	}
	if err := SetDevice(ordinal); err != nil {
		return nil, err
	}
	var h C.cublasHandle_t
	if rc := C.cublasCreate(&h); rc != C.CUBLAS_STATUS_SUCCESS {
		return nil, fmt.Errorf("cublasCreate: status %d", int(rc))
	}
	bh := &BlasHandle{handle: h}
	if ws, err := MallocRetry(blasWorkspace); err == nil {
		bh.ws = ws
	}
	bh.stream = ^uintptr(0) // useStream sets the stream and the workspace
	blasHandleByOrd[ordinal] = bh
	return bh, bh.useStream(current.Load())
}

// useStream points the handle at s (the package's current stream) when
// that changed since the last call.
func (bh *BlasHandle) useStream(s uintptr) error {
	if bh.stream == s {
		return nil
	}
	if rc := C.cublasSetStream(bh.handle, C.cudaStream_t(unsafe.Pointer(s))); rc != C.CUBLAS_STATUS_SUCCESS {
		return fmt.Errorf("cublasSetStream: status %d", int(rc))
	}
	// cublasSetStream resets the workspace to cuBLAS's default pool.
	if bh.ws != 0 {
		if rc := C.cublasSetWorkspace(bh.handle, unsafe.Pointer(bh.ws), C.size_t(blasWorkspace)); rc != C.CUBLAS_STATUS_SUCCESS {
			return fmt.Errorf("cublasSetWorkspace: status %d", int(rc))
		}
	}
	bh.stream = s
	return nil
}

// SgemmRowMajor computes C = A @ B in row-major semantics.
//
//	A: (M, K), B: (K, N), C: (M, N) — all row-major contiguous on device.
//
// cuBLAS is column-major, so we swap the call order: asking cuBLAS to compute
// the column-major gemm (B_col)·(A_col) yields the transpose we want.
func SgemmRowMajor(h *BlasHandle, m, n, k int, a, b, c uintptr) error {
	alpha := C.float(1.0)
	beta := C.float(0.0)
	span := gpuSpanBegin(fmt.Sprintf("gemm f32 %dx%dx%d", m, n, k))
	defer span.end()
	rc := C.cublasSgemm(
		h.handle,
		C.CUBLAS_OP_N, C.CUBLAS_OP_N,
		C.int(n), C.int(m), C.int(k),
		&alpha,
		(*C.float)(unsafe.Pointer(b)), C.int(n),
		(*C.float)(unsafe.Pointer(a)), C.int(k),
		&beta,
		(*C.float)(unsafe.Pointer(c)), C.int(n),
	)
	if rc != C.CUBLAS_STATUS_SUCCESS {
		return fmt.Errorf("cublasSgemm: status %d", int(rc))
	}
	return nil
}

// SgemmRowMajorTransB computes C = A @ B^T in row-major semantics, without
// allocating an explicit transpose of B. This is the workhorse for nn.Linear,
// where B is the weight matrix W of shape (out, in) and we want y = x @ W^T.
//
//	A: (M, K), B: (N, K), C: (M, N) — all row-major contiguous on device.
//
// In column-major terms M_A=A^T (K,M), M_B=B^T (K,N), M_C=C^T (N,M); the
// row-major C = A @ B^T corresponds to M_C = M_B^T @ M_A.
func SgemmRowMajorTransB(h *BlasHandle, m, n, k int, a, b, c uintptr) error {
	alpha := C.float(1.0)
	beta := C.float(0.0)
	span := gpuSpanBegin(fmt.Sprintf("gemm f32 ᵀ %dx%dx%d", m, n, k))
	defer span.end()
	rc := C.cublasSgemm(
		h.handle,
		C.CUBLAS_OP_T, C.CUBLAS_OP_N,
		C.int(n), C.int(m), C.int(k),
		&alpha,
		(*C.float)(unsafe.Pointer(b)), C.int(k),
		(*C.float)(unsafe.Pointer(a)), C.int(k),
		&beta,
		(*C.float)(unsafe.Pointer(c)), C.int(n),
	)
	if rc != C.CUBLAS_STATUS_SUCCESS {
		return fmt.Errorf("cublasSgemm(T,N): status %d", int(rc))
	}
	return nil
}

// GemmExBF16RowMajorTransB computes C = A @ B^T in row-major semantics with
// BF16 inputs and F32 accumulation/output via cublasGemmEx. Used for
// mixed-precision inference: the activation `a` is cast to BF16 by the
// caller, the model weight `b` stays in BF16 storage, and the result lands
// in F32 — so downstream norms / softmax / etc. still run in F32.
//
//	A: (M, K), B: (N, K), C: (M, N) — all row-major contiguous on device.
//	Atype=Btype=BF16, Ctype=F32, computeType=F32.
func GemmExBF16RowMajorTransB(h *BlasHandle, m, n, k int, a, b, c uintptr) error {
	tally(&counters.Gemms)
	span := gpuSpanBegin(fmt.Sprintf("gemm %s %dx%dx%d", gemmLabel("bf16"), m, n, k))
	alpha := C.float(1.0)
	beta := C.float(0.0)
	rc := C.cublasGemmEx(
		h.handle,
		C.CUBLAS_OP_T, C.CUBLAS_OP_N,
		C.int(n), C.int(m), C.int(k),
		unsafe.Pointer(&alpha),
		unsafe.Pointer(b), C.CUDA_R_16BF, C.int(k),
		unsafe.Pointer(a), C.CUDA_R_16BF, C.int(k),
		unsafe.Pointer(&beta),
		unsafe.Pointer(c), C.CUDA_R_32F, C.int(n),
		C.CUBLAS_COMPUTE_32F,
		C.CUBLAS_GEMM_DEFAULT,
	)
	span.end()
	if rc != C.CUBLAS_STATUS_SUCCESS {
		return fmt.Errorf("cublasGemmEx(BF16,BF16→F32,T,N): status %d", int(rc))
	}
	return nil
}

// GemmExBF16OutBF16RowMajorTransB is the same shape contract as
// GemmExBF16RowMajorTransB but the output also lands in BF16. F32 accumulate
// is still used internally so precision matches cuBLAS's tensor-core path —
// only the output store converts back to BF16. This is the "fully BF16"
// inference path for nn.Linear.
func GemmExBF16OutBF16RowMajorTransB(h *BlasHandle, m, n, k int, a, b, c uintptr) error {
	tally(&counters.Gemms)
	span := gpuSpanBegin(fmt.Sprintf("gemm %s %dx%dx%d", gemmLabel("bf16"), m, n, k))
	alpha := C.float(1.0)
	beta := C.float(0.0)
	rc := C.cublasGemmEx(
		h.handle,
		C.CUBLAS_OP_T, C.CUBLAS_OP_N,
		C.int(n), C.int(m), C.int(k),
		unsafe.Pointer(&alpha),
		unsafe.Pointer(b), C.CUDA_R_16BF, C.int(k),
		unsafe.Pointer(a), C.CUDA_R_16BF, C.int(k),
		unsafe.Pointer(&beta),
		unsafe.Pointer(c), C.CUDA_R_16BF, C.int(n),
		C.CUBLAS_COMPUTE_32F,
		C.CUBLAS_GEMM_DEFAULT,
	)
	span.end()
	if rc != C.CUBLAS_STATUS_SUCCESS {
		return fmt.Errorf("cublasGemmEx(BF16,BF16→BF16,T,N): status %d", int(rc))
	}
	return nil
}

// GemmExBF16BatchedRowMajor computes a stack of `count` row-major BF16 GEMMs
// with BF16 outputs (no transpose; both operands taken as-is). Used for
// attention's batched Q @ Kᵀ and attn @ V — both fully BF16 with F32
// internal accumulation.
//
//	A: (count, M, K), B: (count, K, N), C: (count, M, N)
//	C[i] = A[i] @ B[i]
func GemmExBF16BatchedRowMajor(h *BlasHandle, m, n, k int, a, b, c uintptr, count int) error {
	tally(&counters.Gemms)
	span := gpuSpanBegin(fmt.Sprintf("gemm %s %dx%dx%d", gemmLabel("bf16"), m, n, k))
	alpha := C.float(1.0)
	beta := C.float(0.0)
	rc := C.cublasGemmStridedBatchedEx(
		h.handle,
		C.CUBLAS_OP_N, C.CUBLAS_OP_N,
		C.int(n), C.int(m), C.int(k),
		unsafe.Pointer(&alpha),
		unsafe.Pointer(b), C.CUDA_R_16BF, C.int(n), C.longlong(k*n),
		unsafe.Pointer(a), C.CUDA_R_16BF, C.int(k), C.longlong(m*k),
		unsafe.Pointer(&beta),
		unsafe.Pointer(c), C.CUDA_R_16BF, C.int(n), C.longlong(m*n),
		C.int(count),
		C.CUBLAS_COMPUTE_32F,
		C.CUBLAS_GEMM_DEFAULT,
	)
	span.end()
	if rc != C.CUBLAS_STATUS_SUCCESS {
		return fmt.Errorf("cublasGemmStridedBatchedEx(BF16): status %d", int(rc))
	}
	return nil
}

// SgemmStridedBatchedRowMajor computes a stack of `count` row-major gemms:
//
//	A: (count, M, K), B: (count, K, N), C: (count, M, N)
//	C[i] = A[i] @ B[i]
//
// Per-slice strides are M*K / K*N / M*N floats. cuBLAS is column-major so we
// apply the same swap trick used by SgemmRowMajor.
func SgemmStridedBatchedRowMajor(h *BlasHandle, m, n, k int, a, b, c uintptr, count int) error {
	alpha := C.float(1.0)
	beta := C.float(0.0)
	rc := C.cublasSgemmStridedBatched(
		h.handle,
		C.CUBLAS_OP_N, C.CUBLAS_OP_N,
		C.int(n), C.int(m), C.int(k),
		&alpha,
		(*C.float)(unsafe.Pointer(b)), C.int(n), C.longlong(k*n),
		(*C.float)(unsafe.Pointer(a)), C.int(k), C.longlong(m*k),
		&beta,
		(*C.float)(unsafe.Pointer(c)), C.int(n), C.longlong(m*n),
		C.int(count),
	)
	if rc != C.CUBLAS_STATUS_SUCCESS {
		return fmt.Errorf("cublasSgemmStridedBatched: status %d", int(rc))
	}
	return nil
}

// GemmExBF16BatchedRowMajorTransB is GemmExBF16BatchedRowMajor with B given
// transposed: bT is (count, N, K) row-major (the untransposed key cache, say)
// and C[i] = A[i] @ bT[i]ᵀ. Saves materialising kᵀ on every attention step.
func GemmExBF16BatchedRowMajorTransB(h *BlasHandle, m, n, k int, a, bT, c uintptr, count int) error {
	tally(&counters.Gemms)
	span := gpuSpanBegin(fmt.Sprintf("gemm %s %dx%dx%d", gemmLabel("bf16"), m, n, k))
	alpha := C.float(1.0)
	beta := C.float(0.0)
	rc := C.cublasGemmStridedBatchedEx(
		h.handle,
		C.CUBLAS_OP_T, C.CUBLAS_OP_N,
		C.int(n), C.int(m), C.int(k),
		unsafe.Pointer(&alpha),
		unsafe.Pointer(bT), C.CUDA_R_16BF, C.int(k), C.longlong(k*n),
		unsafe.Pointer(a), C.CUDA_R_16BF, C.int(k), C.longlong(m*k),
		unsafe.Pointer(&beta),
		unsafe.Pointer(c), C.CUDA_R_16BF, C.int(n), C.longlong(m*n),
		C.int(count),
		C.CUBLAS_COMPUTE_32F,
		C.CUBLAS_GEMM_DEFAULT,
	)
	span.end()
	if rc != C.CUBLAS_STATUS_SUCCESS {
		return fmt.Errorf("cublasGemmStridedBatchedEx(bf16, transB): status %d", int(rc))
	}
	return nil
}

// SgemmStridedBatchedRowMajorTransB is the F32 counterpart of
// GemmExBF16BatchedRowMajorTransB.
func SgemmStridedBatchedRowMajorTransB(h *BlasHandle, m, n, k int, a, bT, c uintptr, count int) error {
	tally(&counters.Gemms)
	span := gpuSpanBegin(fmt.Sprintf("gemm %s %dx%dx%d", gemmLabel("f32"), m, n, k))
	alpha := C.float(1.0)
	beta := C.float(0.0)
	rc := C.cublasSgemmStridedBatched(
		h.handle,
		C.CUBLAS_OP_T, C.CUBLAS_OP_N,
		C.int(n), C.int(m), C.int(k),
		&alpha,
		(*C.float)(unsafe.Pointer(bT)), C.int(k), C.longlong(k*n),
		(*C.float)(unsafe.Pointer(a)), C.int(k), C.longlong(m*k),
		&beta,
		(*C.float)(unsafe.Pointer(c)), C.int(n), C.longlong(m*n),
		C.int(count),
	)
	span.end()
	if rc != C.CUBLAS_STATUS_SUCCESS {
		return fmt.Errorf("cublasSgemmStridedBatched(transB): status %d", int(rc))
	}
	return nil
}

// DgemmRowMajor is the F64 counterpart of SgemmRowMajor.
func DgemmRowMajor(h *BlasHandle, m, n, k int, a, b, c uintptr) error {
	alpha := C.double(1.0)
	beta := C.double(0.0)
	rc := C.cublasDgemm(
		h.handle,
		C.CUBLAS_OP_N, C.CUBLAS_OP_N,
		C.int(n), C.int(m), C.int(k),
		&alpha,
		(*C.double)(unsafe.Pointer(b)), C.int(n),
		(*C.double)(unsafe.Pointer(a)), C.int(k),
		&beta,
		(*C.double)(unsafe.Pointer(c)), C.int(n),
	)
	if rc != C.CUBLAS_STATUS_SUCCESS {
		return fmt.Errorf("cublasDgemm: status %d", int(rc))
	}
	return nil
}

// DataType selects the cuBLAS storage type of a GEMM operand.
type DataType int

const (
	DataF16 DataType = iota
	DataBF16
	DataF32
)

func (d DataType) cuda() C.cudaDataType {
	switch d {
	case DataF16:
		return C.CUDA_R_16F
	case DataBF16:
		return C.CUDA_R_16BF
	default:
		return C.CUDA_R_32F
	}
}

// Size is the element width in bytes.
func (d DataType) Size() int {
	if d == DataF32 {
		return 4
	}
	return 2
}

// GemmExRowMajor computes C = A @ B (transB false; B is (K, N)) or
// C = A @ Bᵀ (transB true; B is (N, K)) in row-major semantics with F32
// accumulation, for any mix of F16 / BF16 / F32 operand and output types
// cuBLAS accepts (e.g. F16×F16→F16, F16×F16→F32, BF16×BF16→BF16).
//
//	A: (M, K), C: (M, N) — row-major contiguous on device.
func GemmExRowMajor(h *BlasHandle, m, n, k int, a, b, c uintptr, aType, bType, cType DataType, transB bool) error {
	tally(&counters.Gemms)
	span := gpuSpanBegin(fmt.Sprintf("gemm %s %dx%dx%d", gemmLabel(aType), m, n, k))
	alpha := C.float(1.0)
	beta := C.float(0.0)
	opB, ldb := C.cublasOperation_t(C.CUBLAS_OP_N), C.int(n)
	if transB {
		opB, ldb = C.cublasOperation_t(C.CUBLAS_OP_T), C.int(k)
	}
	rc := C.cublasGemmEx(
		h.handle,
		opB, C.CUBLAS_OP_N,
		C.int(n), C.int(m), C.int(k),
		unsafe.Pointer(&alpha),
		unsafe.Pointer(b), bType.cuda(), ldb,
		unsafe.Pointer(a), aType.cuda(), C.int(k),
		unsafe.Pointer(&beta),
		unsafe.Pointer(c), cType.cuda(), C.int(n),
		C.CUBLAS_COMPUTE_32F,
		C.CUBLAS_GEMM_DEFAULT,
	)
	span.end()
	if rc != C.CUBLAS_STATUS_SUCCESS {
		return fmt.Errorf("cublasGemmEx(%v×%v→%v, transB=%v): status %d", aType, bType, cType, transB, int(rc))
	}
	return nil
}

// GemmInt8RowMajorTransB computes C (M, N) int32 = A (M, K) int8 @ Bᵀ with
// B (N, K) int8, row-major, int32 accumulation (cublasGemmEx with
// CUBLAS_COMPUTE_32I: the IMMA path on Turing and later). cuBLAS wants the
// int8 leading dimensions (K here) to be multiples of 4.
func GemmInt8RowMajorTransB(h *BlasHandle, m, n, k int, a, b, c uintptr) error {
	tally(&counters.Gemms)
	span := gpuSpanBegin(fmt.Sprintf("gemm %s %dx%dx%d", gemmLabel("f32"), m, n, k))
	alpha := C.int(1)
	beta := C.int(0)
	rc := C.cublasGemmEx(
		h.handle,
		C.CUBLAS_OP_T, C.CUBLAS_OP_N,
		C.int(n), C.int(m), C.int(k),
		unsafe.Pointer(&alpha),
		unsafe.Pointer(b), C.CUDA_R_8I, C.int(k),
		unsafe.Pointer(a), C.CUDA_R_8I, C.int(k),
		unsafe.Pointer(&beta),
		unsafe.Pointer(c), C.CUDA_R_32I, C.int(n),
		C.CUBLAS_COMPUTE_32I,
		C.CUBLAS_GEMM_DEFAULT,
	)
	span.end()
	if rc != C.CUBLAS_STATUS_SUCCESS {
		return fmt.Errorf("cublasGemmEx(int8×int8→int32, m=%d n=%d k=%d): status %d", m, n, k, int(rc))
	}
	return nil
}

// GemmStridedBatchedExRowMajor computes C[i] = A[i] @ B[i] for `count`
// row-major slices with a single storage dtype (F16 / BF16 / F32) and F32
// accumulation.
//
//	A: (count, M, K), B: (count, K, N), C: (count, M, N)
func GemmStridedBatchedExRowMajor(h *BlasHandle, m, n, k int, a, b, c uintptr, dt DataType, count int) error {
	tally(&counters.Gemms)
	span := gpuSpanBegin(fmt.Sprintf("gemm %s %dx%dx%d", gemmLabel(dt), m, n, k))
	alpha := C.float(1.0)
	beta := C.float(0.0)
	rc := C.cublasGemmStridedBatchedEx(
		h.handle,
		C.CUBLAS_OP_N, C.CUBLAS_OP_N,
		C.int(n), C.int(m), C.int(k),
		unsafe.Pointer(&alpha),
		unsafe.Pointer(b), dt.cuda(), C.int(n), C.longlong(k*n),
		unsafe.Pointer(a), dt.cuda(), C.int(k), C.longlong(m*k),
		unsafe.Pointer(&beta),
		unsafe.Pointer(c), dt.cuda(), C.int(n), C.longlong(m*n),
		C.int(count),
		C.CUBLAS_COMPUTE_32F,
		C.CUBLAS_GEMM_DEFAULT,
	)
	span.end()
	if rc != C.CUBLAS_STATUS_SUCCESS {
		return fmt.Errorf("cublasGemmStridedBatchedEx(%v): status %d", dt, int(rc))
	}
	return nil
}

func (d DataType) String() string {
	switch d {
	case DataF16:
		return "F16"
	case DataBF16:
		return "BF16"
	default:
		return "F32"
	}
}

// BatchedOperand is one row-major operand of GemmStridedBatched: Ptr is
// the first element of slice 0, LD the distance (elements) between rows as
// stored, Stride the distance between consecutive slices, and Trans says
// the logical (rows, cols) matrix is stored as its transpose (cols, rows).
// A narrowed KV-cache buffer (B·KH slices of (len, HD) rows inside a (cap,
// HD) block) is LD = HD, Stride = cap·HD; its transpose view for q·kᵀ is
// the same memory with Trans set.
type BatchedOperand struct {
	Ptr    uintptr
	LD     int
	Stride int
	Trans  bool
}

// SgemmStridedBatched is GemmStridedBatched for F32 with an explicit output
// slice stride and a scale: C[i] = alpha · A[i] @ B[i], C[i] at c +
// i·cStride floats (≥ M·N), so results can land inside a larger tensor.
func SgemmStridedBatched(h *BlasHandle, m, n, k int, a, b BatchedOperand, c uintptr, cStride int, alpha float32, count int) error {
	tally(&counters.Gemms)
	span := gpuSpanBegin(fmt.Sprintf("gemm f32 %dx%dx%d", m, n, k))
	var opA, opB C.cublasOperation_t = C.CUBLAS_OP_N, C.CUBLAS_OP_N
	if a.Trans {
		opA = C.CUBLAS_OP_T
	}
	if b.Trans {
		opB = C.CUBLAS_OP_T
	}
	al, beta := C.float(alpha), C.float(0.0)
	rc := C.cublasSgemmStridedBatched(
		h.handle, opB, opA,
		C.int(n), C.int(m), C.int(k),
		&al,
		(*C.float)(unsafe.Pointer(b.Ptr)), C.int(b.LD), C.longlong(b.Stride),
		(*C.float)(unsafe.Pointer(a.Ptr)), C.int(a.LD), C.longlong(a.Stride),
		&beta,
		(*C.float)(unsafe.Pointer(c)), C.int(n), C.longlong(cStride),
		C.int(count),
	)
	span.end()
	if rc != C.CUBLAS_STATUS_SUCCESS {
		return fmt.Errorf("cublasSgemmStridedBatched(transA=%v, transB=%v): status %d", a.Trans, b.Trans, int(rc))
	}
	return nil
}

// GemmStridedBatched computes C[i] = A[i] @ B[i] for `count` row-major
// slices, A (M, K), B (K, N), C (M, N) contiguous, with each input's
// leading dimension, slice stride and transposition taken from its
// BatchedOperand. F32 goes through cublasSgemmStridedBatched, F16 / BF16
// through cublasGemmStridedBatchedEx with F32 accumulation.
func GemmStridedBatched(h *BlasHandle, m, n, k int, a, b BatchedOperand, c uintptr, dt DataType, count int) error {
	tally(&counters.Gemms)
	span := gpuSpanBegin(fmt.Sprintf("gemm %s %dx%dx%d", gemmLabel(dt), m, n, k))
	// cuBLAS is column-major: Cᵀ (n×m) = op(Bᵀ) · op(Aᵀ). A row-major
	// (rows, cols) block is the column-major (cols, rows) block with the
	// same leading dimension, so an operand stored untransposed is op N
	// and one stored transposed is op T.
	var opA, opB C.cublasOperation_t = C.CUBLAS_OP_N, C.CUBLAS_OP_N
	if a.Trans {
		opA = C.CUBLAS_OP_T
	}
	if b.Trans {
		opB = C.CUBLAS_OP_T
	}
	var rc C.cublasStatus_t
	if dt == DataF32 {
		alpha, beta := C.float(1.0), C.float(0.0)
		rc = C.cublasSgemmStridedBatched(
			h.handle, opB, opA,
			C.int(n), C.int(m), C.int(k),
			&alpha,
			(*C.float)(unsafe.Pointer(b.Ptr)), C.int(b.LD), C.longlong(b.Stride),
			(*C.float)(unsafe.Pointer(a.Ptr)), C.int(a.LD), C.longlong(a.Stride),
			&beta,
			(*C.float)(unsafe.Pointer(c)), C.int(n), C.longlong(m*n),
			C.int(count),
		)
	} else {
		alpha, beta := C.float(1.0), C.float(0.0)
		rc = C.cublasGemmStridedBatchedEx(
			h.handle, opB, opA,
			C.int(n), C.int(m), C.int(k),
			unsafe.Pointer(&alpha),
			unsafe.Pointer(b.Ptr), dt.cuda(), C.int(b.LD), C.longlong(b.Stride),
			unsafe.Pointer(a.Ptr), dt.cuda(), C.int(a.LD), C.longlong(a.Stride),
			unsafe.Pointer(&beta),
			unsafe.Pointer(c), dt.cuda(), C.int(n), C.longlong(m*n),
			C.int(count),
			C.CUBLAS_COMPUTE_32F,
			C.CUBLAS_GEMM_DEFAULT,
		)
	}
	span.end()
	if rc != C.CUBLAS_STATUS_SUCCESS {
		return fmt.Errorf("cublasGemmStridedBatched(%v, transA=%v, transB=%v): status %d", dt, a.Trans, b.Trans, int(rc))
	}
	return nil
}

// gemmLabel names a GEMM's storage type for GPU-time attribution.
func gemmLabel(dt any) string {
	switch v := dt.(type) {
	case DataType:
		return v.String()
	case string:
		return v
	}
	return "?"
}

// SgemmStridedBatchedLD is SgemmStridedBatched with the output's row
// distance cLD (≥ N) as well: C[i] at c + i·cStride floats, its rows cLD
// apart, so a product can land in strided rows of a larger tensor (one
// head's columns of a (S, H·D) activation).
func SgemmStridedBatchedLD(h *BlasHandle, m, n, k int, a, b BatchedOperand, c uintptr, cLD, cStride int, alpha float32, count int) error {
	tally(&counters.Gemms)
	span := gpuSpanBegin(fmt.Sprintf("gemm f32 %dx%dx%d", m, n, k))
	var opA, opB C.cublasOperation_t = C.CUBLAS_OP_N, C.CUBLAS_OP_N
	if a.Trans {
		opA = C.CUBLAS_OP_T
	}
	if b.Trans {
		opB = C.CUBLAS_OP_T
	}
	al, beta := C.float(alpha), C.float(0.0)
	rc := C.cublasSgemmStridedBatched(
		h.handle, opB, opA,
		C.int(n), C.int(m), C.int(k),
		&al,
		(*C.float)(unsafe.Pointer(b.Ptr)), C.int(b.LD), C.longlong(b.Stride),
		(*C.float)(unsafe.Pointer(a.Ptr)), C.int(a.LD), C.longlong(a.Stride),
		&beta,
		(*C.float)(unsafe.Pointer(c)), C.int(cLD), C.longlong(cStride),
		C.int(count),
	)
	span.end()
	if rc != C.CUBLAS_STATUS_SUCCESS {
		return fmt.Errorf("cublasSgemmStridedBatched(transA=%v, transB=%v, ldc=%d): status %d", a.Trans, b.Trans, cLD, int(rc))
	}
	return nil
}
