//go:build !nocuda && cgo

package cudart

/*
#cgo LDFLAGS: -lcublasLt

#include <cublasLt.h>
#include <stdlib.h>
*/
import "C"

import (
	"fmt"
	"sync"
	"unsafe"
)

// LtHandle wraps a cublasLtHandle_t plus a device workspace for the
// heuristic-selected algorithms. One per device, process lifetime.
type LtHandle struct {
	handle    C.cublasLtHandle_t
	workspace uintptr
	wsBytes   uintptr
	scales    uintptr // NVFP4 block scales in tiles (Scales)
	scaleCap  uintptr
	scalars   uintptr // two floats: one for callers, one 0 (Scalars)

	mu    sync.Mutex
	plans map[ltKey]*ltPlan
}

// Scalars are two device floats for a GEMM's scale or alpha: the first free
// to write (work runs in order on one stream, so each GEMM reads the value
// queued before it), the second always 0.
func (lt *LtHandle) Scalars() (free, zero uintptr) { return lt.scalars, lt.scalars + 4 }

// Scales is a device buffer of at least n bytes for the block scales of the
// next NVFP4 GEMM, shared by all of them (work runs in order on one stream).
func (lt *LtHandle) Scales(n uintptr) (uintptr, error) {
	lt.mu.Lock()
	defer lt.mu.Unlock()
	if n <= lt.scaleCap {
		return lt.scales, nil
	}
	p, err := MallocRetry(n)
	if err != nil {
		return 0, err
	}
	if lt.scales != 0 { // GEMMs queued with the old one finish first
		if err := DeviceSynchronize(); err != nil {
			return 0, err
		}
		if err := Free(lt.scales); err != nil {
			return 0, err
		}
	}
	lt.scales, lt.scaleCap = p, n
	return p, nil
}

const ltWorkspaceBytes = 32 << 20 // cuBLASLt's recommended size for Hopper+

var ltHandleMu sync.Mutex
var ltHandleByOrd = map[int]*LtHandle{}

// GetLtHandle returns the cached cuBLASLt handle for a device ordinal.
func GetLtHandle(ordinal int) (*LtHandle, error) {
	ltHandleMu.Lock()
	defer ltHandleMu.Unlock()
	if h, ok := ltHandleByOrd[ordinal]; ok {
		return h, nil
	}
	if err := SetDevice(ordinal); err != nil {
		return nil, err
	}
	var h C.cublasLtHandle_t
	if rc := C.cublasLtCreate(&h); rc != C.CUBLAS_STATUS_SUCCESS {
		return nil, fmt.Errorf("cublasLtCreate: status %d", int(rc))
	}
	ws, err := Malloc(ltWorkspaceBytes)
	if err != nil {
		C.cublasLtDestroy(h)
		return nil, err
	}
	sc, err := Malloc(8)
	if err == nil {
		err = Memset(sc, 0, 8)
	}
	if err != nil {
		C.cublasLtDestroy(h)
		return nil, err
	}
	lt := &LtHandle{handle: h, workspace: ws, wsBytes: ltWorkspaceBytes, scalars: sc, plans: map[ltKey]*ltPlan{}}
	ltHandleByOrd[ordinal] = lt
	return lt, nil
}

// ltKey names a low-precision GEMM: C (M, N) = A (M, K) @ B (N, K)ᵀ.
type ltKey struct {
	m, n, k int
	in      ltFormat
	out     DataType
}

type ltFormat int

const (
	ltFP8   ltFormat = iota // E4M3, scalar scales, host alpha
	ltNVFP4                 // E2M1, an E4M3 scale per 16 values, device alpha and beta
)

// ltPlan is a GEMM's descriptors and the algorithm cuBLASLt chose for them.
type ltPlan struct {
	op      C.cublasLtMatmulDesc_t
	w, x, c C.cublasLtMatrixLayout_t
	algo    C.cublasLtMatmulAlgo_t
}

func (p *ltPlan) destroy() {
	if p.op != nil {
		C.cublasLtMatmulDescDestroy(p.op)
	}
	for _, l := range []C.cublasLtMatrixLayout_t{p.w, p.x, p.c} {
		if l != nil {
			C.cublasLtMatrixLayoutDestroy(l)
		}
	}
}

func (p *ltPlan) set(attr C.cublasLtMatmulDescAttributes_t, v unsafe.Pointer, size uintptr) error {
	if rc := C.cublasLtMatmulDescSetAttribute(p.op, attr, v, C.size_t(size)); rc != C.CUBLAS_STATUS_SUCCESS {
		return fmt.Errorf("cublasLtMatmulDescSetAttribute(%d): status %d", int(attr), int(rc))
	}
	return nil
}

// setScales points the plan at this call's scales (0: none).
func (p *ltPlan) setScales(w, x uintptr) error {
	if err := p.set(C.CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, unsafe.Pointer(&w), unsafe.Sizeof(w)); err != nil {
		return err
	}
	return p.set(C.CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, unsafe.Pointer(&x), unsafe.Sizeof(x))
}

// maxLtPlans bounds the cache: a model has a few shapes per image size.
const maxLtPlans = 512

// plan returns k's plan, made on first use. cuBLASLt's heuristic search and
// the descriptors cost tens of microseconds a call otherwise. w and x are
// the first call's scales. Callers hold lt.mu.
func (lt *LtHandle) plan(k ltKey, w, x uintptr) (*ltPlan, error) {
	if p := lt.plans[k]; p != nil {
		return p, p.setScales(w, x)
	}
	p := &ltPlan{}
	ok := false
	defer func() {
		if !ok {
			p.destroy()
		}
	}()
	if rc := C.cublasLtMatmulDescCreate(&p.op, C.CUBLAS_COMPUTE_32F, C.CUDA_R_32F); rc != C.CUBLAS_STATUS_SUCCESS {
		return nil, fmt.Errorf("cublasLtMatmulDescCreate: status %d", int(rc))
	}
	// cuBLASLt's first operand is our B, the weight, its second our A: the
	// "TN" layout, the only one NVFP4 has and the one FP8 has on every GPU.
	transA, transB := C.cublasOperation_t(C.CUBLAS_OP_T), C.cublasOperation_t(C.CUBLAS_OP_N)
	if err := p.set(C.CUBLASLT_MATMUL_DESC_TRANSA, unsafe.Pointer(&transA), unsafe.Sizeof(transA)); err != nil {
		return nil, err
	}
	if err := p.set(C.CUBLASLT_MATMUL_DESC_TRANSB, unsafe.Pointer(&transB), unsafe.Sizeof(transB)); err != nil {
		return nil, err
	}
	in := C.cudaDataType(C.CUDA_R_8F_E4M3)
	if k.in == ltNVFP4 {
		in = C.CUDA_R_4F_E2M1
		mode := C.int32_t(C.CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3)
		dev := C.int32_t(C.CUBLASLT_POINTER_MODE_DEVICE)
		for _, a := range []struct {
			attr C.cublasLtMatmulDescAttributes_t
			v    *C.int32_t
		}{{C.CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &mode}, {C.CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &mode}, {C.CUBLASLT_MATMUL_DESC_POINTER_MODE, &dev}} {
			if err := p.set(a.attr, unsafe.Pointer(a.v), unsafe.Sizeof(*a.v)); err != nil {
				return nil, err
			}
		}
	}
	if err := p.setScales(w, x); err != nil {
		return nil, err
	}
	// Stored shapes, column-major: weight (K, N), activation (K, M), result (N, M).
	for _, l := range []struct {
		dst        *C.cublasLtMatrixLayout_t
		dt         C.cudaDataType
		rows, cols int
	}{{&p.w, in, k.k, k.n}, {&p.x, in, k.k, k.m}, {&p.c, k.out.cuda(), k.n, k.m}} {
		if rc := C.cublasLtMatrixLayoutCreate(l.dst, l.dt, C.uint64_t(l.rows), C.uint64_t(l.cols), C.int64_t(l.rows)); rc != C.CUBLAS_STATUS_SUCCESS {
			return nil, fmt.Errorf("cublasLtMatrixLayoutCreate: status %d", int(rc))
		}
	}
	var pref C.cublasLtMatmulPreference_t
	if rc := C.cublasLtMatmulPreferenceCreate(&pref); rc != C.CUBLAS_STATUS_SUCCESS {
		return nil, fmt.Errorf("cublasLtMatmulPreferenceCreate: status %d", int(rc))
	}
	defer C.cublasLtMatmulPreferenceDestroy(pref)
	ws := C.size_t(lt.wsBytes)
	if rc := C.cublasLtMatmulPreferenceSetAttribute(pref, C.CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, unsafe.Pointer(&ws), C.size_t(unsafe.Sizeof(ws))); rc != C.CUBLAS_STATUS_SUCCESS {
		return nil, fmt.Errorf("cublasLtMatmulPreferenceSetAttribute: status %d", int(rc))
	}
	var heur C.cublasLtMatmulHeuristicResult_t
	var found C.int
	if rc := C.cublasLtMatmulAlgoGetHeuristic(lt.handle, p.op, p.w, p.x, p.c, p.c, pref, 1, &heur, &found); rc != C.CUBLAS_STATUS_SUCCESS || found == 0 {
		return nil, fmt.Errorf("cublasLtMatmulAlgoGetHeuristic: status %d, %d algorithms for %dx%dx%d (FP8 needs sm_89+, NVFP4 Blackwell)", int(rc), int(found), k.m, k.n, k.k)
	}
	p.algo = heur.algo
	if len(lt.plans) >= maxLtPlans {
		for _, old := range lt.plans {
			old.destroy()
		}
		clear(lt.plans)
	}
	lt.plans[k], ok = p, true
	return p, nil
}

func (lt *LtHandle) run(k ltKey, x, xs, w, ws, c uintptr, alpha, beta unsafe.Pointer) error {
	lt.mu.Lock()
	defer lt.mu.Unlock()
	p, err := lt.plan(k, ws, xs)
	if err != nil {
		return err
	}
	tally(&counters.Gemms)
	name := "lt"
	if k.in == ltNVFP4 {
		name = "lt4"
	}
	span := gpuSpanBegin(fmt.Sprintf("gemm %s %dx%dx%d", name, k.m, k.n, k.k))
	rc := C.cublasLtMatmul(lt.handle, p.op, alpha, unsafe.Pointer(w), p.w, unsafe.Pointer(x), p.x, beta,
		unsafe.Pointer(c), p.c, unsafe.Pointer(c), p.c,
		&p.algo, unsafe.Pointer(lt.workspace), C.size_t(lt.wsBytes), C.cudaStream_t(unsafe.Pointer(current.Load())))
	span.end()
	if rc != C.CUBLAS_STATUS_SUCCESS {
		return fmt.Errorf("cublasLtMatmul(%s %dx%dx%d -> %v): status %d", name, k.m, k.n, k.k, k.out, int(rc))
	}
	return nil
}

// MatmulFP8RowMajor computes, in row-major semantics,
//
//	C (M, N) = aScale · bScale · A (M, K) @ B (N, K)ᵀ
//
// with A and B stored as F8E4M3 and C at cType (F16, BF16 or F32), F32
// accumulation. aScale / bScale are device pointers to one float each (the
// de-quantisation factors; pass 0 for an implicit 1.0).
//
// Constraints from cuBLASLt: K must be a multiple of 16, N·sizeof(C) a
// multiple of 16 bytes, all pointers 16-byte aligned.
func MatmulFP8RowMajor(lt *LtHandle, m, n, k int, a, b, c uintptr, aScale, bScale uintptr, cType DataType) error {
	if k%16 != 0 {
		return fmt.Errorf("cublasLt fp8: K=%d must be a multiple of 16", k)
	}
	if (n*cType.Size())%16 != 0 {
		return fmt.Errorf("cublasLt fp8: N=%d at %v must give a 16-byte row stride", n, cType)
	}
	alpha, beta := C.float(1), C.float(0)
	return lt.run(ltKey{m, n, k, ltFP8, cType}, a, aScale, b, bScale, c, unsafe.Pointer(&alpha), unsafe.Pointer(&beta))
}

// MatmulNVFP4RowMajor computes C (M, N) = *alpha · A (M, K) @ B (N, K)ᵀ with
// A and B in NVFP4: E2M1 codes, the even column in the low nibble, times an
// unsigned E4M3 scale per 16 values of a row (aScales (M, K/16), bScales (N,
// K/16)) in the tiled order cuBLASLt reads (nf_swizzle in native_fp.cu).
// alpha and zero are device floats, alpha the product of the two
// global scales, as NVIDIA's Transformer Engine passes them; cType is F32 or
// BF16. K must be a multiple of 32 and the GPU a Blackwell.
func MatmulNVFP4RowMajor(lt *LtHandle, m, n, k int, a, aScales, b, bScales, c, alpha, zero uintptr, cType DataType) error {
	if k%32 != 0 {
		return fmt.Errorf("cublasLt nvfp4: K=%d must be a multiple of 32", k)
	}
	if (n*cType.Size())%16 != 0 {
		return fmt.Errorf("cublasLt nvfp4: N=%d at %v must give a 16-byte row stride", n, cType)
	}
	return lt.run(ltKey{m, n, k, ltNVFP4, cType}, a, aScales, b, bScales, c, unsafe.Pointer(alpha), unsafe.Pointer(zero))
}
