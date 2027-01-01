//go:build !nocuda && cgo

package cuda

import (
	_ "embed"
	"fmt"
	"runtime"
	"sync"
	"unsafe"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/cudart"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/tensor"
)

//go:embed ptx/matmul_q_tc.ptx
var matmulQTCPTX []byte

// matmulQTCNames are the formats of src/matmul_q_tc.cu, the tensor-core
// prefill matmul for quantized weights.
var matmulQTCNames = map[dtype.DType]string{
	dtype.Q4_0: "q4_0",
	dtype.Q5_0: "q5_0",
	dtype.Q8_0: "q8_0",
	dtype.Q4_K: "q4_k",
	dtype.Q5_K: "q5_k",
	dtype.Q6_K: "q6_k",
}

// MatMulQTCTileM forces the row tile of the tensor-core quantized matmul
// (64 or 128); 0 picks it from the grid size. For benchmarks.
var MatMulQTCTileM = 0

// Light's tensor-core prefill matmuls for quantized weights (compute
// capability 8.0 and newer; ErrUnsupported elsewhere):
//
//	matmul_q_tc (DType = GGUF weight type): Inputs x F32 (M, K), w (N, K)
//	  quantized; Output F32 (M, N); Attrs "half" dtype.F16, dtype.BF16 or
//	  dtype.F32 (near-F32: see below).
//	int4_matmul_tc (DType = x's, F32 or BF16): Inputs x (M, K), codes U32
//	  (N, K/8), scales, zeros F32 (N, K/G); Output (M, N) at x's dtype;
//	  Attrs "group", "half" (BF16 x: BF16 only).
//
// The weight tiles decode to the 16-bit type in shared memory; with F16 the
// x rows are scaled by a power of two first (mmq_row_scale), so the result
// is exact up to the rounding of x and w to 16 bits and F32 accumulation.
// "half" F32 runs the near-F32 kernels (mmq_tc_*_s2_64): the weight's
// integer codes in F16 (exact), x split into two F16 parts after the row
// scale (about 22 bits), two mma per step and the weight scales applied in
// F32, which is the F32 product up to F32 rounding.
func init() {
	modules = append(modules, &lazyModule{name: "matmul_q_tc", data: matmulQTCPTX})
	for dt := range matmulQTCNames {
		registry.Register(registry.Key{Op: "matmul_q_tc", Dev: device.KindCUDA, DType: dt}, matmulQTCLauncher)
	}
	for _, dt := range []dtype.DType{dtype.F32, dtype.BF16} {
		registry.Register(registry.Key{Op: "int4_matmul_tc", Dev: device.KindCUDA, DType: dt}, int4MatMulTCLauncher)
	}
}

var smCount sync.Map // device ordinal -> multiprocessor count

func multiProcessors(ord int) int {
	if v, ok := smCount.Load(ord); ok {
		return v.(int)
	}
	p, err := cudart.GetDeviceProperties(ord)
	if err != nil || p.MultiProcCount <= 0 {
		return 1
	}
	smCount.Store(ord, p.MultiProcCount)
	return p.MultiProcCount
}

func matmulQTCLauncher(ctx *registry.Context) error {
	x, w, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Output
	name, ok := matmulQTCNames[w.DType()]
	if !ok || x.DType() != dtype.F32 {
		return registry.ErrUnsupported
	}
	rowBytes := int64(x.Dim(1) / w.DType().BlockElems() * w.DType().BlockBytes())
	return mmqTC(ctx, name, x, w, nil, nil, 0, out, rowBytes)
}

func int4MatMulTCLauncher(ctx *registry.Context) error {
	x, codes, s, z, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Inputs[2], ctx.Inputs[3], ctx.Output
	G, _ := ctx.Attrs["group"].(int)
	if G <= 0 || G%32 != 0 || x.Dim(1)%G != 0 || s.Offset() != 0 || z.Offset() != 0 {
		return registry.ErrUnsupported
	}
	name := "int4"
	if x.DType() == dtype.BF16 {
		if h, _ := ctx.Attrs["half"].(dtype.DType); h != dtype.BF16 {
			return registry.ErrUnsupported
		}
		name = "int4_bf16x"
	}
	return mmqTC(ctx, name, x, codes, s, z, G, out, int64(x.Dim(1)/2))
}

// mmqTC launches mmq_tc_<name>_<half>_<BM> on x (M, K) and the weight w
// (rowBytes per row of N), F16 ones after the row scale.
func mmqTC(ctx *registry.Context, name string, x, w, s, z *tensor.Tensor, G int, out *tensor.Tensor, rowBytes int64) error {
	M, K, N := x.Dim(0), x.Dim(1), w.Dim(0)
	half, _ := ctx.Attrs["half"].(dtype.DType)
	if half != dtype.F16 && half != dtype.BF16 && (half != dtype.F32 || x.DType() != dtype.F32) {
		return fmt.Errorf("cuda %s: half %v (want F16 or BF16, or F32 for F32 x)", name, half)
	}
	if K%32 != 0 || x.Offset() != 0 || w.Offset() != 0 || out.Offset() != 0 || !x.IsContiguous() || M == 0 || N == 0 {
		return registry.ErrUnsupported
	}
	if err := cudart.SetDevice(out.Device().Ordinal()); err != nil {
		return err
	}
	if cc, err := currentCC(); err != nil || cc < 80 {
		return registry.ErrUnsupported
	}
	kname := "mmq_tc_" + name
	if name != "int4_bf16x" {
		kname += map[dtype.DType]string{dtype.F16: "_f16", dtype.BF16: "_bf16", dtype.F32: "_s2"}[half]
	}
	// 64-row tiles up to 255 rows (twice the blocks; 0.32 against 0.51 ms
	// for 64 x 4096 · (11008 x 4096)ᵀ on an RTX 5060 Ti), 128 from 256
	// rows when the grid fills the GPU (0.87 against 0.92 ms at 256 rows).
	bm := MatMulQTCTileM
	if bm != 64 && bm != 128 {
		bm = 64
		if M >= 256 && ((N+127)/128)*((M+127)/128) >= multiProcessors(out.Device().Ordinal()) {
			bm = 128
		}
	}
	if half == dtype.F32 {
		bm = 64 // the near-F32 kernels' only tile
	}
	fn, err := GetKernel(fmt.Sprintf("%s_%d", kname, bm))
	if err != nil {
		return err
	}
	xP, wP, oP := x.Storage().CUDAPtr(), w.Storage().CUDAPtr(), out.Storage().CUDAPtr()
	var sP, zP, rsP uintptr
	if s != nil {
		sP, zP = s.Storage().CUDAPtr(), z.Storage().CUDAPtr()
	}
	var rs *tensor.Tensor
	if half == dtype.F16 || half == dtype.F32 {
		if rs, err = tensor.Empty(dtype.F32, []int{M}, out.Device()); err != nil {
			return err
		}
		rsFn, err := GetKernel("mmq_row_scale")
		if err != nil {
			return err
		}
		rsP = rs.Storage().CUDAPtr()
		m32, k32 := int32(M), int32(K)
		if err := cudart.LaunchKernel(rsFn, uint32(M), 1, 1, 256, 1, 1, 0, 0, []unsafe.Pointer{
			unsafe.Pointer(&xP), unsafe.Pointer(&rsP), unsafe.Pointer(&m32), unsafe.Pointer(&k32)}); err != nil {
			return err
		}
	}
	m32, n32, k32, g32 := int32(M), int32(N), int32(K), int32(G)
	args := []unsafe.Pointer{
		unsafe.Pointer(&xP), unsafe.Pointer(&wP), unsafe.Pointer(&sP), unsafe.Pointer(&zP), unsafe.Pointer(&rsP),
		unsafe.Pointer(&oP), unsafe.Pointer(&m32), unsafe.Pointer(&n32), unsafe.Pointer(&k32), unsafe.Pointer(&g32),
		unsafe.Pointer(&rowBytes),
	}
	err = cudart.LaunchKernel(fn, uint32((N+127)/128), uint32((M+bm-1)/bm), 1, 256, 1, 1, 0, 0, args)
	runtime.KeepAlive(rs) // queued work reads it; the pool reuses it in stream order
	return err
}
