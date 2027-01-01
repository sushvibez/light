//go:build !nocuda && cgo

package cuda

import (
	_ "embed"
	"fmt"
	"runtime"
	"strings"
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
	dtype.Q4_1: "q4_1",
	dtype.Q5_1: "q5_1",
	dtype.Q2_K: "q2_k",
	dtype.Q3_K: "q3_k",
}

// MatMulQTCTileM forces the row tile of the tensor-core quantized matmul
// (32, 64 or 128); 0 picks it (see mmqTile). For benchmarks.
var MatMulQTCTileM = 0

// MatMulQTCSplitK forces the K splits of the tensor-core quantized matmul
// (1 turns splitting off); 0 picks them (see mmqSplits). For benchmarks.
var MatMulQTCSplitK = 0

// MatMulQTCSmallRows is the most rows (up to 16) the tensor-core quantized
// matmul runs on its small-row kernels (mmq_sr_*; K % 64 == 0, BF16 or
// near-F32 compute); 0 keeps every row count on the tile kernels.
var MatMulQTCSmallRows = 16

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
// "half" F32 runs the near-F32 kernels (mmq_tc_*_s2_<BM>): the weight's
// integer codes in F16 (exact), x split into two F16 parts after the row
// scale (about 22 bits), two mma per step and the weight scales applied in
// F32, which is the F32 product up to F32 rounding. Up to 16 rows (K % 64
// == 0, BF16 or near F32) run the small-row kernels (mmq_sr_*: the weight
// decoded straight into the mma's A registers, x the B operand, K split
// over the block's warps); up to 32 rows the 32-row tile, split over K
// when the tile grid alone does not fill the GPU (mmqSplits).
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
	sms := multiProcessors(out.Device().Ordinal())
	var fn *cudart.Function
	var err error
	var smem uint32
	var gx, gy uint32
	threads, S := uint32(256), MatMulQTCSplitK
	if M <= MatMulQTCSmallRows && M <= 16 && K%64 == 0 && half != dtype.F16 && !(name == "int4" && half == dtype.BF16) {
		// The small-row kernels (mmq_sr_*): 16 weight rows a block, its 8
		// warps splitting K, gridDim.z more splits when the rows are few.
		nx := 1
		if M > 8 {
			nx = 2
		}
		if fn, err = GetKernel(fmt.Sprintf("mmq_sr_%s_%d", strings.TrimPrefix(kname, "mmq_tc_"), nx)); err != nil {
			return err
		}
		gx, gy = uint32((N+15)/16), 1
		steps := K / 64
		if S <= 0 {
			S = 1
			if blocks := (N + 15) / 16; blocks < 8*sms {
				S = (8*sms + blocks - 1) / blocks
			}
		}
		S = min(max(S, 1), (steps+7)/8, 16)
	} else {
		bm := MatMulQTCTileM
		if bm != 32 && bm != 64 && bm != 128 {
			bm = mmqTile(name, M, N, half == dtype.F32, sms)
		}
		if fn, err = GetKernel(fmt.Sprintf("%s_%d", kname, bm)); err != nil {
			return err
		}
		bn := 128
		if half == dtype.F32 {
			bn, threads = mmqS2Cols(bm), uint32(2*mmqS2Cols(bm))
			smem = uint32(mmqS2Smem(bm, name))
			if smem > 48<<10 {
				if _, done := mmqSmemSet.Load(fn); !done {
					if err := fn.SetMaxDynamicSharedMemory(int(smem)); err != nil {
						return err
					}
					mmqSmemSet.Store(fn, true)
				}
			}
		}
		gx, gy = uint32((N+bn-1)/bn), uint32((M+bm-1)/bm)
		iters := K / 32
		if S <= 0 {
			S = mmqSplits(M, N, bm, bn, iters, sms)
		}
		S = min(max(S, 1), iters)
		per := (iters + S - 1) / S
		S = (iters + per - 1) / per // no empty split
	}
	xP, wP, oP := x.Storage().CUDAPtr(), w.Storage().CUDAPtr(), out.Storage().CUDAPtr()
	var sP, zP, rsP, wsP uintptr
	if s != nil {
		sP, zP = s.Storage().CUDAPtr(), z.Storage().CUDAPtr()
	}
	var ws *tensor.Tensor
	if S > 1 {
		if ws, err = tensor.Empty(dtype.F32, []int{S * M * N}, out.Device()); err != nil {
			return err
		}
		wsP = ws.Storage().CUDAPtr()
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
		unsafe.Pointer(&oP), unsafe.Pointer(&wsP), unsafe.Pointer(&m32), unsafe.Pointer(&n32), unsafe.Pointer(&k32),
		unsafe.Pointer(&g32), unsafe.Pointer(&rowBytes),
	}
	err = cudart.LaunchKernel(fn, gx, gy, uint32(S), threads, 1, 1, smem, 0, args)
	if err == nil && S > 1 {
		sum := "mmq_splitk_sum_f32"
		if out.DType() == dtype.BF16 {
			sum = "mmq_splitk_sum_bf16"
		}
		var sfn *cudart.Function
		if sfn, err = GetKernel(sum); err != nil {
			return err
		}
		s32, mn := int32(S), int64(M)*int64(N)
		blocks := min((mn+255)/256, int64(8*sms))
		err = cudart.LaunchKernel(sfn, uint32(blocks), 1, 1, 256, 1, 1, 0, 0, []unsafe.Pointer{
			unsafe.Pointer(&wsP), unsafe.Pointer(&oP), unsafe.Pointer(&s32), unsafe.Pointer(&mn)})
	}
	runtime.KeepAlive(rs) // queued work reads them; the pool reuses them in stream order
	runtime.KeepAlive(ws)
	return err
}

var mmqSmemSet sync.Map // *cudart.Function opted in to its dynamic shared memory

// mmqS2Cols is the weight rows of the near-F32 kernel's bm-row tile (its
// threads are twice that): 128 x 256 with 512 threads, else bm x 128.
func mmqS2Cols(bm int) int {
	if bm == 128 {
		return 256
	}
	return 128
}

// mmqS2Smem is mmq_s2_smem<bm, threads, mmq_minh>::bytes in
// src/matmul_q_tc.cu: the near-F32 kernels' dynamic shared memory for a
// bm-row tile of format name (Q2_K keeps a min per 16 k, the rest per 32).
func mmqS2Smem(bm int, name string) int {
	const kp = 40
	h := 1
	if name == "q2_k" {
		h = 2
	}
	bn := mmqS2Cols(bm)
	a := 2 * bm * kp * 2
	return 2*a + 2*bn*kp*2 + 2*2*bn*4 + 2*h*bn*4 + 2*h*bm*4
}

// mmqNearF32Tile128 is the rows from which a format's near-F32 matmul
// takes the 128 x 256 tile (512 threads) when its grid fills the GPU: on
// an RTX 5060 Ti, 11008 x 4096, Q8_0 1.50 against 1.67 ms at 256 rows,
// 5.44 against 6.31 at 1024, 21.2 against 24.9 at 4096; Q4_0 4.89 against
// 5.27 at 1024 (slower at 256); Q6_K 6.26 against 6.37 at 1024. Q4_K, Q5_K
// (which spill registers there), Q5_0 and 4-bit stay on 64 x 128.
var mmqNearF32Tile128 = map[string]int{"q8_0": 256, "q4_0": 1024, "q6_k": 1024}

// mmqTile picks the row tile of format name for M x N (near-F32 or 16-bit
// kernels) on a GPU with sms multiprocessors: 32 rows up to 32 (with K
// splits, 0.25 to 0.30 against 0.43 to 0.50 ms near F32 for Q4_K 11008 x
// 4096 from 4 to 32 rows, where 16 rows or fewer take the small-row kernels).
func mmqTile(name string, M, N int, nearF32 bool, sms int) int {
	if M <= 32 {
		return 32
	}
	if nearF32 {
		if r, ok := mmqNearF32Tile128[name]; ok && M >= r && ((N+255)/256)*((M+127)/128) >= sms {
			return 128
		}
		return 64
	}
	// 64-row tiles up to 255 rows (twice the blocks; 0.32 against 0.51 ms
	// for 64 x 4096 · (11008 x 4096)ᵀ on an RTX 5060 Ti), 128 from 256
	// rows when the grid fills the GPU (0.87 against 0.92 ms at 256 rows).
	if M >= 256 && ((N+127)/128)*((M+127)/128) >= sms {
		return 128
	}
	return 64
}

// mmqSplits picks the K splits: when the tile grid has fewer than 4 blocks
// per multiprocessor (few rows), enough splits for 8, each at least 4 K
// steps of 32. On an RTX 5060 Ti, 11008 x 4096 at 64 rows: 0.48 against
// 0.54 ms near F32; at 96 and 128 rows (172 blocks) splitting gains nothing.
func mmqSplits(M, N, bm, bn, iters, sms int) int {
	blocks := ((N + bn - 1) / bn) * ((M + bm - 1) / bm)
	if blocks >= 4*sms {
		return 1
	}
	return min((8*sms+blocks-1)/blocks, max(iters/4, 1), 16)
}
