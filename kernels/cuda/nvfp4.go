//go:build !nocuda && cgo

package cuda

import (
	_ "embed"
	"fmt"
	"os"
	"strconv"
	"unsafe"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/cudart"
	"github.com/sushvibez/light/internal/registry"
)

//go:embed ptx/nvfp4.ptx
var nvfp4PTX []byte

func init() {
	modules = append(modules, &lazyModule{name: "nvfp4", data: nvfp4PTX})
	for dt, s := range map[dtype.DType]string{dtype.F32: "f32", dtype.BF16: "bf16"} {
		registry.Register(registry.Key{Op: "moe_gemm_nvfp4", Dev: device.KindCUDA, DType: dt}, moeGemmNVFP4Launcher(s))
		registry.Register(registry.Key{Op: "moe_nvfp4_swiglu", Dev: device.KindCUDA, DType: dt}, moeNVFP4SwiGLULauncher(s))
		registry.Register(registry.Key{Op: "moe_nvfp4_down_sum", Dev: device.KindCUDA, DType: dt}, moeNVFP4DownSumLauncher(s))
	}
}

const nvfp4RowsPerBlock = 8 * 4 // NV_WARPS × NV_ROWS

// moeNVFP4SwiGLULauncher runs the first fused decode kernel of
// ops.MoENVFP4SiLU. Inputs: x (T, K), gate-up codes, scales, row scales,
// the top-k expert ids (M,); Output h (M, I).
func moeNVFP4SwiGLULauncher(suffix string) registry.Kernel {
	return func(ctx *registry.Context) error {
		x, codes, scales, global, ids, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Inputs[2], ctx.Inputs[3], ctx.Inputs[4], ctx.Output
		M, I, K := out.Dim(0), int32(out.Dim(1)), int32(x.Dim(1))
		topk := int32(ctx.Attrs["topk"].(int))
		if err := cudart.SetDevice(out.Device().Ordinal()); err != nil {
			return err
		}
		fn, err := GetKernel("moe_nvfp4_swiglu_" + suffix)
		if err != nil {
			return err
		}
		xP, cP, sP, gP, iP, oP := devPtr(x), devPtr(codes), devPtr(scales), devPtr(global), devPtr(ids), devPtr(out)
		args := []unsafe.Pointer{unsafe.Pointer(&xP), unsafe.Pointer(&cP), unsafe.Pointer(&sP), unsafe.Pointer(&gP), unsafe.Pointer(&iP),
			unsafe.Pointer(&oP), unsafe.Pointer(&topk), unsafe.Pointer(&I), unsafe.Pointer(&K)}
		if err := cudart.LaunchKernel(fn, uint32((int(I)+nvfp4RowsPerBlock-1)/nvfp4RowsPerBlock), uint32(M), 1, 256, 1, 1, 0, 0, args); err != nil {
			return fmt.Errorf("cuda moe_nvfp4_swiglu_%s: %w", suffix, err)
		}
		return nil
	}
}

// moeNVFP4DownSumLauncher runs the second: Inputs h (M, I), down codes,
// scales, row scales, the top-k expert ids and routing weights (M,);
// Output (T, H).
func moeNVFP4DownSumLauncher(suffix string) registry.Kernel {
	return func(ctx *registry.Context) error {
		h, codes, scales, global, ids, w, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Inputs[2], ctx.Inputs[3], ctx.Inputs[4], ctx.Inputs[5], ctx.Output
		T, H, I := out.Dim(0), int32(out.Dim(1)), int32(h.Dim(1))
		topk := int32(ctx.Attrs["topk"].(int))
		if err := cudart.SetDevice(out.Device().Ordinal()); err != nil {
			return err
		}
		fn, err := GetKernel("moe_nvfp4_down_" + suffix)
		if err != nil {
			return err
		}
		hP, cP, sP, gP, iP, wP, oP := devPtr(h), devPtr(codes), devPtr(scales), devPtr(global), devPtr(ids), devPtr(w), devPtr(out)
		args := []unsafe.Pointer{unsafe.Pointer(&hP), unsafe.Pointer(&cP), unsafe.Pointer(&sP), unsafe.Pointer(&gP), unsafe.Pointer(&iP),
			unsafe.Pointer(&wP), unsafe.Pointer(&oP), unsafe.Pointer(&topk), unsafe.Pointer(&H), unsafe.Pointer(&I)}
		if err := cudart.LaunchKernel(fn, uint32((int(H)+nvfp4RowsPerBlock-1)/nvfp4RowsPerBlock), uint32(T), 1, 256, 1, 1, 0, 0, args); err != nil {
			return fmt.Errorf("cuda moe_nvfp4_down_%s: %w", suffix, err)
		}
		return nil
	}
}

// nvfp4GemvMaxPairs is the most routed pairs the decode kernel takes (one
// block a pair and 32 rows); more run the tensor-core tiles.
// LIGHT_NVFP4_GEMV_MAX overrides it (0: always the tiles).
var nvfp4GemvMaxPairs = func() int {
	if v, err := strconv.Atoi(os.Getenv("LIGHT_NVFP4_GEMV_MAX")); err == nil && v >= 0 {
		return v
	}
	return 64
}()

// moeGemmNVFP4Launcher runs ops.MoEGemmNVFP4 (src/nvfp4.cu). Inputs: x,
// codes, scales, row scales, sorted pairs, sorted experts, counts, offsets,
// tiles (I32 scratch), then the routing weights or none.
func moeGemmNVFP4Launcher(suffix string) registry.Kernel {
	return func(ctx *registry.Context) error {
		x, codes, scales, global, pairs, experts, counts, offsets, tiles, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Inputs[2],
			ctx.Inputs[3], ctx.Inputs[4], ctx.Inputs[5], ctx.Inputs[6], ctx.Inputs[7], ctx.Inputs[8], ctx.Output
		var topkW uintptr
		if len(ctx.Inputs) > 9 && ctx.Inputs[9] != nil {
			topkW = ctx.Inputs[9].Storage().CUDAPtr()
		}
		topk := int32(ctx.Attrs["topk"].(int))
		rowPerPair := int32(0)
		if ctx.Attrs["row_per_pair"].(bool) {
			rowPerPair = 1
		}
		E, N, K := int32(codes.Dim(0)), int32(codes.Dim(1)), int32(2*codes.Dim(2))
		M := pairs.Dim(0)
		sizeM := int32(out.Dim(0))
		if M == 0 {
			return nil
		}
		if err := cudart.SetDevice(out.Device().Ordinal()); err != nil {
			return err
		}
		xPtr, cPtr, sPtr, gPtr := x.Storage().CUDAPtr(), codes.Storage().CUDAPtr(), scales.Storage().CUDAPtr(), global.Storage().CUDAPtr()
		pairPtr, expPtr, outPtr := pairs.Storage().CUDAPtr(), experts.Storage().CUDAPtr(), out.Storage().CUDAPtr()
		if M <= nvfp4GemvMaxPairs {
			fn, err := GetKernel("moe_nvfp4_gemv_" + suffix)
			if err != nil {
				return err
			}
			args := []unsafe.Pointer{
				unsafe.Pointer(&xPtr), unsafe.Pointer(&cPtr), unsafe.Pointer(&sPtr), unsafe.Pointer(&gPtr),
				unsafe.Pointer(&pairPtr), unsafe.Pointer(&expPtr), unsafe.Pointer(&topkW), unsafe.Pointer(&outPtr),
				unsafe.Pointer(&topk), unsafe.Pointer(&sizeM), unsafe.Pointer(&N), unsafe.Pointer(&K), unsafe.Pointer(&rowPerPair),
			}
			const rowsPerBlock = 8 * 4 // NV_WARPS × NV_ROWS
			if err := cudart.LaunchKernel(fn, uint32((int(N)+rowsPerBlock-1)/rowsPerBlock), uint32(M), 1, 256, 1, 1, 0, 0, args); err != nil {
				return fmt.Errorf("cuda moe_nvfp4_gemv_%s: %w", suffix, err)
			}
			return nil
		}
		countFn, err := GetKernel("moe_count_experts")
		if err != nil {
			return err
		}
		offFn, err := GetKernel("moe_nvfp4_offsets")
		if err != nil {
			return err
		}
		fn, err := GetKernel("moe_nvfp4_mma_" + suffix)
		if err != nil {
			return err
		}
		m64 := uint64(M)
		cntPtr, offPtr, tilePtr := counts.Storage().CUDAPtr(), offsets.Storage().CUDAPtr(), tiles.Storage().CUDAPtr()
		if err := Launch1D(countFn, m64, []unsafe.Pointer{unsafe.Pointer(&expPtr), unsafe.Pointer(&cntPtr), unsafe.Pointer(&m64)}); err != nil {
			return err
		}
		if err := cudart.LaunchKernel(offFn, 1, 1, 1, 32, 1, 1, 0, 0,
			[]unsafe.Pointer{unsafe.Pointer(&cntPtr), unsafe.Pointer(&offPtr), unsafe.Pointer(&tilePtr), unsafe.Pointer(&E)}); err != nil {
			return err
		}
		args := []unsafe.Pointer{
			unsafe.Pointer(&xPtr), unsafe.Pointer(&cPtr), unsafe.Pointer(&sPtr), unsafe.Pointer(&gPtr),
			unsafe.Pointer(&pairPtr), unsafe.Pointer(&offPtr), unsafe.Pointer(&tilePtr), unsafe.Pointer(&topkW),
			unsafe.Pointer(&outPtr), unsafe.Pointer(&topk), unsafe.Pointer(&sizeM), unsafe.Pointer(&N), unsafe.Pointer(&K),
			unsafe.Pointer(&rowPerPair), unsafe.Pointer(&E),
		}
		const bm, bn = 64, 64 // NT_BM, NT_BN
		// Every expert's pairs in tiles of 64: at most M/64 + E tiles.
		gridY := (M+bm-1)/bm + int(E)
		if gridY > 65535 {
			return fmt.Errorf("cuda moe_nvfp4_mma: %d routed pairs over %d experts need %d tiles, more than one grid holds", M, E, gridY)
		}
		if err := cudart.LaunchKernel(fn, uint32((int(N)+bn-1)/bn), uint32(gridY), 1, 128, 1, 1, 0, 0, args); err != nil {
			return fmt.Errorf("cuda moe_nvfp4_mma_%s: %w", suffix, err)
		}
		return nil
	}
}
