//go:build !nocuda && cgo

package cuda

import (
	_ "embed"
	"fmt"
	"unsafe"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/cudart"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/tensor"
)

//go:embed ptx/native_fp.ptx
var nativeFPPTX []byte

// The FP8 and NVFP4 tensor-core GEMMs and their activations (ops/native_fp.go
// checks shapes; src/native_fp.cu has the rounding).
func init() {
	modules = append(modules, &lazyModule{name: "native_fp", data: nativeFPPTX})
	for _, dt := range []dtype.DType{dtype.F32, dtype.BF16} {
		registry.Register(registry.Key{Op: "quant_act_f8", Dev: device.KindCUDA, DType: dt}, quantActF8)
		registry.Register(registry.Key{Op: "quant_act_nvfp4", Dev: device.KindCUDA, DType: dt}, quantActNVFP4)
		registry.Register(registry.Key{Op: "nvfp4_dequant", Dev: device.KindCUDA, DType: dt}, nvfp4Dequant)
	}
	registry.Register(registry.Key{Op: "matmul_f8_act", Dev: device.KindCUDA, DType: dtype.F32}, matmulF8Act)
	registry.Register(registry.Key{Op: "matmul_nvfp4_act", Dev: device.KindCUDA, DType: dtype.F32}, matmulNVFP4Act)
}

// nfScalar queues *out = *in · mul (other when in is 0 or *in is not positive).
func nfScalar(out, in uintptr, mul, other float32) error {
	fn, err := GetKernel("nf_scalar")
	if err != nil {
		return err
	}
	return cudart.LaunchKernel(fn, 1, 1, 1, 1, 1, 1, 0, 0, []unsafe.Pointer{unsafe.Pointer(&out), unsafe.Pointer(&in), unsafe.Pointer(&mul), unsafe.Pointer(&other)})
}

// nfLaunch runs fn over n values, per values a block.
func nfLaunch(name string, n, per int64, args ...unsafe.Pointer) error {
	fn, err := GetKernel(name)
	if err != nil {
		return err
	}
	return cudart.LaunchKernel(fn, uint32((n+per-1)/per), 1, 1, 256, 1, 1, 0, 0, args)
}

// nfAmax queues *scale = max |x| · mul (1 for all zeros).
func nfAmax(x uintptr, sfx string, scale uintptr, mul float32, n int64) error {
	if err := nfScalar(scale, 0, 0, 0); err != nil {
		return err
	}
	if err := nfLaunch("nf_amax_"+sfx, n, 256*64, unsafe.Pointer(&x), unsafe.Pointer(&scale), unsafe.Pointer(&n)); err != nil {
		return err
	}
	return nfScalar(scale, scale, mul, 1)
}

// quantActF8: Inputs x, scale F32 (1) (written); Output codes F8E4M3.
func quantActF8(ctx *registry.Context) error {
	x, out := ctx.Inputs[0], ctx.Output
	if err := cudart.SetDevice(out.Device().Ordinal()); err != nil {
		return err
	}
	xP, sP, oP, n := devPtr(x), devPtr(ctx.Inputs[1]), devPtr(out), int64(x.NumElements())
	sfx := kernelSuffix(x.DType())
	if err := nfAmax(xP, sfx, sP, 1.0/448, n); err != nil {
		return err
	}
	return nfLaunch("nf_quant_f8_"+sfx, n, 256*32, unsafe.Pointer(&xP), unsafe.Pointer(&sP), unsafe.Pointer(&oP), unsafe.Pointer(&n))
}

// quantActNVFP4: Inputs x, global F32 (1) and scales F8E4M3 (both written);
// Output codes U8.
func quantActNVFP4(ctx *registry.Context) error {
	x, out := ctx.Inputs[0], ctx.Output
	if err := cudart.SetDevice(out.Device().Ordinal()); err != nil {
		return err
	}
	xP, gP, sP, oP, n := devPtr(x), devPtr(ctx.Inputs[1]), devPtr(ctx.Inputs[2]), devPtr(out), int64(x.NumElements())
	sfx := kernelSuffix(x.DType())
	if err := nfAmax(xP, sfx, gP, 1.0/(6*448), n); err != nil {
		return err
	}
	return nfLaunch("nf_quant_fp4_"+sfx, n, 256*64, unsafe.Pointer(&xP), unsafe.Pointer(&gP), unsafe.Pointer(&oP), unsafe.Pointer(&sP), unsafe.Pointer(&n))
}

// nvfp4Dequant: Inputs codes, scales; Attr global; Output F32 or BF16.
func nvfp4Dequant(ctx *registry.Context) error {
	out := ctx.Output
	if err := cudart.SetDevice(out.Device().Ordinal()); err != nil {
		return err
	}
	cP, sP, oP, n, g := devPtr(ctx.Inputs[0]), devPtr(ctx.Inputs[1]), devPtr(out), int64(out.NumElements()), ctx.Attrs["global"].(float32)
	return nfLaunch("nf_dequant_fp4_"+kernelSuffix(out.DType()), n, 256*16, unsafe.Pointer(&cP), unsafe.Pointer(&sP), unsafe.Pointer(&g), unsafe.Pointer(&oP), unsafe.Pointer(&n))
}

// matmulF8Act: Inputs x codes (M, K), x scale (1), weight codes (N, K); Attr
// w_scale; Output F32 (M, N).
func matmulF8Act(ctx *registry.Context) error {
	x, xs, w, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Inputs[2], ctx.Output
	ord := out.Device().Ordinal()
	if err := fp8GEMMSupported(ord); err != nil {
		return err
	}
	if err := cudart.SetDevice(ord); err != nil {
		return err
	}
	lt, err := cudart.GetLtHandle(ord)
	if err != nil {
		return err
	}
	s, _ := lt.Scalars() // both scales as one factor of x
	if err := nfScalar(s, devPtr(xs), ctx.Attrs["w_scale"].(float32), 0); err != nil {
		return err
	}
	return cudart.MatmulFP8RowMajor(lt, x.Dim(0), w.Dim(0), w.Dim(1), devPtr(x), devPtr(w), devPtr(out), s, 0, cudart.DataF32)
}

// nfSwizzle queues the block scales s (rows, blocks) into out in cuBLASLt's order.
func nfSwizzle(s *tensor.Tensor, out uintptr) error {
	in, rows, blocks := devPtr(s), int32(s.Dim(0)), int32(s.Dim(1))
	return nfLaunch("nf_swizzle", int64(rows)*int64((blocks+3)/4), 256, unsafe.Pointer(&in), unsafe.Pointer(&out), unsafe.Pointer(&rows), unsafe.Pointer(&blocks))
}

// nfTileBytes is the size of (rows, blocks) scales in whole tiles.
func nfTileBytes(s *tensor.Tensor) uintptr {
	return uintptr((s.Dim(0)+127)/128*128) * uintptr((s.Dim(1)+3)/4*4)
}

// matmulNVFP4Act: Inputs x codes (M, K/2), x global (1), x scales (M, K/16),
// weight codes (N, K/2), weight scales (N, K/16); Attr w_global; Output F32
// (M, N). The two global scales go in as the GEMM's alpha, on the device.
func matmulNVFP4Act(ctx *registry.Context) error {
	x, xg, xs, w, ws, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Inputs[2], ctx.Inputs[3], ctx.Inputs[4], ctx.Output
	ord := out.Device().Ordinal()
	if major, minor, err := device.CUDAComputeCapability(ord); err == nil && major < 10 {
		return fmt.Errorf("cuda: NVFP4 matmul needs a Blackwell GPU (compute capability 10.0+); CUDA(%d) is %d.%d", ord, major, minor)
	}
	if err := cudart.SetDevice(ord); err != nil {
		return err
	}
	lt, err := cudart.GetLtHandle(ord)
	if err != nil {
		return err
	}
	nx := nfTileBytes(xs)
	sx, err := lt.Scales(nx + nfTileBytes(ws))
	if err != nil {
		return err
	}
	sw := sx + nx
	if err := nfSwizzle(xs, sx); err != nil {
		return err
	}
	if err := nfSwizzle(ws, sw); err != nil {
		return err
	}
	alpha, zero := lt.Scalars()
	if err := nfScalar(alpha, devPtr(xg), ctx.Attrs["w_global"].(float32), 0); err != nil {
		return err
	}
	return cudart.MatmulNVFP4RowMajor(lt, x.Dim(0), w.Dim(0), 2*w.Dim(1), devPtr(x), sx, devPtr(w), sw, devPtr(out), alpha, zero, cudart.DataF32)
}
