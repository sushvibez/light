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
)

//go:embed ptx/half_ops.ptx
var halfOpsPTX []byte

// F16 kernels for a half-precision diffusion VAE / UNet: conv2d (Light's
// tensor-core kernels or cuDNN, as BF16), GroupNorm, softmax, nearest upsampling, the zero pad (F16 and BF16)
// and the unary ops BF16 already has. Kernels: src/half_ops.cu.
func init() {
	modules = append(modules, &lazyModule{name: "half_ops", data: halfOpsPTX})
	reg := func(op string, dt dtype.DType, k registry.Kernel) {
		registry.Register(registry.Key{Op: op, Dev: device.KindCUDA, DType: dt}, k)
	}
	reg("conv2d", dtype.F16, func(ctx *registry.Context) error {
		if a, ok := conv2dLightArgs(ctx, ""); ok {
			if len(ctx.Inputs) > 2 {
				a.bias = ctx.Inputs[2]
			}
			return lightConv(a)
		}
		return conv2dCudnnLauncher(ctx, cudart.DnnF16, dtype.F16)
	})
	reg("groupnorm", dtype.F16, groupnormF16CUDA)
	reg("softmax", dtype.F16, softmaxF16CUDA)
	// upsample_nearest_bf16 moves 16-bit values without arithmetic.
	reg("upsample_nearest", dtype.F16, upsampleNearestBF16Launcher)
	reg("pad", dtype.F16, pad16CUDA)
	reg("pad", dtype.BF16, pad16CUDA)

	type key = struct {
		op string
		dt dtype.DType
	}
	for _, op := range []string{"sign", "erf", "recip", "sqr", "mish", "hard_sigmoid", "hard_swish", "abs", "sin", "cos"} {
		kernelName[key{op, dtype.F16}] = op + "_f16"
		registerUnary(op, dtype.F16)
	}
	for _, op := range []string{"clamp", "elu", "leaky_relu", "powf", "affine"} {
		reg(op, dtype.F16, makeUnaryParamLauncher(op+"_f16", dtype.F16))
	}
}

// groupnormF16CUDA: ops.GroupNorm on (N, C, H, W) F16 with F16 gamma / beta.
//
//	Attrs: "groups" int, "eps" float64
func groupnormF16CUDA(ctx *registry.Context) error {
	x, gamma, beta, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Inputs[2], ctx.Output
	G, _ := ctx.Attrs["groups"].(int)
	eps, _ := ctx.Attrs["eps"].(float64)
	if x.Rank() != 4 {
		return fmt.Errorf("cuda groupnorm_f16: input rank %d != 4", x.Rank())
	}
	if gamma.DType() != dtype.F16 || beta.DType() != dtype.F16 {
		return fmt.Errorf("cuda groupnorm_f16: gamma/beta must be F16 (got %v / %v)", gamma.DType(), beta.DType())
	}
	N, C, HW := uint64(x.Dim(0)), uint64(x.Dim(1)), uint64(x.Dim(2)*x.Dim(3))
	if G <= 0 || int(C)%G != 0 {
		return fmt.Errorf("cuda groupnorm_f16: C (%d) not divisible by groups (%d)", C, G)
	}
	if N*uint64(G) == 0 {
		return nil
	}
	if err := cudart.SetDevice(out.Device().Ordinal()); err != nil {
		return err
	}
	fn, err := GetKernel("groupnorm_f16")
	if err != nil {
		return err
	}
	xP, gP, bP, oP := x.Storage().CUDAPtr(), gamma.Storage().CUDAPtr(), beta.Storage().CUDAPtr(), out.Storage().CUDAPtr()
	g64, epsF := uint64(G), float32(eps)
	return cudart.LaunchKernel(fn, uint32(N*g64), 1, 1, 256, 1, 1, 0, 0, []unsafe.Pointer{
		unsafe.Pointer(&xP), unsafe.Pointer(&gP), unsafe.Pointer(&bP), unsafe.Pointer(&oP),
		unsafe.Pointer(&N), unsafe.Pointer(&C), unsafe.Pointer(&g64), unsafe.Pointer(&HW), unsafe.Pointer(&epsF),
	})
}

// softmaxF16CUDA: last-axis softmax of an F16 tensor (a strided input is
// made contiguous on the device first).
func softmaxF16CUDA(ctx *registry.Context) error {
	a, out := ctx.Inputs[0], ctx.Output
	axis, _ := ctx.Attrs["axis"].(int)
	if axis != a.Rank()-1 {
		return fmt.Errorf("cuda softmax_f16: only last-axis softmax supported")
	}
	a, err := contigInput(a)
	if err != nil {
		return err
	}
	rows, cols := softmaxRowsCols(a.Shape().Dims(), axis)
	if rows*cols == 0 {
		return nil
	}
	if err := cudart.SetDevice(out.Device().Ordinal()); err != nil {
		return err
	}
	fn, err := GetKernel("softmax_f16")
	if err != nil {
		return err
	}
	aP, oP := a.Storage().CUDAPtr(), out.Storage().CUDAPtr()
	return cudart.LaunchKernel(fn, uint32(rows), 1, 1, 256, 1, 1, 0, 0, []unsafe.Pointer{
		unsafe.Pointer(&aP), unsafe.Pointer(&oP), unsafe.Pointer(&rows), unsafe.Pointer(&cols),
	})
}

// pad16CUDA: ops.Pad (zeros) of an F16 or BF16 tensor along one axis.
func pad16CUDA(ctx *registry.Context) error {
	in, out := ctx.Inputs[0], ctx.Output
	dim := ctx.Attrs["dim"].(int)
	left := int64(ctx.Attrs["left"].(int))
	outer, size, inner := splitAroundDim(in.Shape().Dims(), dim)
	outSize := uint64(out.Dim(dim))
	if err := cudart.SetDevice(out.Device().Ordinal()); err != nil {
		return err
	}
	fn, err := GetKernel("pad_u16")
	if err != nil {
		return err
	}
	inP, outP := in.Storage().CUDAPtr(), out.Storage().CUDAPtr()
	return Launch1D(fn, outer*outSize*inner, []unsafe.Pointer{
		unsafe.Pointer(&inP), unsafe.Pointer(&outP),
		unsafe.Pointer(&outer), unsafe.Pointer(&size), unsafe.Pointer(&outSize), unsafe.Pointer(&inner),
		unsafe.Pointer(&left),
	})
}
