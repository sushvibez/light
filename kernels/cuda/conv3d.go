//go:build !nocuda && cgo

package cuda

import (
	"fmt"
	"os"
	"unsafe"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/cudart"
	"github.com/sushvibez/light/internal/registry"
)

func init() {
	registry.Register(registry.Key{Op: "conv3d", Dev: device.KindCUDA, DType: dtype.F32}, conv3dF32Launcher)
	registry.Register(registry.Key{Op: "conv3d", Dev: device.KindCUDA, DType: dtype.BF16}, conv3d16Launcher(cudart.DnnBF16, dtype.BF16))
	registry.Register(registry.Key{Op: "conv3d", Dev: device.KindCUDA, DType: dtype.F16}, conv3d16Launcher(cudart.DnnF16, dtype.F16))
	registry.Register(registry.Key{Op: "conv3d_fused", Dev: device.KindCUDA, DType: dtype.F32}, conv3dFusedF32Launcher)
}

// conv3dFusedF32Launcher is ops.Conv3dFused on CUDA: Light's convolution
// kernel with the bias, activation and residual in its epilogue where it
// takes the shape, else cuDNN's convolution without the bias and
// conv_epilogue_f32 in place (not with a causal pad: Attrs "causal_pad"
// zero frames in front, which Light's kernel reads as zeros). Inputs: x, w,
// bias, residual (the last two may be nil).
func conv3dFusedF32Launcher(ctx *registry.Context) error {
	if Conv3dNaive {
		return registry.ErrUnsupported
	}
	if a, ok := conv3dLightArgs(ctx); ok {
		return lightConv(a)
	}
	act, err := epilogueAct(ctx.Attrs["act"])
	if cp, _ := ctx.Attrs["causal_pad"].(int); err != nil || act == 3 || cp > 0 {
		return registry.ErrUnsupported
	}
	out := ctx.Output
	bare := &registry.Context{Inputs: ctx.Inputs[:2], Output: out, Attrs: ctx.Attrs}
	if err := conv3dCudnnLauncher(cudart.DnnF32, dtype.F32)(bare); err != nil {
		return err
	}
	od := out.Shape().Dims()
	alpha, _ := ctx.Attrs["alpha"].(float64)
	return convEpilogue(out, out, ctx.Inputs[2], nil, ctx.Inputs[3], od[0], od[1], od[2]*od[3]*od[4], 1, 1, act, alpha)
}

// Conv3dNaive routes F32 conv3d to the one-thread-per-output kernel instead
// of cuDNN (LIGHT_CONV3D_NAIVE=1; also flipped by the benchmark).
var Conv3dNaive = os.Getenv("LIGHT_CONV3D_NAIVE") == "1"

func conv3dF32Launcher(ctx *registry.Context) error {
	if Conv3dNaive {
		return conv3dF32CUDA(ctx)
	}
	if a, ok := conv3dLightArgs(ctx); ok {
		return lightConv(a)
	}
	return conv3dCudnnLauncher(cudart.DnnF32, dtype.F32)(ctx)
}

// conv3d16Launcher runs a BF16 / F16 conv3d on Light's tensor-core kernels
// where they take the shape, else through cuDNN.
func conv3d16Launcher(dt cudart.DnnDType, expect dtype.DType) registry.Kernel {
	dnn := conv3dCudnnLauncher(dt, expect)
	return func(ctx *registry.Context) error {
		if a, ok := conv3dLightArgs(ctx); ok {
			return lightConv(a)
		}
		return dnn(ctx)
	}
}

// conv3dLightArgs describes a conv3d (Inputs x, w, bias, and for
// conv3d_fused the residual; Attrs stride, padding, "act", "alpha") for
// Light's kernels; ok false when they don't take it.
func conv3dLightArgs(ctx *registry.Context) (*lightConvArgs, bool) {
	in, w, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Output
	dt, ok := lightConvDType(in, w, out)
	if !ok {
		return nil, false
	}
	code, err := epilogueAct(ctx.Attrs["act"])
	if err != nil || code == 3 {
		return nil, false
	}
	id, wd, od := in.Shape().Dims(), w.Shape().Dims(), out.Shape().Dims()
	a := &lightConvArgs{x: in, w: w, out: out, dt: dt,
		N: id[0], Cin: id[1], D: id[2], H: id[3], W: id[4],
		Cout: wd[0], kD: wd[2], kH: wd[3], kW: wd[4],
		Do: od[2], Ho: od[3], Wo: od[4],
		s: ctx.Attrs["stride"].([3]int), p: ctx.Attrs["padding"].([3]int), d: [3]int{1, 1, 1},
		r: 1, act: code}
	// Causal frames in front: the kernel reads frames before the first as
	// zeros, and Do already counts them.
	cp, _ := ctx.Attrs["causal_pad"].(int)
	a.p[0] += cp
	a.alpha, _ = ctx.Attrs["alpha"].(float64)
	if len(ctx.Inputs) > 2 {
		a.bias = ctx.Inputs[2]
	}
	if len(ctx.Inputs) > 3 {
		a.res = ctx.Inputs[3]
	}
	if !lightConvTakes(a) {
		return nil, false
	}
	return a, true
}

// conv3dCudnnLauncher runs conv3d through cuDNN's N-d convolution (5-D
// NCDHW descriptors, F32 compute; tensor cores for BF16 / F16 data). The
// plan (descriptors, algorithm, workspace size) is cached per shape like
// conv2d's.
func conv3dCudnnLauncher(dt cudart.DnnDType, expect dtype.DType) registry.Kernel {
	return func(ctx *registry.Context) error {
		in, w, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Output
		if dt == cudart.DnnBF16 && convBF16ViaF32(out) {
			return bf16ViaF32(ctx, conv3dCudnnLauncher(cudart.DnnF32, dtype.F32))
		}
		if in.DType() != expect || w.DType() != expect || out.DType() != expect {
			return fmt.Errorf("cuda conv3d %v: dtype mismatch (in=%v w=%v out=%v)", expect, in.DType(), w.DType(), out.DType())
		}
		stride := ctx.Attrs["stride"].([3]int)
		pad := ctx.Attrs["padding"].([3]int)
		id, wd, od := in.Shape().Dims(), w.Shape().Dims(), out.Shape().Dims()
		var biasPtr uintptr
		if len(ctx.Inputs) > 2 && ctx.Inputs[2] != nil {
			if ctx.Inputs[2].DType() != expect {
				return fmt.Errorf("cuda conv3d %v: bias dtype %v", expect, ctx.Inputs[2].DType())
			}
			biasPtr = ctx.Inputs[2].Storage().CUDAPtr()
		}
		if err := cudart.SetDevice(out.Device().Ordinal()); err != nil {
			return err
		}
		h, err := cudart.GetDnnHandle(out.Device().Ordinal())
		if err != nil {
			return err
		}
		return cudart.Conv3DForward(h, dt,
			in.Storage().CUDAPtr(), w.Storage().CUDAPtr(), biasPtr, out.Storage().CUDAPtr(),
			id[0], id[1], id[2], id[3], id[4],
			wd[0], wd[2], wd[3], wd[4],
			od[2], od[3], od[4],
			stride, pad)
	}
}

// conv3dF32CUDA launches the one-thread-per-output naive kernel.
//
//	Inputs[0]: (N, Cin, D, H, W) F32   Inputs[1]: (Cout, Cin, kD, kH, kW)
//	Inputs[2]: (Cout,) bias, optional  Output:    (N, Cout, Dout, Hout, Wout)
//	Attrs: stride [3]int, padding [3]int
func conv3dF32CUDA(ctx *registry.Context) error {
	in, w, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Output
	stride := ctx.Attrs["stride"].([3]int)
	pad := ctx.Attrs["padding"].([3]int)
	inDims := in.Shape().Dims()
	wDims := w.Shape().Dims()
	outDims := out.Shape().Dims()

	i32 := func(v int) int32 { return int32(v) }
	N, Cin, D, H, W := i32(inDims[0]), i32(inDims[1]), i32(inDims[2]), i32(inDims[3]), i32(inDims[4])
	Cout, kD, kH, kW := i32(wDims[0]), i32(wDims[2]), i32(wDims[3]), i32(wDims[4])
	Dout, Hout, Wout := i32(outDims[2]), i32(outDims[3]), i32(outDims[4])
	sD, sH, sW := i32(stride[0]), i32(stride[1]), i32(stride[2])
	pD, pH, pW := i32(pad[0]), i32(pad[1]), i32(pad[2])

	var biasPtr uintptr
	hasBias := int32(0)
	if len(ctx.Inputs) > 2 && ctx.Inputs[2] != nil {
		biasPtr = ctx.Inputs[2].Storage().CUDAPtr()
		hasBias = 1
	}
	if err := cudart.SetDevice(out.Device().Ordinal()); err != nil {
		return err
	}
	fn, err := GetKernel("conv3d_f32")
	if err != nil {
		return err
	}
	inPtr := in.Storage().CUDAPtr()
	wPtr := w.Storage().CUDAPtr()
	outPtr := out.Storage().CUDAPtr()
	args := []unsafe.Pointer{
		unsafe.Pointer(&inPtr), unsafe.Pointer(&wPtr), unsafe.Pointer(&biasPtr), unsafe.Pointer(&outPtr),
		unsafe.Pointer(&N), unsafe.Pointer(&Cin), unsafe.Pointer(&D), unsafe.Pointer(&H), unsafe.Pointer(&W),
		unsafe.Pointer(&Cout), unsafe.Pointer(&kD), unsafe.Pointer(&kH), unsafe.Pointer(&kW),
		unsafe.Pointer(&Dout), unsafe.Pointer(&Hout), unsafe.Pointer(&Wout),
		unsafe.Pointer(&sD), unsafe.Pointer(&sH), unsafe.Pointer(&sW),
		unsafe.Pointer(&pD), unsafe.Pointer(&pH), unsafe.Pointer(&pW),
		unsafe.Pointer(&hasBias),
	}
	total := uint64(out.NumElements())
	if err := Launch1D(fn, total, args); err != nil {
		return err
	}
	return nil
}
