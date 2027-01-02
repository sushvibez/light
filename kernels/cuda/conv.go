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
	"github.com/sushvibez/light/tensor"
)

func init() {
	registry.Register(registry.Key{Op: "conv2d", Dev: device.KindCUDA, DType: dtype.F32}, conv2dF32Launcher)
	registry.Register(registry.Key{Op: "conv2d", Dev: device.KindCUDA, DType: dtype.BF16}, conv2dBF16Launcher)
	registry.Register(registry.Key{Op: "conv2d_fused", Dev: device.KindCUDA, DType: dtype.F32}, conv2dFusedF32Launcher)
	registry.Register(registry.Key{Op: "conv1d", Dev: device.KindCUDA, DType: dtype.F32}, conv1dF32Launcher)
	registry.Register(registry.Key{Op: "maxpool2d", Dev: device.KindCUDA, DType: dtype.F32}, pool2dLauncher("maxpool2d_f32"))
	registry.Register(registry.Key{Op: "avgpool2d", Dev: device.KindCUDA, DType: dtype.F32}, pool2dLauncher("avgpool2d_f32"))
	registry.Register(registry.Key{Op: "upsample_nearest", Dev: device.KindCUDA, DType: dtype.F32}, upsampleNearestLauncher)
	registry.Register(registry.Key{Op: "upsample_nearest", Dev: device.KindCUDA, DType: dtype.BF16}, upsampleNearestBF16Launcher)
	for _, dt := range []dtype.DType{dtype.F32, dtype.BF16} {
		sfx := map[dtype.DType]string{dtype.F32: "f32", dtype.BF16: "bf16"}[dt]
		registry.Register(registry.Key{Op: "conv_transpose2d", Dev: device.KindCUDA, DType: dt}, convTranspose2dLauncher("conv_transpose2d_"+sfx))
	}
	for _, dt := range []dtype.DType{dtype.F32, dtype.BF16, dtype.F16} {
		sfx := map[dtype.DType]string{dtype.F32: "f32", dtype.BF16: "bf16", dtype.F16: "f16"}[dt]
		registry.Register(registry.Key{Op: "upsample_bilinear2d", Dev: device.KindCUDA, DType: dt}, upsampleBilinear2dLauncher("upsample_bilinear2d_"+sfx))
	}
}

// conv2dBF16Launcher runs BF16 conv2d on Light's tensor-core kernels where
// they take the shape (compute capability 8.0 and newer), else through
// cuDNN. cuDNN picks an
// implicit-GEMM or Winograd algorithm via heuristic and runs BF16 in / F32
// accumulate / BF16 out on tensor cores. Bias is added by cuDNN's
// `cudnnAddTensor` after conv.
func conv2dBF16Launcher(ctx *registry.Context) error {
	return conv2d16Launcher(ctx, cudart.DnnBF16)
}

// conv2d16Launcher is conv2d in BF16 or F16 (out's dtype, dnn cuDNN's
// name for it). ops.Conv2d lets the bias stay F32 with a 16-bit input;
// the kernels read the bias as the output's dtype, so an F32 bias takes
// conv2d16BiasF32.
func conv2d16Launcher(ctx *registry.Context, dnn cudart.DnnDType) error {
	if len(ctx.Inputs) > 2 && ctx.Inputs[2] != nil && ctx.Inputs[2].DType() == dtype.F32 {
		return conv2d16BiasF32(ctx, dnn)
	}
	dt := ctx.Output.DType()
	if a, ok := conv2dLightArgs(ctx, ""); ok {
		if len(ctx.Inputs) > 2 {
			a.bias = ctx.Inputs[2]
		}
		return lightConv(a)
	}
	if dt == dtype.BF16 && convBF16ViaF32(ctx.Output) {
		return bf16ViaF32(ctx, conv2dF32Launcher)
	}
	return conv2dCudnnLauncher(ctx, dnn, dt)
}

// conv2d16BiasF32 is a 16-bit conv2d with an F32 bias. On Light's kernels
// it runs with an F32 output (the _o32 variants: the bias added to the F32
// sums), then rounds once into ctx.Output, as with a 16-bit bias. On cuDNN
// (which rounds its output before adding the bias anyway) and the Turing
// route the bias is rounded to the output's dtype first.
func conv2d16BiasF32(ctx *registry.Context, dnn cudart.DnnDType) error {
	dt, bias := ctx.Output.DType(), ctx.Inputs[2]
	o32, err := tensor.Empty(dtype.F32, ctx.Output.Shape().Dims(), ctx.Output.Device())
	if err != nil {
		return err
	}
	c := *ctx
	c.Output = o32
	if a, ok := conv2dLightArgs(&c, ""); ok {
		a.bias = bias
		if err := lightConv(a); err != nil {
			return err
		}
		if n := uint64(o32.NumElements()); n > 0 {
			return launchCast(dtype.F32, dt, o32.Storage().CUDAPtr(), wanPtr(ctx.Output), n)
		}
		return nil
	}
	b16, err := tensor.Empty(dt, bias.Shape().Dims(), bias.Device())
	if err != nil {
		return err
	}
	if n := uint64(bias.NumElements()); n > 0 {
		if err := launchCast(dtype.F32, dt, wanPtr(bias), b16.Storage().CUDAPtr(), n); err != nil {
			return err
		}
	}
	c = *ctx
	c.Inputs = append([]*tensor.Tensor{}, ctx.Inputs...)
	c.Inputs[2] = b16
	return conv2d16Launcher(&c, dnn)
}

// convBF16ViaF32 reports whether a BF16 cuDNN convolution into out runs as
// F32 (bf16ViaF32): on GPUs below compute capability 8.0 (Turing) cuDNN has
// no BF16 convolution (CUDNN_STATUS_NOT_SUPPORTED_ARCH_MISMATCH).
func convBF16ViaF32(out *tensor.Tensor) bool {
	if cudart.SetDevice(out.Device().Ordinal()) != nil {
		return false
	}
	cc, err := currentCC()
	return err == nil && cc < 80
}

// bf16ViaF32 runs the F32 kernel f for the BF16 ctx: every input is widened
// into an F32 copy, f writes an F32 output and that is rounded into
// ctx.Output. The result is the F32 convolution of the BF16 operands
// rounded once, at least as close to exact as cuDNN's BF16 path.
func bf16ViaF32(ctx *registry.Context, f registry.Kernel) error {
	c := *ctx
	c.Inputs = make([]*tensor.Tensor, len(ctx.Inputs))
	for i, t := range ctx.Inputs {
		if t == nil {
			continue
		}
		if t.DType() != dtype.BF16 {
			return fmt.Errorf("cuda: BF16 kernel input %d is %v", i, t.DType())
		}
		w, err := tensor.Empty(dtype.F32, t.Shape().Dims(), t.Device())
		if err != nil {
			return err
		}
		if n := uint64(t.NumElements()); n > 0 {
			if err := launchCast(dtype.BF16, dtype.F32, wanPtr(t), w.Storage().CUDAPtr(), n); err != nil {
				return err
			}
		}
		c.Inputs[i] = w
	}
	o, err := tensor.Empty(dtype.F32, ctx.Output.Shape().Dims(), ctx.Output.Device())
	if err != nil {
		return err
	}
	c.Output = o
	if err := f(&c); err != nil {
		return err
	}
	n := uint64(o.NumElements())
	if n == 0 {
		return nil
	}
	return launchCast(dtype.F32, dtype.BF16, o.Storage().CUDAPtr(), wanPtr(ctx.Output), n)
}

func upsampleNearestBF16Launcher(ctx *registry.Context) error {
	in := ctx.Inputs[0]
	out := ctx.Output
	scale := ctx.Attrs["scale"].([2]int)
	sH, sW := int32(scale[0]), int32(scale[1])
	inDims := in.Shape().Dims()
	outDims := out.Shape().Dims()
	N := uint64(inDims[0])
	C := uint64(inDims[1])
	H := uint64(inDims[2])
	W := uint64(inDims[3])
	Hout := uint64(outDims[2])
	Wout := uint64(outDims[3])
	if err := cudart.SetDevice(out.Device().Ordinal()); err != nil {
		return err
	}
	fn, err := GetKernel("upsample_nearest_bf16")
	if err != nil {
		return err
	}
	inPtr := in.Storage().CUDAPtr()
	outPtr := out.Storage().CUDAPtr()
	args := []unsafe.Pointer{
		unsafe.Pointer(&inPtr), unsafe.Pointer(&outPtr),
		unsafe.Pointer(&N), unsafe.Pointer(&C), unsafe.Pointer(&H), unsafe.Pointer(&W),
		unsafe.Pointer(&Hout), unsafe.Pointer(&Wout),
		unsafe.Pointer(&sH), unsafe.Pointer(&sW),
	}
	total := N * C * Hout * Wout
	if err := Launch1D(fn, total, args); err != nil {
		return err
	}
	return nil
}

func conv1dF32Launcher(ctx *registry.Context) error {
	in := ctx.Inputs[0]
	w := ctx.Inputs[1]
	out := ctx.Output
	stride := int32(ctx.Attrs["stride"].(int))
	pad := int32(ctx.Attrs["padding"].(int))
	inDims := in.Shape().Dims()
	wDims := w.Shape().Dims()
	outDims := out.Shape().Dims()
	N := uint64(inDims[0])
	Cin := uint64(inDims[1])
	L := uint64(inDims[2])
	Cout := uint64(wDims[0])
	kL := uint64(wDims[2])
	Lout := uint64(outDims[2])
	var biasPtr uintptr
	hasBias := int32(0)
	if len(ctx.Inputs) > 2 && ctx.Inputs[2] != nil {
		biasPtr = ctx.Inputs[2].Storage().CUDAPtr()
		hasBias = 1
	}
	if err := cudart.SetDevice(out.Device().Ordinal()); err != nil {
		return err
	}
	fn, err := GetKernel("conv1d_f32")
	if err != nil {
		return err
	}
	inPtr := in.Storage().CUDAPtr()
	wPtr := w.Storage().CUDAPtr()
	outPtr := out.Storage().CUDAPtr()
	args := []unsafe.Pointer{
		unsafe.Pointer(&inPtr),
		unsafe.Pointer(&wPtr),
		unsafe.Pointer(&biasPtr),
		unsafe.Pointer(&outPtr),
		unsafe.Pointer(&N),
		unsafe.Pointer(&Cin),
		unsafe.Pointer(&L),
		unsafe.Pointer(&Cout),
		unsafe.Pointer(&kL),
		unsafe.Pointer(&Lout),
		unsafe.Pointer(&stride),
		unsafe.Pointer(&pad),
		unsafe.Pointer(&hasBias),
	}
	total := N * Cout * Lout
	if err := Launch1D(fn, total, args); err != nil {
		return err
	}
	return nil
}

func upsampleNearestLauncher(ctx *registry.Context) error {
	in := ctx.Inputs[0]
	out := ctx.Output
	scale := ctx.Attrs["scale"].([2]int)
	sH, sW := int32(scale[0]), int32(scale[1])
	inDims := in.Shape().Dims()
	outDims := out.Shape().Dims()
	N := uint64(inDims[0])
	C := uint64(inDims[1])
	H := uint64(inDims[2])
	W := uint64(inDims[3])
	Hout := uint64(outDims[2])
	Wout := uint64(outDims[3])
	if err := cudart.SetDevice(out.Device().Ordinal()); err != nil {
		return err
	}
	fn, err := GetKernel("upsample_nearest_f32")
	if err != nil {
		return err
	}
	inPtr := in.Storage().CUDAPtr()
	outPtr := out.Storage().CUDAPtr()
	args := []unsafe.Pointer{
		unsafe.Pointer(&inPtr),
		unsafe.Pointer(&outPtr),
		unsafe.Pointer(&N),
		unsafe.Pointer(&C),
		unsafe.Pointer(&H),
		unsafe.Pointer(&W),
		unsafe.Pointer(&Hout),
		unsafe.Pointer(&Wout),
		unsafe.Pointer(&sH),
		unsafe.Pointer(&sW),
	}
	total := N * C * Hout * Wout
	if err := Launch1D(fn, total, args); err != nil {
		return err
	}
	return nil
}

// conv2dF32Launcher runs F32 conv2d on Light's kernels (conv_light.go) where
// they take the shape, else through cuDNN: same heuristic algorithm pick as
// the BF16 path; tensor cores aren't enabled on F32 since
// CUDNN_TENSOR_OP_MATH would silently downcast filter to BF16/TF32
// (LIGHT_CONV_TF32=1 allows it, and keeps every F32 conv on cuDNN).
func conv2dF32Launcher(ctx *registry.Context) error {
	if a, ok := conv2dLightArgs(ctx, ""); ok {
		if len(ctx.Inputs) > 2 {
			a.bias = ctx.Inputs[2]
		}
		return lightConv(a)
	}
	return conv2dCudnnLauncher(ctx, cudart.DnnF32, dtype.F32)
}

// lightConvDType is the input / weight dtype of a convolution Light's
// kernels run: F32 throughout, or BF16 / F16 input and weight with an
// output of the same dtype or F32; ok false for anything else.
func lightConvDType(in, w, out *tensor.Tensor) (dtype.DType, bool) {
	dt := in.DType()
	if w.DType() != dt {
		return 0, false
	}
	switch dt {
	case dtype.F32:
		return dt, out.DType() == dt
	case dtype.BF16, dtype.F16:
		return dt, out.DType() == dt || out.DType() == dtype.F32
	}
	return 0, false
}

// conv2dLightArgs describes a conv2d (ctx as conv2d's or conv2d_fused's)
// for Light's kernels; ok false when they don't take it.
func conv2dLightArgs(ctx *registry.Context, act any) (*lightConvArgs, bool) {
	in, w, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Output
	dt, ok := lightConvDType(in, w, out)
	if !ok {
		return nil, false
	}
	code, err := epilogueAct(act)
	if err != nil {
		return nil, false
	}
	stride := ctx.Attrs["stride"].([2]int)
	pad := ctx.Attrs["padding"].([2]int)
	dil := [2]int{1, 1}
	if d, ok := ctx.Attrs["dilation"].([2]int); ok {
		dil = d
	}
	r := 1
	if v, ok := ctx.Attrs["shuffle"].(int); ok && v > 1 {
		r = v
	}
	id, wd := in.Shape().Dims(), w.Shape().Dims()
	a := &lightConvArgs{x: in, w: w, out: out, dt: dt,
		N: id[0], Cin: id[1], D: 1, H: id[2], W: id[3],
		Cout: wd[0], kD: 1, kH: wd[2], kW: wd[3],
		Do: 1, Ho: out.Dim(2) / r, Wo: out.Dim(3) / r,
		s: [3]int{1, stride[0], stride[1]}, p: [3]int{0, pad[0], pad[1]}, d: [3]int{1, dil[0], dil[1]},
		r: r, act: code}
	a.alpha, _ = ctx.Attrs["alpha"].(float64)
	if !lightConvTakes(a) {
		return nil, false
	}
	return a, true
}

// conv2dCudnnLauncher is the shared cuDNN dispatch used by the F32, BF16
// and F16 conv2d launchers; Attrs["dilation"] ([2]int, absent for 1) is
// passed to cuDNN. It validates dtypes, fetches the per-device cuDNN
// handle, and forwards to cudart.Conv2DForward.
func conv2dCudnnLauncher(ctx *registry.Context, dt cudart.DnnDType, expect dtype.DType) error {
	in := ctx.Inputs[0]
	w := ctx.Inputs[1]
	out := ctx.Output
	stride := ctx.Attrs["stride"].([2]int)
	pad := ctx.Attrs["padding"].([2]int)
	if in.DType() != expect || w.DType() != expect || out.DType() != expect {
		return fmt.Errorf("cuda conv2d %v: dtype mismatch (in=%v w=%v out=%v)", expect, in.DType(), w.DType(), out.DType())
	}
	inDims := in.Shape().Dims()
	wDims := w.Shape().Dims()
	outDims := out.Shape().Dims()
	N := inDims[0]
	Cin := inDims[1]
	H := inDims[2]
	W := inDims[3]
	Cout := wDims[0]
	kH := wDims[2]
	kW := wDims[3]
	Hout := outDims[2]
	Wout := outDims[3]
	var biasPtr uintptr
	if len(ctx.Inputs) > 2 && ctx.Inputs[2] != nil {
		if ctx.Inputs[2].DType() != expect {
			return fmt.Errorf("cuda conv2d %v: bias dtype %v != %v", expect, ctx.Inputs[2].DType(), expect)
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
	dil := [2]int{1, 1}
	if d, ok := ctx.Attrs["dilation"].([2]int); ok {
		dil = d
	}
	return cudart.Conv2DForwardDilated(
		h, dt,
		in.Storage().CUDAPtr(), w.Storage().CUDAPtr(), biasPtr, out.Storage().CUDAPtr(),
		N, Cin, H, W,
		Cout, kH, kW,
		Hout, Wout,
		stride[0], stride[1], pad[0], pad[1], dil[0], dil[1],
	)
}

// conv2dFusedF32Launcher is ops.Conv2dFused on CUDA: Light's convolution
// kernel with the bias, activation, pixel shuffle and residual in its
// epilogue where it takes the shape; else the cuDNN convolution without its
// bias, then conv_epilogue_f32 for the rest in one pass (in place when there
// is no shuffle). The separate kernels (cudnnAddTensor, relu / leaky_relu /
// prelu, PixelShuffle's copy, add) read and write the activation once each;
// either way the result is the unfused ops' bit for bit on the same
// convolution path. Inputs: x, w, bias, PReLU slopes,
// residual (each but x and w may be nil). Light's kernel takes the extra
// end padding (Attrs "pad_end": out is that much taller and wider; the rows
// past the input read as zeros); ErrUnsupported for it on cuDNN's path and
// for the input upsample and reflection pad, which take the separate ops.
func conv2dFusedF32Launcher(ctx *registry.Context) error {
	in, w, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Output
	if up, _ := ctx.Attrs["upsample"].(int); up > 1 {
		return registry.ErrUnsupported
	}
	if rp, _ := ctx.Attrs["reflect_pad"].(int); rp > 0 {
		return registry.ErrUnsupported
	}
	act, err := epilogueAct(ctx.Attrs["act"])
	if err != nil {
		return err
	}
	if a, ok := conv2dLightArgs(ctx, ctx.Attrs["act"]); ok {
		a.bias, a.slope, a.res = ctx.Inputs[2], ctx.Inputs[3], ctx.Inputs[4]
		return lightConv(a)
	}
	if pe, _ := ctx.Attrs["pad_end"].([2]int); pe != [2]int{} {
		return registry.ErrUnsupported // cuDNN pads symmetrically
	}
	r := 1
	if v, ok := ctx.Attrs["shuffle"].(int); ok && v > 1 {
		r = v
	}
	stride := ctx.Attrs["stride"].([2]int)
	pad := ctx.Attrs["padding"].([2]int)
	id, wd := in.Shape().Dims(), w.Shape().Dims()
	N, Cout := id[0], wd[0]
	Hc, Wc := out.Dim(2)/r, out.Dim(3)/r
	y := out
	if r > 1 {
		if y, err = tensor.Empty(dtype.F32, []int{N, Cout, Hc, Wc}, out.Device()); err != nil {
			return err
		}
	}
	if err := cudart.SetDevice(out.Device().Ordinal()); err != nil {
		return err
	}
	h, err := cudart.GetDnnHandle(out.Device().Ordinal())
	if err != nil {
		return err
	}
	if err := cudart.Conv2DForward(h, cudart.DnnF32,
		in.Storage().CUDAPtr(), w.Storage().CUDAPtr(), 0, y.Storage().CUDAPtr(),
		N, id[1], id[2], id[3], Cout, wd[2], wd[3], Hc, Wc,
		stride[0], stride[1], pad[0], pad[1]); err != nil {
		return err
	}
	alpha, _ := ctx.Attrs["alpha"].(float64)
	return convEpilogue(y, out, ctx.Inputs[2], ctx.Inputs[3], ctx.Inputs[4], N, Cout, Hc, Wc, r, act, alpha)
}

// epilogueAct is conv_epilogue_f32's activation code.
func epilogueAct(a any) (int32, error) {
	switch s, _ := a.(string); s {
	case "":
		return 0, nil
	case "relu":
		return 1, nil
	case "leaky":
		return 2, nil
	case "prelu":
		return 3, nil
	case "silu":
		return 4, nil
	default:
		return 0, fmt.Errorf("cuda conv epilogue: unknown activation %q", s)
	}
}

// convEpilogue launches conv_epilogue_f32 from y (N, C, H, W) to out; bias,
// slope and res may be nil.
func convEpilogue(y, out, bias, slope, res *tensor.Tensor, N, C, H, W, r int, act int32, alpha float64) error {
	fn, err := GetKernel("conv_epilogue_f32")
	if err != nil {
		return err
	}
	ptr := func(t *tensor.Tensor) uintptr {
		if t == nil {
			return 0
		}
		return t.Storage().CUDAPtr()
	}
	yPtr, oPtr, bPtr, sPtr, rPtr := ptr(y), ptr(out), ptr(bias), ptr(slope), ptr(res)
	if act == 3 && slope == nil {
		return fmt.Errorf("cuda conv epilogue: prelu without slopes")
	}
	n, c, hh, ww := int64(N), int64(C), int64(H), int64(W)
	rr := int32(r)
	a := float32(alpha)
	shared := int32(0)
	if slope != nil && slope.NumElements() == 1 {
		shared = 1
	}
	args := []unsafe.Pointer{
		unsafe.Pointer(&yPtr), unsafe.Pointer(&bPtr), unsafe.Pointer(&sPtr), unsafe.Pointer(&rPtr), unsafe.Pointer(&oPtr),
		unsafe.Pointer(&n), unsafe.Pointer(&c), unsafe.Pointer(&hh), unsafe.Pointer(&ww),
		unsafe.Pointer(&rr), unsafe.Pointer(&act), unsafe.Pointer(&a), unsafe.Pointer(&shared),
	}
	return Launch1D(fn, uint64(N*C*H*W), args)
}

func pool2dLauncher(kname string) registry.Kernel {
	return func(ctx *registry.Context) error {
		in := ctx.Inputs[0]
		out := ctx.Output
		kSize := ctx.Attrs["kernel"].([2]int)
		stride := ctx.Attrs["stride"].([2]int)
		pad := ctx.Attrs["padding"].([2]int)
		inDims := in.Shape().Dims()
		outDims := out.Shape().Dims()
		N := uint64(inDims[0])
		C := uint64(inDims[1])
		H := uint64(inDims[2])
		W := uint64(inDims[3])
		Hout := uint64(outDims[2])
		Wout := uint64(outDims[3])
		kH, kW := int32(kSize[0]), int32(kSize[1])
		sH, sW := int32(stride[0]), int32(stride[1])
		pH, pW := int32(pad[0]), int32(pad[1])

		if err := cudart.SetDevice(out.Device().Ordinal()); err != nil {
			return err
		}
		fn, err := GetKernel(kname)
		if err != nil {
			return err
		}
		inPtr := in.Storage().CUDAPtr()
		outPtr := out.Storage().CUDAPtr()
		args := []unsafe.Pointer{
			unsafe.Pointer(&inPtr),
			unsafe.Pointer(&outPtr),
			unsafe.Pointer(&N),
			unsafe.Pointer(&C),
			unsafe.Pointer(&H),
			unsafe.Pointer(&W),
			unsafe.Pointer(&Hout),
			unsafe.Pointer(&Wout),
			unsafe.Pointer(&kH),
			unsafe.Pointer(&kW),
			unsafe.Pointer(&sH),
			unsafe.Pointer(&sW),
			unsafe.Pointer(&pH),
			unsafe.Pointer(&pW),
		}
		total := N * C * Hout * Wout
		if err := Launch1D(fn, total, args); err != nil {
			return err
		}
		return nil
	}
}

// ---- conv_transpose2d + upsample_bilinear2d (src/conv_transpose.cu) ----

func convTranspose2dLauncher(name string) registry.Kernel {
	return func(ctx *registry.Context) error {
		in, w, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Output
		stride := ctx.Attrs["stride"].([2]int)
		pad := ctx.Attrs["padding"].([2]int)
		dil := ctx.Attrs["dilation"].([2]int)
		groups := int32(ctx.Attrs["groups"].(int))
		inD, wD, outD := in.Shape().Dims(), w.Shape().Dims(), out.Shape().Dims()
		N, Cin, H, W := uint64(inD[0]), uint64(inD[1]), uint64(inD[2]), uint64(inD[3])
		kH, kW := uint64(wD[2]), uint64(wD[3])
		Cout, Hout, Wout := uint64(outD[1]), uint64(outD[2]), uint64(outD[3])
		sH, sW := int32(stride[0]), int32(stride[1])
		pH, pW := int32(pad[0]), int32(pad[1])
		dH, dW := int32(dil[0]), int32(dil[1])
		hasBias := int32(0)
		biasPtr := out.Storage().CUDAPtr() // placeholder when no bias
		if len(ctx.Inputs) > 2 && ctx.Inputs[2] != nil {
			hasBias = 1
			biasPtr = ctx.Inputs[2].Storage().CUDAPtr()
		}
		if err := cudart.SetDevice(out.Device().Ordinal()); err != nil {
			return err
		}
		inPtr, wPtr, outPtr := in.Storage().CUDAPtr(), w.Storage().CUDAPtr(), out.Storage().CUDAPtr()
		if name == "conv_transpose2d_f32" && groups == 1 && dH == 1 && dW == 1 && !convTransposeNaive &&
			N*Cin*H*W < 1<<31 && N*Cout*Hout*Wout < 1<<31 && Cin*Cout*kH*kW < 1<<31 && N*uint64(sH*sW) < 65536 {
			// The tiled kernel: the same arithmetic per output, shared loads.
			if fn, err := GetKernel("conv_transpose2d_tiled_f32"); err == nil {
				const tile = 128
				ph, pw := (Hout+uint64(sH)-1)/uint64(sH), (Wout+uint64(sW)-1)/uint64(sW)
				ci, hh, ww, co, kh, kw, ho, wo := int32(Cin), int32(H), int32(W), int32(Cout), int32(kH), int32(kW), int32(Hout), int32(Wout)
				args := []unsafe.Pointer{
					unsafe.Pointer(&inPtr), unsafe.Pointer(&wPtr), unsafe.Pointer(&biasPtr), unsafe.Pointer(&outPtr),
					unsafe.Pointer(&ci), unsafe.Pointer(&hh), unsafe.Pointer(&ww), unsafe.Pointer(&co),
					unsafe.Pointer(&kh), unsafe.Pointer(&kw), unsafe.Pointer(&ho), unsafe.Pointer(&wo),
					unsafe.Pointer(&sH), unsafe.Pointer(&sW), unsafe.Pointer(&pH), unsafe.Pointer(&pW), unsafe.Pointer(&hasBias),
				}
				gx, gy, gz := uint32((ph*pw+tile-1)/tile), uint32((Cout+tile-1)/tile), uint32(N*uint64(sH*sW))
				return cudart.LaunchKernel(fn, gx, gy, gz, 256, 1, 1, 0, 0, args)
			}
		}
		fn, err := GetKernel(name)
		if err != nil {
			return err
		}
		args := []unsafe.Pointer{
			unsafe.Pointer(&inPtr), unsafe.Pointer(&wPtr), unsafe.Pointer(&biasPtr), unsafe.Pointer(&outPtr),
			unsafe.Pointer(&N), unsafe.Pointer(&Cin), unsafe.Pointer(&H), unsafe.Pointer(&W),
			unsafe.Pointer(&Cout), unsafe.Pointer(&kH), unsafe.Pointer(&kW),
			unsafe.Pointer(&Hout), unsafe.Pointer(&Wout),
			unsafe.Pointer(&sH), unsafe.Pointer(&sW), unsafe.Pointer(&pH), unsafe.Pointer(&pW),
			unsafe.Pointer(&dH), unsafe.Pointer(&dW), unsafe.Pointer(&groups), unsafe.Pointer(&hasBias),
		}
		if err := Launch1D(fn, N*Cout*Hout*Wout, args); err != nil {
			return err
		}
		return nil
	}
}

func upsampleBilinear2dLauncher(name string) registry.Kernel {
	return func(ctx *registry.Context) error {
		in, out := ctx.Inputs[0], ctx.Output
		align := int32(0)
		if ctx.Attrs["align_corners"].(bool) {
			align = 1
		}
		inD, outD := in.Shape().Dims(), out.Shape().Dims()
		N, C, H, W := uint64(inD[0]), uint64(inD[1]), uint64(inD[2]), uint64(inD[3])
		Hout, Wout := uint64(outD[2]), uint64(outD[3])
		if err := cudart.SetDevice(out.Device().Ordinal()); err != nil {
			return err
		}
		fn, err := GetKernel(name)
		if err != nil {
			return err
		}
		inPtr, outPtr := in.Storage().CUDAPtr(), out.Storage().CUDAPtr()
		args := []unsafe.Pointer{
			unsafe.Pointer(&inPtr), unsafe.Pointer(&outPtr),
			unsafe.Pointer(&N), unsafe.Pointer(&C), unsafe.Pointer(&H), unsafe.Pointer(&W),
			unsafe.Pointer(&Hout), unsafe.Pointer(&Wout), unsafe.Pointer(&align),
		}
		if err := Launch1D(fn, N*C*Hout*Wout, args); err != nil {
			return err
		}
		return nil
	}
}

// convTransposeNaive sends F32 transposed convolutions to the one-thread-per-
// output kernel instead of the tiled one (LIGHT_CONV_TRANSPOSE_NAIVE=1;
// tests compare the two, which give the same bits).
var convTransposeNaive = os.Getenv("LIGHT_CONV_TRANSPOSE_NAIVE") == "1"

// SetConvTransposeNaive sets convTransposeNaive (tests in other packages).
func SetConvTransposeNaive(on bool) { convTransposeNaive = on }
