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

//go:embed ptx/vision.ptx
var visionPTX []byte

func init() {
	modules = append(modules, &lazyModule{name: "vision", data: visionPTX})
	reg := func(op string, k registry.Kernel) {
		registry.Register(registry.Key{Op: op, Dev: device.KindCUDA, DType: dtype.F32}, k)
	}
	reg("prelu", preluCUDA)
	reg("reflection_pad2d", reflectionPad2dCUDA)
	reg("warp_bilinear", warpBilinearCUDA)
	reg("roi_align", roiAlignCUDA)
	reg("neighborhood_attn3d", neighborhoodAttn3DCUDA)
}

// ptrArgs appends the addresses of ptrs and then of vals to one argument
// list (the slices must outlive the launch).
func ptrArgs(ptrs []uintptr, vals ...unsafe.Pointer) []unsafe.Pointer {
	args := make([]unsafe.Pointer, 0, len(ptrs)+len(vals))
	for i := range ptrs {
		args = append(args, unsafe.Pointer(&ptrs[i]))
	}
	return append(args, vals...)
}

// preluCUDA: ops.PReLU on a contiguous (N, C, inner) view.
//
//	Inputs: x, w ((C,) or (1,))
//	Attrs:  "channels", "inner" int, "shared" bool
func preluCUDA(ctx *registry.Context) error {
	x, out := ctx.Inputs[0], ctx.Output
	C, inner := uint64(ctx.Attrs["channels"].(int)), uint64(ctx.Attrs["inner"].(int))
	shared := int32(0)
	if ctx.Attrs["shared"].(bool) {
		shared = 1
	}
	n := uint64(x.NumElements())
	if n == 0 {
		return nil
	}
	if err := cudart.SetDevice(out.Device().Ordinal()); err != nil {
		return err
	}
	fn, err := GetKernel("prelu_f32")
	if err != nil {
		return err
	}
	ptrs := []uintptr{x.Storage().CUDAPtr(), ctx.Inputs[1].Storage().CUDAPtr(), out.Storage().CUDAPtr()}
	return Launch1D(fn, n, ptrArgs(ptrs, unsafe.Pointer(&n), unsafe.Pointer(&C), unsafe.Pointer(&inner), unsafe.Pointer(&shared)))
}

// reflectionPad2dCUDA: ops.ReflectionPad2d on a contiguous (N, C, H, W).
//
//	Attrs: "left", "top" int
func reflectionPad2dCUDA(ctx *registry.Context) error {
	in, out := ctx.Inputs[0], ctx.Output
	planes := uint64(in.Dim(0) * in.Dim(1))
	H, W, Ho, Wo := int64(in.Dim(2)), int64(in.Dim(3)), int64(out.Dim(2)), int64(out.Dim(3))
	left, top := int64(ctx.Attrs["left"].(int)), int64(ctx.Attrs["top"].(int))
	n := planes * uint64(Ho*Wo)
	if n == 0 {
		return nil
	}
	if err := cudart.SetDevice(out.Device().Ordinal()); err != nil {
		return err
	}
	fn, err := GetKernel("reflection_pad2d_f32")
	if err != nil {
		return err
	}
	ptrs := []uintptr{in.Storage().CUDAPtr(), out.Storage().CUDAPtr()}
	return Launch1D(fn, n, ptrArgs(ptrs, unsafe.Pointer(&planes), unsafe.Pointer(&H), unsafe.Pointer(&W),
		unsafe.Pointer(&Ho), unsafe.Pointer(&Wo), unsafe.Pointer(&left), unsafe.Pointer(&top)))
}

// warpBilinearCUDA: ops.WarpBilinear on contiguous (N, C, H, W) and
// (N, 2, H, W), one thread per output pixel.
func warpBilinearCUDA(ctx *registry.Context) error {
	in, flow, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Output
	N, C, H, W := int64(in.Dim(0)), int64(in.Dim(1)), int64(in.Dim(2)), int64(in.Dim(3))
	n := uint64(N * H * W)
	if n == 0 || C == 0 {
		return nil
	}
	if err := cudart.SetDevice(out.Device().Ordinal()); err != nil {
		return err
	}
	fn, err := GetKernel("warp_bilinear_f32")
	if err != nil {
		return err
	}
	ptrs := []uintptr{in.Storage().CUDAPtr(), flow.Storage().CUDAPtr(), out.Storage().CUDAPtr()}
	return Launch1D(fn, n, ptrArgs(ptrs, unsafe.Pointer(&N), unsafe.Pointer(&C), unsafe.Pointer(&H), unsafe.Pointer(&W)))
}

// roiAlignCUDA: ops.RoIAlign, one thread per output element.
//
//	Inputs: x (N, C, H, W), rois (K, 5)
//	Output: (K, C, PH, PW)
//	Attrs:  "spatial_scale" float32, "sampling_ratio" int, "aligned" bool
func roiAlignCUDA(ctx *registry.Context) error {
	x, rois, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Output
	C, H, W := int32(x.Dim(1)), int32(x.Dim(2)), int32(x.Dim(3))
	PH, PW := int32(out.Dim(2)), int32(out.Dim(3))
	scale := ctx.Attrs["spatial_scale"].(float32)
	sampling := int32(ctx.Attrs["sampling_ratio"].(int))
	aligned := int32(0)
	if ctx.Attrs["aligned"].(bool) {
		aligned = 1
	}
	total := uint64(out.NumElements())
	if total == 0 {
		return nil
	}
	if err := cudart.SetDevice(out.Device().Ordinal()); err != nil {
		return err
	}
	fn, err := GetKernel("roi_align_f32")
	if err != nil {
		return err
	}
	ptrs := []uintptr{x.Storage().CUDAPtr(), rois.Storage().CUDAPtr(), out.Storage().CUDAPtr()}
	return Launch1D(fn, total, ptrArgs(ptrs, unsafe.Pointer(&total), unsafe.Pointer(&C), unsafe.Pointer(&H),
		unsafe.Pointer(&W), unsafe.Pointer(&PH), unsafe.Pointer(&PW), unsafe.Pointer(&scale),
		unsafe.Pointer(&sampling), unsafe.Pointer(&aligned)))
}

// neighborhoodAttn3DCUDA: ops.NeighborhoodAttention3D, a warp per (token,
// head).
//
//	Inputs: q, k, v (B, T, H, W, heads, D) F32 contiguous, D <= 128
//	Attrs:  "kernel", "dilation" [3]int, "causal" [3]bool, "scale" float32
func neighborhoodAttn3DCUDA(ctx *registry.Context) error {
	q, out := ctx.Inputs[0], ctx.Output
	kern, dil := ctx.Attrs["kernel"].([3]int), ctx.Attrs["dilation"].([3]int)
	causal, scale := ctx.Attrs["causal"].([3]bool), ctx.Attrs["scale"].(float32)
	B, T, H, W, NH, D := q.Dim(0), q.Dim(1), q.Dim(2), q.Dim(3), q.Dim(4), q.Dim(5)
	if D > 128 {
		return fmt.Errorf("cuda neighborhood_attn3d: head dim %d (up to 128 supported)", D)
	}
	n := uint64(B * T * H * W * NH)
	if n == 0 {
		return nil
	}
	var bits int32
	for a, c := range causal {
		if c {
			bits |= 1 << a
		}
	}
	if err := cudart.SetDevice(out.Device().Ordinal()); err != nil {
		return err
	}
	fn, err := GetKernel("neighborhood_attn3d_f32")
	if err != nil {
		return err
	}
	ints := [11]int32{int32(T), int32(H), int32(W), int32(NH), int32(D),
		int32(kern[0]), int32(kern[1]), int32(kern[2]), int32(dil[0]), int32(dil[1]), int32(dil[2])}
	ptrs := []uintptr{q.Storage().CUDAPtr(), ctx.Inputs[1].Storage().CUDAPtr(), ctx.Inputs[2].Storage().CUDAPtr(), out.Storage().CUDAPtr()}
	vals := []unsafe.Pointer{unsafe.Pointer(&n)}
	for i := range ints {
		vals = append(vals, unsafe.Pointer(&ints[i]))
	}
	vals = append(vals, unsafe.Pointer(&bits), unsafe.Pointer(&scale))
	const warps = 8 // 256 threads
	return cudart.LaunchKernel(fn, uint32((n+warps-1)/warps), 1, 1, 32*warps, 1, 1, 0, 0, ptrArgs(ptrs, vals...))
}
