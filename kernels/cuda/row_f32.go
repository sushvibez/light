//go:build !nocuda && cgo

package cuda

import (
	_ "embed"
	"unsafe"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/cudart"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/tensor"
)

//go:embed ptx/row_f32.ptx
var rowF32PTX []byte

func init() {
	modules = append(modules, &lazyModule{name: "row_f32", data: rowF32PTX})
	registry.Register(registry.Key{Op: "row_gemv", Dev: device.KindCUDA, DType: dtype.F32}, rowGemvCUDA)
}

// rowGemvCUDA (ops.RowLinearF32 checks the shapes): Inputs x, r, gamma,
// beta, then 1-4 weights; Attrs outs []*tensor.Tensor, xout *tensor.Tensor
// (nil without r), eps, gelu.
func rowGemvCUDA(ctx *registry.Context) error {
	in, ws := ctx.Inputs[:4], ctx.Inputs[4:]
	outs := ctx.Attrs["outs"].([]*tensor.Tensor)
	xout, _ := ctx.Attrs["xout"].(*tensor.Tensor)
	if err := cudart.SetDevice(in[0].Device().Ordinal()); err != nil {
		return err
	}
	fn, err := GetKernel("row_gemv_f32")
	if err != nil {
		return err
	}
	// RowSegs by value: 4 x {w ptr, y ptr, int32 n, int32 pad}, as GemvSegs.
	var segs [gemvMaxSeg * gemvSegBytes]byte
	total := 0
	for i, w := range ws {
		base := i * gemvSegBytes
		*(*uintptr)(unsafe.Pointer(&segs[base])) = devPtr(w)
		*(*uintptr)(unsafe.Pointer(&segs[base+8])) = devPtr(outs[i])
		*(*int32)(unsafe.Pointer(&segs[base+16])) = int32(w.Dim(0))
		total += w.Dim(0)
	}
	K := in[0].NumElements()
	x, r, g, b, xo := wanPtr(in[0]), wanPtr(in[1]), wanPtr(in[2]), wanPtr(in[3]), wanPtr(xout)
	nseg, k32, eps, gelu := int32(len(ws)), int32(K), wanF32Attr(ctx, "eps"), int32(0)
	if v, _ := ctx.Attrs["gelu"].(bool); v {
		gelu = 1
	}
	args := []unsafe.Pointer{unsafe.Pointer(&x), unsafe.Pointer(&r), unsafe.Pointer(&xo), unsafe.Pointer(&g), unsafe.Pointer(&b),
		unsafe.Pointer(&segs[0]), unsafe.Pointer(&nseg), unsafe.Pointer(&k32), unsafe.Pointer(&eps), unsafe.Pointer(&gelu)}
	grid := uint32((total + gemvWarps - 1) / gemvWarps)
	return cudart.LaunchKernel(fn, grid, 1, 1, 32*gemvWarps, 1, 1, uint32((K+gemvWarps)*4), 0, args)
}
