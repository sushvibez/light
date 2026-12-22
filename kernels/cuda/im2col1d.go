//go:build !nocuda && cgo

package cuda

import (
	_ "embed"
	"unsafe"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/cudart"
	"github.com/sushvibez/light/internal/registry"
)

//go:embed ptx/im2col1d.ptx
var im2col1dPTX []byte

func init() {
	modules = append(modules, &lazyModule{name: "im2col1d", data: im2col1dPTX})
	registry.Register(registry.Key{Op: "im2col1d", Dev: device.KindCUDA, DType: dtype.F32}, im2col1dLauncher)
}

// im2col1dLauncher: ops.Im2Col1d on CUDA (im2col1d_f32), the CPU kernel's
// gather with one thread per output element. x is contiguous (the op makes
// it so).
func im2col1dLauncher(ctx *registry.Context) error {
	x, out := ctx.Inputs[0], ctx.Output
	if err := cudart.SetDevice(out.Device().Ordinal()); err != nil {
		return err
	}
	fn, err := GetKernel("im2col1d_f32")
	if err != nil {
		return err
	}
	a := ctx.Attrs
	C, L, k, dil := int32(a["C"].(int)), int32(a["L"].(int)), int32(a["k"].(int)), int32(a["dil"].(int))
	pad, start, n := int32(a["pad"].(int)), int32(a["start"].(int)), int32(a["n"].(int))
	xP, oP := f32Ptr(x), f32Ptr(out)
	args := []unsafe.Pointer{
		unsafe.Pointer(&xP), unsafe.Pointer(&oP), unsafe.Pointer(&C), unsafe.Pointer(&L), unsafe.Pointer(&k),
		unsafe.Pointer(&dil), unsafe.Pointer(&pad), unsafe.Pointer(&start), unsafe.Pointer(&n),
	}
	total := int(k) * int(C) * int(n)
	return cudart.LaunchKernel(fn, uint32((total+255)/256), 1, 1, 256, 1, 1, 0, 0, args)
}
