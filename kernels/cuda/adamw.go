//go:build !nocuda && cgo

package cuda

import (
	"unsafe"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/cudart"
	"github.com/sushvibez/light/internal/registry"
)

func init() {
	registry.Register(registry.Key{Op: "adamw_update", Dev: device.KindCUDA, DType: dtype.F32}, adamwUpdateLauncher)
}

// adamwUpdateLauncher: ops.AdamWUpdate on CUDA (adamw_update_f32), one
// grid-stride launch per parameter with the step's constants as kernel
// arguments.
//
//	Inputs: g, m, v (written); Output: p (written). Attrs["h"]: [10]float32
//	{β1, β2, 1-β1, 1-β2, bc1, bc2, ε, lr, decay, wd != 0}.
func adamwUpdateLauncher(ctx *registry.Context) error {
	p, g, m, v := ctx.Output, ctx.Inputs[0], ctx.Inputs[1], ctx.Inputs[2]
	if err := cudart.SetDevice(p.Device().Ordinal()); err != nil {
		return err
	}
	fn, err := GetKernel("adamw_update_f32")
	if err != nil {
		return err
	}
	h := ctx.Attrs["h"].([10]float32)
	pP, gP, mP, vP := f32Ptr(p), f32Ptr(g), f32Ptr(m), f32Ptr(v)
	n := int64(p.NumElements())
	wd := int32(0)
	if h[9] != 0 {
		wd = 1
	}
	args := []unsafe.Pointer{
		unsafe.Pointer(&pP), unsafe.Pointer(&gP), unsafe.Pointer(&mP), unsafe.Pointer(&vP), unsafe.Pointer(&n),
		unsafe.Pointer(&h[0]), unsafe.Pointer(&h[1]), unsafe.Pointer(&h[2]), unsafe.Pointer(&h[3]),
		unsafe.Pointer(&h[4]), unsafe.Pointer(&h[5]), unsafe.Pointer(&h[6]), unsafe.Pointer(&h[7]),
		unsafe.Pointer(&h[8]), unsafe.Pointer(&wd),
	}
	const block = 256
	grid := min((n+block-1)/block, 4096)
	return cudart.LaunchKernel(fn, uint32(grid), 1, 1, block, 1, 1, 0, 0, args)
}
