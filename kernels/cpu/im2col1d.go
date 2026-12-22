package cpu

import (
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/registry"
)

func init() {
	registry.Register(registry.Key{Op: "im2col1d", Dev: device.KindCPU, DType: dtype.F32}, im2col1dKernel)
}

// im2col1dKernel is ops.Im2Col1d.
func im2col1dKernel(ctx *registry.Context) error {
	a := ctx.Attrs
	C, L, k, dil, pad, start, n := a["C"].(int), a["L"].(int), a["k"].(int), a["dil"].(int), a["pad"].(int), a["start"].(int), a["n"].(int)
	x, out := asSlice[float32](ctx.Inputs[0]), asSlice[float32](ctx.Output)
	for j := range k {
		for c := range C {
			row := out[(j*C+c)*n : (j*C+c+1)*n]
			xr := x[c*L : (c+1)*L]
			off := start + j*dil - pad
			for t := range row {
				if p := off + t; p >= 0 && p < L {
					row[t] = xr[p]
				} else {
					row[t] = 0
				}
			}
		}
	}
	return nil
}
