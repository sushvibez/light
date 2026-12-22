//go:build !nowebgpu

package webgpu

import (
	"fmt"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/internal/wgpudev"
)

func init() {
	registry.Register(registry.Key{Op: "mamba_scan", Dev: device.KindWebGPU, DType: dtype.F32}, mambaScanF32)
}

// mambaScanF32: ops.Mamba.Scan on WebGPU, a thread per (batch, channel).
//
//	Inputs: x, dt (B,T,E), xdbc (B,T,R+2N), proj (B,T,2E), coef (E,N+2),
//	        state (B,E,N), final (B,E,N) written
//	Output: (B,T,E)
//	Attrs:  "rank", "state" int
func mambaScanF32(ctx *registry.Context) error {
	x := ctx.Inputs[0]
	R, N := ctx.Attrs["rank"].(int), ctx.Attrs["state"].(int)
	if N > 64 {
		return fmt.Errorf("webgpu mamba_scan: state size %d (up to 64 supported)", N)
	}
	B, T, E := x.Dim(0), x.Dim(1), x.Dim(2)
	if B*E == 0 {
		return nil
	}
	d, err := dev()
	if err != nil {
		return err
	}
	params, err := d.Uniform(uint32(B*E), uint32(T), uint32(E), uint32(N), uint32(R), 0, 0, 0)
	if err != nil {
		return err
	}
	defer params.Release()
	binds := make([]wgpudev.Binding, 0, 9)
	for _, t := range ctx.Inputs[:6] {
		c, err := contig(t)
		if err != nil {
			return err
		}
		binds = append(binds, rd(raw(c)))
	}
	binds = append(binds, rw(raw(ctx.Inputs[6])), rw(raw(ctx.Output)), uni(params))
	return run1D(d, "mamba_scan", binds, B*E)
}
