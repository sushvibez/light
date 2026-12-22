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
	registry.Register(registry.Key{Op: "conv3d", Dev: device.KindWebGPU, DType: dtype.F32}, conv3dF32)
}

// conv3dF32 launches the direct one-thread-per-output Conv3d shader
// (contiguous F32 input, weight and optional bias).
func conv3dF32(ctx *registry.Context) error {
	in, w, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Output
	stride := ctx.Attrs["stride"].([3]int)
	pad := ctx.Attrs["padding"].([3]int)
	if in.DType() != dtype.F32 || w.DType() != dtype.F32 {
		return fmt.Errorf("webgpu conv3d: F32 only (in=%v w=%v)", in.DType(), w.DType())
	}
	d, err := dev()
	if err != nil {
		return err
	}
	inD, wD, outD := in.Shape().Dims(), w.Shape().Dims(), out.Shape().Dims()
	biasBuf := raw(in) // dummy binding when there is no bias
	hasBias := uint32(0)
	if len(ctx.Inputs) > 2 && ctx.Inputs[2] != nil {
		biasBuf = raw(ctx.Inputs[2])
		hasBias = 1
	}
	u := func(a, b, c, e int) ([4]uint32, error) {
		for _, v := range [4]int{a, b, c, e} {
			if v < 0 || v > 1<<31 {
				return [4]uint32{}, fmt.Errorf("webgpu conv3d: dimension %d out of range", v)
			}
		}
		return [4]uint32{uint32(a), uint32(b), uint32(c), uint32(e)}, nil
	}
	if out.NumElements() >= 1<<32-1 || in.NumElements() >= 1<<32-1 {
		return fmt.Errorf("webgpu conv3d: tensor too large for 32-bit indexing")
	}
	params := [5][4]int{
		{inD[0], inD[1], wD[0], inD[2]},
		{inD[3], inD[4], wD[2], wD[3]},
		{wD[4], stride[0], stride[1], stride[2]},
		{pad[0], pad[1], pad[2], outD[2]},
		{outD[3], outD[4], int(hasBias), 0},
	}
	binds := []wgpudev.Binding{rd(raw(in)), rd(raw(w)), rd(biasBuf), rw(raw(out))}
	for _, p := range params {
		v, err := u(p[0], p[1], p[2], p[3])
		if err != nil {
			return err
		}
		b, err := d.Uniform(v[0], v[1], v[2], v[3])
		if err != nil {
			return err
		}
		defer b.Release()
		binds = append(binds, uni(b))
	}
	return run1D(d, "conv3d", binds, out.NumElements())
}
