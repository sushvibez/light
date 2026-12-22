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
	registry.Register(registry.Key{Op: "neighborhood_attn3d", Dev: device.KindWebGPU, DType: dtype.F32}, neighborhoodAttn3D)
}

// neighborhoodAttn3D: ops.NeighborhoodAttention3D on WebGPU, a thread per
// (token, head).
//
//	Inputs: q, k, v (B, T, H, W, heads, D) F32 contiguous
//	Output: (B, T, H, W, heads, D)
//	Attrs:  "kernel", "dilation" [3]int, "causal" [3]bool, "scale" float32
func neighborhoodAttn3D(ctx *registry.Context) error {
	q := ctx.Inputs[0]
	kern, dil := ctx.Attrs["kernel"].([3]int), ctx.Attrs["dilation"].([3]int)
	causal, scale := ctx.Attrs["causal"].([3]bool), ctx.Attrs["scale"].(float32)
	B, T, H, W, NH, D := q.Dim(0), q.Dim(1), q.Dim(2), q.Dim(3), q.Dim(4), q.Dim(5)
	if D > 128 {
		return fmt.Errorf("webgpu neighborhood_attn3d: head dim %d (up to 128 supported)", D)
	}
	n := B * T * H * W * NH
	if uint64(n) >= 1<<32 {
		return fmt.Errorf("webgpu neighborhood_attn3d: %d queries", n)
	}
	d, err := dev()
	if err != nil {
		return err
	}
	var bits uint32
	for a, c := range causal {
		if c {
			bits |= 1 << a
		}
	}
	x, y := d.Grid1D(uint64(n), wgSize)
	params, err := d.Uniform(uint32(n), uint32(T), uint32(H), uint32(W),
		uint32(NH), uint32(D), uint32(kern[0]), uint32(kern[1]),
		uint32(kern[2]), uint32(dil[0]), uint32(dil[1]), uint32(dil[2]),
		bits, f32bits(scale), x*wgSize, 0)
	if err != nil {
		return err
	}
	defer params.Release()
	binds := []wgpudev.Binding{rd(raw(q)), rd(raw(ctx.Inputs[1])), rd(raw(ctx.Inputs[2])), rw(raw(ctx.Output)), uni(params)}
	return d.Run("neighborhood_attn3d", shader("neighborhood_attn3d"), binds, x, y, 1)
}
