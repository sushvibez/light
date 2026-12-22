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
	registry.Register(registry.Key{Op: "mamba2_scan", Dev: device.KindWebGPU, DType: dtype.F32}, mamba2ScanF32)
}

// mamba2ScanF32: ops.Mamba2.Scan on WebGPU, a workgroup per (batch, head).
//
//	Inputs: xbc (B,T,C), proj (B,T,W), dtBias, negA, d (H,), state, final (B,H,P,N)
//	Output: (B,T,H*P)
//	Attrs:  "heads", "head_dim", "groups", "state" int
func mamba2ScanF32(ctx *registry.Context) error {
	proj := ctx.Inputs[1]
	H, P, G, N := ctx.Attrs["heads"].(int), ctx.Attrs["head_dim"].(int), ctx.Attrs["groups"].(int), ctx.Attrs["state"].(int)
	if P > 128 || N > 128 {
		return fmt.Errorf("webgpu mamba2_scan: head dim %d, state size %d (up to 128 supported)", P, N)
	}
	B, T, W := proj.Dim(0), proj.Dim(1), proj.Dim(2)
	if B*H > 65535 {
		return fmt.Errorf("webgpu mamba2_scan: %d batch-heads exceed 65535 workgroups", B*H)
	}
	d, err := dev()
	if err != nil {
		return err
	}
	params, err := d.Uniform(uint32(B*H), uint32(T), uint32(H), uint32(P), uint32(G), uint32(N), uint32(W), 0)
	if err != nil {
		return err
	}
	defer params.Release()
	binds := make([]wgpudev.Binding, 0, 9)
	for _, x := range ctx.Inputs[:6] {
		binds = append(binds, rd(raw(x)))
	}
	binds = append(binds, rw(raw(ctx.Inputs[6])), rw(raw(ctx.Output)), uni(params))
	return d.Run("mamba2_scan", shader("mamba2_scan"), binds, uint32(B*H), 1, 1)
}
