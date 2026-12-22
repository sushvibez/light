//go:build !nowebgpu

package webgpu

import (
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/internal/wgpudev"
	"github.com/sushvibez/light/tensor"
)

func init() {
	registry.Register(registry.Key{Op: "mamba2_conv", Dev: device.KindWebGPU, DType: dtype.F32}, mamba2ConvF32)
}

// mamba2ConvF32: ops.Mamba2.Conv, the causal depthwise convolution with
// SiLU over proj's conv channels, and the new state (the last K-1 inputs).
// One dispatch: threads [0, B·T·C) write the output, the next B·C·(K-1)
// the state.
//
//	Inputs: proj (B,T,W), w (C,K), bias (C,), state (B,C,K-1), final (B,C,K-1) written
//	Output: (B,T,C)
//	Attrs:  "off" int, the first conv channel of proj
func mamba2ConvF32(ctx *registry.Context) error {
	in := make([]*tensor.Tensor, 4)
	for i := range in {
		var err error
		if in[i], err = contig(ctx.Inputs[i]); err != nil {
			return err
		}
	}
	proj, w, final, out := in[0], in[1], ctx.Inputs[4], ctx.Output
	B, T, W, C, K := proj.Dim(0), proj.Dim(1), proj.Dim(2), w.Dim(0), w.Dim(1)
	nOut, nState := B*T*C, B*C*(K-1)
	if nOut+nState == 0 {
		return nil
	}
	d, err := dev()
	if err != nil {
		return err
	}
	params, err := d.Uniform(uint32(nOut), uint32(nState), uint32(T), uint32(W),
		uint32(C), uint32(K), uint32(ctx.Attrs["off"].(int)), 0)
	if err != nil {
		return err
	}
	defer params.Release()
	return run1D(d, "mamba2_conv", []wgpudev.Binding{
		rd(raw(proj)), rd(raw(w)), rd(raw(in[2])), rd(raw(in[3])), rw(raw(final)), rw(raw(out)), uni(params),
	}, nOut+nState)
}
