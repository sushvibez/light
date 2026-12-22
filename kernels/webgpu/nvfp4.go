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
	registry.Register(registry.Key{Op: "moe_gemm_nvfp4", Dev: device.KindWebGPU, DType: dtype.F32}, moeGemmNVFP4WebGPU)
}

// moeGemmNVFP4WebGPU: ops.MoEGemmNVFP4 for F32 activations (Inputs: x,
// codes, scales, row scales, sorted pairs, sorted experts, three scratch
// tensors[, topk weights]); the codes are widened as they are read.
func moeGemmNVFP4WebGPU(ctx *registry.Context) error {
	x, codes, scales, global, pairs, experts, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Inputs[2], ctx.Inputs[3], ctx.Inputs[4], ctx.Inputs[5], ctx.Output
	if x.DType() != dtype.F32 {
		return fmt.Errorf("webgpu moe_gemm_nvfp4: F32 activations only, got %v", x.DType())
	}
	topk := ctx.Attrs["topk"].(int)
	perPair := uint32(0)
	if ctx.Attrs["row_per_pair"].(bool) {
		perPair = 1
	}
	N, K := codes.Dim(1), 2*codes.Dim(2)
	n := pairs.Dim(0) * N
	if n == 0 {
		return nil
	}
	d, err := dev()
	if err != nil {
		return err
	}
	useW := uint32(0)
	var tw wgpudev.Binding
	if len(ctx.Inputs) > 9 && ctx.Inputs[9] != nil {
		useW, tw = 1, rd(raw(ctx.Inputs[9]))
	} else {
		dummy, err := d.StorageTemp(make([]byte, 16))
		if err != nil {
			return err
		}
		defer dummy.Release()
		tw = rdp(dummy)
	}
	params, err := d.Uniform(uint32(n), uint32(N), uint32(K), uint32(out.Dim(0)), uint32(topk), perPair, useW, 0)
	if err != nil {
		return err
	}
	defer params.Release()
	return run1D(d, "moe_gemm_nvfp4", []wgpudev.Binding{rd(raw(x)), rd(raw(codes)), rd(raw(scales)), rd(raw(global)),
		rd(raw(pairs)), rd(raw(experts)), tw, rw(raw(out)), uni(params)}, n)
}
