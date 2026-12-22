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
	registry.Register(registry.Key{Op: "geglu", Dev: device.KindWebGPU, DType: dtype.F32}, gegluWebGPU)
	// F32 activations: the FP8 GEMV is matmul_w8's gemv8 (M ≤ 8).
	registry.Register(registry.Key{Op: "fp8_block_gemv", Dev: device.KindWebGPU, DType: dtype.F32}, matmulW8)
	for dt := range ggufFormats {
		registry.Register(registry.Key{Op: "moe_gemm_q", Dev: device.KindWebGPU, DType: dt}, moeGemmQWebGPU)
	}
}

// gegluWebGPU: ops.GeGLU, x (..., 2C) → (..., C) = hidden · GELU(gate),
// exact (erf) GELU as the composed path computes it.
func gegluWebGPU(ctx *registry.Context) error {
	a, out := ctx.Inputs[0], ctx.Output
	twoC := a.Dim(-1)
	if twoC%2 != 0 || out.Dim(-1) != twoC/2 {
		return fmt.Errorf("webgpu geglu: input %v, output %v", a.Shape(), out.Shape())
	}
	a, err := contig(a)
	if err != nil {
		return err
	}
	d, err := dev()
	if err != nil {
		return err
	}
	n := out.NumElements()
	if n == 0 {
		return nil
	}
	params, err := d.Uniform(uint32(n), uint32(twoC/2), 0, 0)
	if err != nil {
		return err
	}
	defer params.Release()
	return run1D(d, "geglu", []wgpudev.Binding{rd(raw(a)), rw(raw(out)), uni(params)}, n)
}

// moeGemmQWebGPU: ops.MoEGemmQ on WebGPU, moe_gemm's contract with GGUF
// expert weights (E, N, K) decoded in the shader (gguf_common).
func moeGemmQWebGPU(ctx *registry.Context) error {
	in, w, pairs, experts, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Inputs[2], ctx.Inputs[3], ctx.Output
	if in.DType() != dtype.F32 {
		return fmt.Errorf("webgpu moe_gemm_q: input %v, want F32", in.DType())
	}
	topk := ctx.Attrs["topk"].(int)
	perPair := uint32(0)
	if ctx.Attrs["row_per_pair"].(bool) {
		perPair = 1
	}
	N, K := w.Dim(1), w.Dim(2)
	n := pairs.Dim(0) * N
	if n == 0 {
		return nil
	}
	d, err := dev()
	if err != nil {
		return err
	}
	if in, err = contig(in); err != nil {
		return err
	}
	if w, err = contig(w); err != nil {
		return err
	}
	useW := uint32(0)
	var tw wgpudev.Binding
	if len(ctx.Inputs) > 6 && ctx.Inputs[6] != nil {
		useW, tw = 1, rd(raw(ctx.Inputs[6]))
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
	name, code := ggufShader(w.DType(), "moe_gemm_q")
	x, y := d.Grid1D(uint64(n), wgSize)
	return d.Run(name, code, []wgpudev.Binding{rd(raw(w)), rd(raw(in)), rd(raw(pairs)), rd(raw(experts)), tw, rw(raw(out)), uni(params)}, x, y, 1)
}
