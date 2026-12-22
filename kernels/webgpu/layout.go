//go:build !nowebgpu

package webgpu

import (
	"fmt"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/internal/wgpudev"
)

// Index-remapping copies (shaders/layout.wgsl): flip, roll, tril / triu and
// dropout. Inputs arrive contiguous from the ops wrappers.
func init() {
	reg := func(op string, k registry.Kernel) {
		registry.Register(registry.Key{Op: op, Dev: device.KindWebGPU, DType: dtype.F32}, k)
	}
	reg("flip", flipWGPU)
	reg("roll", rollWGPU)
	reg("tril", triangleWGPU(2))
	reg("triu", triangleWGPU(3))
	reg("dropout", dropoutWGPU)
}

// runLayout dispatches layout.wgsl: words fill p.a / p.b (word 1, the
// length, is set here); shp is the shader's i32 table.
func runLayout(ctx *registry.Context, shp []int, words ...uint32) error {
	in, out := ctx.Inputs[0], ctx.Output
	in, err := contig(in)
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
	w := make([]uint32, 8)
	copy(w, words)
	w[1] = uint32(n)
	params, err := d.Uniform(w...)
	if err != nil {
		return err
	}
	defer params.Release()
	if len(shp) == 0 {
		shp = []int{0}
	}
	table, err := d.StorageTemp(i32Bytes(shp))
	if err != nil {
		return err
	}
	defer table.Release()
	return run1D(d, "layout", []wgpudev.Binding{rd(raw(in)), rw(raw(out)), rdp(table), uni(params)}, n)
}

func flipWGPU(ctx *registry.Context) error {
	dims := ctx.Inputs[0].Shape().Dims()
	flags := make([]int, len(dims))
	for _, d := range ctx.Attrs["dims"].([]int) {
		flags[d] = 1
	}
	return runLayout(ctx, append(append([]int{}, dims...), flags...), 0, 0, uint32(len(dims)))
}

func rollWGPU(ctx *registry.Context) error {
	dims := ctx.Inputs[0].Shape().Dims()
	dim, shift := ctx.Attrs["dim"].(int), ctx.Attrs["shift"].(int)
	size, inner := dims[dim], 1
	for _, v := range dims[dim+1:] {
		inner *= v
	}
	if size == 0 || inner == 0 {
		return nil
	}
	shift = ((shift % size) + size) % size
	return runLayout(ctx, nil, 1, 0, uint32(size), uint32(inner), uint32(shift))
}

func triangleWGPU(mode uint32) registry.Kernel {
	return func(ctx *registry.Context) error {
		t := ctx.Inputs[0]
		if t.Rank() < 2 {
			return fmt.Errorf("webgpu tril/triu: rank %d", t.Rank())
		}
		k := ctx.Attrs["k"].(int)
		return runLayout(ctx, nil, mode, 0, uint32(t.Dim(-2)), uint32(t.Dim(-1)), uint32(int32(k)))
	}
}

// dropoutWGPU zeroes each element with probability p from a hash of its
// index and the call's seed (like the CUDA kernel, a different stream from
// the CPU's math/rand), scaling the rest by 1/(1-p).
func dropoutWGPU(ctx *registry.Context) error {
	p := ctx.Attrs["p"].(float64)
	scale := ctx.Attrs["scale"].(float64)
	seed, _ := ctx.Attrs["seed"].(uint64)
	return runLayout(ctx, nil, 4, 0, 0, 0, uint32(seed), uint32(seed>>32), f32bits(float32(p)), f32bits(float32(scale)))
}
