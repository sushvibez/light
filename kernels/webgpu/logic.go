//go:build !nowebgpu

package webgpu

import (
	"fmt"
	"math"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/internal/wgpudev"
	"github.com/sushvibez/light/shape"
	"github.com/sushvibez/light/tensor"
)

// U8 tensors live in 4-byte-padded buffers; WGSL has no u8, so these
// kernels read bytes out of u32 words and write U8 outputs one whole word
// (four elements) per invocation.

var compareOp = map[string]uint32{"lt": 0, "le": 1, "gt": 2, "ge": 3, "eq": 4, "ne": 5}

// cmpDType is the shaders' dtype code for raw-word inputs.
var cmpDType = map[dtype.DType]uint32{dtype.F32: 0, dtype.I32: 1, dtype.U32: 2, dtype.I64: 3, dtype.U8: 4}

func init() {
	reg := func(op string, dt dtype.DType, k registry.Kernel) {
		registry.Register(registry.Key{Op: op, Dev: device.KindWebGPU, DType: dt}, k)
	}
	for op, code := range compareOp {
		for dt := range cmpDType {
			reg(op, dt, makeCompare(op, code, cmpDType[dt]))
		}
	}
	reg("logical_and", dtype.U8, makeCompare("logical_and", 6, 4))
	reg("logical_or", dtype.U8, makeCompare("logical_or", 7, 4))
	reg("logical_not", dtype.U8, makeCompare("logical_not", 8, 4))
	for _, dt := range []dtype.DType{dtype.F32, dtype.I32, dtype.U32, dtype.I64} {
		reg("where", dt, whereKernel)
	}
	reg("all", dtype.U8, makeReduceBool(0))
	reg("any", dtype.U8, makeReduceBool(1))
	reg("l2norm", dtype.F32, makeReduceNorm(0))
	reg("lpnorm", dtype.F32, makeReduceNorm(1))
	for _, dt := range []dtype.DType{dtype.F32, dtype.I32, dtype.I64} {
		reg("argmax", dt, makeArgScan(0))
		reg("argmin", dt, makeArgScan(1))
		reg("cumsum", dt, makeArgScan(2))
		reg("cumprod", dt, makeArgScan(3))
	}
}

// makeCompare: out (U8) = op(a, b) with broadcasting; logical_not reads a
// alone (passed as both inputs).
func makeCompare(op string, code, dt uint32) registry.Kernel {
	return func(ctx *registry.Context) error {
		a, out := ctx.Inputs[0], ctx.Output
		b := a
		if len(ctx.Inputs) > 1 {
			b = ctx.Inputs[1]
		}
		n := out.NumElements()
		if n == 0 {
			return nil
		}
		if out.DType() != dtype.U8 || out.Offset() != 0 || !out.IsContiguous() {
			return fmt.Errorf("webgpu %s: want a fresh U8 output", op)
		}
		aStr, err := shape.BroadcastStrides(a.Shape(), a.Strides(), out.Shape())
		if err != nil {
			return fmt.Errorf("webgpu %s: %w", op, err)
		}
		bStr, err := shape.BroadcastStrides(b.Shape(), b.Strides(), out.Shape())
		if err != nil {
			return fmt.Errorf("webgpu %s: %w", op, err)
		}
		d, err := dev()
		if err != nil {
			return err
		}
		dims := out.Shape().Dims()
		meta, err := d.StorageTemp(i32Bytes(dims, aStr.Slice(), bStr.Slice(), []int{0}))
		if err != nil {
			return err
		}
		defer meta.Release()
		params, err := d.Uniform(code, uint32(n), uint32(len(dims)), dt)
		if err != nil {
			return err
		}
		defer params.Release()
		params2, err := d.Uniform(uint32(a.Offset()), uint32(b.Offset()), 0, 0)
		if err != nil {
			return err
		}
		defer params2.Release()
		return run1D(d, "compare", []wgpudev.Binding{
			rd(raw(a)), rd(raw(b)), rw(raw(out)), rdp(meta), uni(params), uni(params2),
		}, (n+3)/4)
	}
}

// whereKernel: out = cond ? a : b with broadcasting; cond is U8, a / b /
// out 4- or 8-byte elements.
func whereKernel(ctx *registry.Context) error {
	c, a, b, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Inputs[2], ctx.Output
	n := out.NumElements()
	if n == 0 {
		return nil
	}
	if out.Offset() != 0 || !out.IsContiguous() {
		return fmt.Errorf("webgpu where: want a fresh output")
	}
	width := out.DType().Size() / 4
	var strs [][]int
	for _, x := range []*tensor.Tensor{c, a, b} {
		s, err := shape.BroadcastStrides(x.Shape(), x.Strides(), out.Shape())
		if err != nil {
			return fmt.Errorf("webgpu where: %w", err)
		}
		strs = append(strs, s.Slice())
	}
	d, err := dev()
	if err != nil {
		return err
	}
	dims := out.Shape().Dims()
	meta, err := d.StorageTemp(i32Bytes(dims, strs[0], strs[1], strs[2], []int{0}))
	if err != nil {
		return err
	}
	defer meta.Release()
	params, err := d.Uniform(uint32(n), uint32(len(dims)), uint32(width), 0)
	if err != nil {
		return err
	}
	defer params.Release()
	params2, err := d.Uniform(uint32(c.Offset()), uint32(a.Offset()), uint32(b.Offset()), 0)
	if err != nil {
		return err
	}
	defer params2.Release()
	return run1D(d, "where", []wgpudev.Binding{
		rd(raw(c)), rd(raw(a)), rd(raw(b)), rw(raw(out)), rdp(meta), uni(params), uni(params2),
	}, n)
}

// reduceMeta splits a's dims and strides into the kept axes (in order: the
// output's element order) and the reduced axes.
func reduceMeta(a *tensor.Tensor, axes []int) (kept, keptStr, red, redStr []int, cols int) {
	rank := a.Rank()
	isRed := make([]bool, rank)
	for _, ax := range axes {
		if ax < 0 {
			ax += rank
		}
		isRed[ax] = true
	}
	dims, str := a.Shape().Dims(), a.Strides().Slice()
	cols = 1
	for i := range rank {
		if isRed[i] {
			red = append(red, dims[i])
			redStr = append(redStr, str[i])
			cols *= dims[i]
		} else {
			kept = append(kept, dims[i])
			keptStr = append(keptStr, str[i])
		}
	}
	return kept, keptStr, red, redStr, cols
}

func makeReduceBool(code uint32) registry.Kernel {
	return func(ctx *registry.Context) error {
		return reduceStrided(ctx, "reduce_bool", code, 0, true)
	}
}

func makeReduceNorm(code uint32) registry.Kernel {
	return func(ctx *registry.Context) error {
		p := 2.0
		if code == 1 {
			p, _ = ctx.Attrs["p"].(float64)
		}
		return reduceStrided(ctx, "reduce_norm", code, math.Float32bits(float32(p)), false)
	}
}

// reduceStrided runs a workgroup-per-output reduction over arbitrary axes
// of a strided input; packed: U8 output, one workgroup per output word.
func reduceStrided(ctx *registry.Context, name string, code, pbits uint32, packed bool) error {
	a, out := ctx.Inputs[0], ctx.Output
	axes, _ := ctx.Attrs["axes"].([]int)
	nOut := out.NumElements()
	if nOut == 0 {
		return nil
	}
	if out.Offset() != 0 || !out.IsContiguous() {
		return fmt.Errorf("webgpu %s: want a fresh output", name)
	}
	kept, keptStr, red, redStr, cols := reduceMeta(a, axes)
	d, err := dev()
	if err != nil {
		return err
	}
	meta, err := d.StorageTemp(i32Bytes(kept, keptStr, red, redStr, []int{0}))
	if err != nil {
		return err
	}
	defer meta.Release()
	params, err := d.Uniform(code, uint32(nOut), uint32(len(kept)), uint32(len(red)))
	if err != nil {
		return err
	}
	defer params.Release()
	params2, err := d.Uniform(uint32(cols), uint32(a.Offset()), pbits, 0)
	if err != nil {
		return err
	}
	defer params2.Release()
	groups := nOut
	if packed {
		groups = (nOut + 3) / 4
	}
	return runRows(d, name, []wgpudev.Binding{rd(raw(a)), rw(raw(out)), rdp(meta), uni(params), uni(params2)}, groups)
}

// makeArgScan: argmax / argmin (attrs "axes", one axis; I64 output) and
// cumsum / cumprod (attr "dim") over a contiguous input.
func makeArgScan(code uint32) registry.Kernel {
	return func(ctx *registry.Context) error {
		a, out := ctx.Inputs[0], ctx.Output
		if !a.IsContiguous() {
			var err error
			if a, err = a.Contiguous(); err != nil {
				return err
			}
		}
		if out.Offset() != 0 || !out.IsContiguous() {
			return fmt.Errorf("webgpu argscan: want a fresh output")
		}
		var ax int
		if code < 2 {
			axes, _ := ctx.Attrs["axes"].([]int)
			if len(axes) != 1 {
				return fmt.Errorf("webgpu argmax / argmin: want one axis, got %v", axes)
			}
			ax = axes[0]
		} else {
			ax, _ = ctx.Attrs["dim"].(int)
		}
		dims := a.Shape().Dims()
		if ax < 0 {
			ax += len(dims)
		}
		outer, inner := 1, 1
		for i, v := range dims {
			if i < ax {
				outer *= v
			} else if i > ax {
				inner *= v
			}
		}
		axis := dims[ax]
		n := outer * inner
		if n == 0 || axis == 0 {
			return nil
		}
		d, err := dev()
		if err != nil {
			return err
		}
		params, err := d.Uniform(code, uint32(n), uint32(axis), uint32(inner))
		if err != nil {
			return err
		}
		defer params.Release()
		params2, err := d.Uniform(cmpDType[a.DType()], uint32(a.Offset()), 0, 0)
		if err != nil {
			return err
		}
		defer params2.Release()
		return run1D(d, "argscan", []wgpudev.Binding{rd(raw(a)), rw(raw(out)), uni(params), uni(params2)}, n)
	}
}
