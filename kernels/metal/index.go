//go:build darwin && arm64 && !nometal

package metal

import (
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/metaldev"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/tensor"
)

// gather, scatter, scatter_add and index_add (index.metal) with I64
// indices, for the dtypes the CPU registers them for: the moves for every
// 2-, 4- and 8-byte one, the adds in F32, I32, BF16 and F16 (F64 / I64
// adds stay on the CPU). The scatters walk each column's source axis in
// order, so they match the CPU bit for bit, duplicate indices included.
// Out-of-range indices gather 0 or are skipped (the CPU reports them).

func init() {
	for _, dt := range []dtype.DType{dtype.F32, dtype.F64, dtype.I32, dtype.I64, dtype.BF16, dtype.F16} {
		registry.Register(key("gather", dt), gatherK)
		registry.Register(key("scatter", dt), makeScatter("scatter", false))
	}
	for _, dt := range []dtype.DType{dtype.F32, dtype.I32, dtype.BF16, dtype.F16} {
		registry.Register(key("scatter_add", dt), makeScatter("scatter_add", false))
		registry.Register(key("index_add", dt), makeScatter("index_add", true))
	}
}

// axisDims is (outer, axis, inner) of dims split at dim.
func axisDims(dims []int, dim int) (outer, axis, inner int) {
	outer, inner = 1, 1
	for i, s := range dims {
		switch {
		case i < dim:
			outer *= s
		case i > dim:
			inner *= s
		}
	}
	return outer, dims[dim], inner
}

// sameOffAxis reports whether a and b have one rank and equal dims off dim.
func sameOffAxis(a, b *tensor.Tensor, dim int) bool {
	if a.Rank() != b.Rank() || dim < 0 || dim >= a.Rank() {
		return false
	}
	for i := range a.Rank() {
		if i != dim && a.Dim(i) != b.Dim(i) {
			return false
		}
	}
	return true
}

// indexParams is IndexParams in index.metal.
func indexParams(n, outAxis, srcAxis, inner int, oneD bool, c uint32) metaldev.Arg {
	o := uint32(0)
	if oneD {
		o = 1
	}
	return words(uint32(n), uint32(outAxis), uint32(srcAxis), uint32(inner), o, c, 0, 0)
}

// gatherK: ops.Gather — Inputs src, indices (I64, the output's shape; the
// device path narrows src to it off dim), Attr "dim".
func gatherK(ctx *registry.Context) error {
	src, idx, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Output
	dim, _ := ctx.Attrs["dim"].(int)
	suf, ok := widthSuffix(src.DType().Size())
	if !ok || suf == "u8" || idx.DType() != dtype.I64 || out.DType() != src.DType() || !out.IsContiguous() ||
		!idx.Shape().Equal(out.Shape()) || !sameOffAxis(src, out, dim) {
		return onCPU("gather", ctx)
	}
	ts, err := contigAll(src, idx)
	if err != nil {
		return err
	}
	src, idx = ts[0], ts[1]
	n := out.NumElements()
	if n == 0 {
		return nil
	}
	_, outAxis, inner := axisDims(out.Shape().Dims(), dim)
	if err := checkU32("gather", n, src.NumElements()); err != nil {
		return err
	}
	d, err := dev()
	if err != nil {
		return err
	}
	return run1D(d, "index", "gather_"+suf, []metaldev.Arg{arg(src), arg(idx), arg(out),
		indexParams(n, outAxis, src.Dim(dim), inner, false, 0)}, n)
}

// makeScatter: ops.Scatter / ScatterAdd / IndexAdd — Inputs src, indices
// (I64: src's shape, or 1-D of src.Dim(dim) for index_add), Output a copy
// of base (updated in place), Attr "dim".
func makeScatter(op string, oneD bool) registry.Kernel {
	return func(ctx *registry.Context) error {
		src, idx, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Output
		dim, _ := ctx.Attrs["dim"].(int)
		dt := src.DType()
		if idx.DType() != dtype.I64 || out.DType() != dt || !out.IsContiguous() || !sameOffAxis(src, out, dim) {
			return onCPU(op, ctx)
		}
		if oneD && (idx.Rank() != 1 || idx.Dim(0) != src.Dim(dim)) || !oneD && !idx.Shape().Equal(src.Shape()) {
			return onCPU(op, ctx)
		}
		var fn string
		var c uint32
		if op == "scatter" {
			suf, ok := widthSuffix(dt.Size())
			if !ok || suf == "u8" {
				return onCPU(op, ctx)
			}
			fn = "scatter_" + suf
		} else {
			switch dt {
			case dtype.F32:
				fn = "scatter_add_f32"
			case dtype.I32:
				fn = "scatter_add_i32"
			case dtype.BF16, dtype.F16:
				fn = "scatter_add_h"
				c, _ = dcode(dt)
			default:
				return onCPU(op, ctx)
			}
		}
		ts, err := contigAll(src, idx)
		if err != nil {
			return err
		}
		src, idx = ts[0], ts[1]
		outer, srcAxis, inner := axisDims(src.Shape().Dims(), dim)
		n := outer * inner
		if n == 0 || srcAxis == 0 {
			return nil
		}
		if err := checkU32(op, n, out.NumElements(), src.NumElements()); err != nil {
			return err
		}
		d, err := dev()
		if err != nil {
			return err
		}
		return run1D(d, "index", fn, []metaldev.Arg{arg(src), arg(idx), arg(out),
			indexParams(n, out.Dim(dim), srcAxis, inner, oneD, c)}, n)
	}
}
