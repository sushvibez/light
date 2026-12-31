//go:build darwin && arm64 && !nometal

package metal

import (
	"fmt"

	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/metaldev"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/shape"
	"github.com/sushvibez/light/tensor"
)

// Layout and selection ops on raw elements (gather.metal): index_select,
// concat, pad, upsample_nearest and where for every dtype the CPU
// registers them for (one kernel per element width), and the comparisons.

func init() {
	// index_select: the CPU's typed and raw-row dtypes. Rows move as whole
	// units of 4 bytes when they can, else 2 or 1 (block-quantized rows are
	// raw bytes too).
	for _, dt := range []dtype.DType{
		dtype.F32, dtype.F64, dtype.I32, dtype.I64,
		dtype.F16, dtype.BF16, dtype.F8E4M3, dtype.U8, dtype.I8, dtype.U16, dtype.I16, dtype.U32, dtype.U64,
		dtype.Q4_0, dtype.Q4_1, dtype.Q5_0, dtype.Q5_1, dtype.Q8_0, dtype.Q8_1,
		dtype.Q2_K, dtype.Q3_K, dtype.Q4_K, dtype.Q5_K, dtype.Q6_K, dtype.Q8_K, dtype.FV5, dtype.FV5B,
	} {
		registry.Register(key("index_select", dt), indexSelect)
	}
	for _, dt := range []dtype.DType{
		dtype.F32, dtype.F64, dtype.F16, dtype.BF16, dtype.I8, dtype.U8, dtype.I16, dtype.U16,
		dtype.I32, dtype.U32, dtype.I64, dtype.U64,
	} {
		registry.Register(key("concat", dt), concat)
	}
	for _, dt := range []dtype.DType{dtype.F32, dtype.F64, dtype.F16, dtype.BF16, dtype.I32, dtype.I64, dtype.U8, dtype.I8} {
		registry.Register(key("pad", dt), pad)
		registry.Register(key("where", dt), where)
	}
	for _, dt := range []dtype.DType{dtype.F32, dtype.F64, dtype.F16, dtype.BF16} {
		registry.Register(key("upsample_nearest", dt), upsampleNearest)
	}
	for op, code := range compareOp {
		for dt := range cmpSuffix {
			registry.Register(key(op, dt), makeCompare(op, code))
		}
	}
	for op, code := range map[string]uint32{"logical_and": 6, "logical_or": 7, "logical_not": 8} {
		registry.Register(key(op, dtype.U8), makeCompare(op, code))
	}
}

var compareOp = map[string]uint32{"lt": 0, "le": 1, "gt": 2, "ge": 3, "eq": 4, "ne": 5}

// cmpSuffix names the comparison kernel per input dtype.
var cmpSuffix = map[dtype.DType]string{dtype.F32: "f32", dtype.F16: "f16", dtype.I32: "i32", dtype.I64: "i64", dtype.U8: "u8"}

// widthSuffix is the raw kernel suffix for elements of n bytes.
func widthSuffix(n int) (string, bool) {
	switch n {
	case 1:
		return "u8", true
	case 2:
		return "u16", true
	case 4:
		return "u32", true
	case 8:
		return "u64", true
	}
	return "", false
}

func indexSelect(ctx *registry.Context) error {
	src, idx, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Output
	var idx64 uint32
	switch idx.DType() {
	case dtype.I64:
		idx64 = 1
	case dtype.I32:
	default:
		return onCPU("index_select", ctx)
	}
	src, err := contig(src)
	if err != nil {
		return err
	}
	if idx, err = contig(idx); err != nil {
		return err
	}
	rowElems := 1
	for _, s := range src.Shape().Dims()[1:] {
		rowElems *= s
	}
	rowBytes := src.DType().ByteSize(rowElems)
	unit := 1
	for _, u := range []int{4, 2} {
		if rowBytes%u == 0 && arg(src).Off%uint64(u) == 0 && arg(out).Off%uint64(u) == 0 {
			unit = u
			break
		}
	}
	suf, _ := widthSuffix(unit)
	rowLen := rowBytes / unit
	n := idx.Dim(0) * rowLen
	if n == 0 {
		return nil
	}
	if err := checkU32("index_select", n, src.Dim(0), src.Dim(0)*rowLen); err != nil {
		return err
	}
	d, err := dev()
	if err != nil {
		return err
	}
	return run1D(d, "gather", "index_select_"+suf,
		[]metaldev.Arg{arg(src), arg(idx), arg(out), words(uint32(n), uint32(rowLen), uint32(src.Dim(0)), idx64)}, n)
}

// concat copies each input's (outer, len·inner) slab into its columns of
// the output, one dispatch per input.
func concat(ctx *registry.Context) error {
	axis := ctx.Attrs["axis"].(int)
	out := ctx.Output
	suf, ok := widthSuffix(out.DType().Size())
	if !ok {
		return onCPU("concat", ctx)
	}
	dims := out.Shape().Dims()
	outer, inner := 1, 1
	for i, s := range dims {
		if i < axis {
			outer *= s
		} else if i > axis {
			inner *= s
		}
	}
	dstRow := dims[axis] * inner
	if err := checkU32("concat", out.NumElements()); err != nil {
		return err
	}
	d, err := dev()
	if err != nil {
		return err
	}
	off := 0
	for _, src := range ctx.Inputs {
		srcRow := src.Dim(axis) * inner
		if srcRow == 0 || outer == 0 {
			continue
		}
		src, err := contig(src)
		if err != nil {
			return err
		}
		n := outer * srcRow
		if err := run1D(d, "gather", "slab_"+suf,
			[]metaldev.Arg{arg(src), arg(out), words(uint32(n), uint32(srcRow), uint32(dstRow), uint32(off))}, n); err != nil {
			return err
		}
		off += srcRow
	}
	return nil
}

func pad(ctx *registry.Context) error {
	x, out := ctx.Inputs[0], ctx.Output
	dim, _ := ctx.Attrs["dim"].(int)
	left, _ := ctx.Attrs["left"].(int)
	suf, ok := widthSuffix(out.DType().Size())
	if !ok {
		return onCPU("pad", ctx)
	}
	x, err := contig(x)
	if err != nil {
		return err
	}
	n := out.NumElements()
	if n == 0 {
		return nil
	}
	if err := checkU32("pad", n); err != nil {
		return err
	}
	inner := 1
	for _, s := range out.Shape().Dims()[dim+1:] {
		inner *= s
	}
	d, err := dev()
	if err != nil {
		return err
	}
	return run1D(d, "gather", "pad_"+suf, []metaldev.Arg{arg(x), arg(out),
		words(uint32(n), uint32(out.Dim(dim)), uint32(inner), uint32(left), uint32(x.Dim(dim)), 0, 0, 0)}, n)
}

func upsampleNearest(ctx *registry.Context) error {
	x, out := ctx.Inputs[0], ctx.Output
	scale, _ := ctx.Attrs["scale"].([2]int)
	suf, ok := widthSuffix(out.DType().Size())
	if !ok || x.Rank() != 4 || scale[0] <= 0 || scale[1] <= 0 {
		return onCPU("upsample_nearest", ctx)
	}
	x, err := contig(x)
	if err != nil {
		return err
	}
	n := out.NumElements()
	if n == 0 {
		return nil
	}
	if err := checkU32("upsample_nearest", n); err != nil {
		return err
	}
	d, err := dev()
	if err != nil {
		return err
	}
	return run1D(d, "gather", "upsample_nearest_"+suf, []metaldev.Arg{arg(x), arg(out),
		words(uint32(n), uint32(out.Dim(2)), uint32(out.Dim(3)), uint32(x.Dim(2)), uint32(x.Dim(3)),
			uint32(scale[0]), uint32(scale[1]), 0)}, n)
}

// broadcastMeta is the dims + per-input broadcast strides table.
func broadcastMeta(op string, out *tensor.Tensor, ins ...*tensor.Tensor) (metaldev.Arg, error) {
	tables := [][]int{out.Shape().Dims()}
	for _, x := range ins {
		s, err := shape.BroadcastStrides(x.Shape(), x.Strides(), out.Shape())
		if err != nil {
			return metaldev.Arg{}, fmt.Errorf("metal %s: %w", op, err)
		}
		tables = append(tables, s.Slice())
	}
	return ints(tables...)
}

func where(ctx *registry.Context) error {
	c, a, b, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Inputs[2], ctx.Output
	suf, ok := widthSuffix(out.DType().Size())
	if !ok || c.DType() != dtype.U8 || a.DType() != out.DType() || b.DType() != out.DType() || !out.IsContiguous() {
		return onCPUAs("where", out.DType(), ctx)
	}
	n := out.NumElements()
	if n == 0 {
		return nil
	}
	if err := checkU32("where", n); err != nil {
		return err
	}
	meta, err := broadcastMeta("where", out, c, a, b)
	if err != nil {
		return err
	}
	d, err := dev()
	if err != nil {
		return err
	}
	return run1D(d, "gather", "where_"+suf, []metaldev.Arg{arg(c), arg(a), arg(b), arg(out), meta,
		words(uint32(n), uint32(out.Rank()), 0, 0)}, n)
}

// makeCompare: out (U8) = op(a, b) with broadcasting; logical_not reads a
// alone (bound as both inputs).
func makeCompare(op string, code uint32) registry.Kernel {
	return func(ctx *registry.Context) error {
		a, out := ctx.Inputs[0], ctx.Output
		b := a
		if len(ctx.Inputs) > 1 && ctx.Inputs[1] != nil {
			b = ctx.Inputs[1]
		}
		suf, ok := cmpSuffix[a.DType()]
		if !ok || b.DType() != a.DType() || out.DType() != dtype.U8 || !out.IsContiguous() {
			return onCPU(op, ctx)
		}
		n := out.NumElements()
		if n == 0 {
			return nil
		}
		if err := checkU32(op, n); err != nil {
			return err
		}
		meta, err := broadcastMeta(op, out, a, b)
		if err != nil {
			return err
		}
		d, err := dev()
		if err != nil {
			return err
		}
		return run1D(d, "gather", "cmp_"+suf, []metaldev.Arg{arg(a), arg(b), arg(out), meta,
			words(code, uint32(n), uint32(out.Rank()), 0)}, n)
	}
}
