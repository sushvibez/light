//go:build darwin && arm64 && !nometal

package metal

import (
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/metaldev"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/tensor"
)

var reduceOp = map[string]uint32{"sum": 0, "mean": 1, "max": 2, "min": 3, "prod": 4}

func init() {
	for op, code := range reduceOp {
		registry.Register(key(op, dtype.F32), makeReduce(op, code))
	}
	registry.Register(key("softmax", dtype.F32), softmaxLauncher("softmax", 0))
	registry.Register(key("logsoftmax", dtype.F32), softmaxLauncher("logsoftmax", 1))
}

// makeReduce reduces the trailing axes with the row kernel; other axes are
// first permuted to the end and made contiguous (the output ops allocates
// keeps the other axes in order, which is that permutation's row order).
func makeReduce(op string, code uint32) registry.Kernel {
	return func(ctx *registry.Context) error {
		a, out := ctx.Inputs[0], ctx.Output
		axes, _ := ctx.Attrs["axes"].([]int)
		rank := a.Rank()
		var err error
		if !isTrailing(axes, rank) {
			perm, newAxes := permuteForReduce(rank, axes)
			pT, err := a.Permute(perm...)
			if err != nil {
				return err
			}
			if a, err = pT.Contiguous(); err != nil {
				return err
			}
			axes = newAxes
		} else if a, err = contig(a); err != nil {
			return err
		}
		dims := a.Shape().Dims()
		cols := 1
		for _, ax := range axes {
			if ax < 0 {
				ax += rank
			}
			cols *= dims[ax]
		}
		total := a.NumElements()
		if total == 0 || cols == 0 {
			return onCPU(op, ctx) // empty reductions: the CPU's identities
		}
		rows := total / cols
		if err := checkU32(op, rows, cols); err != nil {
			return err
		}
		d, err := dev()
		if err != nil {
			return err
		}
		if c, ok := dcode(a.DType()); ok && c != 0 && out.DType() == a.DType() && out.IsContiguous() {
			return runRows(d, "norm16", "rowreduce16",
				[]metaldev.Arg{arg(a), arg(out), words(code, uint32(rows), uint32(cols), c)}, rows)
		}
		if a.DType() != dtype.F32 || out.DType() != dtype.F32 {
			return onCPU(op, ctx)
		}
		return runRows(d, "reduce", "rowreduce",
			[]metaldev.Arg{arg(a), arg(out), words(code, uint32(rows), uint32(cols), 0)}, rows)
	}
}

// isTrailing reports whether axes is exactly the trailing len(axes) axes.
func isTrailing(axes []int, rank int) bool {
	if len(axes) == 0 {
		return rank == 0
	}
	seen := make(map[int]bool, len(axes))
	for _, ax := range axes {
		if ax < 0 {
			ax += rank
		}
		seen[ax] = true
	}
	for i := rank - len(seen); i < rank; i++ {
		if !seen[i] {
			return false
		}
	}
	return true
}

// permuteForReduce moves the reduced axes last, the others keeping order.
func permuteForReduce(rank int, axes []int) (perm, newAxes []int) {
	axSet := make(map[int]bool, len(axes))
	for _, ax := range axes {
		if ax < 0 {
			ax += rank
		}
		axSet[ax] = true
	}
	for i := range rank {
		if !axSet[i] {
			perm = append(perm, i)
		}
	}
	for _, ax := range axes {
		if ax < 0 {
			ax += rank
		}
		perm = append(perm, ax)
	}
	start := rank - len(axes)
	newAxes = make([]int, len(axes))
	for i := range axes {
		newAxes[i] = start + i
	}
	return perm, newAxes
}

// softmaxLauncher runs the last-axis row kernel; any other axis is moved
// last, reduced, and moved back, all on the device.
func softmaxLauncher(op string, mode uint32) registry.Kernel {
	return func(ctx *registry.Context) error {
		a, out := ctx.Inputs[0], ctx.Output
		rank := a.Rank()
		axis := rank - 1
		if v, ok := ctx.Attrs["axis"].(int); ok {
			axis = v
		}
		if axis < 0 {
			axis += rank
		}
		if a.NumElements() == 0 {
			return nil
		}
		if axis == rank-1 {
			src, err := contig(a)
			if err != nil {
				return err
			}
			return rowSoftmax(src, out, mode)
		}
		perm := make([]int, 0, rank)
		for i := range rank {
			if i != axis {
				perm = append(perm, i)
			}
		}
		perm = append(perm, axis)
		pT, err := a.Permute(perm...)
		if err != nil {
			return err
		}
		pC, err := pT.Contiguous()
		if err != nil {
			return err
		}
		tmp, err := tensor.Empty(a.DType(), pC.Shape().Dims(), a.Device())
		if err != nil {
			return err
		}
		if err := rowSoftmax(pC, tmp, mode); err != nil {
			return err
		}
		inv := make([]int, rank)
		for i, p := range perm {
			inv[p] = i
		}
		back, err := tmp.Permute(inv...)
		if err != nil {
			return err
		}
		return copyStridedToContig(out, back)
	}
}

func rowSoftmax(src, out *tensor.Tensor, mode uint32) error {
	cols := src.Dim(-1)
	if cols == 0 {
		return nil
	}
	rows := src.NumElements() / cols
	if err := checkU32("softmax", rows, cols); err != nil {
		return err
	}
	d, err := dev()
	if err != nil {
		return err
	}
	if c, _ := dcode(src.DType()); c != 0 {
		return runRows(d, "norm16", "softmax16",
			[]metaldev.Arg{arg(src), arg(out), words(mode, uint32(rows), uint32(cols), c)}, rows)
	}
	return runRows(d, "reduce", "softmax",
		[]metaldev.Arg{arg(src), arg(out), words(mode, uint32(rows), uint32(cols), 0)}, rows)
}
