//go:build darwin && arm64 && !nometal

package metal

import (
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/metaldev"
	"github.com/sushvibez/light/internal/registry"
)

func init() {
	for _, dt := range []dtype.DType{dtype.F32, dtype.BF16, dtype.F16} {
		registry.Register(key("cast", dt), castLauncher)
	}
}

// castModes are cast.metal's modes; castx.metal takes F16 <-> BF16 and
// F32 / BF16 / F16 -> F8E4M3; other pairs run on the CPU in place.
var castModes = map[[2]dtype.DType]struct {
	fn   string
	mode uint32
}{
	{dtype.F32, dtype.BF16}: {"cast_narrow", 0},
	{dtype.BF16, dtype.F32}: {"cast_widen", 1},
	{dtype.F32, dtype.F16}:  {"cast_narrow", 2},
	{dtype.F16, dtype.F32}:  {"cast_widen", 3},
}

func castLauncher(ctx *registry.Context) error {
	a, out := ctx.Inputs[0], ctx.Output
	from, to := a.DType(), out.DType()
	n := a.NumElements()
	if n == 0 {
		return nil
	}
	d, err := dev()
	if err != nil {
		return err
	}
	a, err = contig(a)
	if err != nil {
		return err
	}
	if from == to {
		return copyBytes(d, out, a, from.ByteSize(n))
	}
	c, ok := castModes[[2]dtype.DType{from, to}]
	ci, co, okx := castxCodes(from, to)
	if !ok && (!okx || !out.IsContiguous()) {
		return onCPU("cast", ctx)
	}
	if err := checkU32("cast", n); err != nil {
		return err
	}
	if !ok {
		return castX(d, a, out, ci, co, n) // F16 <-> BF16, to F8E4M3
	}
	return run1D(d, "cast", c.fn, []metaldev.Arg{arg(a), arg(out), words(c.mode, uint32(n), 0, 0)}, n)
}
