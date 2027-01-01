//go:build darwin && arm64 && !nometal

package metal

import (
	"fmt"

	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/metaldev"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/tensor"
)

// castx.metal: the F16 <-> BF16 casts and F32 / BF16 / F16 -> F8E4M3 (the
// pairs cast.metal lacks), bit for bit the CPU's conversions, and the FP8
// activation quantisation of ops.QuantAct.

func init() {
	for _, dt := range []dtype.DType{dtype.F32, dtype.BF16} {
		registry.Register(key("quant_act_f8", dt), quantActF8)
	}
}

// castxCode is a dtype's code in castx.metal: dcode's, and 3 for F8E4M3.
func castxCode(dt dtype.DType) (uint32, bool) {
	if dt == dtype.F8E4M3 {
		return 3, true
	}
	return dcode(dt)
}

// castxCodes reports whether cast_x converts from to to.
func castxCodes(from, to dtype.DType) (ci, co uint32, ok bool) {
	ci, ok1 := castxCode(from)
	co, ok2 := castxCode(to)
	return ci, co, ok1 && ok2 && ci != co
}

// castX runs cast_x over n elements of the contiguous a into out.
func castX(d *metaldev.Device, a, out *tensor.Tensor, ci, co uint32, n int) error {
	return run1D(d, "castx", "cast_x", []metaldev.Arg{arg(a), arg(out), words(uint32(n), ci, co, 0)}, n)
}

// qaParts bounds qa_amax's threadgroups (the partial maxima qa_scale reads).
const qaParts = 256

// quantActF8: ops.QuantAct.Set for FP8, as the CPU's quantActF8CPU.
//
//	Inputs: x F32 or BF16 (contiguous), scale F32 (1), written: max|x| / 448
//	        (1 when x is all zeros)
//	Output: F8E4M3 codes of x / scale, its first x.NumElements() written
func quantActF8(ctx *registry.Context) error {
	x, s, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Output
	c, ok := dcode(x.DType())
	if !ok || c == 2 || s.DType() != dtype.F32 || out.DType() != dtype.F8E4M3 || !x.IsContiguous() || !out.IsContiguous() {
		return onCPU("quant_act_f8", ctx)
	}
	n := x.NumElements()
	if n == 0 || s.NumElements() < 1 || out.NumElements() < n {
		return fmt.Errorf("metal quant_act_f8: %d values, scale %v, codes %v", n, s.Shape(), out.Shape())
	}
	if err := checkU32("quant_act_f8", n); err != nil {
		return err
	}
	parts := min(ceilDiv(n, wg*16), qaParts)
	part, err := tensor.Empty(dtype.F32, []int{parts}, x.Device())
	if err != nil {
		return err
	}
	d, err := dev()
	if err != nil {
		return err
	}
	p := words(uint32(n), c, uint32(parts), f32w(float32(1.0/448)))
	if err := d.Run("castx", source("castx"), "qa_amax", []metaldev.Arg{arg(x), arg(part), p},
		[3]int{parts, 1, 1}, [3]int{wg, 1, 1}); err != nil {
		return err
	}
	if err := d.Run("castx", source("castx"), "qa_scale", []metaldev.Arg{arg(part), arg(s), p},
		[3]int{1, 1, 1}, [3]int{wg, 1, 1}); err != nil {
		return err
	}
	return run1D(d, "castx", "qa_codes", []metaldev.Arg{arg(x), arg(s), arg(out), p}, n)
}
