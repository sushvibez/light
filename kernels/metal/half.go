//go:build darwin && arm64 && !nometal

package metal

import (
	"fmt"

	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/metaldev"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/shape"
)

// BF16 / F16 activations: elementwise ops, RMSNorm / LayerNorm, RoPE,
// softmax and the row reductions (shaders ew16.metal, norm16.metal), each
// computed in F32 and rounded once to the tensor's dtype, as the CPU's
// 16-bit kernels do.

// halfTypes are the 16-bit activation dtypes.
var halfTypes = []dtype.DType{dtype.BF16, dtype.F16}

// dcode is a dtype's code in f16util.metal: 0 F32, 1 BF16, 2 F16.
func dcode(dt dtype.DType) (uint32, bool) {
	switch dt {
	case dtype.F32:
		return 0, true
	case dtype.BF16:
		return 1, true
	case dtype.F16:
		return 2, true
	}
	return 0, false
}

func init() {
	for _, dt := range halfTypes {
		c, _ := dcode(dt)
		for op, code := range binaryOp {
			registry.Register(key(op, dt), makeBinary16(op, code, dt, c))
		}
		for op, code := range unaryOp {
			registry.Register(key(op, dt), makeUnary16(op, code, false, dt, c))
		}
		for op, code := range unaryParamOp {
			registry.Register(key(op, dt), makeUnary16(op, code, true, dt, c))
		}
		registry.Register(key("rmsnorm", dt), rmsnorm16)
		registry.Register(key("layernorm", dt), layernorm16)
		for op, code := range reduceOp {
			registry.Register(key(op, dt), makeReduce(op, code))
		}
		registry.Register(key("softmax", dt), softmaxLauncher("softmax", 0))
		registry.Register(key("logsoftmax", dt), softmaxLauncher("logsoftmax", 1))
	}
	// ops.RoPE / RoPEWithInvFreq take BF16 (not F16).
	registry.Register(key("rope", dtype.BF16), ropeLauncher("rope", 0))
	registry.Register(key("rope_i", dtype.BF16), ropeLauncher("rope_i", 1))
	registry.Register(key("rope_scaled", dtype.BF16), ropeLauncher("rope_scaled", 0))
}

// same reports whether every tensor has dtype dt.
func same(dt dtype.DType, ts ...interface{ DType() dtype.DType }) bool {
	for _, t := range ts {
		if t.DType() != dt {
			return false
		}
	}
	return true
}

func makeBinary16(op string, code uint32, dt dtype.DType, c uint32) registry.Kernel {
	return func(ctx *registry.Context) error {
		a, b, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Output
		n := out.NumElements()
		if n == 0 {
			return nil
		}
		if !same(dt, a, b, out) || !out.IsContiguous() {
			return onCPU(op, ctx)
		}
		if err := checkU32(op, n); err != nil {
			return err
		}
		d, err := dev()
		if err != nil {
			return err
		}
		if a.Shape().Equal(out.Shape()) && b.Shape().Equal(out.Shape()) && a.IsContiguous() && b.IsContiguous() {
			return run1D(d, "ew16", "binary16",
				[]metaldev.Arg{arg(a), arg(b), arg(out), words(code, uint32(n), 0, 0, c, 0, 0, 0)}, n)
		}
		aStr, err := shape.BroadcastStrides(a.Shape(), a.Strides(), out.Shape())
		if err != nil {
			return fmt.Errorf("metal %s: %w", op, err)
		}
		bStr, err := shape.BroadcastStrides(b.Shape(), b.Strides(), out.Shape())
		if err != nil {
			return fmt.Errorf("metal %s: %w", op, err)
		}
		dims := out.Shape().Dims()
		meta, err := ints(dims, aStr.Slice(), bStr.Slice())
		if err != nil {
			return err
		}
		return run1D(d, "ew16", "binary16_strided",
			[]metaldev.Arg{arg(a), arg(b), arg(out), meta, words(code, uint32(n), uint32(len(dims)), c)}, n)
	}
}

func makeUnary16(op string, code uint32, params bool, dt dtype.DType, c uint32) registry.Kernel {
	return func(ctx *registry.Context) error {
		a, out := ctx.Inputs[0], ctx.Output
		if !a.Shape().Equal(out.Shape()) {
			return fmt.Errorf("metal %s: shape mismatch %v vs %v", op, a.Shape(), out.Shape())
		}
		n := out.NumElements()
		if n == 0 {
			return nil
		}
		if !same(dt, a, out) || !out.IsContiguous() {
			return onCPU(op, ctx)
		}
		if err := checkU32(op, n); err != nil {
			return err
		}
		var p0, p1 float32
		if params {
			v0, _ := ctx.Attrs["p0"].(float64)
			v1, _ := ctx.Attrs["p1"].(float64)
			p0, p1 = float32(v0), float32(v1)
		}
		a, err := contig(a)
		if err != nil {
			return err
		}
		d, err := dev()
		if err != nil {
			return err
		}
		return run1D(d, "ew16", "unary16",
			[]metaldev.Arg{arg(a), arg(out), words(code, uint32(n), f32w(p0), f32w(p1), c, 0, 0, 0)}, n)
	}
}

// norm16Params is Norm16Params in norm16.metal.
func norm16Params(cols, rows int, eps float64, c uint32) metaldev.Arg {
	return words(uint32(cols), uint32(rows), f32w(float32(eps)), c)
}

// rmsnorm16: x and weight of one 16-bit dtype (ops.RMSNorm requires it).
func rmsnorm16(ctx *registry.Context) error {
	eps, _ := ctx.Attrs["eps"].(float64)
	ts, err := contigAll(ctx.Inputs[0], ctx.Inputs[1])
	if err != nil {
		return err
	}
	x, w, out := ts[0], ts[1], ctx.Output
	c, ok := dcode(x.DType())
	if !ok || c == 0 || !same(x.DType(), w, out) {
		return onCPU("rmsnorm", ctx)
	}
	cols := x.Dim(-1)
	if cols == 0 || x.NumElements() == 0 {
		return nil
	}
	rows := x.NumElements() / cols
	if err := checkU32("rmsnorm", rows, cols); err != nil {
		return err
	}
	d, err := dev()
	if err != nil {
		return err
	}
	return runRows(d, "norm16", "rmsnorm16", []metaldev.Arg{arg(x), arg(w), arg(out), norm16Params(cols, rows, eps, c)}, rows)
}

func layernorm16(ctx *registry.Context) error {
	eps, _ := ctx.Attrs["eps"].(float64)
	ts, err := contigAll(ctx.Inputs[0], ctx.Inputs[1], ctx.Inputs[2])
	if err != nil {
		return err
	}
	x, g, b, out := ts[0], ts[1], ts[2], ctx.Output
	c, ok := dcode(x.DType())
	if !ok || c == 0 || !same(x.DType(), g, b, out) {
		return onCPU("layernorm", ctx)
	}
	cols := x.Dim(-1)
	if cols == 0 || x.NumElements() == 0 {
		return nil
	}
	rows := x.NumElements() / cols
	if err := checkU32("layernorm", rows, cols); err != nil {
		return err
	}
	d, err := dev()
	if err != nil {
		return err
	}
	return runRows(d, "norm16", "layernorm16", []metaldev.Arg{arg(x), arg(g), arg(b), arg(out), norm16Params(cols, rows, eps, c)}, rows)
}
