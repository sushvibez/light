//go:build darwin && arm64 && !nometal

package metal

import (
	"fmt"

	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/metaldev"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/shape"
)

// Op codes shared with elementwise.metal (and kernels/webgpu).
var binaryOp = map[string]uint32{"add": 0, "sub": 1, "mul": 2, "div": 3, "pow": 4, "maximum": 5, "minimum": 6}

var unaryOp = map[string]uint32{
	"relu": 0, "sigmoid": 1, "tanh": 2, "neg": 3, "exp": 4, "log": 5, "sqrt": 6,
	"gelu": 7, "silu": 8, "abs": 9, "sin": 10, "cos": 11, "tan": 12,
	"floor": 13, "ceil": 14, "round": 15, "softplus": 16, "gelu_erf": 17, "sqr": 21,
	"erf": 22, "recip": 23, "mish": 24, "hard_sigmoid": 25, "hard_swish": 26, "sign": 27,
}

// unaryParamOp are the ops taking p0 / p1 attributes.
var unaryParamOp = map[string]uint32{"clamp": 18, "affine": 19, "leaky_relu": 20, "elu": 28, "powf": 29}

func init() {
	for op, code := range binaryOp {
		registry.Register(key(op, dtype.F32), makeBinary(op, code))
	}
	for op, code := range unaryOp {
		registry.Register(key(op, dtype.F32), makeUnary(op, code, false))
	}
	for op, code := range unaryParamOp {
		registry.Register(key(op, dtype.F32), makeUnary(op, code, true))
	}
}

// makeBinary: a same-shape contiguous fast path, and a broadcast / strided
// path driven by a shape + strides table.
func makeBinary(op string, code uint32) registry.Kernel {
	return func(ctx *registry.Context) error {
		a, b, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Output
		n := out.NumElements()
		if n == 0 {
			return nil
		}
		if a.DType() != dtype.F32 || b.DType() != dtype.F32 {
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
			return run1D(d, "elementwise", "binary",
				[]metaldev.Arg{arg(a), arg(b), arg(out), words(code, uint32(n), 0, 0)}, n)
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
		return run1D(d, "elementwise", "binary_strided",
			[]metaldev.Arg{arg(a), arg(b), arg(out), meta, words(code, uint32(n), uint32(len(dims)), 0)}, n)
	}
}

func makeUnary(op string, code uint32, params bool) registry.Kernel {
	return func(ctx *registry.Context) error {
		a, out := ctx.Inputs[0], ctx.Output
		if !a.Shape().Equal(out.Shape()) {
			return fmt.Errorf("metal %s: shape mismatch %v vs %v", op, a.Shape(), out.Shape())
		}
		n := out.NumElements()
		if n == 0 {
			return nil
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
		return run1D(d, "elementwise", "unary",
			[]metaldev.Arg{arg(a), arg(out), words(code, uint32(n), f32w(p0), f32w(p1))}, n)
	}
}
