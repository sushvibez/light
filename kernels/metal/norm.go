//go:build darwin && arm64 && !nometal

package metal

import (
	"encoding/binary"
	"math"
	"sync"

	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/metaldev"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/tensor"
)

func init() {
	registry.Register(key("rmsnorm", dtype.F32), rmsnormF32)
	registry.Register(key("layernorm", dtype.F32), layernormF32)
	registry.Register(key("groupnorm", dtype.F32), groupnormF32)
	registry.Register(key("rope", dtype.F32), ropeLauncher("rope", 0))
	registry.Register(key("rope_i", dtype.F32), ropeLauncher("rope_i", 1))
	registry.Register(key("rope_scaled", dtype.F32), ropeLauncher("rope_scaled", 0))
}

// contigAll makes every tensor contiguous (on the device).
func contigAll(ts ...*tensor.Tensor) ([]*tensor.Tensor, error) {
	out := make([]*tensor.Tensor, len(ts))
	for i, t := range ts {
		c, err := contig(t)
		if err != nil {
			return nil, err
		}
		out[i] = c
	}
	return out, nil
}

// normParams is NormParams in norm.metal.
func normParams(cols, rows int, eps float64, aux, groups int) metaldev.Arg {
	return words(uint32(cols), uint32(rows), f32w(float32(eps)), uint32(aux), uint32(groups), 0, 0, 0)
}

func rmsnormF32(ctx *registry.Context) error {
	eps, _ := ctx.Attrs["eps"].(float64)
	ts, err := contigAll(ctx.Inputs[0], ctx.Inputs[1])
	if err != nil {
		return err
	}
	x, w, out := ts[0], ts[1], ctx.Output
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
	return runRows(d, "norm", "rmsnorm", []metaldev.Arg{arg(x), arg(w), arg(out), normParams(cols, rows, eps, 0, 0)}, rows)
}

func layernormF32(ctx *registry.Context) error {
	eps, _ := ctx.Attrs["eps"].(float64)
	ts, err := contigAll(ctx.Inputs[0], ctx.Inputs[1], ctx.Inputs[2])
	if err != nil {
		return err
	}
	x, g, b, out := ts[0], ts[1], ts[2], ctx.Output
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
	return runRows(d, "norm", "layernorm", []metaldev.Arg{arg(x), arg(g), arg(b), arg(out), normParams(cols, rows, eps, 0, 0)}, rows)
}

// groupnormF32: ops.GroupNorm on (N, C, H, W).
func groupnormF32(ctx *registry.Context) error {
	G, _ := ctx.Attrs["groups"].(int)
	eps, _ := ctx.Attrs["eps"].(float64)
	ts, err := contigAll(ctx.Inputs[0], ctx.Inputs[1], ctx.Inputs[2])
	if err != nil {
		return err
	}
	x, g, b, out := ts[0], ts[1], ts[2], ctx.Output
	if x.Rank() != 4 || G <= 0 || x.Dim(1)%G != 0 {
		return onCPU("groupnorm", ctx)
	}
	N, C, HW := x.Dim(0), x.Dim(1), x.Dim(2)*x.Dim(3)
	if N*C*HW == 0 {
		return nil
	}
	M := (C / G) * HW
	if err := checkU32("groupnorm", M, N*G); err != nil {
		return err
	}
	d, err := dev()
	if err != nil {
		return err
	}
	return runRows(d, "norm", "groupnorm", []metaldev.Arg{arg(x), arg(g), arg(b), arg(out), normParams(M, N*G, eps, HW, G)}, N*G)
}

// invFreqCache holds base^(-2i/headDim) per (base, headDim), computed in
// f64 like the CPU kernel and uploaded once.
var invFreqCache = struct {
	sync.Mutex
	m map[[2]float64]*tensor.Tensor
}{m: map[[2]float64]*tensor.Tensor{}}

func invFreq(dev *tensor.Tensor, base float64, headDim int) (*tensor.Tensor, error) {
	k := [2]float64{base, float64(headDim)}
	invFreqCache.Lock()
	defer invFreqCache.Unlock()
	if t, ok := invFreqCache.m[k]; ok {
		return t, nil
	}
	data := make([]byte, 4*(headDim/2))
	for i := range headDim / 2 {
		binary.LittleEndian.PutUint32(data[4*i:], math.Float32bits(float32(math.Pow(base, -float64(2*i)/float64(headDim)))))
	}
	t, err := tensor.FromBytes(data, dtype.F32, []int{headDim / 2}, dev.Device())
	if err != nil {
		return nil, err
	}
	invFreqCache.m[k] = t
	return t, nil
}

// ropeLauncher launches rope (mode 0, rotate-half), rope_i (mode 1,
// interleaved) and rope_scaled (mode 0, the caller's inverse frequencies
// as a third input) on F32 (rope.metal) or BF16 / F16 x (rope16 in
// norm16.metal). Positions are I64, one per sequence index.
func ropeLauncher(op string, mode uint32) registry.Kernel {
	return func(ctx *registry.Context) error {
		ts, err := contigAll(ctx.Inputs[0], ctx.Inputs[1])
		if err != nil {
			return err
		}
		x, pos, out := ts[0], ts[1], ctx.Output
		if x.NumElements() == 0 {
			return nil
		}
		c, ok := dcode(x.DType())
		if !ok || pos.DType() != dtype.I64 || pos.Device().Kind() != x.Device().Kind() || out.DType() != x.DType() {
			return onCPU(op, ctx)
		}
		hd, seq := x.Dim(-1), x.Dim(-2)
		var invf *tensor.Tensor
		if len(ctx.Inputs) > 2 {
			if invf, err = contig(ctx.Inputs[2]); err != nil {
				return err
			}
			if invf.Device().Kind() != x.Device().Kind() {
				if invf, err = invf.To(x.Device()); err != nil {
					return err
				}
			}
		} else {
			base, _ := ctx.Attrs["base"].(float64)
			if invf, err = invFreq(x, base, hd); err != nil {
				return err
			}
		}
		rows := x.NumElements() / hd
		if err := checkU32(op, rows*hd); err != nil {
			return err
		}
		d, err := dev()
		if err != nil {
			return err
		}
		if c != 0 {
			return run1D(d, "norm16", "rope16", []metaldev.Arg{arg(x), arg(pos), arg(invf), arg(out),
				words(uint32(hd), uint32(seq), uint32(rows), mode, c, 0, 0, 0)}, rows*hd/2)
		}
		return run1D(d, "rope", "rope", []metaldev.Arg{arg(x), arg(pos), arg(invf), arg(out),
			words(uint32(hd), uint32(seq), uint32(rows), mode)}, rows*hd/2)
	}
}
