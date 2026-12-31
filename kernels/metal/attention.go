//go:build darwin && arm64 && !nometal

package metal

import (
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/metaldev"
	"github.com/sushvibez/light/internal/registry"
)

func init() {
	registry.Register(key("flash_attention", dtype.F32), flashAttnF32)
}

// attnMaxD is MAXD in attention.metal; attnThreads is AT.
const (
	attnMaxD    = 512
	attnThreads = 64
)

// flashAttnF32: ops.FlashAttention, q, k, v contiguous (BH, S, D), Attrs
// "scale" and "causal"; one threadgroup per query row.
func flashAttnF32(ctx *registry.Context) error {
	ts, err := contigAll(ctx.Inputs[0], ctx.Inputs[1], ctx.Inputs[2])
	if err != nil {
		return err
	}
	q, k, v, out := ts[0], ts[1], ts[2], ctx.Output
	scale, _ := ctx.Attrs["scale"].(float64)
	causal, _ := ctx.Attrs["causal"].(bool)
	BH, S, D := q.Dim(0), q.Dim(1), q.Dim(2)
	if D > attnMaxD || k.Dim(1) != S {
		return onCPU("flash_attention", ctx)
	}
	rows := BH * S
	if rows == 0 || D == 0 {
		return nil
	}
	if err := checkU32("flash_attention", rows*D); err != nil {
		return err
	}
	c := uint32(0)
	if causal {
		c = 1
	}
	d, err := dev()
	if err != nil {
		return err
	}
	return d.Run("attention", source("attention"), "flash_attn",
		[]metaldev.Arg{arg(q), arg(k), arg(v), arg(out),
			words(uint32(D), uint32(S), uint32(S), uint32(S), c, uint32(rows), f32w(float32(scale)), 0)},
		[3]int{rows, 1, 1}, [3]int{attnThreads, 1, 1})
}
