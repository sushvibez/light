//go:build !nowebgpu

package webgpu

import (
	"fmt"
	"math"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/internal/wgpudev"
	"github.com/sushvibez/light/tensor"
)

func init() {
	registry.Register(registry.Key{Op: "flash_attention", Dev: device.KindWebGPU, DType: dtype.F32}, flashAttnWebGPU)
	registry.Register(registry.Key{Op: "attn_decode", Dev: device.KindWebGPU, DType: dtype.F32}, attnDecodeWebGPU)
}

// attnMaxD is the head size the attention shader holds per workgroup.
const attnMaxD = 512

// flashAttnWebGPU: ops.FlashAttention — q, k, v contiguous (BH, S, D),
// Attrs "scale", "causal"; one workgroup per query row.
func flashAttnWebGPU(ctx *registry.Context) error {
	q, k, v, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Inputs[2], ctx.Output
	scale := ctx.Attrs["scale"].(float64)
	causal := ctx.Attrs["causal"].(bool)
	BH, S, D := q.Dim(0), q.Dim(1), q.Dim(2)
	c := uint32(0)
	if causal {
		c = 1
	}
	return runAttention("flash_attention", q, k, v, out, D, S, S, S, BH*S,
		[4]uint32{c, 1, uint32(S * D), 0}, uint32(D), 0, float32(scale))
}

// attnDecodeWebGPU: ops.AttnDecode — q (B, H, 1, D) with strides qb / qh and
// an element offset, rings k, v (B, H, Cap, D); attends slots [0, n).
func attnDecodeWebGPU(ctx *registry.Context) error {
	q, k, v, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Inputs[2], ctx.Output
	B, H, D, Cap := q.Dim(0), q.Dim(1), q.Dim(3), k.Dim(2)
	n, scale, qb, qh := ctx.Attrs["n"].(int), ctx.Attrs["scale"].(float32), ctx.Attrs["qb"].(int), ctx.Attrs["qh"].(int)
	return runAttention("attn_decode", q, k, v, out, D, 1, Cap, n, B*H,
		[4]uint32{0, uint32(H), uint32(qb), uint32(qh)}, 0, uint32(q.Offset()), scale)
}

func runAttention(op string, q, k, v, out *tensor.Tensor, D, S, kvRows, nKeys, rows int, p1 [4]uint32, qi, qoff uint32, scale float32) error {
	if D > attnMaxD {
		return fmt.Errorf("webgpu %s: head size %d above %d", op, D, attnMaxD)
	}
	if rows == 0 || D == 0 {
		return nil
	}
	for _, t := range []*tensor.Tensor{k, v} {
		if !t.IsContiguous() || t.Offset() != 0 {
			return fmt.Errorf("webgpu %s: k / v must be contiguous", op)
		}
	}
	d, err := dev()
	if err != nil {
		return err
	}
	params, err := d.Uniform(uint32(D), uint32(S), uint32(kvRows), uint32(nKeys),
		p1[0], p1[1], p1[2], p1[3],
		qi, qoff, math.Float32bits(scale), uint32(rows))
	if err != nil {
		return err
	}
	defer params.Release()
	return runRows(d, "flash_attn", []wgpudev.Binding{rd(raw(q)), rd(raw(k)), rd(raw(v)), rw(raw(out)), uni(params)}, rows)
}
