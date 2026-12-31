//go:build !nowebgpu

package webgpu

import (
	"fmt"
	"math"
	"os"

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

// attnDispatchMAC and attnTiledDispatchMAC, when above zero, fix the
// multiply-adds of one attention dispatch (row-per-workgroup and tiled
// kernel); tests set them to force a split. At zero (the default) the
// dispatches are sized by measuring the device (attention_split.go).
var (
	attnDispatchMAC      = 0
	attnTiledDispatchMAC = 0
)

// attnOld reports whether LIGHT_WEBGPU_ATTN=old selects the row-per-
// workgroup kernel (flash_attn.wgsl) for every call, kept for comparison.
func attnOld() bool { return os.Getenv("LIGHT_WEBGPU_ATTN") == "old" }

// flashAttnWebGPU: ops.FlashAttention — q, k, v contiguous (BH, S, D),
// Attrs "scale", "causal". Head sizes up to 64 (multiples of 4) run the
// tiled kernel (attention_tiled.go), others one workgroup per query row.
func flashAttnWebGPU(ctx *registry.Context) error {
	q, k, v, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Inputs[2], ctx.Output
	scale := ctx.Attrs["scale"].(float64)
	causal := ctx.Attrs["causal"].(bool)
	BH, S, D := q.Dim(0), q.Dim(1), q.Dim(2)
	c := uint32(0)
	if causal {
		c = 1
	}
	if on, acc := approxF16Mode(); on && attnTiledOK(D) && !attnOld() {
		if d, err := dev(); err == nil && d.ShaderF16 {
			if err := checkKV("flash_attention", k, v); err != nil {
				return err
			}
			if q, err = contig(q); err != nil {
				return err
			}
			return runAttnF16(d, q, k, v, out, BH, S, D, c, float32(scale), acc) // opt-in approximate path
		}
	}
	if attnTiledOK(D) && !attnOld() {
		return runAttentionTiled(q, k, v, out, BH, S, D, c, float32(scale))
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

func checkKV(op string, k, v *tensor.Tensor) error {
	for _, t := range []*tensor.Tensor{k, v} {
		if !t.IsContiguous() || t.Offset() != 0 {
			return fmt.Errorf("webgpu %s: k / v must be contiguous", op)
		}
	}
	return nil
}

func runAttention(op string, q, k, v, out *tensor.Tensor, D, S, kvRows, nKeys, rows int, p1 [4]uint32, qi, qoff uint32, scale float32) error {
	if D > attnMaxD {
		return fmt.Errorf("webgpu %s: head size %d above %d", op, D, attnMaxD)
	}
	if rows == 0 || D == 0 {
		return nil
	}
	if err := checkKV(op, k, v); err != nil {
		return err
	}
	d, err := dev()
	if err != nil {
		return err
	}
	keys := nKeys
	if p1[0] == 1 { // causal: row i reads i + 1 keys, at most S
		keys = min(nKeys, S)
	}
	return attnRowSplit.run(d, attnDispatchMAC, rows, keys*D*2, func(first, n int) error {
		params, err := d.Uniform(uint32(D), uint32(S), uint32(kvRows), uint32(nKeys),
			p1[0], p1[1], p1[2], p1[3],
			qi, qoff, math.Float32bits(scale), uint32(first+n),
			uint32(first), 0, 0, 0)
		if err != nil {
			return err
		}
		defer params.Release()
		x, y := d.Rows(uint64(n))
		return d.Run("flash_attn", shader("flash_attn"), []wgpudev.Binding{rd(raw(q)), rd(raw(k)), rd(raw(v)), rw(raw(out)), uni(params)}, x, y, 1)
	})
}

// runAttentionTiled runs the tiled kernel over BH heads of S rows, in
// dispatches of whole query blocks (attnTiledSplit sizes them).
func runAttentionTiled(q, k, v, out *tensor.Tensor, BH, S, D int, causal uint32, scale float32) error {
	if BH == 0 || S == 0 {
		return nil
	}
	if err := checkKV("flash_attention", k, v); err != nil {
		return err
	}
	q, err := contig(q)
	if err != nil {
		return err
	}
	d, err := dev()
	if err != nil {
		return err
	}
	blocks := (S + attnBQ - 1) / attnBQ
	items := BH * blocks
	mac := attnBQ * S * D * 2
	name, src := attnTiledName(D), attnTiledSource(D)
	return attnTiledSplit.run(d, attnTiledDispatchMAC, items, mac, func(first, n int) error {
		params, err := d.Uniform(uint32(S), uint32(S), causal, math.Float32bits(scale),
			uint32(blocks), uint32(first), uint32(n), 0)
		if err != nil {
			return err
		}
		defer params.Release()
		x, y := d.Rows(uint64(n))
		return d.Run(name, src, []wgpudev.Binding{rd(raw(q)), rd(raw(k)), rd(raw(v)), rw(raw(out)), uni(params)}, x, y, 1)
	})
}
