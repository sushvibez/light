//go:build darwin && arm64 && !nometal

package metal

import (
	"fmt"

	"github.com/sushvibez/light/internal/metaldev"
	"github.com/sushvibez/light/internal/registry"
)

func init() {
	for _, dt := range halfTypes {
		registry.Register(key("flash_attention_bf16", dt), flashAttn16)
	}
}

// flashAttn16: flash_attention_bf16 (ops.FlashAttentionBF16, BF16SeqMajor,
// BF16Prior, F16SeqMajor, WanAttentionBF16) on attn16.metal: f32 scores,
// softmax and sums over the widened inputs, one rounding to the output's
// dtype (F32 for BF16 in, F16 for F16 in, as the callers allocate it).
// Any head dim up to attnMaxD, not only CUDA's 64 / 128 / 256.
//
//	Inputs: q, k, v of one 16-bit dtype: (BH, S, D) and (BH, Sk, D), or
//	        with "seq_major" (B, S, H, D) and (B, Sk, H, D)
//	Output: q's shape, F32 / BF16 / F16
//	Attrs:  "scale" float64, "causal" bool, "seq_major" bool, "prior" int
//	        (causal: keys cached in front of the queries, Sk = prior + S)
func flashAttn16(ctx *registry.Context) error {
	ts, err := contigAll(ctx.Inputs[0], ctx.Inputs[1], ctx.Inputs[2])
	if err != nil {
		return err
	}
	q, k, v, out := ts[0], ts[1], ts[2], ctx.Output
	c, ok := dcode(q.DType())
	oc, ok2 := dcode(out.DType())
	if !ok || !ok2 || c == 0 || !same(q.DType(), k, v) || !out.IsContiguous() {
		return fmt.Errorf("metal flash_attention_bf16: want BF16 / F16 q, k, v and an F32 / BF16 / F16 output, got %v, %v, %v -> %v",
			q.DType(), k.DType(), v.DType(), out.DType())
	}
	scale, _ := ctx.Attrs["scale"].(float64)
	causal, _ := ctx.Attrs["causal"].(bool)
	seqMajor, _ := ctx.Attrs["seq_major"].(bool)
	prior, _ := ctx.Attrs["prior"].(int)
	var BH, S, Sk, H, D int
	if seqMajor {
		if q.Rank() != 4 || k.Rank() != 4 || k.Dim(0) != q.Dim(0) || k.Dim(2) != q.Dim(2) || k.Dim(3) != q.Dim(3) {
			return fmt.Errorf("metal flash_attention_bf16: seq-major q %v, k %v", q.Shape(), k.Shape())
		}
		S, H, D, Sk = q.Dim(1), q.Dim(2), q.Dim(3), k.Dim(1)
		BH = q.Dim(0) * H
	} else {
		if q.Rank() != 3 || k.Rank() != 3 || k.Dim(0) != q.Dim(0) || k.Dim(2) != q.Dim(2) {
			return fmt.Errorf("metal flash_attention_bf16: head-major q %v, k %v", q.Shape(), k.Shape())
		}
		BH, S, D, Sk, H = q.Dim(0), q.Dim(1), q.Dim(2), k.Dim(1), 1
	}
	if !v.Shape().Equal(k.Shape()) || !out.Shape().Equal(q.Shape()) {
		return fmt.Errorf("metal flash_attention_bf16: v %v for k %v, out %v for q %v", v.Shape(), k.Shape(), out.Shape(), q.Shape())
	}
	if D > attnMaxD {
		return fmt.Errorf("metal flash_attention_bf16: head dim %d exceeds %d", D, attnMaxD)
	}
	if prior < 0 || (prior > 0 && !causal) {
		return fmt.Errorf("metal flash_attention_bf16: prior %d wants causal attention", prior)
	}
	rows := BH * S
	if rows == 0 || D == 0 {
		return nil
	}
	if err := checkU32("flash_attention_bf16", rows*D, BH*Sk*D, prior+S); err != nil {
		return err
	}
	cz := uint32(0)
	if causal {
		cz = 1
	}
	sm := uint32(0)
	if seqMajor {
		sm = 1
	}
	d, err := dev()
	if err != nil {
		return err
	}
	return d.Run("attn16", source("attn16"), "flash_attn16",
		[]metaldev.Arg{arg(q), arg(k), arg(v), arg(out),
			words(uint32(D), uint32(S), uint32(Sk), uint32(H), sm, cz, uint32(prior), uint32(rows),
				f32w(float32(scale)), c, oc, 0)},
		[3]int{rows, 1, 1}, [3]int{attnThreads, 1, 1})
}
