package models

import (
	"fmt"
	"math"

	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// JeverationHidden runs an uncached, unpadded image-decision sequence.
// Prefix tokens remain causal; the final nDecision tokens see one another.
// DeltaNet layers retain their trained causal recurrence.
func (m *Qwen35) JeverationHidden(x *tensor.Tensor, nDecision int) (*tensor.Tensor, error) {
	if x == nil || x.Rank() != 3 || x.Dim(0) != 1 || x.Dim(2) != m.Cfg.HiddenSize || nDecision < 1 || nDecision > x.Dim(1) {
		return nil, fmt.Errorf("jeveration: expected unpadded (1,T,%d) embeddings and valid decision count", m.Cfg.HiddenSize)
	}
	t := x.Dim(1)
	data := make([]float32, t*t)
	pos := make([]int64, t)
	for i := range t {
		pos[i] = int64(i)
		for j := range t {
			if j > i && !(i >= t-nDecision && j >= t-nDecision) {
				data[i*t+j] = float32(math.Inf(-1))
			}
		}
	}
	mask, err := tensor.New(data, []int{t, t}, x.Device())
	if err != nil {
		return nil, err
	}
	if x.DType() != dtype.F32 { // scores use the activation dtype
		if mask, err = ops.Cast(mask, x.DType()); err != nil {
			return nil, err
		}
	}
	positions, err := tensor.New(pos, []int{t}, x.Device())
	if err != nil {
		return nil, err
	}
	for i, b := range m.Blocks {
		x, err = m.runBlockMasked(b, x, 1, t, 0, positions, x.Device(), nil, i, mask)
		if err != nil {
			return nil, fmt.Errorf("jeveration layer %d: %w", i, err)
		}
		prefillGC(x.Device(), t, i)
	}
	return m.FinalNorm.Forward(x)
}

// JeverationLinears exposes only the released adapter targets, without
// changing the backbone's base weights or merging low-rank matrices densely.
func (m *Qwen35) JeverationLinears() map[string]*nn.Linear {
	out := map[string]*nn.Linear{}
	for i, b := range m.Blocks {
		p := fmt.Sprintf("lm.layers.%d.", i)
		out[p+"mlp.gate_proj"] = b.Gate
		out[p+"mlp.up_proj"] = b.Up
		out[p+"mlp.down_proj"] = b.Down
		if b.linear {
			out[p+"linear_attn.in_proj_qkv"] = b.InQKV
			out[p+"linear_attn.in_proj_z"] = b.InZ
			out[p+"linear_attn.out_proj"] = b.OutProj
		} else {
			out[p+"self_attn.q_proj"] = b.QProj
			out[p+"self_attn.k_proj"] = b.KProj
			out[p+"self_attn.v_proj"] = b.VProj
			out[p+"self_attn.o_proj"] = b.OProj
		}
	}
	return out
}
