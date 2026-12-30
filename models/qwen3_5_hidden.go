package models

import (
	"fmt"

	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/tensor"
)

// HiddenAfter runs tokens (1, T) I64 causally through the first n decoder
// layers, without a cache, and returns their output (1, T, D) without the
// final norm: transformers' hidden_states[n] (hidden_states[-3] of a 32-layer
// model is n = 30). For pipelines that condition on a Qwen3.5 layer's
// states, e.g. PAN 2's text encoder.
func (m *Qwen35) HiddenAfter(tokens *tensor.Tensor, n int) (*tensor.Tensor, error) {
	if tokens.Rank() != 2 || tokens.Dim(0) != 1 || tokens.DType() != dtype.I64 {
		return nil, fmt.Errorf("Qwen35.HiddenAfter: tokens must be (1, T) I64, got %v %v", tokens.Shape(), tokens.DType())
	}
	if n < 1 || n > len(m.Blocks) {
		return nil, fmt.Errorf("Qwen35.HiddenAfter: %d layers of %d", n, len(m.Blocks))
	}
	if m.Cfg.Qwen4 != nil || m.Mixer != nil {
		return nil, fmt.Errorf("Qwen35.HiddenAfter: Qwen4 checkpoints are not supported")
	}
	T := tokens.Dim(1)
	dev := tokens.Device()
	h, err := m.TokenEmb.Forward(tokens)
	if err != nil {
		return nil, err
	}
	pos := make([]int64, T)
	for i := range pos {
		pos[i] = int64(i)
	}
	p, err := tensor.New(pos, []int{T}, dev)
	if err != nil {
		return nil, err
	}
	for i, blk := range m.Blocks[:n] {
		if h, err = m.runBlock(blk, h, 1, T, 0, p, dev, nil, i); err != nil {
			return nil, fmt.Errorf("layer %d: %w", i, err)
		}
		prefillGC(dev, T, i)
	}
	return h, nil
}

// HiddenFinal is HiddenAfter over every layer, then the final norm:
// transformers' last_hidden_state (MOSS-Image's text encoder output).
func (m *Qwen35) HiddenFinal(tokens *tensor.Tensor) (*tensor.Tensor, error) {
	if m.FinalNorm == nil {
		return nil, fmt.Errorf("Qwen35.HiddenFinal: no final norm")
	}
	h, err := m.HiddenAfter(tokens, len(m.Blocks))
	if err != nil {
		return nil, err
	}
	return m.FinalNorm.Forward(h)
}
