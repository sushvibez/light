package models

import (
	"fmt"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// HiddenStatesQwen3VLPreNorm is HiddenStatesQwen3VL whose last layer's
// states are taken before the final norm (Qwen-Image 2.1).
func (m *Llama) HiddenStatesQwen3VLPreNorm(tokens, image *tensor.Tensor, deep []*tensor.Tensor, pos [3][]int64, layer int) (*tensor.Tensor, error) {
	m.noFinalNorm = true
	defer func() { m.noFinalNorm = false }()
	return m.HiddenStatesQwen3VL(tokens, image, deep, pos, layer)
}

// HiddenStatesQwen3VL is HiddenStates (one layer, no padding) for a
// Qwen3-VL prompt with images, as MiniMax-H3 reads its conditioner
// (Qwen3VLModel's hidden_states[layer]): the image placeholder tokens take
// the tower's merged rows, deepstack feature i is added at those rows
// after decoder layer i, and RoPE is interleaved MRoPE on pos
// (Qwen35RopeIndex). image / deep nil: a text prompt with explicit
// positions. Works with streamed and truncated encoders
// (CausalLMOptions); the final norm applies only to the checkpoint's last
// layer.
func (m *Llama) HiddenStatesQwen3VL(tokens, image *tensor.Tensor, deep []*tensor.Tensor, pos [3][]int64, layer int) (*tensor.Tensor, error) {
	if !m.IsQwen3VL() {
		return nil, fmt.Errorf("Llama.HiddenStatesQwen3VL: not a Qwen3-VL model")
	}
	if tokens.Rank() != 2 || tokens.Dim(0) != 1 || tokens.DType() != dtype.I64 {
		return nil, fmt.Errorf("Llama.HiddenStatesQwen3VL: tokens must be (1, T) I64, got %v %v", tokens.Shape(), tokens.DType())
	}
	T := tokens.Dim(1)
	if len(pos[0]) != T || len(pos[1]) != T || len(pos[2]) != T {
		return nil, fmt.Errorf("Llama.HiddenStatesQwen3VL: %d positions for %d tokens", len(pos[0]), T)
	}
	if layer < 1 || layer > m.keptLayers() {
		return nil, fmt.Errorf("Llama.HiddenStatesQwen3VL: layer %d out of range (1..%d)", layer, m.keptLayers())
	}
	dev := tokens.Device()
	h, err := m.TokenEmb.Forward(tokens)
	if err != nil {
		return nil, err
	}
	var adds []*tensor.Tensor
	if image != nil || len(deep) > 0 {
		cpu, err := tokens.To(device.CPU())
		if err != nil {
			return nil, err
		}
		ids := tensor.MustSlice[int64](cpu)
		tok := m.Cfg.ImageTokenID
		if image != nil {
			if image.DType() != h.DType() {
				if image, err = ops.Cast(image, h.DType()); err != nil {
					return nil, err
				}
			}
			if h, err = scatterImage(h, ids, tok, image); err != nil {
				return nil, err
			}
		}
		zero, err := tensor.Zeros(h.DType(), []int{1, T, h.Dim(2)}, dev)
		if err != nil {
			return nil, err
		}
		for i, d := range deep {
			if d.DType() != h.DType() {
				if d, err = ops.Cast(d, h.DType()); err != nil {
					return nil, err
				}
			}
			a, err := scatterImage(zero, ids, tok, d)
			if err != nil {
				return nil, fmt.Errorf("deepstack %d: %w", i, err)
			}
			adds = append(adds, a)
		}
	}
	c, s, err := m.qwen3VLMRoPETables(pos, dev)
	if err != nil {
		return nil, err
	}
	if act := h.DType(); act != dtype.F32 {
		if c, err = ops.Cast(c, act); err != nil {
			return nil, err
		}
		if s, err = ops.Cast(s, act); err != nil {
			return nil, err
		}
	}
	m.mrope = &[2]*tensor.Tensor{c, s}
	defer func() { m.mrope = nil }()
	step := func(i int, blk *llamaBlock) error {
		if h, err = m.runBlock(blk, h, 1, T, 0, dev, nil, i); err != nil {
			return err
		}
		if i < len(adds) {
			if h, err = ops.Add(h, adds[i]); err != nil {
				return err
			}
		}
		if i+1 == m.fullLayers() && !m.noFinalNorm {
			if h, err = m.FinalNorm.Forward(h); err != nil {
				return err
			}
		}
		prefillGC(dev, T, i)
		return nil
	}
	if m.stream != nil {
		if err := m.stream.each(m, layer, step); err != nil {
			return nil, err
		}
		return h, nil
	}
	for i, blk := range m.Blocks[:layer] {
		if err := step(i, blk); err != nil {
			return nil, err
		}
	}
	return h, nil
}
