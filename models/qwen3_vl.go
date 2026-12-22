package models

import (
	"fmt"
	"math"
	"strings"

	"github.com/sushvibez/light/autograd"
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// Qwen3-VL (model_type qwen3_vl, Qwen3VLForConditionalGeneration): the
// Qwen3.5 vision tower with deepstack mergers (Qwen35Vision.ForwardDeepstack)
// in front of a Qwen3 dense decoder (a Llama with QK-norm) that rotates with
// interleaved MRoPE and adds each deepstack feature to its hidden states at
// the image positions after the matching early decoder layer. The prompt's
// position streams come from Qwen35RopeIndex (the same get_rope_index).

// IsQwen3VL reports whether the Llama was loaded from a Qwen3-VL checkpoint
// (MRoPE sections and an image token in its config).
func (m *Llama) IsQwen3VL() bool { return len(m.Cfg.MRoPESection) == 3 && m.Cfg.ImageTokenID != 0 }

// qwen3VLMRoPETables builds (T, HeadDim) cos / sin for three-stream
// positions: frequency j takes stream h when j % 3 == 1 and j <
// 3·section[1], w when j % 3 == 2 and j < 3·section[2], else t
// (Qwen3VLTextRotaryEmbedding), halves repeated for rotate_half.
func (m *Llama) qwen3VLMRoPETables(pos [3][]int64, dev device.Device) (*tensor.Tensor, *tensor.Tensor, error) {
	rot := m.Cfg.HeadDim
	nf := rot / 2
	sec := m.Cfg.MRoPESection
	T := len(pos[0])
	cs, sn := make([]float32, T*rot), make([]float32, T*rot)
	for j := range nf {
		inv := float32(1 / math.Pow(m.Cfg.RopeBase, float64(2*j)/float64(rot)))
		s := 0
		switch {
		case m.Cfg.MRoPEContiguous: // Qwen2.5-VL: t, then h, then w
			if j >= sec[0] {
				s = 1
			}
			if j >= sec[0]+sec[1] {
				s = 2
			}
		case j%3 == 1 && j < 3*sec[1]:
			s = 1
		case j%3 == 2 && j < 3*sec[2]:
			s = 2
		}
		for t := range T {
			a := float32(pos[s][t]) * inv
			c, si := float32(math.Cos(float64(a))), float32(math.Sin(float64(a)))
			cs[t*rot+j], cs[t*rot+nf+j] = c, c
			sn[t*rot+j], sn[t*rot+nf+j] = si, si
		}
	}
	c, err := tensor.New(cs, []int{T, rot}, dev)
	if err != nil {
		return nil, nil, err
	}
	s, err := tensor.New(sn, []int{T, rot}, dev)
	return c, s, err
}

// ForwardQwen3VL runs one sequence (1, T) of a Qwen3-VL decoder: the image
// placeholder tokens (Cfg.ImageTokenID) take, in order, the rows of image
// (the tower's merged tokens, (N, HiddenSize)); after decoder layer i <
// len(deep) the rows of deep[i] (N, HiddenSize) are added at the same
// positions; RoPE is interleaved MRoPE on pos (Qwen35RopeIndex, offset for a
// cache prefix). image and deep may be nil for a text continuation that
// still needs pos (decode after an image: every stream = cache length +
// delta). Returns F32 logits (1, T, V).
func (m *Llama) ForwardQwen3VL(tokens, image *tensor.Tensor, deep []*tensor.Tensor, pos [3][]int64, cache *KVCache) (*tensor.Tensor, error) {
	if !m.IsQwen3VL() {
		return nil, fmt.Errorf("Llama.ForwardQwen3VL: not a Qwen3-VL model (no mrope_section / image_token_id)")
	}
	if tokens.Rank() != 2 || tokens.Dim(0) != 1 {
		return nil, fmt.Errorf("Llama.ForwardQwen3VL: tokens must be (1, T), got %v", tokens.Shape())
	}
	T := tokens.Dim(1)
	if len(pos[0]) != T || len(pos[1]) != T || len(pos[2]) != T {
		return nil, fmt.Errorf("Llama.ForwardQwen3VL: %d positions for %d tokens", len(pos[0]), T)
	}
	if len(deep) > len(m.Blocks) {
		return nil, fmt.Errorf("Llama.ForwardQwen3VL: %d deepstack features for %d layers", len(deep), len(m.Blocks))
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
			if h, err = scatterImage(h, ids, tok, image); err != nil {
				return nil, err
			}
		}
		if len(deep) > 0 {
			zero, err := tensor.Zeros(h.DType(), []int{1, h.Dim(1), h.Dim(2)}, dev)
			if err != nil {
				return nil, err
			}
			for i, d := range deep {
				a, err := scatterImage(zero, ids, tok, d)
				if err != nil {
					return nil, fmt.Errorf("deepstack %d: %w", i, err)
				}
				adds = append(adds, a)
			}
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
	m.mrope, m.deepstack = &[2]*tensor.Tensor{c, s}, adds
	defer func() { m.mrope, m.deepstack = nil, nil }()
	return m.ForwardEmbeds(h, cache)
}

// loadQwen3VLMoE loads a qwen3_vl_moe checkpoint's decoder (Qwen3-VL-30B-A3B
// layout): a Llama with Qwen3-MoE layers whose fused experts are stored as
// gate_up_proj (E, H, 2I) and down_proj (E, I, H), transposed here to the
// (E, 2I, H) / (E, H, I) layout transformers 5 and nn.SparseMoE use.
// Expert streaming and 4-bit installs are not wired for this layout.
func loadQwen3VLMoE(repo string, dev device.Device, weightDT dtype.DType) (*Llama, error) {
	cfg, err := fetchLlamaConfig(repo)
	if err != nil {
		return nil, err
	}
	cfg.WeightDType, cfg.SkipInit = weightDT, true
	hf, err := loadSafetensorsAuto(repo)
	if err != nil {
		return nil, fmt.Errorf("loadQwen3VLMoE: %w", err)
	}
	H, I := cfg.HiddenSize, cfg.MoEIntermediateSize
	for k, t := range hf {
		var hub bool
		switch {
		case strings.HasSuffix(k, "mlp.experts.gate_up_proj"):
			hub = t.Rank() == 3 && t.Dim(1) == H && t.Dim(2) == 2*I
		case strings.HasSuffix(k, "mlp.experts.down_proj"):
			hub = t.Rank() == 3 && t.Dim(1) == I && t.Dim(2) == H
		default:
			continue
		}
		if !hub {
			continue
		}
		p, err := autograd.Permute(t, 0, 2, 1)
		if err != nil {
			return nil, err
		}
		if hf[k], err = p.Contiguous(); err != nil {
			return nil, err
		}
	}
	m, err := NewLlama(cfg, dev)
	if err != nil {
		return nil, err
	}
	if err := mapHFToLlama(m, hf); err != nil {
		return nil, fmt.Errorf("loadQwen3VLMoE: %w", err)
	}
	return m, nil
}
