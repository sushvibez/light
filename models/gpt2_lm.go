package models

import (
	"fmt"
	"math"

	"github.com/sushvibez/light/autograd"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// GPT-2 as a CausalLM: the inference path the chat engine drives (model_type
// "gpt2" in LoadChatModelFromHF), with a KV cache. It runs on the same
// weights as GPT2.Forward (the autograd path the training examples use) and
// follows transformers' GPT2LMHeadModel: learned absolute positions, pre-norm
// LayerNorm blocks, one scaled-score attention (scale_attn_weights,
// scale_attn_by_inverse_layer_idx) and the configured activation.

func (m *GPT2) NumLayers() int     { return m.Cfg.NLayer }
func (m *GPT2) VocabSize() int     { return m.Cfg.VocabSize }
func (m *GPT2) MaxContext() int    { return m.Cfg.NPositions }
func (m *GPT2) SlidingWindow() int { return 0 }

var _ CausalLM = (*GPT2)(nil)

// gpt2Act maps activation_function to an op.
func gpt2Act(name string) (func(*tensor.Tensor) (*tensor.Tensor, error), error) {
	switch name {
	case "", "gelu_new", "gelu_pytorch_tanh", "gelu_fast":
		return ops.Gelu, nil // the tanh approximation
	case "gelu":
		return ops.GeluErf, nil
	case "relu":
		return ops.Relu, nil
	case "silu", "swish":
		return ops.SiLU, nil
	}
	return nil, fmt.Errorf("GPT-2: activation_function %q not supported", name)
}

// attnScale is the factor transformers' GPT2Attention multiplies the scores
// by in layer i.
func (cfg GPT2Config) attnScale(layer int) float32 {
	s := 1.0
	if !cfg.NoScaleAttn {
		s = math.Pow(float64(cfg.NEmbd/cfg.NHead), -0.5)
	}
	if cfg.ScaleByInverseLayerIdx {
		s /= float64(layer + 1)
	}
	return float32(s)
}

// ForwardWithCache runs tokens (B, T) I64 after cache.Len earlier positions
// and returns F32 logits (B, T, V). A nil cache is a stateless forward.
func (m *GPT2) ForwardWithCache(tokens *tensor.Tensor, cache *KVCache) (*tensor.Tensor, error) {
	if tokens.Rank() != 2 || tokens.DType() != dtype.I64 {
		return nil, fmt.Errorf("GPT2.ForwardWithCache: tokens must be (B, T) I64, got %v %v", tokens.Shape(), tokens.DType())
	}
	B, T := tokens.Dim(0), tokens.Dim(1)
	dev := tokens.Device()
	prior := 0
	if cache != nil {
		if len(cache.K) != m.Cfg.NLayer {
			return nil, fmt.Errorf("GPT2.ForwardWithCache: cache has %d layers, model %d", len(cache.K), m.Cfg.NLayer)
		}
		prior = cache.Len
	}
	if prior+T > m.Cfg.NPositions {
		return nil, fmt.Errorf("GPT2: sequence length %d > n_positions %d", prior+T, m.Cfg.NPositions)
	}
	act, err := gpt2Act(m.Cfg.Act)
	if err != nil {
		return nil, err
	}
	h, err := m.TokenEmb.Forward(tokens)
	if err != nil {
		return nil, err
	}
	posData := make([]int64, B*T)
	for b := range B {
		for i := range T {
			posData[b*T+i] = int64(prior + i)
		}
	}
	pos, err := tensor.New(posData, []int{B, T}, dev)
	if err != nil {
		return nil, err
	}
	ph, err := m.PosEmb.Forward(pos)
	if err != nil {
		return nil, err
	}
	if h, err = ops.Add(h, ph); err != nil {
		return nil, err
	}
	var mask *tensor.Tensor
	if T > 1 {
		if mask, err = causalMaskF32(T, prior, dev); err != nil {
			return nil, err
		}
	}
	for i, blk := range m.Blocks {
		if h, err = m.blockCached(blk, h, B, T, prior, mask, cache, i, act); err != nil {
			return nil, fmt.Errorf("GPT2 layer %d: %w", i, err)
		}
	}
	if cache != nil {
		cache.Len = prior + T
	}
	if h, err = m.FinalNorm.Forward(h); err != nil {
		return nil, err
	}
	return m.LMHead.Forward(h)
}

func (m *GPT2) blockCached(blk *gpt2Block, x *tensor.Tensor, B, T, prior int, mask *tensor.Tensor, cache *KVCache, layer int, act func(*tensor.Tensor) (*tensor.Tensor, error)) (*tensor.Tensor, error) {
	a, err := blk.Norm1.Forward(x)
	if err != nil {
		return nil, err
	}
	if a, err = m.attentionCached(blk, a, B, T, prior, mask, cache, layer); err != nil {
		return nil, err
	}
	if x, err = ops.Add(x, a); err != nil {
		return nil, err
	}
	f, err := blk.Norm2.Forward(x)
	if err != nil {
		return nil, err
	}
	if f, err = blk.FC1.Forward(f); err != nil {
		return nil, err
	}
	if f, err = act(f); err != nil {
		return nil, err
	}
	if f, err = blk.FC2.Forward(f); err != nil {
		return nil, err
	}
	return ops.Add(x, f)
}

func (m *GPT2) attentionCached(blk *gpt2Block, h *tensor.Tensor, B, T, prior int, mask *tensor.Tensor, cache *KVCache, layer int) (*tensor.Tensor, error) {
	NH := m.Cfg.NHead
	HD := m.Cfg.NEmbd / NH
	heads := func(x *tensor.Tensor, err error) (*tensor.Tensor, error) {
		if err != nil {
			return nil, err
		}
		if x, err = autograd.Reshape(x, B, T, NH, HD); err != nil {
			return nil, err
		}
		if x, err = autograd.Permute(x, 0, 2, 1, 3); err != nil {
			return nil, err
		}
		return autograd.Contiguous(x)
	}
	q, err := heads(blk.Attn.QProj.Forward(h))
	if err != nil {
		return nil, err
	}
	k, err := heads(blk.Attn.KProj.Forward(h))
	if err != nil {
		return nil, err
	}
	v, err := heads(blk.Attn.VProj.Forward(h))
	if err != nil {
		return nil, err
	}
	total := T
	if cache != nil {
		if cache.K[layer] != nil {
			if k, err = ops.Concat([]*tensor.Tensor{cache.K[layer], k}, 2); err != nil {
				return nil, err
			}
			if v, err = ops.Concat([]*tensor.Tensor{cache.V[layer], v}, 2); err != nil {
				return nil, err
			}
		}
		cache.K[layer], cache.V[layer] = k, v
		total = prior + T
	}
	if q, err = autograd.Reshape(q, B*NH, T, HD); err != nil {
		return nil, err
	}
	if k, err = autograd.Reshape(k, B*NH, total, HD); err != nil {
		return nil, err
	}
	if v, err = autograd.Reshape(v, B*NH, total, HD); err != nil {
		return nil, err
	}
	kT, err := autograd.Transpose(k, 1, 2)
	if err != nil {
		return nil, err
	}
	scores, err := autograd.MatMul(q, kT)
	if err != nil {
		return nil, err
	}
	scale, err := tensor.New([]float32{m.Cfg.attnScale(layer)}, []int{1}, h.Device())
	if err != nil {
		return nil, err
	}
	if scores, err = ops.Mul(scores, scale); err != nil {
		return nil, err
	}
	if mask != nil {
		if scores, err = autograd.Reshape(scores, B, NH, T, total); err != nil {
			return nil, err
		}
		if scores, err = ops.Add(scores, mask); err != nil { // (T, total)
			return nil, err
		}
		if scores, err = autograd.Reshape(scores, B*NH, T, total); err != nil {
			return nil, err
		}
	}
	p, err := ops.Softmax(scores, -1)
	if err != nil {
		return nil, err
	}
	ctx, err := autograd.MatMul(p, v)
	if err != nil {
		return nil, err
	}
	if ctx, err = autograd.Reshape(ctx, B, NH, T, HD); err != nil {
		return nil, err
	}
	if ctx, err = autograd.Permute(ctx, 0, 2, 1, 3); err != nil {
		return nil, err
	}
	if ctx, err = autograd.Contiguous(ctx); err != nil {
		return nil, err
	}
	if ctx, err = autograd.Reshape(ctx, B, T, NH*HD); err != nil {
		return nil, err
	}
	return blk.Attn.OProj.Forward(ctx)
}
