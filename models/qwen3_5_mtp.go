package models

import (
	"errors"
	"fmt"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// Qwen35MTP is the multi-token-prediction head of Qwen3.5 / 3.8 (the mtp.*
// tensors), a drafter for speculative decoding. From the main model's hidden
// state h_t after its final norm and the token after it,
//
//	x = fc([pre_fc_norm_embedding(emb(t+1)), pre_fc_norm_hidden(h_t)])
//	x = one gated full-attention decoder layer (its own K/V, position t)
//	h' = norm(x)            logits for token t+2 = lm_head(h')
//
// with the main model's embedding and LM head. A longer draft feeds h' back
// with the drafted token. transformers ignores these tensors; this follows
// vLLM's qwen3_5_mtp.py and SGLang's, which agree on every point above.
type Qwen35MTP struct {
	EmbNorm, HiddenNorm, Norm *nn.RMSNorm // zero-centred, (1 + w) stored pre-added
	FC                        *nn.Linear  // (2D -> D), embedding first; Qwen4: (D -> D), of the embedding only
	Block                     *qwen35Block
	q4                        *qwen4MTP // Qwen4, which has no HiddenNorm and Norm
}

// ErrNoMTP says a checkpoint has no multi-token-prediction head.
var ErrNoMTP = errors.New("the checkpoint has no MTP head (mtp.*)")

// LoadMTP reads the head from the checkpoint the model came from and sets
// m.MTP: 41 MB for Qwen3.5-0.8B, 122 MB for 2B, 241 MB for 4B, 487 MB for
// 9B, 849 MB for the 27B ones and 1.69 GB for 35B-A3B, in BF16. ErrNoMTP
// when there is none.
func (m *Qwen35) LoadMTP(repo string) error {
	if m.MTP != nil {
		return nil
	}
	cfg := m.Cfg
	if cfg.MTPLayers == 0 {
		return ErrNoMTP
	}
	if cfg.MTPLayers != 1 || cfg.mtpOwnEmbedding {
		return fmt.Errorf("qwen3.5: an MTP head of %d layers (own embeddings: %v) is not supported", cfg.MTPLayers, cfg.mtpOwnEmbedding)
	}
	paths, err := hub.DownloadModelSafetensors(repo, "main")
	if err != nil {
		return fmt.Errorf("qwen3.5 MTP head: %w", err)
	}
	all, meta, err := safetensors.LoadFiles(paths, device.CPU())
	if err != nil {
		return fmt.Errorf("qwen3.5 MTP head: %w", err)
	}
	hf := map[string]*tensor.Tensor{}
	for name, t := range all {
		if strings.HasPrefix(name, "mtp.") {
			hf[name] = t
		}
	}
	fc, fcIn := "mtp.fc", 2*cfg.HiddenSize
	if cfg.Qwen4 != nil {
		fc, fcIn = "mtp.fc_embedding", cfg.HiddenSize
	}
	if hf[fc+".weight"] == nil {
		return ErrNoMTP
	}
	dev := m.device()
	cfg.lazyWeights = true
	r := newQwen35Reader(cfg, hf, meta, dev)
	h := &Qwen35MTP{}
	if h.Block, err = newQwen35Block(cfg, false, -1, dev); err != nil {
		return fmt.Errorf("qwen3.5 MTP head: %w", err)
	}
	if h.FC, err = cfg.newLinear(fcIn, cfg.HiddenSize, dev); err != nil {
		return err
	}
	if err := r.setLinear(h.FC, fc); err != nil {
		return err
	}
	type norm struct {
		dst  **nn.RMSNorm
		name string
	}
	norms := []norm{{&h.EmbNorm, "pre_fc_norm_embedding"}}
	if cfg.Qwen4 == nil {
		norms = append(norms, norm{&h.HiddenNorm, "pre_fc_norm_hidden"}, norm{&h.Norm, "norm"})
	} else if h.q4, err = r.qwen4MTP(); err != nil {
		return err
	}
	for _, n := range norms {
		if *n.dst, err = nn.NewRMSNormWithDType(cfg.HiddenSize, cfg.RmsEps, r.act, dev); err != nil {
			return err
		}
		if err := r.normPlusOne(&(*n.dst).Weight, "mtp."+n.name+".weight"); err != nil {
			return err
		}
	}
	if err := r.block(h.Block, "mtp.layers.0."); err != nil {
		return err
	}
	m.MTP = h
	return nil
}

// mtpStepwise is the longest run of pairs the head takes one position at a
// time (the decode attention); a prompt goes through the prefill attention.
const mtpStepwise = 8

// mtpForward runs the head on hidden states (1, T, D) and the T tokens that
// follow them, appending to its own one-layer cache, and returns the hidden
// states after its norm (1, T, D). mtpLogits reads them.
func (m *Qwen35) mtpForward(hidden *tensor.Tensor, tokens []int64, cache *KVCache) (*tensor.Tensor, error) {
	T := len(tokens)
	if m.MTP == nil {
		return nil, ErrNoMTP
	}
	if hidden.Rank() != 3 || hidden.Dim(0) != 1 || hidden.Dim(1) != T {
		return nil, fmt.Errorf("qwen3.5 MTP head: hidden states %v for %d tokens", hidden.Shape(), T)
	}
	dev := hidden.Device()
	ids, err := tensor.New(tokens, []int{1, T}, dev)
	if err != nil {
		return nil, err
	}
	emb, err := m.TokenEmb.Forward(ids)
	if err != nil {
		return nil, err
	}
	if emb, err = m.MTP.EmbNorm.Forward(emb); err != nil {
		return nil, err
	}
	var x *tensor.Tensor
	if m.MTP.q4 != nil {
		if err := m.beginQwen4(tokens, nil, cache, dev); err != nil {
			return nil, err
		}
		defer func() { m.q4 = nil }()
		x, err = m.mtpStreams(hidden, emb)
	} else {
		var h *tensor.Tensor
		if h, err = m.MTP.HiddenNorm.Forward(hidden); err != nil {
			return nil, err
		}
		if x, err = ops.Concat([]*tensor.Tensor{emb, h}, 2); err != nil {
			return nil, err
		}
		x, err = m.MTP.FC.Forward(x)
	}
	if err != nil {
		return nil, err
	}
	prior := cache.Len
	pos, err := positions(prior, T, dev)
	if err != nil {
		return nil, err
	}
	stepwise := T <= mtpStepwise
	if stepwise {
		if m.spec, err = newSpecPass(pos, 0); err != nil {
			return nil, err
		}
	}
	x, err = m.runBlock(m.MTP.Block, x, 1, T, prior, pos, dev, cache, 0)
	m.spec = nil
	if err != nil {
		return nil, fmt.Errorf("qwen3.5 MTP head: %w", err)
	}
	if stepwise {
		err = cache.extend(T)
	} else {
		err = cache.advance(T)
	}
	if err != nil {
		return nil, err
	}
	if m.MTP.q4 != nil {
		x, _, err = m.mixStreams(m.MTP.q4.Mixer, x)
		return x, err
	}
	return m.MTP.Norm.Forward(x)
}

func (m *Qwen35) device() device.Device { return m.attnScale.Device() }

// positions is the I64 tensor prior, prior+1, ... of T values on dev.
func positions(prior, T int, dev device.Device) (*tensor.Tensor, error) {
	p := make([]int64, T)
	for i := range p {
		p[i] = int64(prior + i)
	}
	return tensor.New(p, []int{T}, dev)
}
