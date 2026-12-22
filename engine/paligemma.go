package engine

import (
	"fmt"
	"strings"

	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/tokenizer"
)

// paligemmaTemplate is PaliGemmaProcessor's prompt (PaliGemma has no chat
// template; it is a single-turn task model: "caption en", "detect cat",
// "answer en What is ...?"): an "<image>" placeholder per image (expanded
// to image_seq_length by multimodalPaliGemma), <bos>, the last user turn's
// text and "\n". The text is encoded without parsing special tokens.
func paligemmaTemplate(tok *tokenizer.BPE) Template {
	parts := func(msgs []Message) (int, string) {
		n, text := 0, ""
		for _, m := range msgs {
			n += len(m.Images)
			if m.Role == "user" {
				text = m.Content
			}
		}
		return n, text
	}
	return Template{Family: "paligemma", Source: "paligemma", Stop: []string{"<eos>"},
		Render: func(msgs []Message) string {
			n, text := parts(msgs)
			return strings.Repeat("<image>", n) + "<bos>" + text + "\n"
		},
		Encode: func(msgs []Message, _ GenOpts) ([]int32, error) {
			n, text := parts(msgs)
			img, bos := tok.TokenToID("<image>"), tok.TokenToID("<bos>")
			if bos < 0 || (n > 0 && img < 0) {
				return nil, fmt.Errorf("engine: the PaliGemma tokenizer has no <bos> / <image> token")
			}
			var ids []int32
			for range n {
				ids = append(ids, int32(img))
			}
			ids = append(ids, int32(bos))
			return append(ids, tok.EncodePlain(text+"\n")...), nil
		},
	}
}

// multimodalPaliGemma is multimodal for PaliGemma 1 / 2: each "<image>"
// placeholder becomes image_seq_length image tokens; the prefill scatters
// the SigLIP features into the scaled embeddings and runs the whole prompt
// as one bidirectional prefix (token_type_ids 0), the decode steps are
// plain causal ones.
func (m *Model) multimodalPaliGemma(lm *models.Gemma3, msgs []Message, ids []int32, cache *models.KVCache) (func([]int64) ([]float32, error), []int64, error) {
	if m.pali == nil {
		var v *models.PaliGemmaVision
		err := m.loadTower(func() (err error) { v, err = models.LoadPaliGemmaVisionFromHF(m.Spec.Repo, m.Dev); return })
		if err != nil {
			return nil, nil, fmt.Errorf("engine: vision tower: %w", err)
		}
		m.pali = v
	}
	imgTok := m.pali.ImageTokenID
	var parts []*tensor.Tensor
	for _, msg := range msgs {
		for _, img := range msg.Images {
			p, err := m.pali.Preprocess(img)
			if err != nil {
				return nil, nil, err
			}
			f, err := m.pali.Features(p)
			if err != nil {
				return nil, nil, fmt.Errorf("engine: vision tower: %w", err)
			}
			parts = append(parts, f)
		}
	}
	var out []int64
	g := 0
	for _, id := range ids {
		if int64(id) != imgTok {
			out = append(out, int64(id))
			continue
		}
		if g >= len(parts) {
			return nil, nil, fmt.Errorf("engine: the prompt has more image placeholders than images (%d)", len(parts))
		}
		for range m.pali.NumTokens {
			out = append(out, imgTok)
		}
		g++
	}
	if g != len(parts) {
		return nil, nil, fmt.Errorf("engine: %d images but the prompt placed %d", len(parts), g)
	}
	feats := parts[0]
	if len(parts) > 1 {
		var err error
		if feats, err = concatRows(parts); err != nil {
			return nil, nil, err
		}
	}
	settle()
	first := true
	forward := func(tokens []int64) ([]float32, error) {
		if !first {
			return m.step(tokens, cache)
		}
		first = false
		x, err := tensor.New(tokens, []int{1, len(tokens)}, m.Dev)
		if err != nil {
			return nil, err
		}
		h, err := lm.Embed(x)
		if err != nil {
			return nil, err
		}
		if h, err = models.ScatterImage(h, tokens, imgTok, feats); err != nil {
			return nil, err
		}
		logits, err := lm.ForwardEmbeds(h, cache, len(tokens))
		if err != nil {
			return nil, err
		}
		return m.lastLogits(logits, len(tokens))
	}
	return forward, out, nil
}
