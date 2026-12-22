package engine

import (
	"fmt"

	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/tensor"
)

// museGlimmerTokens are the processor's image tokens.
const (
	museImageToken = "<|patch|>"
	museImageStart = "<|image_start|>"
	museImageEnd   = "<|image_end|>"
)

// multimodalMuseGlimmer is multimodal for Muse Glimmer 1.5: the chat
// template writes one <|patch|> per image, which becomes <|image_start|>,
// one <|patch|> per merged image token and <|image_end|> (as
// MuseGlimmerProcessor expands it); the prefill scatters the image path's
// features over those <|patch|> rows of the normed embeddings, and the
// text model runs causally as for text.
func (m *Model) multimodalMuseGlimmer(lm *models.Gemma3, msgs []Message, ids []int32, cache *models.KVCache) (func([]int64) ([]float32, error), []int64, error) {
	if m.muse == nil {
		var v *models.MuseGlimmerVision
		err := m.loadTower(func() (err error) { v, err = models.LoadMuseGlimmerVisionFromHF(m.Spec.Repo, m.Dev); return })
		if err != nil {
			return nil, nil, fmt.Errorf("engine: vision tower: %w", err)
		}
		m.muse = v
	}
	t := m.Tok
	patch, start, end := t.TokenToID(museImageToken), t.TokenToID(museImageStart), t.TokenToID(museImageEnd)
	if patch < 0 || start < 0 || end < 0 {
		return nil, nil, fmt.Errorf("engine: the tokenizer lacks %s / %s / %s", museImageToken, museImageStart, museImageEnd)
	}
	if want := m.muse.Top.ImageTokenID; want != 0 && int64(patch) != want {
		return nil, nil, fmt.Errorf("engine: %s is id %d, config image_token_id %d", museImageToken, patch, want)
	}
	var parts []*tensor.Tensor
	var counts []int
	for _, msg := range msgs {
		for _, img := range msg.Images {
			px, grid, err := models.MuseGlimmerImagePatches(img, m.muse.Cfg, 0)
			if err != nil {
				return nil, nil, err
			}
			pt, err := tensor.New(px, []int{grid[1] * grid[2], m.muse.Cfg.PatchDim()}, m.Dev)
			if err != nil {
				return nil, nil, err
			}
			f, err := m.muse.Forward(pt, [][3]int{grid})
			if err != nil {
				return nil, nil, fmt.Errorf("engine: vision tower: %w", err)
			}
			parts, counts = append(parts, f), append(counts, f.Dim(0))
		}
	}
	out, err := museExpandImages(ids, patch, start, end, counts)
	if err != nil {
		return nil, nil, err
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
		if h, err = models.ScatterImage(h, tokens, int64(patch), feats); err != nil {
			return nil, err
		}
		logits, err := lm.ForwardEmbeds(h, cache, 0)
		if err != nil {
			return nil, err
		}
		return m.lastLogits(logits, len(tokens))
	}
	return forward, out, nil
}

// museExpandImages turns each <|patch|> the chat template wrote into
// <|image_start|>, counts[i] <|patch|> tokens and <|image_end|>.
func museExpandImages(ids []int32, patch, start, end int32, counts []int) ([]int64, error) {
	var out []int64
	g := 0
	for _, id := range ids {
		if id != patch {
			out = append(out, int64(id))
			continue
		}
		if g >= len(counts) {
			return nil, fmt.Errorf("engine: the prompt has more image placeholders than images (%d)", len(counts))
		}
		out = append(out, int64(start))
		for range counts[g] {
			out = append(out, int64(patch))
		}
		out = append(out, int64(end))
		g++
	}
	if g != len(counts) {
		return nil, fmt.Errorf("engine: %d images but the prompt placed %d", len(counts), g)
	}
	return out, nil
}
