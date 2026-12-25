package engine

import (
	"fmt"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/tensor"
)

// multimodalInkling2 is multimodal for Inkling-2: each image placeholder
// the chat template writes (<|content_image|> then one image token) becomes
// one image token per tile of the image, as Inkling2Processor does; the
// prefill puts the vision tower's features in their place, decode steps are
// plain.
func (m *Model) multimodalInkling2(lm *models.Inkling2LM, msgs []Message, ids []int32, cache *models.KVCache) (func([]int64) ([]float32, error), []int64, error) {
	if m.inkling == nil {
		var v *models.Inkling2Vision
		err := m.loadTower(func() (err error) { v, err = models.LoadInkling2Vision(lm.Dir, m.Dev); return })
		if err != nil && device.IsCUDA(m.Dev) && strings.Contains(strings.ToLower(err.Error()), "out of memory") {
			// The tower (1.3 GB at F32) does not fit beside the language
			// model (a 24 GB card): it runs on the CPU, its features then
			// go to the GPU.
			settle()
			err = m.loadTower(func() (err error) { v, err = models.LoadInkling2Vision(lm.Dir, device.CPU()); return })
		}
		if err != nil {
			return nil, nil, fmt.Errorf("engine: vision tower: %w", err)
		}
		m.inkling = v
	}
	v := m.inkling
	tok := v.Cfg.ImageToken
	var parts []*tensor.Tensor
	var counts []int
	for _, msg := range msgs {
		for _, img := range msg.Images {
			px, rows, cols := models.Inkling2ImagePixels(img, v.Cfg.Tile())
			t := v.Cfg.Tile()
			pt, err := tensor.New(px, []int{rows * cols, t, t, 3}, v.Device())
			if err != nil {
				return nil, nil, err
			}
			f, err := v.Encode(pt, [][2]int{{rows, cols}})
			if err == nil {
				f, err = f.To(m.Dev)
			}
			if err != nil {
				return nil, nil, fmt.Errorf("engine: vision tower: %w", err)
			}
			parts, counts = append(parts, f), append(counts, rows*cols)
		}
	}
	out, err := expandPlaceholders(ids, int32(tok), counts)
	if err != nil {
		return nil, nil, err
	}
	feats := parts[0]
	if len(parts) > 1 {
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
		logits, err := lm.ForwardWithImages(x, cache, feats, tok)
		if err != nil {
			return nil, err
		}
		return m.lastLogits(logits, len(tokens))
	}
	return forward, out, nil
}

// expandPlaceholders repeats the i-th tok of ids counts[i] times; the
// number of tok must equal len(counts).
func expandPlaceholders(ids []int32, tok int32, counts []int) ([]int64, error) {
	var out []int64
	g := 0
	for _, id := range ids {
		if id != tok {
			out = append(out, int64(id))
			continue
		}
		if g >= len(counts) {
			return nil, fmt.Errorf("engine: the prompt has more image placeholders than images (%d)", len(counts))
		}
		for range counts[g] {
			out = append(out, int64(tok))
		}
		g++
	}
	if g != len(counts) {
		return nil, fmt.Errorf("engine: %d images but %d image placeholders in the prompt", len(counts), g)
	}
	return out, nil
}
