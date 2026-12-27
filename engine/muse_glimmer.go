package engine

import (
	"fmt"
	"image"

	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/tokenizer"
)

// museGlimmerTokens are the processor's image and video tokens.
const (
	museImageToken = "<|patch|>"
	museImageStart = "<|image_start|>"
	museImageEnd   = "<|image_end|>"
	museVideoToken = "<|video|>"
	museVideoStart = "<|vid_start|>"
	museVideoSep   = "<|vid_frame_separator|>"
	museVideoEnd   = "<|vid_end|>"
)

// multimodalMuseGlimmer is multimodal for Muse Glimmer 1.5: the chat
// template writes one <|patch|> per image, which becomes <|image_start|>,
// one <|patch|> per merged image token and <|image_end|> (as
// MuseGlimmerProcessor expands it), and one <|video|> per video, which
// becomes <|vid_start|>, then for each temporal group "Time: <t>s" and its
// merged tokens, the groups split by <|vid_frame_separator|>, then
// <|vid_end|>. The prefill scatters the image path's features over those
// rows of the normed embeddings (videos go through the same path, a frame
// group at a time in time), and the text model runs causally as for text.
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
	toks, err := museTokens(t)
	if err != nil {
		return nil, nil, err
	}
	if want := m.muse.Top.ImageTokenID; want != 0 && int64(toks.patch) != want {
		return nil, nil, fmt.Errorf("engine: %s is id %d, config image_token_id %d", museImageToken, toks.patch, want)
	}
	var imgParts, vidParts []*tensor.Tensor
	var counts []int
	var videos []museVideoLayout
	for _, msg := range msgs {
		for _, img := range msg.Images {
			px, grid, err := models.MuseGlimmerImagePatches(img, m.muse.Cfg, 0)
			if err != nil {
				return nil, nil, err
			}
			f, err := m.museFeatures(px, grid)
			if err != nil {
				return nil, nil, err
			}
			imgParts, counts = append(imgParts, f), append(counts, f.Dim(0))
		}
		for _, v := range msg.Videos {
			px, grid, ts, err := MuseGlimmerVideoInput(v, m.muse.Cfg, m.muse.Video)
			if err != nil {
				return nil, nil, err
			}
			f, err := m.museFeatures(px, grid)
			if err != nil {
				return nil, nil, err
			}
			vidParts = append(vidParts, f)
			videos = append(videos, museVideoLayout{timestamps: ts, perGroup: grid[1] * grid[2] / (m.muse.Cfg.MergeSize * m.muse.Cfg.MergeSize)})
		}
	}
	out, err := museExpand(ids, toks, counts, videos, t)
	if err != nil {
		return nil, nil, err
	}
	imgFeats, err := joinRows(imgParts)
	if err != nil {
		return nil, nil, err
	}
	vidFeats, err := joinRows(vidParts)
	if err != nil {
		return nil, nil, err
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
		if imgFeats != nil {
			if h, err = models.ScatterImage(h, tokens, int64(toks.patch), imgFeats); err != nil {
				return nil, err
			}
		}
		if vidFeats != nil {
			if h, err = models.ScatterImage(h, tokens, int64(toks.video), vidFeats); err != nil {
				return nil, err
			}
		}
		logits, err := lm.ForwardEmbeds(h, cache, 0)
		if err != nil {
			return nil, err
		}
		return m.lastLogits(logits, len(tokens))
	}
	return forward, out, nil
}

// museFeatures runs the image path on one image's or video's patches.
func (m *Model) museFeatures(px []float32, grid [3]int) (*tensor.Tensor, error) {
	pt, err := tensor.New(px, []int{grid[0] * grid[1] * grid[2], m.muse.Cfg.PatchDim()}, m.Dev)
	if err != nil {
		return nil, err
	}
	f, err := m.muse.Forward(pt, [][3]int{grid})
	if err != nil {
		return nil, fmt.Errorf("engine: vision tower: %w", err)
	}
	return f, nil
}

func joinRows(parts []*tensor.Tensor) (*tensor.Tensor, error) {
	switch len(parts) {
	case 0:
		return nil, nil
	case 1:
		return parts[0], nil
	}
	return concatRows(parts)
}

// MuseGlimmerVideoInput is MuseGlimmerVideoProcessor for one clip: the
// frames sampled (about vc.FPS a second, at most vc.NumFrames, a multiple
// of the temporal patch), resized and cut into patches; with the patch
// grid (groups, h, w) and each group's timestamp in seconds.
func MuseGlimmerVideoInput(v Video, c models.MuseGlimmerVisionConfig, vc models.MuseGlimmerVideoConfig) ([]float32, [3]int, []float64, error) {
	total := len(v.Frames)
	if v.Frames == nil {
		total = v.Total
	}
	if total == 0 || v.Frames == nil && v.Source == nil {
		return nil, [3]int{}, nil, fmt.Errorf("engine: a video without frames")
	}
	idx := make([]int, total)
	for i := range idx {
		idx[i] = i
	}
	if vc.SampleFrames == nil || *vc.SampleFrames {
		idx = models.MuseGlimmerSampleFrames(total, v.FPS, vc.FPS, vc.NumFrames, vc.TemporalPatch)
	}
	var frames []image.Image
	if v.Frames != nil {
		for _, j := range idx {
			frames = append(frames, v.Frames[j])
		}
	} else {
		var err error
		if frames, err = v.Source.ReadFrames(idx); err != nil {
			return nil, [3]int{}, nil, err
		}
		if len(frames) != len(idx) {
			return nil, [3]int{}, nil, fmt.Errorf("engine: read %d of %d video frames", len(frames), len(idx))
		}
	}
	px, grid, err := models.MuseGlimmerVideoPatches(frames, c, vc.MaxFrameTokens)
	if err != nil {
		return nil, [3]int{}, nil, err
	}
	return px, grid, models.MuseGlimmerVideoTimestamps(idx, v.FPS, c.PatchTemporal, grid[0]), nil
}

// museTokenIDs are the ids of the processor's media tokens.
type museTokenIDs struct {
	patch, start, end         int32
	video, vStart, vSep, vEnd int32
}

func museTokens(t tokenizer.Tokenizer) (museTokenIDs, error) {
	var k museTokenIDs
	for _, p := range []struct {
		s  string
		id *int32
	}{{museImageToken, &k.patch}, {museImageStart, &k.start}, {museImageEnd, &k.end},
		{museVideoToken, &k.video}, {museVideoStart, &k.vStart}, {museVideoSep, &k.vSep}, {museVideoEnd, &k.vEnd}} {
		id := t.TokenToID(p.s)
		if id < 0 {
			return k, fmt.Errorf("engine: the tokenizer lacks %s", p.s)
		}
		*p.id = int32(id)
	}
	return k, nil
}

// museVideoLayout is one video's prompt layout: a timestamp per temporal
// group and the merged tokens of each group.
type museVideoLayout struct {
	timestamps []float64
	perGroup   int
}

// museExpand expands the template's media placeholders: each <|patch|>
// into <|image_start|>, counts[i] <|patch|> tokens and <|image_end|>; each
// <|video|> into its layout (see multimodalMuseGlimmer), the timestamp text
// tokenized on its own, as the special tokens around it split the
// processor's text.
func museExpand(ids []int32, k museTokenIDs, counts []int, videos []museVideoLayout, tok tokenizer.Tokenizer) ([]int64, error) {
	var out []int64
	g, v := 0, 0
	for _, id := range ids {
		switch id {
		case k.patch:
			if g >= len(counts) {
				return nil, fmt.Errorf("engine: the prompt has more image placeholders than images (%d)", len(counts))
			}
			out = append(out, int64(k.start))
			for range counts[g] {
				out = append(out, int64(k.patch))
			}
			out = append(out, int64(k.end))
			g++
		case k.video:
			if v >= len(videos) {
				return nil, fmt.Errorf("engine: the prompt has more video placeholders than videos (%d)", len(videos))
			}
			l := videos[v]
			out = append(out, int64(k.vStart))
			for i, ts := range l.timestamps {
				for _, t := range tok.Encode(fmt.Sprintf(models.MuseGlimmerFrameTimestampFormat, ts)) {
					out = append(out, int64(t))
				}
				for range l.perGroup {
					out = append(out, int64(k.video))
				}
				if i < len(l.timestamps)-1 {
					out = append(out, int64(k.vSep))
				} else {
					out = append(out, int64(k.vEnd))
				}
			}
			v++
		default:
			out = append(out, int64(id))
		}
	}
	if g != len(counts) {
		return nil, fmt.Errorf("engine: %d images but the prompt placed %d", len(counts), g)
	}
	if v != len(videos) {
		return nil, fmt.Errorf("engine: %d videos but the prompt placed %d", len(videos), v)
	}
	return out, nil
}

// museExpandImages is museExpand for images only.
func museExpandImages(ids []int32, patch, start, end int32, counts []int) ([]int64, error) {
	return museExpand(ids, museTokenIDs{patch: patch, start: start, end: end, video: -1}, counts, nil, nil)
}
