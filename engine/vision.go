package engine

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	_ "image/gif" // decoders for attached images
	_ "image/jpeg"
	_ "image/png"
	"os"
	"runtime"
	"strings"

	"github.com/sushvibez/light/audio"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// UnmarshalJSON accepts content as a string or as OpenAI content parts:
// {"type": "text", "text": ...} and {"type": "image_url", "image_url":
// {"url": "data:image/...;base64,..."}} (inline images only; the server
// does not fetch URLs), and {"type": "input_audio", "input_audio":
// {"data": <base64 WAV>, "format": "wav"}} (resampled to 16 kHz mono).
func (m *Message) UnmarshalJSON(b []byte) error {
	var raw struct {
		Role    string          `json:"role"`
		Content json.RawMessage `json:"content"`
	}
	if err := json.Unmarshal(b, &raw); err != nil {
		return err
	}
	m.Role, m.Content, m.Images, m.Audios = raw.Role, "", nil, nil
	if len(raw.Content) == 0 || string(raw.Content) == "null" {
		return nil
	}
	if raw.Content[0] == '"' {
		return json.Unmarshal(raw.Content, &m.Content)
	}
	var parts []struct {
		Type     string `json:"type"`
		Text     string `json:"text"`
		ImageURL *struct {
			URL string `json:"url"`
		} `json:"image_url"`
		InputAudio *struct {
			Data   string `json:"data"`
			Format string `json:"format"`
		} `json:"input_audio"`
	}
	if err := json.Unmarshal(raw.Content, &parts); err != nil {
		return fmt.Errorf("message content: %w", err)
	}
	var text []string
	for _, p := range parts {
		switch p.Type {
		case "text":
			text = append(text, p.Text)
		case "image_url":
			if p.ImageURL == nil {
				return errors.New("image_url part without a url")
			}
			img, err := decodeDataURL(p.ImageURL.URL)
			if err != nil {
				return err
			}
			m.Images = append(m.Images, img)
		case "input_audio":
			if p.InputAudio == nil {
				return errors.New("input_audio part without input_audio")
			}
			clip, err := decodeInputAudio(p.InputAudio.Data, p.InputAudio.Format)
			if err != nil {
				return err
			}
			m.Audios = append(m.Audios, clip)
		default:
			return fmt.Errorf("content part type %q not supported (text, image_url, input_audio)", p.Type)
		}
	}
	m.Content = strings.Join(text, "\n")
	return nil
}

// MarshalJSON writes the text content (images are input-only).
func (m Message) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Role    string `json:"role"`
		Content string `json:"content"`
	}{m.Role, m.Content})
}

func decodeDataURL(u string) (image.Image, error) {
	rest, ok := strings.CutPrefix(u, "data:")
	if !ok {
		return nil, errors.New("image_url: only data: URLs are accepted")
	}
	meta, data, ok := strings.Cut(rest, ",")
	if !ok || !strings.HasSuffix(meta, ";base64") {
		return nil, errors.New("image_url: want data:<type>;base64,<data>")
	}
	b, err := base64.StdEncoding.DecodeString(data)
	if err != nil {
		return nil, fmt.Errorf("image_url: %w", err)
	}
	img, _, err := image.Decode(bytes.NewReader(b))
	if err != nil {
		return nil, fmt.Errorf("image_url: %w", err)
	}
	return img, nil
}

// decodeInputAudio decodes an input_audio part: base64 WAV, to 16 kHz mono.
func decodeInputAudio(data, format string) ([]float32, error) {
	if format != "" && !strings.EqualFold(format, "wav") {
		return nil, fmt.Errorf("input_audio: format %q not supported (wav)", format)
	}
	b, err := base64.StdEncoding.DecodeString(data)
	if err != nil {
		return nil, fmt.Errorf("input_audio: %w", err)
	}
	samples, rate, err := audio.DecodeWAV(b)
	if err != nil {
		return nil, fmt.Errorf("input_audio: %w", err)
	}
	return resample16k(samples, rate)
}

// LoadAudio reads a WAV file for Message.Audios (16 kHz mono).
func LoadAudio(path string) ([]float32, error) {
	samples, rate, err := audio.ReadWAV(path)
	if err != nil {
		return nil, err
	}
	out, err := resample16k(samples, rate)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return out, nil
}

func resample16k(samples []float32, rate int) ([]float32, error) {
	if rate == 16000 {
		return samples, nil
	}
	return audio.Resample(samples, rate, 16000)
}

// LoadImage decodes a PNG, JPEG or GIF file for Message.Images.
func LoadImage(path string) (image.Image, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	img, _, err := image.Decode(f)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return img, nil
}

// hasImages reports whether any turn carries images, videos or audio.
func hasImages(msgs []Message) bool {
	for _, m := range msgs {
		if len(m.Images) > 0 || len(m.Videos) > 0 || len(m.Audios) > 0 {
			return true
		}
	}
	return false
}

// multimodal prepares an image + text prompt for a vision-language model:
// the placeholder token of each image expanded to its merged-patch count,
// the vision tower's tokens, and the three-stream positions. It returns a
// forward function for the generation loop (prefill, then decode steps at
// cache length + delta).
func (m *Model) multimodal(msgs []Message, ids []int32, cache *models.KVCache) (func([]int64) ([]float32, error), []int64, error) {
	if m.Template.Source == "builtin" {
		return nil, nil, errors.New("engine: images need the checkpoint's chat template")
	}
	if g, ok := m.LM.(*models.Gemma3); ok && m.modelType == "muse_glimmer" {
		return m.multimodalMuseGlimmer(g, msgs, ids, cache)
	}
	if l, ok := m.LM.(*models.Llama); ok && m.modelType == "qwen2_5_omni" {
		return m.multimodalQwen25Omni(l, msgs, ids, cache)
	}
	for _, msg := range msgs {
		if len(msg.Audios) > 0 {
			return nil, nil, fmt.Errorf("engine: %s does not take audio (Qwen2.5-Omni does)", m.Spec.ID)
		}
	}
	for _, msg := range msgs {
		if len(msg.Videos) > 0 {
			return nil, nil, fmt.Errorf("engine: %s does not take video (Muse Glimmer 1.5 does)", m.Spec.ID)
		}
	}
	if l, ok := m.LM.(*models.Llama); ok && l.IsQwen3VL() {
		return m.multimodalQwen(l.Cfg.ImageTokenID, msgs, ids, cache, func(x, img *tensor.Tensor, deep []*tensor.Tensor, p [3][]int64) (*tensor.Tensor, error) {
			return l.ForwardQwen3VL(x, img, deep, p, cache)
		})
	}
	if l, ok := m.LM.(*models.Llama); ok && (m.modelType == "llava" || m.modelType == "llava_next") {
		return m.multimodalLlava(l, msgs, ids, cache)
	}
	if l, ok := m.LM.(*models.Llama); ok {
		return m.multimodalPixtral(l, msgs, ids, cache)
	}
	if g, ok := m.LM.(*models.Gemma3); ok && m.modelType == "paligemma" {
		return m.multimodalPaliGemma(g, msgs, ids, cache)
	}
	if g, ok := m.LM.(*models.Gemma4); ok {
		return m.multimodalGemma4(g, msgs, ids, cache)
	}
	if l, ok := m.LM.(*models.Inkling2LM); ok {
		return m.multimodalInkling2(l, msgs, ids, cache)
	}
	lm, ok := m.LM.(*models.Qwen35)
	if !ok || lm.Cfg.ImageTokenID == 0 || len(lm.Cfg.MRoPESection) != 3 {
		return nil, nil, fmt.Errorf("engine: %s does not take images", m.Spec.ID)
	}
	return m.multimodalQwen(lm.Cfg.ImageTokenID, msgs, ids, cache, func(x, img *tensor.Tensor, _ []*tensor.Tensor, p [3][]int64) (*tensor.Tensor, error) {
		return lm.ForwardMultimodal(x, img, p, cache)
	})
}

// multimodalQwen is multimodal for the Qwen3.5 / Qwen3-VL tower: patches
// and tower features per image (deepstack features too for Qwen3-VL), each
// placeholder tok expanded to its merged-patch count, three-stream MRoPE
// positions; lmForward runs the LM (image / deep nil after the prefill).
func (m *Model) multimodalQwen(tok int64, msgs []Message, ids []int32, cache *models.KVCache,
	lmForward func(x, img *tensor.Tensor, deep []*tensor.Tensor, pos [3][]int64) (*tensor.Tensor, error)) (func([]int64) ([]float32, error), []int64, error) {
	if m.vision == nil {
		var v *models.Qwen35Vision
		err := m.loadTower(func() (err error) { v, err = models.LoadQwen35VisionFromHF(m.Spec.Repo, m.Dev); return })
		if err != nil {
			return nil, nil, fmt.Errorf("engine: vision tower: %w", err)
		}
		m.vision = v
	}
	var imgs []image.Image
	for _, msg := range msgs {
		imgs = append(imgs, msg.Images...)
	}
	cfg := m.qwenImageConfig()
	merge := cfg.MergeSize
	var grids [][3]int
	var feats []*tensor.Tensor
	var deeps [][]*tensor.Tensor // per image, per deepstack layer
	for _, img := range imgs {
		px, grid, err := models.Qwen35ImagePatches(img, cfg)
		if err != nil {
			return nil, nil, err
		}
		pt, err := tensor.New(px, []int{grid[1] * grid[2], len(px) / (grid[1] * grid[2])}, m.Dev)
		if err != nil {
			return nil, nil, err
		}
		f, deep, err := m.vision.ForwardDeepstack(pt, [][3]int{grid})
		if err != nil {
			return nil, nil, fmt.Errorf("engine: vision tower: %w", err)
		}
		grids, feats, deeps = append(grids, grid), append(feats, f), append(deeps, deep)
	}
	// Expand each placeholder to its image's token count.
	var out []int64
	g := 0
	for _, id := range ids {
		if int64(id) != tok {
			out = append(out, int64(id))
			continue
		}
		if g >= len(grids) {
			return nil, nil, fmt.Errorf("engine: the prompt has more image placeholders than images (%d)", len(grids))
		}
		n := grids[g][0] * grids[g][1] * grids[g][2] / (merge * merge)
		for range n {
			out = append(out, tok)
		}
		g++
	}
	if g != len(grids) {
		return nil, nil, fmt.Errorf("engine: %d images but the template placed %d", len(grids), g)
	}
	pos, delta, err := models.Qwen35RopeIndex(out, tok, grids, merge)
	if err != nil {
		return nil, nil, err
	}
	img := feats[0]
	if len(feats) > 1 {
		parts := make([]*tensor.Tensor, len(feats))
		copy(parts, feats)
		if img, err = concatRows(parts); err != nil {
			return nil, nil, err
		}
	}
	// Deepstack layer j over all images, in prompt order.
	deep := make([]*tensor.Tensor, len(deeps[0]))
	for j := range deep {
		parts := make([]*tensor.Tensor, len(deeps))
		for i, d := range deeps {
			parts[i] = d[j]
		}
		deep[j] = parts[0]
		if len(parts) > 1 {
			if deep[j], err = concatRows(parts); err != nil {
				return nil, nil, err
			}
		}
	}
	first := true
	forward := func(tokens []int64) ([]float32, error) {
		x, err := tensor.New(tokens, []int{1, len(tokens)}, m.Dev)
		if err != nil {
			return nil, err
		}
		p, im, ds := pos, img, deep
		if !first {
			p0 := int64(cache.Len) + delta
			p, im, ds = [3][]int64{}, nil, nil
			for s := range 3 {
				for i := range tokens {
					p[s] = append(p[s], p0+int64(i))
				}
			}
		}
		first = false
		logits, err := lmForward(x, im, ds, p)
		if err != nil {
			return nil, err
		}
		return m.lastLogits(logits, len(tokens))
	}
	return forward, out, nil
}

func concatRows(parts []*tensor.Tensor) (*tensor.Tensor, error) { return ops.Concat(parts, 0) }

// multimodalQwen25Omni is multimodal for Qwen2.5-Omni's thinker: the audio
// encoder and vision tower load on first use around the chat decoder, each
// <|AUDIO|> / <|IMAGE|> the template placed is expanded as the processor
// does, and the prefill runs on the merged embeddings at TMRoPE positions;
// decode steps continue every stream at cache length + delta.
func (m *Model) multimodalQwen25Omni(lm *models.Llama, msgs []Message, ids []int32, cache *models.KVCache) (func([]int64) ([]float32, error), []int64, error) {
	var clips [][]float32
	var imgs []image.Image
	for _, msg := range msgs {
		if len(msg.Videos) > 0 {
			return nil, nil, fmt.Errorf("engine: %s takes images and audio here; video is not wired yet", m.Spec.ID)
		}
		imgs = append(imgs, msg.Images...)
		clips = append(clips, msg.Audios...)
	}
	if m.omni25 == nil || len(imgs) > 0 && m.omni25.Vision == nil {
		// The vision tower only once a picture comes.
		m.omni25 = nil
		var o *models.Qwen25Omni
		err := m.loadTower(func() (err error) {
			o, err = models.LoadQwen25OmniEncoders(m.Spec.Repo, lm, m.Dev, len(imgs) == 0)
			return
		})
		if err != nil {
			return nil, nil, fmt.Errorf("engine: audio / vision encoders: %w", err)
		}
		m.omni25 = o
	}
	in, err := m.omni25.ExpandPrompt(toI64(ids), clips, imgs)
	if err != nil {
		return nil, nil, err
	}
	var delta int64
	first := true
	forward := func(tokens []int64) ([]float32, error) {
		var logits *tensor.Tensor
		var err error
		if first {
			first = false
			logits, delta, err = m.omni25.PrefillCache(in, cache)
		} else {
			logits, err = m.omni25.Step(tokens, delta, cache)
		}
		if err != nil {
			return nil, err
		}
		return m.lastLogits(logits, len(tokens))
	}
	return forward, in.IDs, nil
}

// multimodalPixtral is multimodal for Mistral 3 / Ministral 3 (a Llama
// decoder with a Pixtral tower): each [IMG] the template placed becomes the
// processor's layout ([IMG] per merged column, [IMG_BREAK] per row,
// [IMG_END] last); the prefill runs on embeddings with the image rows
// scattered in, decode steps are plain (1-D positions).
func (m *Model) multimodalPixtral(lm *models.Llama, msgs []Message, ids []int32, cache *models.KVCache) (func([]int64) ([]float32, error), []int64, error) {
	tokID := func(s string) (int64, error) {
		id := m.Tok.TokenToID(s)
		if id < 0 {
			return 0, fmt.Errorf("engine: %s has no %s token; it does not take images", m.Spec.ID, s)
		}
		return int64(id), nil
	}
	imgTok, err := tokID("[IMG]")
	if err != nil {
		return nil, nil, err
	}
	brk, err := tokID("[IMG_BREAK]")
	if err != nil {
		return nil, nil, err
	}
	end, err := tokID("[IMG_END]")
	if err != nil {
		return nil, nil, err
	}
	if m.pixtral == nil {
		var v *models.Pixtral
		err := m.loadTower(func() (err error) { v, err = models.LoadPixtralFromHF(m.Spec.Repo, m.Dev); return })
		if err != nil {
			return nil, nil, fmt.Errorf("engine: vision tower: %w", err)
		}
		m.pixtral = v
	}
	var ims []models.PixtralImage
	for _, msg := range msgs {
		for _, img := range msg.Images {
			im, err := m.pixtral.PixtralPreprocess(img)
			if err != nil {
				return nil, nil, err
			}
			ims = append(ims, im)
		}
	}
	var out []int64
	g := 0
	for _, id := range ids {
		if int64(id) != imgTok {
			out = append(out, int64(id))
			continue
		}
		if g >= len(ims) {
			return nil, nil, fmt.Errorf("engine: the prompt has more image placeholders than images (%d)", len(ims))
		}
		out = append(out, m.pixtral.PixtralTokens(ims[g], imgTok, brk, end)...)
		g++
	}
	if g != len(ims) {
		return nil, nil, fmt.Errorf("engine: %d images but the template placed %d", len(ims), g)
	}
	feats, err := m.pixtral.Forward(ims, m.Dev)
	if err != nil {
		return nil, nil, fmt.Errorf("engine: vision tower: %w", err)
	}
	settle() // the tower's activations go before the LM prefill
	return m.scatterForward(lm, imgTok, feats, cache), out, nil
}

// scatterForward is the generation step of the wrappers that place image
// rows in a plain Llama: the prefill embeds the prompt and scatters feats
// over the imgTok positions, the decode steps are plain.
func (m *Model) scatterForward(lm *models.Llama, imgTok int64, feats *tensor.Tensor, cache *models.KVCache) func([]int64) ([]float32, error) {
	first := true
	return func(tokens []int64) ([]float32, error) {
		if !first {
			return m.step(tokens, cache)
		}
		first = false
		x, err := tensor.New(tokens, []int{1, len(tokens)}, m.Dev)
		if err != nil {
			return nil, err
		}
		h, err := lm.TokenEmb.Forward(x)
		if err != nil {
			return nil, err
		}
		if h, err = models.ScatterImage(h, tokens, imgTok, feats); err != nil {
			return nil, err
		}
		logits, err := lm.ForwardEmbeds(h, cache)
		if err != nil {
			return nil, err
		}
		return m.lastLogits(logits, len(tokens))
	}
}

// multimodalLlava is multimodal for LLaVA 1.5 / LLaVA-NeXT (CLIP tower)
// and Pixtral 12B (a llava checkpoint with a Pixtral tower, which takes
// multimodalPixtral's layout): each image token the template placed
// becomes the processor's run (576 for LLaVA 1.5 at 336 px; LLaVA-NeXT's
// count follows the image's size), the prefill scatters the features.
func (m *Model) multimodalLlava(lm *models.Llama, msgs []Message, ids []int32, cache *models.KVCache) (func([]int64) ([]float32, error), []int64, error) {
	if m.llava == nil {
		var v *models.Llava
		err := m.loadTower(func() (err error) { v, err = models.LoadLlavaFromHF(m.Spec.Repo, m.Dev); return })
		if err != nil {
			return nil, nil, fmt.Errorf("engine: vision tower: %w", err)
		}
		m.llava = v
	}
	if m.llava.Pixtral != nil {
		m.pixtral = m.llava.Pixtral
		return m.multimodalPixtral(lm, msgs, ids, cache)
	}
	imgTok := m.llava.Cfg.ImageTokenID
	var ims []models.LlavaImage
	for _, msg := range msgs {
		for _, img := range msg.Images {
			im, err := m.llava.Preprocess(img)
			if err != nil {
				return nil, nil, err
			}
			ims = append(ims, im)
		}
	}
	var out []int64
	g := 0
	for _, id := range ids {
		if int64(id) != imgTok {
			out = append(out, int64(id))
			continue
		}
		if g >= len(ims) {
			return nil, nil, fmt.Errorf("engine: the prompt has more image placeholders than images (%d)", len(ims))
		}
		out = append(out, m.llava.ImageTokens(ims[g], imgTok, -1, -1)...)
		g++
	}
	if g != len(ims) {
		return nil, nil, fmt.Errorf("engine: %d images but the template placed %d", len(ims), g)
	}
	var parts []*tensor.Tensor
	for _, im := range ims {
		f, err := m.llava.Features(im)
		if err != nil {
			return nil, nil, fmt.Errorf("engine: vision tower: %w", err)
		}
		parts = append(parts, f)
	}
	feats := parts[0]
	if len(parts) > 1 {
		var err error
		if feats, err = concatRows(parts); err != nil {
			return nil, nil, err
		}
	}
	settle()
	return m.scatterForward(lm, imgTok, feats, cache), out, nil
}

// loadTower loads a vision tower with the LM's weight storage (16-bit
// under w16, so a 3B model and its tower fit an integrated GPU together).
func (m *Model) loadTower(load func() error) error {
	return loadWeights(m.w16, m.store16, load)
}

// settle collects garbage twice so device buffers released by tensor
// cleanups are free before the next large allocation.
func settle() {
	runtime.GC()
	runtime.GC()
}

// multimodalGemma4 is multimodal for Gemma 4: each <|image|> the template
// places becomes <|image> + one <|image|> per soft token + <image|>; the
// prefill runs Gemma4.ForwardMultimodal, decode steps are plain.
func (m *Model) multimodalGemma4(lm *models.Gemma4, msgs []Message, ids []int32, cache *models.KVCache) (func([]int64) ([]float32, error), []int64, error) {
	var tok [4]int64
	for i, s := range []string{"<|image|>", "<|image>", "<image|>", "<pad>"} {
		id := m.Tok.TokenToID(s)
		if id < 0 {
			return nil, nil, fmt.Errorf("engine: %s has no %s token; it does not take images", m.Spec.ID, s)
		}
		tok[i] = int64(id)
	}
	imgTok, boi, eoi, pad := tok[0], tok[1], tok[2], tok[3]
	if m.gemma4Vision == nil {
		var v *models.Gemma4Vision
		err := m.loadTower(func() (err error) { v, err = models.LoadGemma4VisionFromHF(m.Spec.Repo, m.Dev); return })
		if err != nil {
			return nil, nil, fmt.Errorf("engine: vision tower: %w", err)
		}
		m.gemma4Vision = v
	}
	var ims []models.Gemma4Image
	for _, msg := range msgs {
		for _, img := range msg.Images {
			im, err := m.gemma4Vision.Gemma4Preprocess(img)
			if err != nil {
				return nil, nil, err
			}
			ims = append(ims, im)
		}
	}
	var out []int64
	g := 0
	for _, id := range ids {
		if int64(id) != imgTok {
			out = append(out, int64(id))
			continue
		}
		if g >= len(ims) {
			return nil, nil, fmt.Errorf("engine: the prompt has more image placeholders than images (%d)", len(ims))
		}
		out = append(out, m.gemma4Vision.Gemma4ImageTokens(ims[g], boi, imgTok, eoi)...)
		g++
	}
	if g != len(ims) {
		return nil, nil, fmt.Errorf("engine: %d images but the template placed %d", len(ims), g)
	}
	feats, err := m.gemma4Vision.Forward(ims, m.Dev)
	if err != nil {
		return nil, nil, fmt.Errorf("engine: vision tower: %w", err)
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
		logits, err := lm.ForwardMultimodal(x, feats, imgTok, pad, cache)
		if err != nil {
			return nil, err
		}
		return m.lastLogits(logits, len(tokens))
	}
	return forward, out, nil
}
