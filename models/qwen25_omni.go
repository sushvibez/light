package models

import (
	"fmt"
	"image"
	"slices"

	"github.com/sushvibez/light/autograd"
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// Qwen2.5-Omni (model_type qwen2_5_omni, Qwen2_5OmniForConditionalGeneration):
// a thinker that reads text, audio (a Whisper-style encoder, chunked
// attention, stride-2 pooling), images and video (the Qwen2.5-VL vision
// tower) through a Qwen2.5 decoder rotating with TMRoPE (contiguous MRoPE
// sections on time-aligned t / h / w positions), and for speech out a
// talker (a small Qwen2 decoder on the thinker's hidden states that writes
// codec tokens) and token2wav (a DiT flow model to an 80-bin mel, then
// BigVGAN at 24 kHz). This file holds the config, the thinker and its
// position index; qwen25_omni_audio.go the audio encoder,
// qwen25_omni_talker.go the talker, qwen25_omni_t2w.go token2wav and
// qwen25_omni_load.go the loader.

// Qwen25OmniConfig is the parsed composite config.
type Qwen25OmniConfig struct {
	Audio  Qwen25OmniAudioConfig
	Vision Qwen25VisionConfig
	Text   LlamaConfig // the thinker's decoder

	AudioTokenID, ImageTokenID, VideoTokenID int64
	AudioStartID, AudioEndID                 int64
	VisionStartID, VisionEndID               int64
	PositionIDPerSeconds                     float64 // 25: TMRoPE time positions a second
	SecondsPerChunk                          float64 // 2: audio-in-video interleave chunk
	EOS                                      []int64

	Talker    *Qwen25OmniTalkerConfig // nil: no talker in the config
	DiT       *Qwen25OmniDiTConfig
	BigVGAN   *MiniMaxH3AudioConfig // LatentChannels = mel bins
	HasTalker bool                  // enable_audio_output
}

// Qwen25OmniAudioClip is one audio input: a (NumMelBins × Frames) row-major
// log-mel spectrogram of its valid frames (Qwen25OmniMel).
type Qwen25OmniAudioClip struct {
	Mel    []float32
	Frames int
}

// Qwen25OmniVisual is one image or video: preprocessed patches (N,
// C·T·P·P) in the processor's order with grid (t, h, w) in patches.
// SecondPerGrid is a video's seconds per temporal patch (temporal_patch_size
// / fps, 1 at 2 fps); images ignore it.
type Qwen25OmniVisual struct {
	Pixels        *tensor.Tensor
	Grid          [3]int
	SecondPerGrid float64
}

// Qwen25OmniInput is one prompt: token ids with the placeholder runs the
// processor writes (<|AUDIO|> per audio token, <|IMAGE|> / <|VIDEO|> per
// merged patch), and the media in order of appearance. With
// UseAudioInVideo each video's audio track is the next Audio entry and its
// tokens interleave with the video's in SecondsPerChunk chunks
// (Qwen25OmniVideoAudioIDs).
type Qwen25OmniInput struct {
	IDs             []int64
	Audio           []Qwen25OmniAudioClip
	Images          []Qwen25OmniVisual
	Videos          []Qwen25OmniVisual
	UseAudioInVideo bool
}

// Qwen25Omni is the model. Talker and T2W are nil unless loaded.
type Qwen25Omni struct {
	Cfg    Qwen25OmniConfig
	Audio  *Qwen25OmniAudio
	Vision *Qwen25Vision
	LM     *Llama
	Talker *Qwen25OmniTalker
	T2W    *Qwen25OmniToken2Wav

	dev device.Device
}

// Device returns the device the weights live on.
func (m *Qwen25Omni) Device() device.Device { return m.dev }

// AudioTokens is the number of <|AUDIO|> tokens a clip of melFrames frames
// becomes (_get_feat_extract_output_lengths).
func (c Qwen25OmniAudioConfig) AudioTokens(melFrames int) int {
	l := (melFrames-1)/2 + 1
	if l < 2 {
		return 0
	}
	return (l-2)/2 + 1
}

// qwen25OmniPos holds the three position streams under construction.
type qwen25OmniPos struct {
	p       [3][]int64
	lastMax int64 // max over the last appended block (get_rope_index's llm_pos_ids_list[-1].max())
}

func (q *qwen25OmniPos) next() int64 { return q.lastMax + 1 }

func (q *qwen25OmniPos) block(t, h, w []int64) {
	mx := int64(-1 << 62)
	for s, v := range [3][]int64{t, h, w} {
		q.p[s] = append(q.p[s], v...)
		for _, x := range v {
			mx = max(mx, x)
		}
	}
	q.lastMax = mx
}

func (q *qwen25OmniPos) text(n int, st int64) {
	r := make([]int64, n)
	for i := range r {
		r[i] = st + int64(i)
	}
	q.block(r, r, r)
}

// qwen25OmniVisionPos is get_llm_pos_ids_for_vision: (t, h, w) of every
// merged patch, t from tIndex, offset by start.
func qwen25OmniVisionPos(start int64, grid [3]int, merge int, tIndex []int64) (t, h, w []int64) {
	gh, gw := grid[1]/merge, grid[2]/merge
	for _, tv := range tIndex {
		for y := range gh {
			for x := range gw {
				t, h, w = append(t, tv+start), append(h, int64(y)+start), append(w, int64(x)+start)
			}
		}
	}
	return
}

// qwen25OmniChunks is get_chunked_index: [start, end) runs of idx whose
// values (minus remove) fall in successive tokensPerChunk ranges.
func qwen25OmniChunks(idx []float64, tokensPerChunk int, remove float64) [][2]int {
	var out [][2]int
	start, cur := 0, 1.0
	for i, v := range idx {
		if v-remove >= cur*float64(tokensPerChunk) {
			out = append(out, [2]int{start, i})
			start = i
			cur++
		}
	}
	return append(out, [2]int{start, len(idx)})
}

func int64sToFloat(v []int64) []float64 {
	f := make([]float64, len(v))
	for i, x := range v {
		f[i] = float64(x)
	}
	return f
}

// RopeIndex is get_rope_index for one unpadded prompt: the t / h / w
// positions of every token and the delta that continues them while
// decoding (position = cache length + delta on all three streams).
// Without images or videos every stream is 0..T-1 and delta is 0.
func (c *Qwen25OmniConfig) RopeIndex(in *Qwen25OmniInput) ([3][]int64, int64, error) {
	ids := in.IDs
	T := len(ids)
	var q qwen25OmniPos
	q.lastMax = -1
	if len(in.Images) == 0 && len(in.Videos) == 0 {
		q.text(T, 0)
		return q.p, 0, nil
	}
	merge := c.Vision.SpatialMergeSize
	var imageNums, videoNums, audioNums int
	for i, id := range ids {
		if id == c.AudioStartID {
			audioNums++
		}
		if id == c.VisionStartID && i+1 < T {
			switch nx := ids[i+1]; {
			case nx == c.ImageTokenID:
				imageNums++
			case in.UseAudioInVideo && nx == c.AudioStartID, !in.UseAudioInVideo && nx == c.VideoTokenID:
				videoNums++
			}
		}
	}
	mm := imageNums + videoNums + audioNums
	if in.UseAudioInVideo {
		mm = imageNums + audioNums
	}
	find := func(tok int64, remain, st int) (int, error) {
		if remain <= 0 || !slices.Contains(ids, tok) {
			return T + 1, nil
		}
		if i := slices.Index(ids[st:], tok); i >= 0 {
			return st + i, nil
		}
		return 0, fmt.Errorf("qwen2.5-omni: token %d not found after position %d", tok, st)
	}
	pps := c.PositionIDPerSeconds
	st := 0
	var imageIdx, videoIdx, audioIdx int
	remImages, remVideos, remAudios := imageNums, videoNums, audioNums
	audioLen := func() (int, error) {
		if audioIdx >= len(in.Audio) {
			return 0, fmt.Errorf("qwen2.5-omni: the prompt has more audio than the %d clips given", len(in.Audio))
		}
		return c.Audio.AudioTokens(in.Audio[audioIdx].Frames), nil
	}
	videoT := func(v Qwen25OmniVisual) []int64 {
		t := make([]int64, v.Grid[0])
		for i := range t { // float32 as torch: arange * second_per_grid * position_id_per_seconds, truncated
			t[i] = int64(float32(float32(i)*float32(v.SecondPerGrid)) * float32(pps))
		}
		return t
	}
	for range mm {
		edImage, err := find(c.ImageTokenID, remImages, st)
		if err != nil {
			return q.p, 0, err
		}
		edVideo, err := find(c.VideoTokenID, remVideos, st)
		if err != nil {
			return q.p, 0, err
		}
		edAudio, err := find(c.AudioTokenID, remAudios, st)
		if err != nil {
			return q.p, 0, err
		}
		minEd := min(edImage, edVideo, edAudio)
		switch {
		case minEd == edAudio:
			textLen := minEd - st - 1
			if textLen != 0 {
				q.text(textLen, q.next())
			}
			q.text(1, q.next())
			n, err := audioLen()
			if err != nil {
				return q.p, 0, err
			}
			q.text(n, q.next())
			q.text(1, q.next())
			st += textLen + 2 + n
			audioIdx++
			remAudios--
		case minEd == edImage:
			if imageIdx >= len(in.Images) {
				return q.p, 0, fmt.Errorf("qwen2.5-omni: the prompt has more images than the %d given", len(in.Images))
			}
			textLen := minEd - st - 1
			if textLen != 0 {
				q.text(textLen, q.next())
			}
			q.text(1, q.next())
			g := in.Images[imageIdx].Grid
			tIdx := make([]int64, g[0])
			for i := range tIdx {
				tIdx[i] = int64(float64(i) * pps)
			}
			q.block(qwen25OmniVisionPos(q.next(), g, merge, tIdx))
			q.text(1, q.next())
			st += textLen + 2 + g[0]*g[1]*g[2]/(merge*merge)
			imageIdx++
			remImages--
		case minEd == edVideo && !in.UseAudioInVideo:
			if videoIdx >= len(in.Videos) {
				return q.p, 0, fmt.Errorf("qwen2.5-omni: the prompt has more videos than the %d given", len(in.Videos))
			}
			textLen := minEd - st - 1
			if textLen != 0 {
				q.text(textLen, q.next())
			}
			q.text(1, q.next())
			v := in.Videos[videoIdx]
			q.block(qwen25OmniVisionPos(q.next(), v.Grid, merge, videoT(v)))
			q.text(1, q.next())
			st += textLen + 2 + v.Grid[0]*v.Grid[1]*v.Grid[2]/(merge*merge)
			videoIdx++
			remVideos--
		default: // a video with its audio track interleaved
			if videoIdx >= len(in.Videos) {
				return q.p, 0, fmt.Errorf("qwen2.5-omni: the prompt has more videos than the %d given", len(in.Videos))
			}
			textLen := minEd - st - 2
			if textLen != 0 {
				q.text(textLen, q.next())
			}
			bos := q.next()
			q.text(1, bos)
			q.text(1, bos)
			start := q.next()
			n, err := audioLen()
			if err != nil {
				return q.p, 0, err
			}
			ap := make([]int64, n)
			for i := range ap {
				ap[i] = start + int64(i)
			}
			v := in.Videos[videoIdx]
			vt, vh, vw := qwen25OmniVisionPos(start, v.Grid, merge, videoT(v))
			tpc := int(pps * c.SecondsPerChunk)
			vc := qwen25OmniChunks(int64sToFloat(vt), tpc, float64(start))
			ac := qwen25OmniChunks(int64sToFloat(ap), tpc, float64(start))
			for j := range max(len(vc), len(ac)) {
				if j < len(vc) {
					a, b := vc[j][0], vc[j][1]
					q.block(vt[a:b], vh[a:b], vw[a:b])
				}
				if j < len(ac) {
					a, b := ac[j][0], ac[j][1]
					q.block(ap[a:b], ap[a:b], ap[a:b])
				}
			}
			eos := q.next()
			q.text(1, eos)
			q.text(1, eos)
			st += textLen + 4 + n + v.Grid[0]*v.Grid[1]*v.Grid[2]/(merge*merge)
			audioIdx++
			videoIdx++
			remVideos--
			remAudios--
		}
	}
	if st < T {
		q.text(T-st, q.next())
	}
	if len(q.p[0]) != T {
		return q.p, 0, fmt.Errorf("qwen2.5-omni: %d positions for %d tokens (placeholder counts do not match the media)", len(q.p[0]), T)
	}
	mx := int64(0)
	for s := range 3 {
		for _, v := range q.p[s] {
			mx = max(mx, v)
		}
	}
	return q.p, mx + 1 - int64(T), nil
}

// VideoWithAudioIDs returns the token run the processor writes for a
// video with its audio track (use_audio_in_video) in place of
// <|vision_bos|><|VIDEO|><|vision_eos|>: vision_bos, audio_bos, the video
// and audio tokens interleaved in SecondsPerChunk chunks, audio_eos,
// vision_eos.
func (c *Qwen25OmniConfig) VideoWithAudioIDs(grid [3]int, secondPerGrid float64, audioFrames int) []int64 {
	merge := c.Vision.SpatialMergeSize
	per := (grid[1] / merge) * (grid[2] / merge)
	vt := make([]float64, 0, grid[0]*per)
	for f := range grid[0] {
		for range per {
			vt = append(vt, float64(f)*secondPerGrid*c.PositionIDPerSeconds)
		}
	}
	at := make([]float64, c.Audio.AudioTokens(audioFrames))
	for i := range at {
		at[i] = float64(i)
	}
	tpc := int(c.PositionIDPerSeconds * c.SecondsPerChunk)
	vc, ac := qwen25OmniChunks(vt, tpc, 0), qwen25OmniChunks(at, tpc, 0)
	ids := []int64{c.VisionStartID, c.AudioStartID}
	for j := range max(len(vc), len(ac)) {
		if j < len(vc) {
			for range vc[j][1] - vc[j][0] {
				ids = append(ids, c.VideoTokenID)
			}
		}
		if j < len(ac) {
			for range ac[j][1] - ac[j][0] {
				ids = append(ids, c.AudioTokenID)
			}
		}
	}
	return append(ids, c.AudioEndID, c.VisionEndID)
}

// Features runs the encoders: the projected audio tokens of every clip
// (concatenated), and the merged image and video tokens, each (N,
// HiddenSize) F32 or nil when the prompt has none.
func (m *Qwen25Omni) Features(in *Qwen25OmniInput) (audio, image, video *tensor.Tensor, err error) {
	if len(in.Audio) > 0 {
		var parts []*tensor.Tensor
		for i, a := range in.Audio {
			f, err := m.Audio.Encode(a.Mel, a.Frames)
			if err != nil {
				return nil, nil, nil, fmt.Errorf("audio %d: %w", i, err)
			}
			parts = append(parts, f)
		}
		if audio, err = concatRows(parts); err != nil {
			return nil, nil, nil, err
		}
	}
	vis := func(vs []Qwen25OmniVisual) (*tensor.Tensor, error) {
		if len(vs) == 0 {
			return nil, nil
		}
		if m.Vision == nil {
			return nil, fmt.Errorf("qwen2.5-omni: no vision tower loaded")
		}
		var px []*tensor.Tensor
		var grids [][3]int
		for _, v := range vs {
			p := v.Pixels
			if !p.Device().SameAs(m.dev) {
				if p, err = p.To(m.dev); err != nil {
					return nil, err
				}
			}
			if p.DType() != dtype.F32 {
				if p, err = ops.Cast(p, dtype.F32); err != nil {
					return nil, err
				}
			}
			px, grids = append(px, p), append(grids, v.Grid)
		}
		all, err := concatRows(px)
		if err != nil {
			return nil, err
		}
		return m.Vision.Forward(all, grids)
	}
	if image, err = vis(in.Images); err != nil {
		return nil, nil, nil, fmt.Errorf("images: %w", err)
	}
	if video, err = vis(in.Videos); err != nil {
		return nil, nil, nil, fmt.Errorf("videos: %w", err)
	}
	return audio, image, video, nil
}

// ImagePatches preprocesses a picture as the processor's
// Qwen2VLImageProcessor does (smart resize to multiples of patch·merge
// within 3136 and 12845056 pixels, torchvision's antialiased bicubic,
// CLIP mean and std), giving the patches on the CPU and their grid.
func (m *Qwen25Omni) ImagePatches(img image.Image) (Qwen25OmniVisual, error) {
	v := m.Cfg.Vision
	px, grid, err := Qwen35ImagePatches(img, Qwen35ImageConfig{PatchSize: v.PatchSize, TemporalPatchSize: v.TemporalPatchSize,
		MergeSize: v.SpatialMergeSize, MinPixels: 3136, MaxPixels: 12845056, Mean: openAICLIPMean, Std: openAICLIPStd, TorchResize: true})
	if err != nil {
		return Qwen25OmniVisual{}, err
	}
	t, err := tensor.New(px, []int{grid[0] * grid[1] * grid[2], v.patchDim()}, device.CPU())
	if err != nil {
		return Qwen25OmniVisual{}, err
	}
	return Qwen25OmniVisual{Pixels: t, Grid: grid}, nil
}

// ImageIDs is the placeholder run for an image of grid g:
// <|vision_bos|>, one <|IMAGE|> per merged patch, <|vision_eos|>.
func (c *Qwen25OmniConfig) ImageIDs(g [3]int) []int64 {
	n := g[0] * g[1] * g[2] / (c.Vision.SpatialMergeSize * c.Vision.SpatialMergeSize)
	ids := []int64{c.VisionStartID}
	for range n {
		ids = append(ids, c.ImageTokenID)
	}
	return append(ids, c.VisionEndID)
}

// AudioIDs is the placeholder run for a clip of melFrames frames:
// <|audio_bos|>, one <|AUDIO|> per audio token, <|audio_eos|>.
func (c *Qwen25OmniConfig) AudioIDs(melFrames int) []int64 {
	ids := []int64{c.AudioStartID}
	for range c.Audio.AudioTokens(melFrames) {
		ids = append(ids, c.AudioTokenID)
	}
	return append(ids, c.AudioEndID)
}

func concatRows(parts []*tensor.Tensor) (*tensor.Tensor, error) {
	if len(parts) == 1 {
		return parts[0], nil
	}
	return ops.Concat(parts, 0)
}

// Embed is the thinker's inputs_embeds (1, T, HiddenSize): token embeddings
// with the audio, image and video features in their placeholder rows.
func (m *Qwen25Omni) Embed(in *Qwen25OmniInput, audio, image, video *tensor.Tensor) (*tensor.Tensor, error) {
	tok, err := tensor.New(slices.Clone(in.IDs), []int{1, len(in.IDs)}, m.dev)
	if err != nil {
		return nil, err
	}
	h, err := m.LM.Embed(tok)
	if err != nil {
		return nil, err
	}
	for _, f := range []struct {
		x   *tensor.Tensor
		tok int64
	}{{audio, m.Cfg.AudioTokenID}, {image, m.Cfg.ImageTokenID}, {video, m.Cfg.VideoTokenID}} {
		if f.x == nil {
			continue
		}
		if h, err = scatterImage(h, in.IDs, f.tok, f.x); err != nil {
			return nil, err
		}
	}
	return h, nil
}

// forwardPos runs the thinker decoder on embeddings h (1, T, D) at the
// given positions, extending cache. Returns F32 logits (1, T, V);
// m.LM.LastHidden holds the final normed states.
func (m *Qwen25Omni) forwardPos(h *tensor.Tensor, pos [3][]int64, cache *KVCache) (*tensor.Tensor, error) {
	return llamaForwardMRoPE(m.LM, h, pos, cache)
}

// llamaForwardMRoPE is ForwardEmbeds with contiguous-section MRoPE tables
// for explicit three-stream positions.
func llamaForwardMRoPE(lm *Llama, h *tensor.Tensor, pos [3][]int64, cache *KVCache) (*tensor.Tensor, error) {
	c, s, err := lm.qwen3VLMRoPETables(pos, h.Device())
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
	lm.mrope = &[2]*tensor.Tensor{c, s}
	defer func() { lm.mrope = nil }()
	return lm.ForwardEmbeds(h, cache)
}

// decodePos is every stream at cache length + delta.
func decodePos(n int, delta int64) [3][]int64 {
	p := []int64{int64(n) + delta}
	return [3][]int64{p, p, p}
}

// Qwen25OmniPrefill is a prompt after one thinker pass.
type Qwen25OmniPrefill struct {
	Logits *tensor.Tensor // (1, T, V) F32
	Embeds *tensor.Tensor // (1, T, D): inputs_embeds with the media rows
	Hidden *tensor.Tensor // (1, T, D): final normed states
	Pos    [3][]int64
	Delta  int64
	Cache  *KVCache
}

// Prefill encodes the media, runs the prompt through the thinker and keeps
// its cache for decoding.
func (m *Qwen25Omni) Prefill(in *Qwen25OmniInput) (*Qwen25OmniPrefill, error) {
	pos, delta, err := m.Cfg.RopeIndex(in)
	if err != nil {
		return nil, err
	}
	audio, image, video, err := m.Features(in)
	if err != nil {
		return nil, err
	}
	h, err := m.Embed(in, audio, image, video)
	if err != nil {
		return nil, err
	}
	cache := NewKVCache(m.LM.Cfg.NumLayers)
	logits, err := m.forwardPos(h, pos, cache)
	if err != nil {
		return nil, err
	}
	return &Qwen25OmniPrefill{Logits: logits, Embeds: h, Hidden: m.LM.LastHidden, Pos: pos, Delta: delta, Cache: cache}, nil
}

// Qwen25OmniGenOpts controls thinker decoding.
type Qwen25OmniGenOpts struct {
	MaxTokens int        // 0: 1024
	Sample    SampleOpts // zero value: greedy
	// OnToken, when set, sees each generated id; returning false stops.
	OnToken func(id int64) bool
	// KeepStates records the embedding and final hidden state of every
	// generated token fed back (what the talker reads).
	KeepStates bool
}

// Qwen25OmniText is a thinker generation.
type Qwen25OmniText struct {
	IDs     []int64 // generated, EOS included when reached
	Prefill *Qwen25OmniPrefill
	// With KeepStates: (1, D) embedding and normed hidden state of each
	// generated token that was fed back (all but the last).
	Embeds, Hidden []*tensor.Tensor
}

func (m *Qwen25Omni) isEOS(id int64) bool { return slices.Contains(m.Cfg.EOS, id) }

// Generate runs the thinker on a prompt and decodes text.
func (m *Qwen25Omni) Generate(in *Qwen25OmniInput, o Qwen25OmniGenOpts) (*Qwen25OmniText, error) {
	pre, err := m.Prefill(in)
	if err != nil {
		return nil, err
	}
	if o.MaxTokens <= 0 {
		o.MaxTokens = 1024
	}
	out := &Qwen25OmniText{Prefill: pre}
	row, err := lastRow(pre.Logits)
	if err != nil {
		return nil, err
	}
	for {
		id := int64(SampleLogits(row, o.Sample))
		out.IDs = append(out.IDs, id)
		if o.OnToken != nil && !o.OnToken(id) {
			break
		}
		if m.isEOS(id) || len(out.IDs) >= o.MaxTokens {
			break
		}
		tok, err := tensor.New([]int64{id}, []int{1, 1}, m.dev)
		if err != nil {
			return out, err
		}
		e, err := m.LM.Embed(tok)
		if err != nil {
			return out, err
		}
		logits, err := m.forwardPos(e, decodePos(pre.Cache.Len, pre.Delta), pre.Cache)
		if err != nil {
			return out, err
		}
		if o.KeepStates {
			e2, err := autograd.Reshape(e, 1, e.Dim(2))
			if err != nil {
				return out, err
			}
			h2, err := autograd.Reshape(m.LM.LastHidden, 1, e.Dim(2))
			if err != nil {
				return out, err
			}
			out.Embeds, out.Hidden = append(out.Embeds, e2), append(out.Hidden, h2)
		}
		if row, err = lastRow(logits); err != nil {
			return out, err
		}
	}
	return out, nil
}
