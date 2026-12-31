package models

import (
	"fmt"
	"image"

	"github.com/sushvibez/light/tensor"
)

// Chat front ends (the engine, light run) render the processor's chat
// template, which places one <|AUDIO|> per clip and one <|IMAGE|> per
// picture between their bos / eos tokens; ExpandPrompt turns that into
// the processor's input, PrefillCache and Step run it in the caller's
// cache.

// Qwen25OmniSystem is the release's system prompt, the one its speech
// output was trained with (the processor warns when another is used with
// audio output).
const Qwen25OmniSystem = "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving " +
	"auditory and visual inputs, as well as generating text and speech."

// ExpandPrompt is the processor for a rendered prompt: clips (16 kHz mono
// samples) become log-mel spectrograms and pictures patches, and each
// <|AUDIO|> / <|IMAGE|> placeholder is repeated for its clip's audio
// tokens or its picture's merged patches, media in prompt order.
func (m *Qwen25Omni) ExpandPrompt(ids []int64, clips [][]float32, images []image.Image) (*Qwen25OmniInput, error) {
	c := &m.Cfg
	in := &Qwen25OmniInput{}
	var filters [][]float32
	nA, nI := 0, 0
	for _, id := range ids {
		switch id {
		case c.AudioTokenID:
			if nA >= len(clips) {
				return nil, fmt.Errorf("qwen2.5-omni: the prompt has more audio placeholders than clips (%d)", len(clips))
			}
			if filters == nil {
				filters = Qwen25OmniMelFilters(c.Audio.NumMelBins)
			}
			clip, err := Qwen25OmniMel(clips[nA], filters)
			if err != nil {
				return nil, fmt.Errorf("audio %d: %w", nA, err)
			}
			n := c.Audio.AudioTokens(clip.Frames)
			if n == 0 {
				return nil, fmt.Errorf("qwen2.5-omni: audio %d is too short", nA)
			}
			in.Audio = append(in.Audio, clip)
			for range n {
				in.IDs = append(in.IDs, id)
			}
			nA++
		case c.ImageTokenID:
			if nI >= len(images) {
				return nil, fmt.Errorf("qwen2.5-omni: the prompt has more image placeholders than images (%d)", len(images))
			}
			if m.Vision == nil {
				return nil, fmt.Errorf("qwen2.5-omni: no vision tower loaded")
			}
			v, err := m.ImagePatches(images[nI])
			if err != nil {
				return nil, fmt.Errorf("image %d: %w", nI, err)
			}
			in.Images = append(in.Images, v)
			merge := c.Vision.SpatialMergeSize
			for range v.Grid[0] * v.Grid[1] * v.Grid[2] / (merge * merge) {
				in.IDs = append(in.IDs, id)
			}
			nI++
		case c.VideoTokenID:
			return nil, fmt.Errorf("qwen2.5-omni: video placeholders are not expanded here")
		default:
			in.IDs = append(in.IDs, id)
		}
	}
	if nA != len(clips) || nI != len(images) {
		return nil, fmt.Errorf("qwen2.5-omni: %d clips and %d images, but the prompt placed %d and %d", len(clips), len(images), nA, nI)
	}
	return in, nil
}

// PrefillCache is Prefill into the caller's cache: the prompt's logits
// (1, T, V) F32 and the delta that continues its positions (Step).
func (m *Qwen25Omni) PrefillCache(in *Qwen25OmniInput, cache *KVCache) (*tensor.Tensor, int64, error) {
	pos, delta, err := m.Cfg.RopeIndex(in)
	if err != nil {
		return nil, 0, err
	}
	audio, image, video, err := m.Features(in)
	if err != nil {
		return nil, 0, err
	}
	h, err := m.Embed(in, audio, image, video)
	if err != nil {
		return nil, 0, err
	}
	logits, err := m.forwardPos(h, pos, cache)
	if err != nil {
		return nil, 0, err
	}
	return logits, delta, nil
}

// Step runs tokens that follow a prefill (every stream at cache length +
// delta onward) and returns their logits (1, len(tokens), V) F32.
func (m *Qwen25Omni) Step(tokens []int64, delta int64, cache *KVCache) (*tensor.Tensor, error) {
	tok, err := tensor.New(append([]int64(nil), tokens...), []int{1, len(tokens)}, m.dev)
	if err != nil {
		return nil, err
	}
	e, err := m.LM.Embed(tok)
	if err != nil {
		return nil, err
	}
	p := make([]int64, len(tokens))
	for i := range p {
		p[i] = int64(cache.Len) + delta + int64(i)
	}
	return m.forwardPos(e, [3][]int64{p, p, p}, cache)
}
