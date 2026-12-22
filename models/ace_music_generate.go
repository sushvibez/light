package models

import (
	"fmt"
	"math"

	"github.com/sushvibez/light/tensor"
)

// ACE Music's window geometry (acemusic/timeline.py): 25 latent frames a
// second, streamed in windows of 256 context + 512 new frames.
const (
	AceMusicFrameRate    = 25
	AceMusicSampleRate   = 48000
	AceMusicContext      = 256
	AceMusicHop          = 512
	AceMusicWindowFrames = AceMusicContext + AceMusicHop
)

// AceMusicSeededNoise is the release's seeded DiT noise (rows × 128):
// MLX's float32 normal from Threefry2x32-20 on a split counter, then
// √2·erfinv of a uniform in (−1, 1) (backend/pytorch/dit_noise.py). Both
// release backends replay a saved seed with it.
func AceMusicSeededNoise(rows int, seed uint64) []float32 {
	half := rows * 128 / 2
	hi, lo := uint32(seed>>32), uint32(seed)
	keys := [3]uint32{hi, lo, hi ^ lo ^ 0x1BD11BDA}
	rot := [2][4]uint32{{13, 15, 26, 6}, {17, 29, 16, 24}}
	out := make([]float32, 2*half)
	upper := math.Nextafter32(1, 0)
	toNormal := func(bits uint32) float32 {
		u := float32(bits) * float32(1.0/4294967296.0)
		u = min(u, upper)
		u = u*2 - upper
		return float32(math.Erfinv(float64(u))) * float32(math.Sqrt2)
	}
	for i := range half {
		l, r := uint32(i)+hi, uint32(half+i)+lo
		for b := range 5 {
			for _, s := range rot[b%2] {
				l += r
				r = l ^ (r<<s | r>>(32-s))
			}
			l += keys[(b+1)%3]
			r += keys[(b+2)%3] + uint32(b+1)
		}
		out[i] = toNormal(l)
		out[half+i] = toNormal(r)
	}
	return out
}

// AceMusicGenerateOptions sets up one DiT call (AceMusicFlashDiT.generate).
type AceMusicGenerateOptions struct {
	Steps   int    // solver intervals, 16 by default
	Sampler string // "midpoint" (default) or "euler"
	// Seed makes the noise reproducible with the release; nil leaves Noise
	// to the caller.
	Seed *uint64
	// Noise, when Seed is nil, is frames × 128 (or a whole window's rows
	// in streaming mode, cut to frames).
	Noise []float32
	// Reference and Redo continue earlier latents (see AceMusicSampleOptions).
	Reference []float32
	Redo      int
	// FullContext generates the whole song in one call instead of one
	// streaming window: an odd length gets one silence row, and the last
	// music token repeats over it.
	FullContext bool
}

// Generate denoises one music-token sequence into latents (frames × 128)
// for the caption and lyrics hidden states, as the release's generate does.
func (d *AceMusicDiT) Generate(music []int64, prompt, lyric *tensor.Tensor, o AceMusicGenerateOptions) ([]float32, error) {
	frames := len(music)
	if frames == 0 {
		return nil, fmt.Errorf("ace music: no music tokens")
	}
	refRows := len(o.Reference) / 128
	if len(o.Reference)%128 != 0 || o.Redo < 0 || o.Redo > refRows || refRows >= frames {
		return nil, fmt.Errorf("ace music: reference of %d rows with redo %d for %d frames", refRows, o.Redo, frames)
	}
	if !o.FullContext && frames > AceMusicWindowFrames {
		return nil, fmt.Errorf("ace music: %d music tokens exceed one streaming window (%d)", frames, AceMusicWindowFrames)
	}
	padded := frames
	if o.FullContext {
		padded += frames % 2
	}
	source := d.SilenceSource(padded)
	codes := make([]int64, padded)
	copy(codes, music)
	for i := frames; i < padded; i++ {
		codes[i] = music[frames-1]
	}
	mask := make([]int64, padded)
	for i := range frames {
		mask[i] = 1
	}
	noise := o.Noise
	if o.Seed != nil {
		rows := AceMusicWindowFrames
		if o.FullContext {
			rows = frames
		}
		noise = AceMusicSeededNoise(rows, *o.Seed)
	}
	if !o.FullContext && len(noise) == AceMusicWindowFrames*128 {
		noise = noise[:frames*128]
	}
	if len(noise) != frames*128 {
		return nil, fmt.Errorf("ace music: noise has %d values, want %d", len(noise), frames*128)
	}
	initial := make([]float32, padded*128)
	copy(initial, noise)
	copy(initial[frames*128:], source[frames*128:])
	w, err := d.PrepareWindow(source, mask, codes, prompt, lyric)
	if err != nil {
		return nil, err
	}
	out, err := d.Sample(w, AceMusicSampleOptions{Steps: o.Steps, Sampler: o.Sampler, Noise: initial, Reference: o.Reference, Redo: o.Redo})
	if err != nil {
		return nil, err
	}
	return out[:frames*128], nil
}
