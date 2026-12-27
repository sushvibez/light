package models

import (
	"fmt"
	"slices"

	"github.com/sushvibez/light/tensor"
)

// Streaming windows, as the release renders a song (acemusic/timeline.py and
// pipeline.render_ready / render_window): the DiT denoises at most 30.72 s
// (768 frames) at a time. The first window is 256 frames; every later one
// continues the song from the last 256 frames of latents it holds, 16 of
// which (redo) it may rewrite, and adds up to 512 new frames. Each window
// is decoded on its own; its first 256 frames of audio are crossfaded with
// the previous window's held-back tail, and its last 256 frames wait for
// the next window. Every window replays the song's seed.

// AceMusicSpan is one streaming window of a song, in latent frames.
type AceMusicSpan struct {
	Start, End int // the frames the DiT denoises
	Overlap    int // frames continued from the latents already written
	Redo       int // of those, the last ones the window may change
	Final      bool
}

// Locked is the number of continued frames the window keeps as they are.
func (s AceMusicSpan) Locked() int { return s.Overlap - s.Redo }

// stablePCMEnd is the absolute sample (per channel) up to which the audio
// is final once this window is accepted.
func (s AceMusicSpan) stablePCMEnd() int {
	frames := s.End
	if !s.Final {
		frames = max(0, s.End-AceMusicContext)
	}
	return frames * aceSamplesPerFrame
}

const aceSamplesPerFrame = AceMusicSampleRate / AceMusicFrameRate // 1920

// AceMusicTimeline is the release's Timeline: the latents written so far,
// the audio committed, and the audio held back for the next crossfade.
type AceMusicTimeline struct {
	Redo  int  // 12, 16 (the release's default) or 32
	Fixed bool // fixed_window: every window 768 frames, the first included

	latent    []float32 // frames × 128
	committed int       // samples per channel already returned
	pending   []float32 // interleaved stereo held back
}

// NewAceMusicTimeline starts a song.
func NewAceMusicTimeline(redo int, fixed bool) (*AceMusicTimeline, error) {
	if redo != 12 && redo != 16 && redo != 32 {
		return nil, fmt.Errorf("ace music: redo must be 12, 16 or 32 frames, not %d", redo)
	}
	return &AceMusicTimeline{Redo: redo, Fixed: fixed}, nil
}

// Frames is the number of latent frames written.
func (tl *AceMusicTimeline) Frames() int { return len(tl.latent) / 128 }

// Latent is the song's latents so far (frames × 128).
func (tl *AceMusicTimeline) Latent() []float32 { return tl.latent }

// Next is next_window: the window to render when available music tokens
// exist (closed: no more will come), or false to wait.
func (tl *AceMusicTimeline) Next(available int, closed bool) (AceMusicSpan, bool) {
	previous := tl.Frames()
	if available <= previous {
		return AceMusicSpan{}, false
	}
	overlap := min(previous, AceMusicContext)
	var target int
	switch {
	case tl.Fixed:
		target = previous - overlap + AceMusicWindowFrames
	case previous > 0:
		target = previous + AceMusicHop
	default:
		target = AceMusicContext
	}
	if !closed && available < target {
		return AceMusicSpan{}, false
	}
	end := min(available, target)
	return AceMusicSpan{
		Start: previous - overlap, End: end, Overlap: overlap,
		Redo: min(overlap, tl.Redo), Final: closed && end == available,
	}, true
}

// Reference is the latents the window continues (overlap × 128), a copy.
func (tl *AceMusicTimeline) Reference(s AceMusicSpan) []float32 {
	return slices.Clone(tl.latent[s.Start*128 : (s.Start+s.Overlap)*128])
}

// AcceptLatent records a window's latents (its frames × 128), as accept
// does, without audio.
func (tl *AceMusicTimeline) AcceptLatent(s AceMusicSpan, latent []float32) error {
	if tl.Frames() != s.Start+s.Overlap {
		return fmt.Errorf("ace music: stale window %d-%d (%d frames written)", s.Start, s.End, tl.Frames())
	}
	if len(latent) != (s.End-s.Start)*128 {
		return fmt.Errorf("ace music: window %d-%d has %d latent values", s.Start, s.End, len(latent))
	}
	locked := s.Locked() * 128
	if !slices.Equal(latent[:locked], tl.latent[s.Start*128:s.Start*128+locked]) {
		return fmt.Errorf("ace music: window %d-%d changed its locked prefix", s.Start, s.End)
	}
	tl.latent = append(tl.latent[:s.Start*128:s.Start*128], latent...)
	return nil
}

// AcceptPCM blends a window's decoded audio (interleaved stereo for its
// frames, from the window's first sample) into the song and returns the
// samples that became final (interleaved). Call it in window order; the
// latents need not be accepted yet.
func (tl *AceMusicTimeline) AcceptPCM(s AceMusicSpan, pcm []float32) ([]float32, error) {
	if len(pcm) != 2*(s.End-s.Start)*aceSamplesPerFrame {
		return nil, fmt.Errorf("ace music: window %d-%d decoded to %d values", s.Start, s.End, len(pcm))
	}
	// The decoder's request starts at the first sample not yet committed
	// (pcm_start); its output is what follows that sample in pcm.
	offset := tl.committed - s.Start*aceSamplesPerFrame
	if offset < 0 || 2*offset > len(pcm) {
		return nil, fmt.Errorf("ace music: window %d-%d does not cover sample %d", s.Start, s.End, tl.committed)
	}
	cont := slices.Clone(pcm[2*offset:])
	// fade_weights: np.linspace(0, 1, samples) in float32.
	if fade := min(len(tl.pending), len(cont)) / 2; fade > 0 {
		for i := range fade {
			w := float32(0)
			if fade > 1 {
				w = float32(float64(i) / float64(fade-1))
			}
			for c := range 2 {
				j := 2*i + c
				cont[j] = (1-w)*tl.pending[j] + w*cont[j]
			}
		}
	}
	count := min(len(cont)/2, max(0, s.stablePCMEnd()-tl.committed))
	tl.committed += count
	tl.pending = cont[2*count:]
	return cont[:2*count], nil
}

// Finish returns the audio still held back (interleaved).
func (tl *AceMusicTimeline) Finish() []float32 {
	p := tl.pending
	tl.committed += len(p) / 2
	tl.pending = nil
	return p
}

// AceMusicStreamWindow is one rendered window: where it lies and its
// latents (frames × 128).
type AceMusicStreamWindow struct {
	Span   AceMusicSpan
	Latent []float32
}

// AceMusicStreamOptions sets up a streamed song.
type AceMusicStreamOptions struct {
	Steps   int    // solver intervals, 16 by default
	Sampler string // "midpoint" (default) or "euler"
	Seed    uint64 // every window replays it
	Redo    int    // 16 by default
	Fixed   bool   // fixed_window
}

// GenerateStream denoises a song window by window, as the release's
// streaming renderer does with every music token already written: the
// windows and their latents, in order. The song's latents are the last
// window's timeline (AceMusicTimeline.Latent of the returned one).
func (d *AceMusicDiT) GenerateStream(music []int64, prompt, lyric *tensor.Tensor, o AceMusicStreamOptions, progress func(AceMusicSpan)) ([]AceMusicStreamWindow, *AceMusicTimeline, error) {
	if o.Redo == 0 {
		o.Redo = 16
	}
	tl, err := NewAceMusicTimeline(o.Redo, o.Fixed)
	if err != nil {
		return nil, nil, err
	}
	var out []AceMusicStreamWindow
	for {
		s, ok := tl.Next(len(music), true)
		if !ok {
			return out, tl, nil
		}
		if progress != nil {
			progress(s)
		}
		seed := o.Seed
		lat, err := d.Generate(music[s.Start:s.End], prompt, lyric, AceMusicGenerateOptions{
			Steps: o.Steps, Sampler: o.Sampler, Seed: &seed, Reference: tl.Reference(s), Redo: s.Redo,
		})
		if err != nil {
			return nil, nil, fmt.Errorf("window %d-%d: %w", s.Start, s.End, err)
		}
		if err := tl.AcceptLatent(s, lat); err != nil {
			return nil, nil, err
		}
		out = append(out, AceMusicStreamWindow{Span: s, Latent: lat})
	}
}

// DecodeStream renders streamed windows as the release's player hears
// them: each window decoded on its own, crossfaded into the previous
// one's tail. Interleaved 48 kHz stereo.
func (m *AceMusicDecoder) DecodeStream(windows []AceMusicStreamWindow, redo int, fixed bool) ([]float32, error) {
	if redo == 0 {
		redo = 16
	}
	tl, err := NewAceMusicTimeline(redo, fixed)
	if err != nil {
		return nil, err
	}
	var song []float32
	for _, w := range windows {
		pcm, err := m.Decode(w.Latent, w.Span.End-w.Span.Start)
		if err != nil {
			return nil, err
		}
		got, err := tl.AcceptPCM(w.Span, pcm)
		if err != nil {
			return nil, err
		}
		song = append(song, got...)
	}
	return append(song, tl.Finish()...), nil
}
