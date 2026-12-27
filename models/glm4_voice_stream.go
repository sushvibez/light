package models

import (
	"errors"
	"fmt"
	"math"
)

// GLM4VoiceStreamBlocks is web_demo.py's growing chunk schedule: the first
// 25 speech tokens are decoded as soon as they are out, then 50, 100, 150
// and 200 at a time.
var GLM4VoiceStreamBlocks = []int{25, 50, 100, 150, 200}

// Streaming constants of flow_inference.py's AudioDecoder.
const (
	glm4vTokenOverlapLen = 5 // token_overlap_len
	glm4vMelCacheLen     = 1 // mel_cache_len (frames)
	glm4vSourceCacheLen  = glm4vMelCacheLen * 256
)

// GLM4VoiceStream decodes one reply's speech tokens chunk by chunk as
// web_demo.py drives AudioDecoder.token2wav: each chunk's flow call has all
// earlier tokens and the mels already returned as its prompt; the chunk's
// mel is cross-faded (Hamming) with the 34 frames held back from the last
// chunk; one mel frame and its 256 source samples are carried into the next
// vocoder call (the HiFT source cache), whose first 256 samples replace the
// last chunk's withheld ones. Not safe for concurrent use.
type GLM4VoiceStream struct {
	d    *GLM4VoiceDecoder
	seed uint64

	tokens   []int       // flow_prompt_speech_token
	mels     [][]float32 // the mels returned so far, one slice per mel channel
	overlap  []float32   // mels × overlap frames held back, or nil
	cacheMel []float32   // mels × mel_cache_len, or nil
	cacheSrc []float32
	chunks   int
	f0       [][]float32 // the vocoder's F0 per chunk (tests: the reference's), nil: predicted
	done     bool
}

// NewStream starts a streamed decode; seed draws the flow's noise and the
// sine generator's (one draw per chunk).
func (d *GLM4VoiceDecoder) NewStream(seed uint64) *GLM4VoiceStream {
	M := d.Flow.Cfg.OutputSize
	return &GLM4VoiceStream{d: d, seed: seed, mels: make([][]float32, M)}
}

// MelOverlap is AudioDecoder.mel_overlap_len: the frames of token_overlap_len
// tokens (34 at 12.5 Hz).
func (d *GLM4VoiceDecoder) MelOverlap() int {
	return int(float64(glm4vTokenOverlapLen) / d.Flow.Cfg.InputFrameRate * 22050 / 256)
}

// glm4vHamming is np.hamming(n).
func glm4vHamming(n int) []float64 {
	w := make([]float64, n)
	if n == 1 {
		w[0] = 1
		return w
	}
	for i := range w {
		k := float64(1 - n + 2*i)
		w[i] = 0.54 + 0.46*math.Cos(math.Pi*k/float64(n-1))
	}
	return w
}

// Decode is one token2wav call: the speech of tokens (the reply's next
// chunk). Unless finalize, the last mel_overlap_len frames and the last
// 256 samples are held back for the next call. After a finalizing call
// the stream is done.
func (s *GLM4VoiceStream) Decode(tokens []int, finalize bool) ([]float32, error) {
	k := uint64(s.chunks)
	n := uint64(len(s.tokens) + len(tokens))
	seed := s.seed + 0x9e3779b97f4a7c15*(k+1)
	wav, _, err := s.decode(tokens, finalize, nil, seed+n, GLM4VoiceSourceNoise{Seed: seed + n + 1})
	return wav, err
}

// Flush ends a stream whose reply had no speech tokens after the last
// Decode: the frames held back are vocoded as a finalizing call would
// (web_demo.py drops them). Nothing when the stream is done or empty.
func (s *GLM4VoiceStream) Flush() ([]float32, error) {
	if s.done || s.overlap == nil {
		s.done = true
		return nil, nil
	}
	M := s.d.Flow.Cfg.OutputSize
	L := len(s.overlap) / M
	mel := glm4vCatFrames(M, s.cacheMel, s.overlap)
	wav, _, err := s.d.HiFT.vocodeCached(mel, len(mel)/M, GLM4VoiceSourceNoise{Seed: s.seed ^ uint64(L)}, nil, s.cacheSrc)
	s.done = true
	return wav, err
}

// glm4vCatFrames joins (M × a) and (M × b) row-major mels along time.
func glm4vCatFrames(M int, x, y []float32) []float32 {
	a, b := len(x)/M, len(y)/M
	out := make([]float32, 0, M*(a+b))
	for c := range M {
		out = append(out, x[c*a:(c+1)*a]...)
		out = append(out, y[c*b:(c+1)*b]...)
	}
	return out
}

// glm4vFrames returns frames [from, to) of an (M × n) row-major mel.
func glm4vFrames(M int, x []float32, from, to int) []float32 {
	n := len(x) / M
	out := make([]float32, 0, M*(to-from))
	for c := range M {
		out = append(out, x[c*n+from:c*n+to]...)
	}
	return out
}

// decode is token2wav with the flow's noise (nil: drawn from flowSeed) and
// the sine generator's draws given; it returns the speech and the mel it
// keeps as the next prompt (token2wav's tts_mel).
func (s *GLM4VoiceStream) decode(tokens []int, finalize bool, noise []float32, flowSeed uint64, rnd GLM4VoiceSourceNoise) ([]float32, []float32, error) {
	if s.done {
		return nil, nil, errors.New("glm4-voice stream: decode after the final chunk")
	}
	if len(tokens) == 0 {
		return nil, nil, errors.New("glm4-voice stream: no tokens")
	}
	M := s.d.Flow.Cfg.OutputSize
	in := GLM4VoiceFlowInput{Tokens: tokens, PromptTokens: s.tokens, Noise: noise, Seed: flowSeed}
	if len(s.mels[0]) > 0 {
		var pm []float32
		for _, row := range s.mels {
			pm = append(pm, row...)
		}
		in.PromptMel = pm
	}
	mel, frames, err := s.d.Flow.Mel(in)
	if err != nil {
		return nil, nil, err
	}
	L := s.d.MelOverlap()
	if s.overlap != nil { // fade_in_out(tts_mel, mel_overlap, mel_window)
		if frames < L {
			return nil, nil, fmt.Errorf("glm4-voice stream: %d mel frames, fewer than the %d to cross-fade", frames, L)
		}
		w := glm4vHamming(2 * L)
		for c := range M {
			row, ov := mel[c*frames:], s.overlap[c*L:]
			for i := range L {
				row[i] = float32(float64(row[i])*w[i] + float64(ov[i])*w[L+i])
			}
		}
	}
	var cache []float32
	if s.cacheMel != nil {
		mel = glm4vCatFrames(M, s.cacheMel, mel)
		frames += len(s.cacheMel) / M
		cache = s.cacheSrc
	}
	var wav, src []float32
	if !finalize {
		if frames <= L {
			return nil, nil, fmt.Errorf("glm4-voice stream: %d mel frames, the overlap alone is %d", frames, L)
		}
		s.overlap = glm4vFrames(M, mel, frames-L, frames)
		mel = glm4vFrames(M, mel, 0, frames-L)
		frames -= L
		if wav, src, err = s.d.HiFT.vocodeCached(mel, frames, rnd, s.chunkF0(), cache); err != nil {
			return nil, nil, err
		}
		s.cacheMel = glm4vFrames(M, mel, frames-glm4vMelCacheLen, frames)
		s.cacheSrc = append([]float32(nil), src[len(src)-glm4vSourceCacheLen:]...)
		wav = wav[:len(wav)-glm4vSourceCacheLen]
	} else {
		if wav, _, err = s.d.HiFT.vocodeCached(mel, frames, rnd, s.chunkF0(), cache); err != nil {
			return nil, nil, err
		}
		s.overlap, s.cacheMel, s.cacheSrc, s.done = nil, nil, nil, true
	}
	// web_demo.py: the returned mels become the next prompt, the tokens too.
	for c := range M {
		s.mels[c] = append(s.mels[c], mel[c*frames:(c+1)*frames]...)
	}
	s.tokens = append(s.tokens, tokens...)
	s.chunks++
	return wav, mel, nil
}

func (s *GLM4VoiceStream) chunkF0() []float32 {
	if s.chunks < len(s.f0) {
		return s.f0[s.chunks]
	}
	return nil
}
