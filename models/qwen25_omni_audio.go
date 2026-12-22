package models

import (
	"fmt"
	"math"

	"github.com/sushvibez/light/audio"
	"github.com/sushvibez/light/autograd"
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// Qwen25OmniAudioConfig is the thinker's audio_config.
type Qwen25OmniAudioConfig struct {
	NumMelBins         int // 128
	DModel             int // 1280
	Layers             int // 32
	Heads              int // 20
	FFN                int // 5120
	NWindow            int // 100: conv / attention chunk = 2·NWindow mel frames
	MaxSourcePositions int // 1500: sinusoid table rows
	OutputDim          int // the thinker's hidden size
}

type qwen25OmniAudioLayer struct {
	LN1        *nn.LayerNorm
	Q, K, V, O *nn.Linear // K has no bias
	LN2        *nn.LayerNorm
	FC1, FC2   *nn.Linear
}

// Qwen25OmniAudio is Qwen2_5OmniAudioEncoder: per chunk of 2·NWindow mel
// frames two Conv1d (k3, the second stride 2) with exact GELU, sinusoid
// positions restarting in every chunk, pre-LN transformer layers attending
// within the chunk, then per clip stride-2 average pooling, ln_post and a
// projection to the thinker's width. F32.
type Qwen25OmniAudio struct {
	Cfg            Qwen25OmniAudioConfig
	Conv1W, Conv1B *tensor.Tensor // (D, mel, 1, 3), (D)
	Conv2W, Conv2B *tensor.Tensor // (D, D, 1, 3), (D)
	Pos            *tensor.Tensor // (MaxSourcePositions, D)
	Layers         []*qwen25OmniAudioLayer
	LNPost         *nn.LayerNorm
	Proj           *nn.Linear

	dev device.Device
}

func newQwen25OmniAudio(cfg Qwen25OmniAudioConfig, dev device.Device) (*Qwen25OmniAudio, error) {
	D := cfg.DModel
	if cfg.Heads <= 0 || D%cfg.Heads != 0 || cfg.NWindow <= 0 || cfg.NumMelBins <= 0 {
		return nil, fmt.Errorf("qwen2.5-omni audio: bad config %+v", cfg)
	}
	if cfg.MaxSourcePositions < cfg.NWindow {
		return nil, fmt.Errorf("qwen2.5-omni audio: %d positions for %d-token chunks", cfg.MaxSourcePositions, cfg.NWindow)
	}
	m := &Qwen25OmniAudio{Cfg: cfg, dev: dev}
	var err error
	z := func(dims ...int) *tensor.Tensor {
		if err != nil {
			return nil
		}
		var t *tensor.Tensor
		t, err = tensor.Zeros(dtype.F32, dims, dev)
		return t
	}
	lin := func(in, out int, bias bool) *nn.Linear {
		if err != nil {
			return nil
		}
		var l *nn.Linear
		l, err = nn.NewLinearUninit(in, out, bias, dtype.F32, dev)
		return l
	}
	ln := func() *nn.LayerNorm {
		if err != nil {
			return nil
		}
		var l *nn.LayerNorm
		l, err = nn.NewLayerNorm(D, 1e-5, dev)
		return l
	}
	m.Conv1W, m.Conv1B = z(D, cfg.NumMelBins, 1, 3), z(D)
	m.Conv2W, m.Conv2B = z(D, D, 1, 3), z(D)
	for range cfg.Layers {
		m.Layers = append(m.Layers, &qwen25OmniAudioLayer{LN1: ln(), Q: lin(D, D, true), K: lin(D, D, false), V: lin(D, D, true),
			O: lin(D, D, true), LN2: ln(), FC1: lin(D, cfg.FFN, true), FC2: lin(cfg.FFN, D, true)})
	}
	m.LNPost, m.Proj = ln(), lin(D, cfg.OutputDim, true)
	if err != nil {
		return nil, err
	}
	if m.Pos, err = sinusoidPositions(cfg.MaxSourcePositions, D, dev); err != nil {
		return nil, err
	}
	return m, nil
}

// front is conv1 → GELU → conv2 (stride 2) → GELU → + positions on a batch
// of equal-length chunks x (B, mel, 1, L), giving (B, L', D).
func (m *Qwen25OmniAudio) front(x *tensor.Tensor) (*tensor.Tensor, error) {
	x, err := ops.Conv2d(x, m.Conv1W, m.Conv1B, [2]int{1, 1}, [2]int{0, 1})
	if err != nil {
		return nil, err
	}
	if x, err = ops.GeluErf(x); err != nil {
		return nil, err
	}
	if x, err = ops.Conv2d(x, m.Conv2W, m.Conv2B, [2]int{1, 2}, [2]int{0, 1}); err != nil {
		return nil, err
	}
	if x, err = ops.GeluErf(x); err != nil {
		return nil, err
	}
	B, D, L := x.Dim(0), x.Dim(1), x.Dim(3)
	if x, err = autograd.Reshape(x, B, D, L); err != nil {
		return nil, err
	}
	if x, err = autograd.Permute(x, 0, 2, 1); err != nil {
		return nil, err
	}
	if x, err = autograd.Contiguous(x); err != nil {
		return nil, err
	}
	pos, err := m.Pos.Narrow(0, 0, L)
	if err != nil {
		return nil, err
	}
	if pos, err = pos.Contiguous(); err != nil {
		return nil, err
	}
	return ops.Add(x, pos)
}

// layers runs the transformer on (B, S, D), attention within each row.
func (m *Qwen25OmniAudio) layers(x *tensor.Tensor) (*tensor.Tensor, error) {
	B, S, D := x.Dim(0), x.Dim(1), x.Dim(2)
	H := m.Cfg.Heads
	hd := D / H
	for _, l := range m.Layers {
		h, err := l.LN1.Forward(x)
		if err != nil {
			return nil, err
		}
		var qkv [3]*tensor.Tensor
		for i, p := range []*nn.Linear{l.Q, l.K, l.V} {
			t, err := p.Forward(h)
			if err != nil {
				return nil, err
			}
			if qkv[i], err = headsForward(t, B, S, H, hd); err != nil {
				return nil, err
			}
		}
		a, err := nn.SDPA(qkv[0], qkv[1], qkv[2], nil)
		if err != nil {
			return nil, err
		}
		if a, err = autograd.Permute(a, 0, 2, 1, 3); err != nil {
			return nil, err
		}
		if a, err = autograd.Contiguous(a); err != nil {
			return nil, err
		}
		if a, err = autograd.Reshape(a, B, S, D); err != nil {
			return nil, err
		}
		if a, err = l.O.Forward(a); err != nil {
			return nil, err
		}
		if x, err = ops.Add(x, a); err != nil {
			return nil, err
		}
		if h, err = l.LN2.Forward(x); err != nil {
			return nil, err
		}
		if h, err = l.FC1.Forward(h); err != nil {
			return nil, err
		}
		if h, err = ops.GeluErf(h); err != nil {
			return nil, err
		}
		if h, err = l.FC2.Forward(h); err != nil {
			return nil, err
		}
		if x, err = ops.Add(x, h); err != nil {
			return nil, err
		}
	}
	return x, nil
}

// Encode runs one clip: mel is (NumMelBins × frames) row-major (its valid
// frames only). Returns the clip's audio tokens (AudioTokens(frames),
// OutputDim) F32.
func (m *Qwen25OmniAudio) Encode(mel []float32, frames int) (*tensor.Tensor, error) {
	nMel, ch := m.Cfg.NumMelBins, 2*m.Cfg.NWindow
	if frames < 3 || len(mel) != nMel*frames {
		return nil, fmt.Errorf("qwen2.5-omni audio: %d values for %d bins × %d frames (at least 3)", len(mel), nMel, frames)
	}
	// Whole chunks run as one batch, the remainder alone: a chunk's
	// zero-padded tail in the reference never reaches its valid outputs.
	chunk := func(start, n, L int) (*tensor.Tensor, error) {
		data := make([]float32, n*nMel*L)
		for c := range n {
			for b := range nMel {
				off := b*frames + start + c*L
				copy(data[(c*nMel+b)*L:(c*nMel+b+1)*L], mel[off:off+L])
			}
		}
		x, err := tensor.New(data, []int{n, nMel, 1, L}, m.dev)
		if err != nil {
			return nil, err
		}
		if x, err = m.front(x); err != nil {
			return nil, err
		}
		if x, err = m.layers(x); err != nil {
			return nil, err
		}
		return autograd.Reshape(x, n*x.Dim(1), x.Dim(2))
	}
	nFull, rem := frames/ch, frames%ch
	var parts []*tensor.Tensor
	if nFull > 0 {
		p, err := chunk(0, nFull, ch)
		if err != nil {
			return nil, err
		}
		parts = append(parts, p)
	}
	if rem > 0 {
		p, err := chunk(nFull*ch, 1, rem)
		if err != nil {
			return nil, err
		}
		parts = append(parts, p)
	}
	x, err := concatRows(parts)
	if err != nil {
		return nil, err
	}
	// Stride-2 average pooling over the clip's tokens (an odd last one is dropped).
	S, D := x.Dim(0), x.Dim(1)
	P := S / 2
	if x, err = x.Narrow(0, 0, 2*P); err != nil {
		return nil, err
	}
	if x, err = autograd.Contiguous(x); err != nil {
		return nil, err
	}
	if x, err = autograd.Reshape(x, P, 2*D); err != nil {
		return nil, err
	}
	a, err := x.Narrow(1, 0, D)
	if err != nil {
		return nil, err
	}
	if a, err = a.Contiguous(); err != nil {
		return nil, err
	}
	b, err := x.Narrow(1, D, D)
	if err != nil {
		return nil, err
	}
	if b, err = b.Contiguous(); err != nil {
		return nil, err
	}
	if x, err = ops.Add(a, b); err != nil {
		return nil, err
	}
	if x, err = ops.Affine(x, 0.5, 0); err != nil {
		return nil, err
	}
	if x, err = m.LNPost.Forward(x); err != nil {
		return nil, err
	}
	return m.Proj.Forward(x)
}

// Qwen25OmniMelFilters is the processor's 128-bin slaney filterbank
// (WhisperFeatureExtractor, 16 kHz, n_fft 400).
func Qwen25OmniMelFilters(nMels int) [][]float32 {
	return audio.MelFilterBank(nMels, audio.WhisperNFFT, audio.WhisperSampleRate, 0, 8000)
}

// Qwen25OmniMaxSamples is the feature extractor's n_samples: 300 s at 16 kHz.
const Qwen25OmniMaxSamples = 300 * audio.WhisperSampleRate

// Qwen25OmniMel is the processor's audio front end for 16 kHz mono
// samples (WhisperFeatureExtractor with chunk_length 300): the clip cut to
// 300 s and zero-padded, Whisper's log-mel, its ceil(len/160) valid frames
// kept. A short zero margin stands in for the padding to 300 s: the kept
// frames see only zeros past the clip either way, and the all-zero frames
// beyond never raise the spectrogram's maximum.
func Qwen25OmniMel(samples []float32, filters [][]float32) (Qwen25OmniAudioClip, error) {
	n := min(len(samples), Qwen25OmniMaxSamples)
	if n == 0 {
		return Qwen25OmniAudioClip{}, fmt.Errorf("qwen2.5-omni: empty audio")
	}
	valid := int(math.Ceil(float64(n) / audio.WhisperHop))
	src := make([]float32, (valid+4)*audio.WhisperHop)
	copy(src, samples[:n])
	full, frames, err := audio.LogMelFrames(src, filters)
	if err != nil {
		return Qwen25OmniAudioClip{}, err
	}
	nMel := len(filters)
	mel := make([]float32, nMel*valid)
	for b := range nMel {
		copy(mel[b*valid:(b+1)*valid], full[b*frames:b*frames+valid])
	}
	return Qwen25OmniAudioClip{Mel: mel, Frames: valid}, nil
}
