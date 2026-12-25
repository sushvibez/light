package models

import (
	"math"

	"github.com/sushvibez/light/audio"
)

// CohereASRFeatureConfig is processor_config.json's feature_extractor block
// (transformers' CohereAsrFeatureExtractor).
type CohereASRFeatureConfig struct {
	FeatureSize     int     `json:"feature_size"`
	SamplingRate    int     `json:"sampling_rate"`
	NFFT            int     `json:"n_fft"`
	WinLength       int     `json:"win_length"`
	Hop             int     `json:"hop_length"`
	Preemphasis     float64 `json:"preemphasis"`
	Dither          float64 `json:"dither"`
	MaxClipSec      float64 `json:"max_audio_clip_s"`
	OverlapSec      float64 `json:"overlap_chunk_second"`
	MinEnergyWindow int     `json:"min_energy_window_samples"`
}

// DefaultCohereASRFeatures is the extractor's defaults (also the release's).
func DefaultCohereASRFeatures() CohereASRFeatureConfig {
	return CohereASRFeatureConfig{FeatureSize: 128, SamplingRate: 16000, NFFT: 512, WinLength: 400, Hop: 160,
		Preemphasis: 0.97, Dither: 1e-5, MaxClipSec: 35, OverlapSec: 5, MinEnergyWindow: 1600}
}

// MelConfig is the NeMo front end the extractor computes: pre-emphasis, a
// 512-point STFT of a symmetric 400-sample Hann window, zero-padded, slaney
// mel, log(x + 2^-24), per-feature normalisation over len/hop frames.
func (c CohereASRFeatureConfig) MelConfig() audio.NeMoMelConfig {
	return audio.NeMoMelConfig{NMels: c.FeatureSize, NFFT: c.NFFT, WinLength: c.WinLength, Hop: c.Hop, Preemph: c.Preemphasis}
}

// CohereASRFeatures computes the features of one chunk of 16 kHz audio as the
// extractor does: dither (torch.randn seeded with the chunk's length, times
// Dither, added in F32), then the NeMo log-mel. Returns (FeatureSize × frames)
// row-major and frames = len/hop (the valid frames; the extractor's one extra
// padded frame is masked out and changes nothing downstream).
func CohereASRFeatures(samples []float32, filters [][]float32, c CohereASRFeatureConfig) ([]float32, int, error) {
	x := samples
	if c.Dither > 0 && len(samples) >= 16 {
		noise := torchRandnN(uint32(len(samples)), len(samples))
		d := float32(c.Dither)
		x = make([]float32, len(samples))
		for i, v := range samples {
			x[i] = v + d*noise[i]
		}
	}
	return audio.NeMoLogMel(x, filters, c.MelConfig())
}

// CohereASRChunk is one chunk of long audio: samples [Start, End).
type CohereASRChunk struct{ Start, End int }

// CohereASRSplit is the extractor's energy-based split of long audio: audio
// up to MaxClipSec − OverlapSec is one chunk; longer audio is cut into chunks
// of at most MaxClipSec, each ending at the quietest MinEnergyWindow-sample
// window (lowest RMS) within OverlapSec before the chunk's limit. chunked
// reports whether the audio was split (the processor's chunk index is set).
func CohereASRSplit(n int, samples []float32, c CohereASRFeatureConfig) (chunks []CohereASRChunk, chunked bool) {
	sr := float64(c.SamplingRate)
	if float64(n)/sr <= math.Max(0, c.MaxClipSec-c.OverlapSec) {
		return []CohereASRChunk{{0, n}}, false
	}
	size := max(1, int(math.RoundToEven(c.MaxClipSec*sr)))
	ctx := max(1, int(math.RoundToEven(c.OverlapSec*sr)))
	win := c.MinEnergyWindow
	if win <= 0 {
		win = 1600
	}
	if n <= size {
		return []CohereASRChunk{{0, n}}, true
	}
	quietest := func(start, end int) int {
		seg := samples[start:end]
		if len(seg) <= win {
			return (start + end) / 2
		}
		best, idx := math.Inf(1), start
		for i := 0; i < len(seg)-win; i += win {
			var ss float64
			for _, v := range seg[i : i+win] {
				ss += float64(v) * float64(v)
			}
			if e := math.Sqrt(ss / float64(win)); e < best {
				best, idx = e, start+i
			}
		}
		return idx
	}
	for idx := 0; idx < n; {
		if idx+size >= n {
			chunks = append(chunks, CohereASRChunk{idx, n})
			break
		}
		lo, hi := max(idx, idx+size-ctx), min(idx+size, n)
		split := idx + size
		if hi > lo {
			split = quietest(lo, hi)
		}
		split = max(idx+1, min(split, n))
		chunks = append(chunks, CohereASRChunk{idx, split})
		idx = split
	}
	return chunks, true
}
