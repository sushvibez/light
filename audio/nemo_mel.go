package audio

import (
	"fmt"
	"math"
	"runtime"
	"sync"
)

// NeMoMelConfig is NeMo's AudioToMelSpectrogramPreprocessor as the
// Parakeet and IndicConformer checkpoints use it: pre-emphasis, a 512-point
// STFT of a symmetric 400-sample Hann window (centred in the frame) at hop
// 160, power spectrum, slaney mel filterbank, log(x + 2^-24) and
// per-feature normalisation over the valid frames.
type NeMoMelConfig struct {
	NMels     int
	NFFT      int     // 512
	WinLength int     // 400
	Hop       int     // 160
	Preemph   float64 // 0.97; 0 = none
	// ReflectPad pads the signal by NFFT/2 on each side by reflection
	// (IndicConformer's TorchScript preprocessor); false zero-pads, as
	// transformers' ParakeetFeatureExtractor.
	ReflectPad bool
	// AllFrames counts every STFT frame (len/hop + 1) as valid
	// (IndicConformer); false drops the last one (len/hop, NeMo's
	// get_seq_len and transformers' Parakeet).
	AllFrames bool
	// VarFloor clamps the per-feature variance from below (IndicConformer
	// 2^-24); 0 leaves it.
	VarFloor float64
	// Window, when set (WinLength values), replaces the symmetric Hann
	// window: NeMo checkpoints that store featurizer.window (Canary-Qwen,
	// in BF16) run with the stored values.
	Window []float32
}

// ParakeetMelConfig is transformers' ParakeetFeatureExtractor (nvidia
// parakeet-*: 128 bins for TDT 0.6B v3, 80 for the older checkpoints).
func ParakeetMelConfig(nMels int) NeMoMelConfig {
	return NeMoMelConfig{NMels: nMels, NFFT: 512, WinLength: 400, Hop: 160, Preemph: 0.97}
}

// IndicConformerMelConfig is ai4bharat/indic-conformer-600m-multilingual's
// preprocessor.ts (80 bins).
func IndicConformerMelConfig() NeMoMelConfig {
	return NeMoMelConfig{NMels: 80, NFFT: 512, WinLength: 400, Hop: 160, Preemph: 0.97,
		ReflectPad: true, AllFrames: true, VarFloor: 5.960464477539063e-08}
}

// NeMoFrames is the number of valid feature frames for n samples.
func (c NeMoMelConfig) NeMoFrames(n int) int {
	if c.AllFrames {
		return n/c.Hop + 1
	}
	return n / c.Hop
}

// NeMoFilterBank is the slaney filterbank for cfg at 16 kHz (librosa.filters.mel
// with norm="slaney", fmin 0, fmax 8000).
func (c NeMoMelConfig) NeMoFilterBank() [][]float32 {
	return MelFilterBank(c.NMels, c.NFFT, WhisperSampleRate, 0, WhisperSampleRate/2)
}

// NeMoLogMel computes the normalised log-mel features of 16 kHz mono
// samples. filters is (NMels × (NFFT/2+1)), e.g. cfg.NeMoFilterBank().
// Returns the (NMels × frames) row-major features and the frame count
// (cfg.NeMoFrames(len(samples)), at least 2).
func NeMoLogMel(samples []float32, filters [][]float32, cfg NeMoMelConfig) ([]float32, int, error) {
	nfft, win, hop := cfg.NFFT, cfg.WinLength, cfg.Hop
	if nfft <= 0 || win <= 0 || win > nfft || hop <= 0 {
		return nil, 0, fmt.Errorf("audio.NeMoLogMel: bad STFT sizes n_fft %d, win %d, hop %d", nfft, win, hop)
	}
	factors := fftFactors(nfft)
	if factors == nil {
		return nil, 0, fmt.Errorf("audio.NeMoLogMel: n_fft %d is not a product of 2, 3, 4 and 5", nfft)
	}
	bins := nfft/2 + 1
	nMels := len(filters)
	if nMels == 0 || (cfg.NMels != 0 && cfg.NMels != nMels) {
		return nil, 0, fmt.Errorf("audio.NeMoLogMel: %d filter rows, config wants %d", nMels, cfg.NMels)
	}
	for m, row := range filters {
		if len(row) != bins {
			return nil, 0, fmt.Errorf("audio.NeMoLogMel: filter row %d has %d bins, want %d", m, len(row), bins)
		}
	}
	n := len(samples)
	frames := cfg.NeMoFrames(n)
	if frames < 2 {
		return nil, 0, fmt.Errorf("audio.NeMoLogMel: %d samples give %d frames, need at least 2", n, frames)
	}
	half := nfft / 2
	if cfg.ReflectPad && n <= half {
		return nil, 0, fmt.Errorf("audio.NeMoLogMel: reflect padding needs more than %d samples, got %d", half, n)
	}
	// Pre-emphasis, then centre padding.
	x := make([]float64, n+2*half)
	prev := 0.0
	for i, s := range samples {
		v := float64(s)
		x[half+i] = v - cfg.Preemph*prev
		prev = v
	}
	if cfg.ReflectPad {
		for i := 1; i <= half; i++ {
			x[half-i] = x[half+i]
			x[half+n-1+i] = x[half+n-1-i]
		}
	}
	// Symmetric Hann (torch.hann_window(periodic=False), F32) centred in
	// the n_fft frame, as torch.stft pads a shorter window.
	if cfg.Window != nil && len(cfg.Window) != win {
		return nil, 0, fmt.Errorf("audio.NeMoLogMel: window has %d values, want %d", len(cfg.Window), win)
	}
	w := make([]float64, nfft)
	off := (nfft - win) / 2
	for i := range win {
		if cfg.Window != nil {
			w[off+i] = float64(cfg.Window[i])
		} else {
			w[off+i] = float64(float32(0.5 - 0.5*math.Cos(2*math.Pi*float64(i)/float64(win-1))))
		}
	}
	tw := make([]complex128, nfft)
	for i := range nfft {
		a := -2 * math.Pi * float64(i) / float64(nfft)
		tw[i] = complex(math.Cos(a), math.Sin(a))
	}
	spanLo, spanHi := make([]int, nMels), make([]int, nMels)
	for m, row := range filters {
		lo, hi := 0, 0
		for k, v := range row {
			if v != 0 {
				if hi == 0 {
					lo = k
				}
				hi = k + 1
			}
		}
		spanLo[m], spanHi[m] = lo, hi
	}
	const guard = 5.960464477539063e-08 // 2^-24
	mel := make([]float64, nMels*frames)
	run := func(start, end int) {
		src := make([]complex128, nfft)
		dst := make([]complex128, nfft)
		power := make([]float64, bins)
		for f := start; f < end; f++ {
			base := f * hop
			for t := range nfft {
				src[t] = complex(x[base+t]*w[t], 0)
			}
			fftMixed(dst, src, nfft, 1, factors, tw)
			for k := range bins {
				c := dst[k]
				power[k] = real(c)*real(c) + imag(c)*imag(c)
			}
			for m := range nMels {
				row := filters[m]
				var acc float64
				for k := spanLo[m]; k < spanHi[m]; k++ {
					acc += float64(row[k]) * power[k]
				}
				mel[m*frames+f] = math.Log(acc + guard)
			}
		}
	}
	workers := min(runtime.GOMAXPROCS(0), (frames+melFramesPerWorker-1)/melFramesPerWorker)
	if workers <= 1 {
		run(0, frames)
	} else {
		var wg sync.WaitGroup
		for k := range workers {
			wg.Go(func() { run(k*frames/workers, (k+1)*frames/workers) })
		}
		wg.Wait()
	}
	out := make([]float32, len(mel))
	for m := range nMels {
		row := mel[m*frames : (m+1)*frames]
		var mean float64
		for _, v := range row {
			mean += v
		}
		mean /= float64(frames)
		var ss float64
		for _, v := range row {
			ss += (v - mean) * (v - mean)
		}
		variance := ss / float64(frames-1)
		if variance < cfg.VarFloor {
			variance = cfg.VarFloor
		}
		den := math.Sqrt(variance) + 1e-5
		for f, v := range row {
			out[m*frames+f] = float32((v - mean) / den)
		}
	}
	return out, frames, nil
}

// fftFactors splits n into radices (4 first, then 2, 3, 5) for fftMixed;
// nil when n has another prime factor.
func fftFactors(n int) []int {
	var fs []int
	for n%4 == 0 {
		fs = append(fs, 4)
		n /= 4
	}
	for _, p := range []int{2, 3, 5} {
		for n%p == 0 {
			fs = append(fs, p)
			n /= p
		}
	}
	if n != 1 {
		return nil
	}
	if len(fs) == 0 {
		fs = []int{1}
	}
	return fs
}
