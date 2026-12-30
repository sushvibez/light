package audio

import (
	"fmt"
	"math"
	"runtime"
	"sync"
)

// twiddles returns exp(-2πik/n), k < n.
func twiddles(n int) []complex128 {
	tw := make([]complex128, n)
	for i := range n {
		a := -2 * math.Pi * float64(i) / float64(n)
		tw[i] = complex(math.Cos(a), math.Sin(a))
	}
	return tw
}

// parallelFrames runs fn over [0, frames) split across the CPUs.
func parallelFrames(frames int, fn func(lo, hi int)) {
	workers := min(runtime.GOMAXPROCS(0), (frames+15)/16)
	if workers <= 1 {
		fn(0, frames)
		return
	}
	var wg sync.WaitGroup
	for w := range workers {
		wg.Go(func() { fn(w*frames/workers, (w+1)*frames/workers) })
	}
	wg.Wait()
}

// STFT is torch.stft(x, nfft, hop, window=window, center=True,
// pad_mode="reflect", normalized=normalized, onesided=True) for a window of
// nfft samples (nil: rectangular). It returns the real and imaginary parts
// bin-major, re[k*frames+t], with frames = 1 + len(x)/hop and bins =
// nfft/2+1. normalized divides by sqrt(nfft). len(x) must exceed nfft/2
// (reflect padding).
func STFT(x []float32, nfft, hop int, window []float64, normalized bool) (re, im []float32, frames, bins int, err error) {
	half := nfft / 2
	if nfft%2 != 0 || hop < 1 || len(x) <= half {
		return nil, nil, 0, 0, fmt.Errorf("audio.STFT: nfft %d, hop %d, %d samples", nfft, hop, len(x))
	}
	if window != nil && len(window) != nfft {
		return nil, nil, 0, 0, fmt.Errorf("audio.STFT: window of %d samples for nfft %d", len(window), nfft)
	}
	factors := fftFactors(nfft)
	if factors == nil {
		return nil, nil, 0, 0, fmt.Errorf("audio.STFT: nfft %d has a prime factor above 5", nfft)
	}
	n := len(x)
	padded := make([]float64, n+2*half)
	for i := range padded {
		j := i - half
		if j < 0 {
			j = -j
		} else if j >= n {
			j = 2*(n-1) - j
		}
		padded[i] = float64(x[j])
	}
	scale := 1.0
	if normalized {
		scale = 1 / math.Sqrt(float64(nfft))
	}
	re, im, frames, bins = stftFrames(padded, nfft, hop, window, factors, scale)
	return re, im, frames, bins, nil
}

// STFTValid is torch.stft(x, nfft, hop, window=window, center=False,
// onesided=True): frames start at 0, hop apart, and lie wholly inside x,
// 1 + (len(x)-nfft)/hop of them. The layout is STFT's (bin-major).
func STFTValid(x []float32, nfft, hop int, window []float64) (re, im []float32, frames, bins int, err error) {
	if nfft%2 != 0 || hop < 1 || len(x) < nfft {
		return nil, nil, 0, 0, fmt.Errorf("audio.STFTValid: nfft %d, hop %d, %d samples", nfft, hop, len(x))
	}
	if window != nil && len(window) != nfft {
		return nil, nil, 0, 0, fmt.Errorf("audio.STFTValid: window of %d samples for nfft %d", len(window), nfft)
	}
	factors := fftFactors(nfft)
	if factors == nil {
		return nil, nil, 0, 0, fmt.Errorf("audio.STFTValid: nfft %d has a prime factor above 5", nfft)
	}
	padded := make([]float64, len(x))
	for i, v := range x {
		padded[i] = float64(v)
	}
	re, im, frames, bins = stftFrames(padded, nfft, hop, window, factors, 1)
	return re, im, frames, bins, nil
}

// stftFrames transforms the frames of padded that start hop apart and fit
// in it.
func stftFrames(padded []float64, nfft, hop int, window []float64, factors []int, scale float64) (re, im []float32, frames, bins int) {
	frames = 1 + (len(padded)-nfft)/hop
	bins = nfft/2 + 1
	tw := twiddles(nfft)
	re = make([]float32, bins*frames)
	im = make([]float32, bins*frames)
	parallelFrames(frames, func(lo, hi int) {
		src := make([]complex128, nfft)
		dst := make([]complex128, nfft)
		for t := lo; t < hi; t++ {
			seg := padded[t*hop : t*hop+nfft]
			for i, v := range seg {
				if window != nil {
					v *= window[i]
				}
				src[i] = complex(v, 0)
			}
			fftMixed(dst, src, nfft, 1, factors, tw)
			for k := range bins {
				re[k*frames+t] = float32(real(dst[k]) * scale)
				im[k*frames+t] = float32(imag(dst[k]) * scale)
			}
		}
	})
	return re, im, frames, bins
}

// ISTFT is torch.istft(X, nfft, hop, window=window, center=True,
// normalized=normalized, onesided=True) for a window of nfft samples (nil:
// rectangular), with re and im bin-major as STFT returns them (bins =
// nfft/2+1). The result has hop*(frames-1) samples (torch's length=None).
// As in torch's inverse real FFT, the imaginary parts of the DC and Nyquist
// bins are ignored; frames are overlap-added and divided by the summed
// squared window.
func ISTFT(re, im []float32, frames, nfft, hop int, window []float64, normalized bool) ([]float32, error) {
	half := nfft / 2
	bins := half + 1
	if nfft%2 != 0 || hop < 1 || frames < 1 || len(re) != bins*frames || len(im) != bins*frames {
		return nil, fmt.Errorf("audio.ISTFT: nfft %d, hop %d, %d frames, %d / %d values", nfft, hop, frames, len(re), len(im))
	}
	if window != nil && len(window) != nfft {
		return nil, fmt.Errorf("audio.ISTFT: window of %d samples for nfft %d", len(window), nfft)
	}
	factors := fftFactors(nfft)
	if factors == nil {
		return nil, fmt.Errorf("audio.ISTFT: nfft %d has a prime factor above 5", nfft)
	}
	win := window
	if win == nil {
		win = make([]float64, nfft)
		for i := range win {
			win[i] = 1
		}
	}
	scale := 1 / float64(nfft)
	if normalized {
		scale = math.Sqrt(float64(nfft)) / float64(nfft)
	}
	tw := twiddles(nfft)
	out := make([]float64, frames*nfft)
	parallelFrames(frames, func(lo, hi int) {
		src := make([]complex128, nfft)
		dst := make([]complex128, nfft)
		for t := lo; t < hi; t++ {
			clear(src)
			// x = conj(FFT(conj(X))) / N; its real part is all that is kept.
			src[0] = complex(float64(re[t]), 0)
			for k := 1; k < half; k++ {
				c := complex(float64(re[k*frames+t]), -float64(im[k*frames+t]))
				src[k] = c
				src[nfft-k] = complex(real(c), -imag(c))
			}
			src[half] = complex(float64(re[half*frames+t]), 0)
			fftMixed(dst, src, nfft, 1, factors, tw)
			row := out[t*nfft : (t+1)*nfft]
			for i := range nfft {
				row[i] = real(dst[i]) * scale * win[i]
			}
		}
	})
	total := nfft + hop*(frames-1)
	y := make([]float64, total)
	env := make([]float64, total)
	for t := range frames {
		off := t * hop
		for i, v := range out[t*nfft : (t+1)*nfft] {
			y[off+i] += v
			env[off+i] += win[i] * win[i]
		}
	}
	res := make([]float32, hop*(frames-1))
	for i := range res {
		j := half + i
		if env[j] < 1e-11 {
			return nil, fmt.Errorf("audio.ISTFT: window overlap-add is zero at sample %d", i)
		}
		res[i] = float32(y[j] / env[j])
	}
	return res, nil
}
