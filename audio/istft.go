package audio

import (
	"fmt"
	"math"
	"runtime"
	"sync"
)

// ISTFTCenter is torch.istft(onesided=True, center=True, length=length) with
// a periodic Hann window of nfft samples (win_length = nfft).
//
// re and im hold frames × bins values, frame-major. bins may be smaller than
// nfft/2+1: the missing high bins are zero (a head that leaves out the
// Nyquist bin). As in torch's inverse real FFT, the imaginary parts of the
// DC and Nyquist bins are ignored. Frames are overlap-added hop apart,
// divided by the summed squared window, and the first nfft/2 samples are
// dropped; the result has length samples, zero past the last frame.
func ISTFTCenter(re, im []float32, frames, bins, nfft, hop, length int) ([]float32, error) {
	half := nfft / 2
	if nfft%2 != 0 || bins < 1 || bins > half+1 || hop < 1 || frames < 1 {
		return nil, fmt.Errorf("ISTFTCenter: nfft %d, bins %d, hop %d, frames %d", nfft, bins, hop, frames)
	}
	if len(re) < frames*bins || len(im) < frames*bins {
		return nil, fmt.Errorf("ISTFTCenter: %d frames of %d bins need %d values, got %d / %d", frames, bins, frames*bins, len(re), len(im))
	}
	factors := fftFactors(nfft)
	if factors == nil {
		return nil, fmt.Errorf("ISTFTCenter: nfft %d has a prime factor above 5", nfft)
	}
	win := make([]float64, nfft)
	tw := make([]complex128, nfft)
	for i := range nfft {
		win[i] = 0.5 - 0.5*math.Cos(2*math.Pi*float64(i)/float64(nfft))
		a := -2 * math.Pi * float64(i) / float64(nfft)
		tw[i] = complex(math.Cos(a), math.Sin(a))
	}

	// Each frame's windowed inverse DFT, in parallel.
	out := make([]float64, frames*nfft)
	run := func(lo, hi int) {
		src := make([]complex128, nfft)
		dst := make([]complex128, nfft)
		for f := lo; f < hi; f++ {
			clear(src)
			r, m := re[f*bins:(f+1)*bins], im[f*bins:(f+1)*bins]
			// x = conj(FFT(conj(X))) / N; its real part is all that is kept.
			src[0] = complex(float64(r[0]), 0)
			for k := 1; k < bins && k < half; k++ {
				c := complex(float64(r[k]), -float64(m[k]))
				src[k] = c
				src[nfft-k] = complex(real(c), -imag(c))
			}
			if bins == half+1 {
				src[half] = complex(float64(r[half]), 0)
			}
			fftMixed(dst, src, nfft, 1, factors, tw)
			row := out[f*nfft : (f+1)*nfft]
			for i := range nfft {
				row[i] = real(dst[i]) / float64(nfft) * win[i]
			}
		}
	}
	workers := min(runtime.GOMAXPROCS(0), (frames+15)/16)
	if workers <= 1 {
		run(0, frames)
	} else {
		var wg sync.WaitGroup
		for w := range workers {
			wg.Go(func() { run(w*frames/workers, (w+1)*frames/workers) })
		}
		wg.Wait()
	}

	total := nfft + hop*(frames-1)
	y := make([]float64, total)
	env := make([]float64, total)
	for f := range frames {
		off := f * hop
		row := out[f*nfft : (f+1)*nfft]
		for i, v := range row {
			y[off+i] += v
			env[off+i] += win[i] * win[i]
		}
	}
	res := make([]float32, length)
	for i := range res {
		j := half + i
		if j >= total {
			break
		}
		v := y[j]
		if e := env[j]; e > 1e-11 {
			v /= e
		}
		res[i] = float32(v)
	}
	return res, nil
}
