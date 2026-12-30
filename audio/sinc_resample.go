package audio

import (
	"fmt"
	"math"
)

// SincKernel is torchaudio's _get_sinc_resample_kernel as
// transforms.Resample builds it (sinc_interp_hann, computed in float64,
// kept as float32): new rows of width 2·w+orig taps, with orig/new the
// rates over their gcd. lowpass is lowpass_filter_width (6 by default),
// rolloff the cutoff over the lower Nyquist (0.99).
func SincKernel(from, to, lowpass int, rolloff float64) (kernel []float32, rows, taps, w int) {
	return sincKernel(from, to, lowpass, rolloff, 0)
}

// sincKernel builds the Hann window kernel (beta 0) or, for beta > 0,
// sinc_interp_kaiser's: i0(beta·sqrt(1 − (t/lowpass)²)) / i0(beta).
func sincKernel(from, to, lowpass int, rolloff, beta float64) (kernel []float32, rows, taps, w int) {
	g := gcd(from, to)
	orig, nw := from/g, to/g
	base := float64(min(orig, nw)) * rolloff
	w = int(math.Ceil(float64(lowpass*orig) / base))
	taps = 2*w + orig
	kernel = make([]float32, nw*taps)
	lw := float64(lowpass)
	scale := base / float64(orig)
	for j := range nw {
		tj := float64(float32(-j) / float32(nw)) // int64 arange / int: float32 in torch
		for k := range taps {
			t := tj + float64(k-w)/float64(orig)
			t *= base
			t = min(max(t, -lw), lw)
			c := math.Cos(t * math.Pi / lw / 2)
			window := c * c
			if beta > 0 {
				r := t / lw
				window = besselI0(beta*math.Sqrt(1-r*r)) / besselI0(beta)
			}
			t *= math.Pi
			v := 1.0
			if t != 0 {
				v = math.Sin(t) / t
			}
			v *= window * scale
			kernel[j*taps+k] = float32(v)
		}
	}
	return kernel, nw, taps, w
}

// ResampleSinc is torchaudio.transforms.Resample(from, to) (and
// functional.resample with its defaults: sinc_interp_hann,
// lowpass_filter_width 6, rolloff 0.99): the input zero-padded by w
// before and w+orig after, convolved with each kernel row at stride orig,
// rows interleaved and cut to ceil(new·n/orig) samples. Sums are taken in
// float64 (torch sums float32 products in its own order).
func ResampleSinc(x []float32, from, to int) ([]float32, error) {
	if from <= 0 || to <= 0 {
		return nil, fmt.Errorf("audio.ResampleSinc: sample rates must be positive, got %d → %d", from, to)
	}
	if from == to {
		return x, nil
	}
	return resampleKernel(x, from, to, 6, 0.99, 0), nil
}

// ResampleKaiserBest is torchaudio.functional.resample with the
// "kaiser_best" settings (librosa's): sinc_interp_kaiser, lowpass_filter_width
// 64, rolloff 0.9475937167399596, beta 14.769656459379492.
func ResampleKaiserBest(x []float32, from, to int) ([]float32, error) {
	if from <= 0 || to <= 0 {
		return nil, fmt.Errorf("audio.ResampleKaiserBest: sample rates must be positive, got %d → %d", from, to)
	}
	if from == to {
		return x, nil
	}
	return resampleKernel(x, from, to, 64, 0.9475937167399596, 14.769656459379492), nil
}

func resampleKernel(x []float32, from, to, lowpass int, rolloff, beta float64) []float32 {
	kernel, nw, taps, w := sincKernel(from, to, lowpass, rolloff, beta)
	orig := from / gcd(from, to)
	n := len(x)
	padded := make([]float32, w+n+w+orig)
	copy(padded[w:], x)
	blocks := (len(padded)-taps)/orig + 1
	target := int(math.Ceil(float64(nw*n) / float64(orig)))
	out := make([]float32, min(target, blocks*nw))
	for i := range out {
		b, j := i/nw, i%nw
		src := padded[b*orig : b*orig+taps]
		row := kernel[j*taps : (j+1)*taps]
		var s float64
		for k, v := range row {
			s += float64(v) * float64(src[k])
		}
		out[i] = float32(s)
	}
	return out
}

// besselI0 is the modified Bessel function of the first kind, order 0
// (power series; converges for every argument).
func besselI0(x float64) float64 {
	sum, term := 1.0, 1.0
	q := x * x / 4
	for k := 1; k < 500; k++ {
		term *= q / float64(k*k)
		sum += term
		if term < sum*1e-17 {
			break
		}
	}
	return sum
}

// ResampleSincKaiser is torchaudio.functional.resample(x, from, to,
// lowpass_filter_width=lowpass, rolloff=rolloff,
// resampling_method="sinc_interp_kaiser", beta=beta): as ResampleSinc
// with a Kaiser window, i0(β·√(1 - (t/lowpass)²)) / i0(β), in place of
// the squared cosine. β is a float32 0-dim tensor in torchaudio, so it
// is rounded to float32 here too.
func ResampleSincKaiser(x []float32, from, to, lowpass int, rolloff, beta float64) ([]float32, error) {
	if from <= 0 || to <= 0 || lowpass <= 0 {
		return nil, fmt.Errorf("audio.ResampleSincKaiser: rates %d → %d, lowpass width %d", from, to, lowpass)
	}
	if from == to {
		return x, nil
	}
	g := gcd(from, to)
	orig, nw := from/g, to/g
	base := float64(min(orig, nw)) * rolloff
	w := int(math.Ceil(float64(lowpass*orig) / base))
	taps := 2*w + orig
	kernel := make([]float32, nw*taps)
	lw := float64(lowpass)
	b := float64(float32(beta))
	norm := float64(float32(besselI0(b)))
	scale := base / float64(orig)
	for j := range nw {
		tj := float64(float32(-j) / float32(nw))
		for k := range taps {
			t := tj + float64(k-w)/float64(orig)
			t *= base
			t = min(max(t, -lw), lw)
			r := t / lw
			window := besselI0(b*math.Sqrt(1-r*r)) / norm
			t *= math.Pi
			v := 1.0
			if t != 0 {
				v = math.Sin(t) / t
			}
			kernel[j*taps+k] = float32(v * window * scale)
		}
	}
	n := len(x)
	padded := make([]float32, w+n+w+orig)
	copy(padded[w:], x)
	blocks := (len(padded)-taps)/orig + 1
	target := int(math.Ceil(float64(nw*n) / float64(orig)))
	out := make([]float32, min(target, blocks*nw))
	parallelFrames(len(out), func(lo, hi int) {
		for i := lo; i < hi; i++ {
			bl, j := i/nw, i%nw
			src := padded[bl*orig : bl*orig+taps]
			row := kernel[j*taps : (j+1)*taps]
			var s float64
			for k, v := range row {
				s += float64(v) * float64(src[k])
			}
			out[i] = float32(s)
		}
	})
	return out, nil
}
