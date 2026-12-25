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
	kernel, nw, taps, w := SincKernel(from, to, 6, 0.99)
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
	return out, nil
}
