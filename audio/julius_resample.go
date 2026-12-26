package audio

import (
	"fmt"
	"math"
)

// ResampleFrac is julius.resample_frac(x, from, to) with its defaults
// (zeros 24, rolloff 0.945): after dividing both rates by their GCD, output
// sample j+k·new of y is the dot product of a Hann-windowed sinc kernel
// (one per phase j, normalised to sum 1) with x replicate-padded by width
// on the left and width+old on the right, taken at stride old; the output
// has floor(new·len/old) samples. Kyutai's STT scripts resample their input
// to Mimi's 24 kHz with it. Kernels are built in float64 (julius builds them
// in float32), sums are float64.
func ResampleFrac(x []float32, from, to int) ([]float32, error) {
	if from <= 0 || to <= 0 {
		return nil, fmt.Errorf("audio.ResampleFrac: sample rates must be positive, got %d → %d", from, to)
	}
	g := gcd(from, to)
	oldSR, newSR := from/g, to/g
	if oldSR == newSR || len(x) == 0 {
		return x, nil
	}
	const zeros, rolloff = 24.0, 0.945
	sr := float64(min(oldSR, newSR)) * rolloff
	width := int(math.Ceil(zeros * float64(oldSR) / sr))
	klen := 2*width + oldSR
	kernels := make([][]float64, newSR)
	for i := range newSR {
		k := make([]float64, klen)
		sum := 0.0
		for n := range klen {
			idx := float64(n - width)
			t := (-float64(i)/float64(newSR) + idx/float64(oldSR)) * sr
			t = max(-zeros, min(zeros, t)) * math.Pi
			w := math.Cos(t / zeros / 2)
			v := 1.0
			if t != 0 {
				v = math.Sin(t) / t
			}
			k[n] = v * w * w
			sum += k[n]
		}
		for n := range k {
			k[n] /= sum
		}
		kernels[i] = k
	}
	L := len(x)
	at := func(p int) float64 { // replicate padding
		return float64(x[max(0, min(L-1, p-width))])
	}
	padded := L + 2*width + oldSR
	frames := (padded-klen)/oldSR + 1
	outLen := newSR * L / oldSR
	y := make([]float32, 0, outLen)
	for f := 0; f < frames && len(y) < outLen; f++ {
		for i := 0; i < newSR && len(y) < outLen; i++ {
			s := 0.0
			for n, kv := range kernels[i] {
				s += kv * at(f*oldSR+n)
			}
			y = append(y, float32(s))
		}
	}
	return y, nil
}
