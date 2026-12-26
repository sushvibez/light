package models

import (
	"math"
	"math/cmplx"
	"sort"
)

// CaramelCandidate is one of the release's best-of-N draws: its patches'
// latent frames (frames, F), the vocoder's raw samples, whether the stop
// head ended it, and its score (NaN when it was too short to score).
type CaramelCandidate struct {
	Latent  []float32
	Samples []float32
	Stopped bool
	Score   CaramelScore
}

// CaramelScore is _score_candidates' score and its parts.
type CaramelScore struct {
	Total, HNR, Fry, Bleed, Sim, DurDev, StopPen float64
}

// caramelRunaway is _patches_batch's early end for b candidates drawn in
// lockstep: once half of them (rounded up) have stopped, the rest get
// 1.35 times the median finished length plus 4 patches. finish holds the
// finished lengths so far; it returns the patch count after which the
// batch ends (cap when no limit applies yet).
func caramelRunaway(cap, b int, finish []int) int {
	if len(finish) < (b+1)/2 {
		return cap
	}
	f := make([]float64, len(finish))
	for i, v := range finish {
		f[i] = float64(v)
	}
	sort.Float64s(f)
	n := len(f)
	med := f[n/2]
	if n%2 == 0 {
		med = (f[n/2-1] + f[n/2]) / 2
	}
	return min(cap, int(med*1.35)+4)
}

// caramelScore is _score_candidates: each candidate's single-voice clarity
// (the median autocorrelation peak of its loud 30 ms frames between 65 and
// 400 Hz) and vocal fry share, the murmur in its pauses, how close its
// latent frames' mean is to the voice's speaker vector, how far its length
// is from the stopped candidates' median, and a penalty when it never
// stopped. It fills each candidate's Score and returns the best index (the
// first of equals; 0 for a single candidate). ref is the voice's vec,
// rows of F.
func caramelScore(cands []CaramelCandidate, ref []float32, F, sr int) int {
	for i := range cands {
		cands[i].Score = CaramelScore{Total: math.NaN()}
	}
	if len(cands) == 1 {
		return 0
	}
	refVec := caramelMeanActive(ref, F, true)
	var rn float64
	for _, v := range refVec {
		rn += v * v
	}
	rn = math.Sqrt(rn) + 1e-8
	for i := range refVec {
		refVec[i] /= rn
	}
	voice := caramelBandpass(3, 80, 3400, float64(sr))
	mid := caramelBandpass(3, 150, 3400, float64(sr))
	win, hop, nfft := int(0.030*float64(sr)), int(0.010*float64(sr)), 4096
	lagLo, lagHi, fryLag := sr/400, sr/65, sr/79

	var clean, all []float64
	for _, c := range cands {
		d := float64(len(c.Samples)) / float64(sr)
		all = append(all, d)
		if c.Stopped {
			clean = append(clean, d)
		}
	}
	if len(clean) == 0 {
		clean = all
	}
	medDur := ntPercentile(clean, 50)

	best, bestScore := 0, -1e9
	for idx := range cands {
		c := &cands[idx]
		wav := c.Samples
		if len(wav) < win*4 {
			continue
		}
		dur := float64(len(wav)) / float64(sr)
		nf := (len(wav)-win)/hop + 1

		// 1. Harmonic clarity and vocal fry.
		band := caramelSOS(voice, wav)
		rms := caramelFrameRMS(band, nf, win, hop)
		p90 := ntPercentile(rms, 90) + 1e-8
		thr := max(0.012, 0.25*p90)
		var peaks []float64
		fry := 0
		buf := make([]complex128, nfft)
		for f := range nf {
			if !(rms[f] > thr) {
				continue
			}
			fr := band[f*hop : f*hop+win]
			var mean float64
			for _, v := range fr {
				mean += float64(v)
			}
			mean /= float64(win)
			for i := range buf {
				buf[i] = 0
			}
			for i, v := range fr {
				buf[i] = complex(float64(float32(float64(v)-mean)), 0)
			}
			caramelFFT(buf, false)
			for i, v := range buf {
				buf[i] = complex(real(v)*real(v)+imag(v)*imag(v), 0)
			}
			caramelFFT(buf, true)
			e0 := real(buf[0])/float64(nfft) + 1e-8
			pk, lag := math.Inf(-1), 0
			for l := lagLo; l < lagHi; l++ {
				if r := real(buf[l]) / float64(nfft) / e0; r > pk {
					pk, lag = r, l
				}
			}
			peaks = append(peaks, pk)
			if lag > fryLag {
				fry++
			}
		}
		hnr, fryFrac := 0.0, 1.0
		if len(peaks) >= 4 {
			hnr = ntPercentile(peaks, 50)
			fryFrac = float64(fry) / float64(len(peaks))
		}

		// 2. Murmur in the pauses.
		mrms := caramelFrameRMS(caramelSOS(mid, wav), nf, win, hop)
		inner := mrms
		if len(mrms) > 40 {
			inner = mrms[15 : len(mrms)-15]
		}
		mp90 := ntPercentile(inner, 90) + 1e-8
		q35 := ntPercentile(inner, 35)
		var quiet []float64
		for _, v := range inner {
			if v <= q35 {
				quiet = append(quiet, v)
			}
		}
		bleed := 0.0
		if len(quiet) > 0 {
			bleed = ntPercentile(quiet, 75) / mp90
		}
		bleedPen := max(0, bleed-0.03)

		// 3. Speaker timbre in latent space.
		cv := caramelMeanActive(c.Latent, F, len(c.Latent)/F > 4)
		var dot, cn float64
		for i, v := range cv {
			dot += v * refVec[i]
			cn += v * v
		}
		sim := dot / (math.Sqrt(cn) + 1e-8)

		// 4. Length consensus and a clean stop.
		durDev := math.Abs(dur-medDur) / max(medDur, 1)
		stopPen := 3.5
		if c.Stopped {
			stopPen = 0
		}
		total := 2.6*hnr - 2.2*fryFrac - 3.5*bleedPen + 1.6*sim - 2.2*durDev - stopPen
		c.Score = CaramelScore{Total: total, HNR: hnr, Fry: fryFrac, Bleed: bleedPen, Sim: sim, DurDev: durDev, StopPen: stopPen}
		if total > bestScore {
			best, bestScore = idx, total
		}
	}
	return best
}

// caramelMeanActive is the mean of the rows (of F) whose norm is at least
// the rows' 25th percentile norm (all rows when filter is false).
func caramelMeanActive(x []float32, F int, filter bool) []float64 {
	n := len(x) / F
	norms := make([]float64, n)
	for r := range n {
		var s float32
		for _, v := range x[r*F : (r+1)*F] {
			s += v * v
		}
		norms[r] = float64(float32(math.Sqrt(float64(s))))
	}
	thr := math.Inf(-1)
	if filter && n > 0 {
		thr = ntPercentile(norms, 25)
	}
	out := make([]float64, F)
	cnt := 0
	for r := range n {
		if norms[r] >= thr {
			for j, v := range x[r*F : (r+1)*F] {
				out[j] += float64(v)
			}
			cnt++
		}
	}
	for j := range out {
		out[j] /= float64(max(cnt, 1))
	}
	return out
}

// caramelFrameRMS is the RMS of nf frames of win samples, hop apart.
func caramelFrameRMS(x []float32, nf, win, hop int) []float64 {
	out := make([]float64, nf)
	for f := range nf {
		var s float64
		for _, v := range x[f*hop : f*hop+win] {
			s += float64(v) * float64(v)
		}
		out[f] = math.Sqrt(s / float64(win))
	}
	return out
}

// caramelBandpass is scipy.signal.butter(order, [lo, hi], "bandpass", fs,
// output="sos"): the analog Butterworth prototype moved to the band and
// through the prewarped bilinear transform. Each section holds a conjugate
// pair (or two real poles) and the zeros +1 and -1; the gain is on the
// first. Rows are b0 b1 b2 a0 a1 a2.
func caramelBandpass(order int, lo, hi, fs float64) [][6]float64 {
	w1 := 4 * math.Tan(math.Pi*(2*lo/fs)/2)
	w2 := 4 * math.Tan(math.Pi*(2*hi/fs)/2)
	bw, wo := w2-w1, math.Sqrt(w1*w2)
	var poles []complex128
	for m := -order + 1; m < order; m += 2 {
		p := -cmplx.Exp(complex(0, math.Pi*float64(m)/float64(2*order))) * complex(bw/2, 0)
		r := cmplx.Sqrt(p*p - complex(wo*wo, 0))
		poles = append(poles, p+r, p-r)
	}
	k := complex(math.Pow(bw, float64(order))*math.Pow(4, float64(order)), 0)
	var cpx, reals []complex128
	for i, p := range poles {
		k /= 4 - p
		z := (4 + p) / (4 - p)
		poles[i] = z
		switch {
		case math.Abs(imag(z)) < 1e-12:
			reals = append(reals, complex(real(z), 0))
		case imag(z) > 0:
			cpx = append(cpx, z)
		}
	}
	sort.Slice(reals, func(i, j int) bool { return real(reals[i]) < real(reals[j]) })
	var sos [][6]float64
	for _, p := range cpx {
		sos = append(sos, [6]float64{1, 0, -1, 1, -2 * real(p), real(p)*real(p) + imag(p)*imag(p)})
	}
	for i := 0; i+1 < len(reals); i += 2 {
		a, b := real(reals[i]), real(reals[i+1])
		sos = append(sos, [6]float64{1, 0, -1, 1, -(a + b), a * b})
	}
	g := real(k)
	sos[0][0], sos[0][1], sos[0][2] = g*sos[0][0], g*sos[0][1], g*sos[0][2]
	return sos
}

// caramelSOS is scipy.signal.sosfilt in float64, returned as float32.
func caramelSOS(sos [][6]float64, x []float32) []float32 {
	y := make([]float64, len(x))
	for i, v := range x {
		y[i] = float64(v)
	}
	for _, s := range sos {
		var z1, z2 float64
		for i, v := range y {
			o := s[0]*v + z1
			z1 = s[1]*v - s[4]*o + z2
			z2 = s[2]*v - s[5]*o
			y[i] = o
		}
	}
	out := make([]float32, len(y))
	for i, v := range y {
		out[i] = float32(v)
	}
	return out
}

// caramelFFT is an in-place radix-2 FFT (len a power of two); inverse
// without the 1/n.
func caramelFFT(a []complex128, inverse bool) {
	n := len(a)
	for i, j := 1, 0; i < n; i++ {
		bit := n >> 1
		for ; j&bit != 0; bit >>= 1 {
			j ^= bit
		}
		j ^= bit
		if i < j {
			a[i], a[j] = a[j], a[i]
		}
	}
	sign := -1.0
	if inverse {
		sign = 1
	}
	for size := 2; size <= n; size <<= 1 {
		half := size / 2
		tw := make([]complex128, half)
		for i := range tw {
			sn, cs := math.Sincos(sign * 2 * math.Pi * float64(i) / float64(size))
			tw[i] = complex(cs, sn)
		}
		for s := 0; s < n; s += size {
			for i := range half {
				u, v := a[s+i], a[s+i+half]*tw[i]
				a[s+i], a[s+i+half] = u+v, u-v
			}
		}
	}
}
