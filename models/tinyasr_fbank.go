package models

import (
	"math"
	"runtime"
	"sync"
	"sync/atomic"

	"github.com/sushvibez/light/internal/parallel"
	"github.com/sushvibez/light/internal/simd"
)

// TinyASR's front end: the Kaldi log-mel filterbank that sherpa-onnx
// computes for Zipformer models (kaldi-native-fbank defaults), as the
// release's fbank.rs does it: 25 ms povey window every 10 ms, DC offset
// removed, pre-emphasis 0.97, 512-point power spectrum, 80 mel bins between
// 20 Hz and 7600 Hz, no dither, snip_edges false (frame i is centred on
// sample 160 i + 80; samples past either end are mirrored).
const (
	taBins  = 80
	taLen   = 400
	taShift = 160
	taFFT   = 512
)

type taMel struct {
	first int
	w     []float32
}

type taFbank struct {
	window []float32
	mel    []taMel
	twr    []float32 // cos, sin of -2 pi k / 512
	twi    []float32
}

func taMelScale(f float64) float64 { return 1127 * math.Log(1+f/700) }

func newTAFbank() *taFbank {
	fb := &taFbank{window: make([]float32, taLen)}
	for i := range fb.window {
		fb.window[i] = float32(math.Pow(0.5-0.5*math.Cos(2*math.Pi*float64(i)/float64(taLen-1)), 0.85))
	}
	lo, hi := taMelScale(20), taMelScale(8000-400)
	delta := (hi - lo) / float64(taBins+1)
	for b := 0; b < taBins; b++ {
		l, c, r := lo+float64(b)*delta, lo+float64(b+1)*delta, lo+float64(b+2)*delta
		m := taMel{first: -1}
		for i := 0; i < taFFT/2; i++ {
			v := taMelScale(float64(i) * 16000 / taFFT)
			if v > l && v < r {
				if m.first < 0 {
					m.first = i
				}
				if v <= c {
					m.w = append(m.w, float32((v-l)/(c-l)))
				} else {
					m.w = append(m.w, float32((r-v)/(r-c)))
				}
			}
		}
		fb.mel = append(fb.mel, m)
	}
	fb.twr = make([]float32, taFFT/2)
	fb.twi = make([]float32, taFFT/2)
	for k := range fb.twr {
		a := -2 * math.Pi * float64(k) / taFFT
		fb.twr[k], fb.twi[k] = float32(math.Cos(a)), float32(math.Sin(a))
	}
	return fb
}

// taNumFrames is the frame count of n samples once the input is complete.
func taNumFrames(n int) int { return (n + taShift/2) / taShift }

// taNumReady is the count of frames that need only the n samples received
// so far (frame i reads [160 i - 120, 160 i + 280)).
func taNumReady(n int) int {
	if n < 280 {
		return 0
	}
	return (n-280)/taShift + 1
}

// frame computes frame i of the audio whose samples from off on are x.
func (fb *taFbank) frame(x []float32, off, i int, out []float32) {
	n := off + len(x)
	start := i*taShift + taShift/2 - taLen/2
	var w [taLen]float32
	if start >= off && start+taLen <= n {
		copy(w[:], x[start-off:start-off+taLen])
	} else {
		for j := range w {
			s := start + j
			for s < 0 || s >= n {
				if s < 0 {
					s = -s - 1
				} else {
					s = 2*n - 1 - s
				}
			}
			w[j] = x[s-off]
		}
	}
	var sum float32
	for _, v := range w {
		sum += v
	}
	mean := sum / taLen
	for j := range w {
		w[j] -= mean
	}
	for j := taLen - 1; j >= 1; j-- {
		w[j] -= 0.97 * w[j-1]
	}
	w[0] -= 0.97 * w[0]
	const H = taFFT / 2
	var re, im [H]float32
	for k := 0; k < taLen/2; k++ {
		re[k] = w[2*k] * fb.window[2*k]
		im[k] = w[2*k+1] * fb.window[2*k+1]
	}
	fb.fftHalf(&re, &im)
	var pow [H]float32
	x0 := re[0] + im[0]
	pow[0] = x0 * x0
	for k := 1; k < H/2; k++ {
		nk := H - k
		zr, zi := re[k], im[k]
		znr, zni := re[nk], im[nk]
		er, ei := 0.5*(zr+znr), 0.5*(zi-zni)
		or, oi := 0.5*(zi+zni), 0.5*(znr-zr)
		c, s := fb.twr[k], fb.twi[k]
		tr, ti := or*c-oi*s, or*s+oi*c
		ar, ai := er+tr, ei+ti
		br, bi := er-tr, ti-ei
		pow[k] = ar*ar + ai*ai
		pow[nk] = br*br + bi*bi
	}
	q := H / 2
	pow[q] = re[q]*re[q] + im[q]*im[q]
	eps := math.Nextafter32(1, 2) - 1
	for b, m := range fb.mel {
		var e float32
		for j, wv := range m.w {
			e += wv * pow[m.first+j]
		}
		out[b] = float32(math.Log(float64(max(e, eps))))
	}
}

// fftHalf is the in-place radix-2 FFT of length 256 with the even twiddles.
func (fb *taFbank) fftHalf(re, im *[taFFT / 2]float32) {
	const H = taFFT / 2
	j := 0
	for i := 1; i < H; i++ {
		bit := H >> 1
		for j&bit != 0 {
			j ^= bit
			bit >>= 1
		}
		j |= bit
		if i < j {
			re[i], re[j] = re[j], re[i]
			im[i], im[j] = im[j], im[i]
		}
	}
	for ln := 2; ln <= H; ln <<= 1 {
		step := taFFT / ln
		for s := 0; s < H; s += ln {
			for k := 0; k < ln/2; k++ {
				c, d := fb.twr[k*step], fb.twi[k*step]
				a, b := s+k, s+k+ln/2
				xr, xi := re[b]*c-im[b]*d, re[b]*d+im[b]*c
				re[b] = re[a] - xr
				im[b] = im[a] - xi
				re[a] += xr
				im[a] += xi
			}
		}
	}
}

// framesAt computes frames lo..hi (taBins each) of the audio whose samples
// from off on are x.
func (fb *taFbank) framesAt(x []float32, off, lo, hi int) []float32 {
	out := make([]float32, (hi-lo)*taBins)
	parallel.For(hi-lo, 16, func(a, b int) {
		for i := a; i < b; i++ {
			fb.frame(x, off, lo+i, out[i*taBins:(i+1)*taBins])
		}
	})
	return out
}

// TinyASRFbank is the front end's features (frames x 80) of 16 kHz audio.
func TinyASRFbank(audio []float32) ([]float32, int) {
	t := taNumFrames(len(audio))
	return newTAFbank().framesAt(audio, 0, 0, t), t
}

// ---------------------------------------------------------------------------
// small dense helpers (row-major, host f32)

// taLinear is y = x W^T + b with W in PyTorch Linear layout (N x K).
type taLinear struct {
	W    []float32
	B    []float32
	N, K int
}

// apply multiplies m rows of K.
func (l *taLinear) apply(x []float32, m int) []float32 {
	out := make([]float32, m*l.N)
	l.applyInto(x, m, out)
	return out
}

// taTasks runs fn(0) .. fn(n-1) on up to GOMAXPROCS goroutines, each
// taking the next task index as it finishes one (uneven tasks and busy
// cores even out; the caller works too).
func taTasks(n int, fn func(i int)) {
	w := min(runtime.GOMAXPROCS(0), n)
	if w <= 1 {
		for i := 0; i < n; i++ {
			fn(i)
		}
		return
	}
	var next atomic.Int64
	run := func() {
		for {
			i := int(next.Add(1) - 1)
			if i >= n {
				return
			}
			fn(i)
		}
	}
	var wg sync.WaitGroup
	wg.Add(w - 1)
	for range w - 1 {
		go func() {
			defer wg.Done()
			run()
		}()
	}
	run()
	wg.Wait()
}

// Products of few rows (the decoder and joiner steps) are split over
// threads only from taParWork multiply-adds on (the release's MIN_WORK),
// in tasks of at least taTaskWork: below that starting the goroutines
// costs more than the work.
const (
	taParWork  = 1 << 19
	taTaskWork = 1 << 17
)

func (l *taLinear) applyInto(x []float32, m int, out []float32) {
	n, k := l.N, l.K
	if m == 0 {
		return
	}
	work := m * n * k
	if m >= 16 {
		// tasks of 64 rows x 192 outputs; inside, 48 weight rows at a time
		// run past the task's rows (both stay in L2: the weights are read
		// once per 64 rows, not once per tile row)
		const rb, cb, wb = 64, 192, 48
		nr, nc := (m+rb-1)/rb, (n+cb-1)/cb
		taTasks(nr*nc, func(u int) {
			r0, c0 := (u/nc)*rb, (u%nc)*cb
			r1, c1 := min(r0+rb, m), min(c0+cb, n)
			for j0 := c0; j0 < c1; j0 += wb {
				j1 := min(j0+wb, c1)
				simd.MatTB(x[r0*k:], k, l.W[j0*k:], k, out[r0*n+j0:], n, r1-r0, j1-j0, k)
			}
			if l.B != nil {
				for i := r0; i < r1; i++ {
					taAdd(out[i*n+c0:i*n+c1], l.B[c0:c1])
				}
			}
		})
		return
	} else if work >= taParWork {
		// column groups of 3 (MatTB's tile width), so every output is
		// computed the same way whatever the split; each task at least
		// taTaskWork multiply-adds
		parallel.For((n+2)/3, max(1, taTaskWork/(3*m*k)), func(lo, hi int) {
			c0, c1 := lo*3, min(hi*3, n)
			simd.MatTB(x, k, l.W[c0*k:], k, out[c0:], n, m, c1-c0, k)
		})
	} else {
		simd.MatTB(x, k, l.W, k, out, n, m, n, k)
	}
	if l.B != nil {
		for i := 0; i < m; i++ {
			row := out[i*n : (i+1)*n]
			for j, b := range l.B {
				row[j] += b
			}
		}
	}
}

// The release's polynomial exp and ln (kernels.rs; simd.ExpPoly, LnPoly):
// following its arithmetic keeps Light on the same side of near ties.
func taExp(x float32) float32 { return simd.ExpPoly(x) }

// taSwoosh: softplus(v - shift) - 0.08 v - c, in place.
func taSwoosh(x []float32, shift, c float32) {
	parallel.For((len(x)+7)/8, 1<<11, func(lo, hi int) {
		simd.Swoosh(x[lo*8:min(hi*8, len(x))], shift, c)
	})
}

func taSwooshL(x []float32) { taSwoosh(x, 4, 0.035) }
func taSwooshR(x []float32) { taSwoosh(x, 1, 0.3132617) }

func taSigmoid(x float32) float32 { return 1 / (1 + taExp(-x)) }
func taTanh(x float32) float32    { return 1 - 2/(taExp(2*x)+1) }

func taAdd(x, y []float32) {
	for i := range x {
		x[i] += y[i]
	}
}

// taBypass: x = orig + (x - orig) * scale, per channel.
func taBypass(orig, x, scale []float32) {
	d := len(scale)
	parallel.For(len(x)/d, max(1, 8192/d), func(lo, hi int) {
		for r := lo * d; r < hi*d; r += d {
			xr, or := x[r:r+d], orig[r:r+d]
			for i, s := range scale {
				o := or[i]
				xr[i] = o + (xr[i]-o)*s
			}
		}
	})
}

func taSoftmaxVec(b []float32) []float32 {
	m := b[0]
	for _, v := range b {
		m = max(m, v)
	}
	out := make([]float32, len(b))
	var s float32
	for i, v := range b {
		out[i] = float32(math.Exp(float64(v - m)))
		s += out[i]
	}
	for i := range out {
		out[i] /= s
	}
	return out
}

func taSoftmaxInPlace(x []float32) {
	m := x[0]
	for _, v := range x {
		m = max(m, v)
	}
	s := simd.ExpSum(x, x, m)
	inv := 1 / s
	for i := range x {
		x[i] *= inv
	}
}

// taLogSumExp is log(sum(e^v)) of v with maximum m, as the release's
// log_sum_exp: its polynomial exp, a float32 sum in order, then ln.
func taLogSumExp(v []float32, m float32) float32 {
	e := make([]float32, len(v))
	for i, x := range v {
		e[i] = x - m
	}
	simd.ExpPolyTo(e, e)
	var s float32
	for _, x := range e {
		s += x
	}
	return m + float32(math.Log(float64(s)))
}
