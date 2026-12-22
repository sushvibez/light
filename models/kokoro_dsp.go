package models

import (
	"math"
	"sync"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// kLSTM is a bidirectional single-layer torch.nn.LSTM (gate order i, f, g,
// o; batch 1, no padding). The input projections of both directions are one
// device matmul; the recurrences run on the host, one goroutine per
// direction.
type kLSTM struct {
	wih  *tensor.Tensor // (In, 8H): forward then reverse gates
	bias *tensor.Tensor // (8H): b_ih + b_hh
	whh  [2][]float32   // (4H, H) per direction, row-major
	H    int
	dev  device.Device
}

// forward maps (n, In) to (n, 2H): [forward h_t, reverse h_t].
func (l *kLSTM) forward(x *tensor.Tensor) (*tensor.Tensor, error) {
	x, err := contig(x)
	if err != nil {
		return nil, err
	}
	n := x.Dim(0)
	g, err := ops.MatMul(x, l.wih)
	if err != nil {
		return nil, err
	}
	if g, err = ops.Add(g, l.bias); err != nil {
		return nil, err
	}
	gates, err := kHost(g)
	if err != nil {
		return nil, err
	}
	H := l.H
	out := make([]float32, n*2*H)
	var wg sync.WaitGroup
	for dir := range 2 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			lstmRun(gates, out, l.whh[dir], n, H, dir)
		}()
	}
	wg.Wait()
	return tensor.New(out, []int{n, 2 * H}, l.dev)
}

func kSigmoid(x float32) float32 { return float32(1 / (1 + math.Exp(-float64(x)))) }

// lstmRun runs one direction over precomputed input gates (n, 8H) and
// writes h into out (n, 2H) at column offset dir·H.
func lstmRun(gates, out, whh []float32, n, H, dir int) {
	h := make([]float32, H)
	c := make([]float32, H)
	z := make([]float32, 4*H)
	for step := range n {
		t := step
		if dir == 1 {
			t = n - 1 - step
		}
		gx := gates[t*8*H+dir*4*H : t*8*H+(dir+1)*4*H]
		for r := range 4 * H {
			w := whh[r*H : (r+1)*H]
			var acc float32
			for k, hv := range h {
				acc += w[k] * hv
			}
			z[r] = gx[r] + acc
		}
		for k := range H {
			i := kSigmoid(z[k])
			f := kSigmoid(z[H+k])
			gg := float32(math.Tanh(float64(z[2*H+k])))
			o := kSigmoid(z[3*H+k])
			c[k] = f*c[k] + i*gg
			h[k] = o * float32(math.Tanh(float64(c[k])))
		}
		copy(out[t*2*H+dir*H:t*2*H+(dir+1)*H], h)
	}
}

// kokoroSource is the generator's harmonic-plus-noise source and its STFT
// (SourceModuleHnNSF + SineGen + TorchSTFT.transform): f0 holds the F0
// curve (one value per up samples), w / b merge the 9 harmonics. It returns
// the (n_fft + 2, frames) magnitude-then-phase spectrogram, row-major.
//
// The arithmetic follows the reference in float32: the phase increment is
// downsampled (linear, scale 1/up), cumulatively summed (in float64, as
// torch's CPU cumsum accumulates), scaled and linearly upsampled back. The
// reference's random initial phases are added at sample 0 only, which the
// downsampling never reads, so they are left out.
func kokoroSource(f0 []float32, w [9]float32, b float32, noise func(n int) []float32, up, nfft, hop int) ([]float32, int) {
	const (
		sr       = float32(KokoroSampleRate)
		sineAmp  = float32(0.1)
		noiseStd = float32(0.003)
		voiced   = float32(10)
		nh       = 9
	)
	N := len(f0)
	L := N * up
	// rad[t][h] = (f0·(h+1) / sr) mod 1 at the downsampled points.
	nDown := int(math.Floor(float64(L) * (1 / float64(up))))
	scaleD := float32(1 / (1 / float64(up)))
	rad := func(t, h int) float32 {
		v := f0[t/up] * float32(h+1) / sr
		return v - float32(math.Floor(float64(v)))
	}
	down := make([]float32, nDown*nh)
	for dst := range nDown {
		i0, i1, l0, l1 := linearIndex(scaleD, dst, L)
		for h := range nh {
			down[dst*nh+h] = rad(i0, h)*l0 + rad(i1, h)*l1
		}
	}
	// phase = cumsum(rad) · 2 · π · up
	phase := make([]float32, nDown*nh)
	pi := float32(math.Pi)
	upf := float32(up)
	for h := range nh {
		var acc float64
		for t := range nDown {
			acc += float64(down[t*nh+h])
			p := float32(acc) * 2
			p *= pi
			phase[t*nh+h] = p * upf
		}
	}
	nUp := int(math.Floor(float64(nDown) * float64(up)))
	scaleU := float32(1 / float64(up))
	if nUp != L {
		nUp = min(nUp, L)
	}
	z := noise(L * nh)
	src := make([]float32, L)
	for t := range nUp {
		i0, i1, l0, l1 := linearIndex(scaleU, t, nDown)
		f := f0[t/up]
		uv := float32(0)
		if f > voiced {
			uv = 1
		}
		amp := uv*noiseStd + (1-uv)*sineAmp/3
		var acc float32
		for h := range nh {
			ph := phase[i0*nh+h]*l0 + phase[i1*nh+h]*l1
			s := float32(math.Sin(float64(ph))) * sineAmp
			s = s*uv + amp*z[t*nh+h]
			acc += w[h] * s
		}
		src[t] = float32(math.Tanh(float64(acc + b)))
	}
	return stft(src, nfft, hop)
}

// linearIndex is torch's linear interpolation source index
// (align_corners=False) in float32.
func linearIndex(scale float32, dst, inSize int) (int, int, float32, float32) {
	real := scale*(float32(dst)+0.5) - 0.5
	if real < 0 {
		real = 0
	}
	i0 := min(int(math.Floor(float64(real))), inSize-1)
	l1 := real - float32(i0)
	l1 = min(max(l1, 0), 1)
	i1 := i0
	if i0 < inSize-1 {
		i1++
	}
	return i0, i1, 1 - l1, l1
}

func hann(n int) []float64 {
	w := make([]float64, n)
	for i := range w {
		w[i] = float64(float32(0.5 - 0.5*math.Cos(2*math.Pi*float64(i)/float64(n))))
	}
	return w
}

// stft is torch.stft(center=True, reflect padding, periodic Hann window,
// onesided) returning [|X|; angle(X)] as (n_fft/2+1)·2 rows × frames.
func stft(x []float32, nfft, hop int) ([]float32, int) {
	L := len(x)
	pad := nfft / 2
	xp := make([]float64, L+2*pad)
	for i := range xp {
		j := i - pad
		if j < 0 {
			j = -j
		} else if j >= L {
			j = 2*(L-1) - j
		}
		j = min(max(j, 0), L-1)
		xp[i] = float64(x[j])
	}
	frames := L/hop + 1
	bins := nfft/2 + 1
	win := hann(nfft)
	cs, sn := dftTables(nfft)
	out := make([]float32, 2*bins*frames)
	for f := range frames {
		seg := xp[f*hop : f*hop+nfft]
		for k := range bins {
			var re, im float64
			for i, v := range seg {
				wv := v * win[i]
				re += wv * cs[(k*i)%nfft]
				im -= wv * sn[(k*i)%nfft]
			}
			out[k*frames+f] = float32(math.Hypot(re, im))
			out[(bins+k)*frames+f] = float32(math.Atan2(float64(float32(im)), float64(float32(re))))
		}
	}
	return out, frames
}

func dftTables(n int) ([]float64, []float64) {
	cs := make([]float64, n)
	sn := make([]float64, n)
	for i := range n {
		a := 2 * math.Pi * float64(i) / float64(n)
		cs[i], sn[i] = math.Cos(a), math.Sin(a)
	}
	return cs, sn
}

// kokoroISTFT is the generator's output stage: x holds (n_fft + 2, frames)
// conv_post outputs; magnitude = exp(first half), phase = sin(second half),
// then torch.istft(center=True, periodic Hann window) to hop·(frames−1)
// samples.
func kokoroISTFT(x []float32, frames, nfft, hop int) []float32 {
	bins := nfft/2 + 1
	win := hann(nfft)
	cs, sn := dftTables(nfft)
	total := nfft + hop*(frames-1)
	y := make([]float64, total)
	env := make([]float64, total)
	frame := make([]float64, nfft)
	re := make([]float64, bins)
	im := make([]float64, bins)
	for f := range frames {
		for k := range bins {
			mag := float64(float32(math.Exp(float64(x[k*frames+f]))))
			ph := float64(float32(math.Sin(float64(x[(bins+k)*frames+f]))))
			re[k] = mag * math.Cos(ph)
			im[k] = mag * math.Sin(ph)
		}
		for i := range nfft {
			v := re[0]
			if nfft%2 == 0 {
				if i%2 == 0 {
					v += re[bins-1]
				} else {
					v -= re[bins-1]
				}
			}
			last := bins - 1
			if nfft%2 == 1 {
				last = bins
			}
			for k := 1; k < last; k++ {
				idx := (k * i) % nfft
				v += 2 * (re[k]*cs[idx] - im[k]*sn[idx])
			}
			frame[i] = v / float64(nfft)
		}
		off := f * hop
		for i := range nfft {
			y[off+i] += frame[i] * win[i]
			env[off+i] += win[i] * win[i]
		}
	}
	pad := nfft / 2
	n := hop * (frames - 1)
	out := make([]float32, n)
	for i := range out {
		v := y[pad+i]
		if e := env[pad+i]; e > 1e-11 {
			v /= e
		}
		out[i] = float32(v)
	}
	return out
}
