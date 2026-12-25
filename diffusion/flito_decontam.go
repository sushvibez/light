package diffusion

import "math"

// EstimateForegroundML is pymatting's estimate_foreground_ml with its
// defaults (Germer et al. 2020, "Fast Multi-Level Foreground Estimation"),
// which the FLiTo demo's decontaminate_rgb runs: for an image I (h × w × 3
// interleaved, [0, 1]) and its alpha a (h × w), smooth foreground F and
// background B with I = a F + (1 − a) B, solved coarse to fine (levels
// w0^(l/L) × h0^(l/L), nearest-neighbour resizes) by Gauss-Seidel sweeps of
// the 2 × 2 per-pixel systems (10 at sizes ≤ 32, 2 above). The arithmetic
// follows numba's typing of the release's kernel: F32 arrays, F64 where a
// float64 literal enters (1 − a and what depends on it). Returns F.
func EstimateForegroundML(img, alpha []float32, w0, h0 int) []float32 {
	const (
		reg       = float32(1e-5)
		gradW     = float32(1)
		smallIter = 10
		bigIter   = 2
		smallSize = 32
	)
	var fm, bm [3]float32
	fc, bc := 0, 0
	for i := range w0 * h0 {
		if alpha[i] > 0.9 {
			for c := range 3 {
				fm[c] += img[3*i+c]
			}
			fc++
		}
		if alpha[i] < 0.1 {
			for c := range 3 {
				bm[c] += img[3*i+c]
			}
			bc++
		}
	}
	for c := range 3 {
		fm[c] = float32(float64(fm[c]) / (float64(fc) + 1e-5))
		bm[c] = float32(float64(bm[c]) / (float64(bc) + 1e-5))
	}
	wp, hp := 1, 1
	F := []float32{fm[0], fm[1], fm[2]}
	B := []float32{bm[0], bm[1], bm[2]}
	levels := int(math.Ceil(math.Log2(float64(max(w0, h0)))))
	// resize is _resize_nearest(_multichannel): dst (h, w, d) from src (hs, ws, d).
	resize := func(src []float32, ws, hs, w, h, d int) []float32 {
		dst := make([]float32, w*h*d)
		for y := range h {
			for x := range w {
				xs := max(0, min(ws-1, x*ws/w))
				ys := max(0, min(hs-1, y*hs/h))
				copy(dst[(y*w+x)*d:(y*w+x+1)*d], src[(ys*ws+xs)*d:(ys*ws+xs+1)*d])
			}
		}
		return dst
	}
	dx := [4]int{-1, 1, 0, 0}
	dy := [4]int{0, 0, -1, 1}
	for l := 0; l <= levels; l++ {
		w, h := w0, h0
		if levels > 0 {
			w = int(math.RoundToEven(math.Pow(float64(w0), float64(l)/float64(levels))))
			h = int(math.RoundToEven(math.Pow(float64(h0), float64(l)/float64(levels))))
		}
		im := resize(img, w0, h0, w, h, 3)
		al := resize(alpha, w0, h0, w, h, 1)
		F = resize(F, wp, hp, w, h, 3)
		B = resize(B, wp, hp, w, h, 3)
		n := bigIter
		if w <= smallSize && h <= smallSize {
			n = smallIter
		}
		for range n {
			for y := range h {
				for x := range w {
					a0 := al[y*w+x]
					a1 := 1.0 - float64(a0)
					a00 := a0 * a0
					a01 := float64(a0) * a1
					a11 := a1 * a1
					var b0, b1 [3]float32
					for c := range 3 {
						b0[c] = a0 * im[(y*w+x)*3+c]
						b1[c] = float32(a1 * float64(im[(y*w+x)*3+c]))
					}
					for d := range 4 {
						x2 := max(0, min(w-1, x+dx[d]))
						y2 := max(0, min(h-1, y+dy[d]))
						g := a0 - al[y2*w+x2]
						if g < 0 {
							g = -g
						}
						da := reg + gradW*g
						a00 += da
						a11 += float64(da)
						for c := range 3 {
							b0[c] += da * F[(y2*w+x2)*3+c]
							b1[c] += da * B[(y2*w+x2)*3+c]
						}
					}
					det := float64(a00)*a11 - a01*a01
					inv := 1.0 / det
					b00, b01, b11 := inv*a11, inv*-a01, inv*float64(a00)
					for c := range 3 {
						fv := b00*float64(b0[c]) + b01*float64(b1[c])
						bv := b01*float64(b0[c]) + b11*float64(b1[c])
						F[(y*w+x)*3+c] = float32(math.Max(0, math.Min(1, fv)))
						B[(y*w+x)*3+c] = float32(math.Max(0, math.Min(1, bv)))
					}
				}
			}
		}
		wp, hp = w, h
	}
	return F
}

// decontaminate is the demo's decontaminate_rgb on 8-bit planes (r, g, b
// in [0, 1] steps of 1/255, alpha in [0, 1]): the colours replaced by the
// estimated foreground, rounded to 8 bits.
func decontaminate(r, g, b, a []float64, w, h int) {
	n := w * h
	img := make([]float32, 3*n)
	al := make([]float32, n)
	for i := range n {
		img[3*i], img[3*i+1], img[3*i+2] = float32(r[i]), float32(g[i]), float32(b[i])
		al[i] = float32(a[i])
	}
	f := EstimateForegroundML(img, al, w, h)
	for i := range n {
		for c, p := range [3][]float64{r, g, b} {
			p[i] = math.RoundToEven(math.Min(math.Max(float64(f[3*i+c]), 0), 1)*255) / 255
		}
	}
}
