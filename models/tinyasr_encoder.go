package models

import (
	"fmt"
	"math"

	"github.com/sushvibez/light/internal/parallel"
	"github.com/sushvibez/light/internal/simd"
)

// TinyASR's encoder: icefall's causal Zipformer2 as the release's model.rs
// runs it (activations row-major t x channels). One set of weights runs
// both ways: full context (one chunk over the whole segment, no mask) and
// streaming (chunks with left context, carrying the attention keys and
// values, the nonlinear-attention input and the convolution tails).

const (
	taFW = 19  // frequency width after the front-end convolutions
	taC3 = 128 // channels out of the last convolution / through ConvNeXt
)

type taBiasNorm struct {
	bias  []float32
	scale float32
}

func (n *taBiasNorm) apply(x []float32) {
	d := len(n.bias)
	parallel.For(len(x)/d, max(1, 8192/d), func(lo, hi int) {
		for r := lo * d; r < hi*d; r += d {
			row := x[r : r+d]
			var ss float32
			for i, v := range row {
				e := v - n.bias[i]
				ss += e * e
			}
			s := n.scale / float32(math.Sqrt(float64(ss/float32(d))))
			for i := range row {
				row[i] *= s
			}
		}
	})
}

func loadTABiasNorm(f *tinyASRFile, k string, dim int) (taBiasNorm, error) {
	b, err := f.vec(k+".bias", dim)
	if err != nil {
		return taBiasNorm{}, err
	}
	ls, err := f.vec(k+".log_scale", 1)
	if err != nil {
		return taBiasNorm{}, err
	}
	return taBiasNorm{bias: b, scale: float32(math.Exp(float64(ls[0])))}, nil
}

// taRelPE is CompactRelPositionalEncoding of relative position v.
func taRelPE(v float32, dim int, out []float32) {
	cl := float32(math.Sqrt(float64(dim)))
	sg := float32(1)
	if v < 0 {
		sg = -1
	}
	av := float32(math.Abs(float64(v)))
	xc := cl * sg * (float32(math.Log(float64(av+cl))) - float32(math.Log(float64(cl))))
	ls := float32(dim) / (2 * math.Pi)
	a := float32(math.Atan(float64(xc / ls)))
	for f := 0; f < dim/2; f++ {
		s, c := math.Sincos(float64(a * float32(f+1)))
		out[2*f] = float32(c)
		out[2*f+1] = float32(s)
	}
	out[dim-1] = 1
}

// taTranspose turns rows x cols into cols x rows.
func taTranspose(x []float32, rows, cols int) []float32 {
	t := make([]float32, len(x))
	for r := 0; r < rows; r++ {
		for c := 0; c < cols; c++ {
			t[c*rows+r] = x[r*cols+c]
		}
	}
	return t
}

// taCatCache returns cat(cache, new) and, when cache is set, keeps its
// last len(*cache) values as the new cache.
func taCatCache(cache *[]float32, nw []float32) []float32 {
	if cache == nil {
		return nw
	}
	keep := len(*cache)
	all := make([]float32, 0, keep+len(nw))
	all = append(all, *cache...)
	all = append(all, nw...)
	*cache = append([]float32(nil), all[len(all)-keep:]...)
	return all
}

type taFF struct{ in, out taLinear }

func (f *taFF) addTo(x []float32, t int) {
	h := f.in.apply(x, t)
	taSwooshL(h)
	taAdd(x, f.out.apply(h, t))
}

type taAttnWeights struct {
	inProj, pos   taLinear
	heads, qd, pd int
}

// taRowBlock is the number of query rows one attention task handles.
const taRowBlock = 32

// taPad8 rounds n up to a multiple of 8 (the AVX2 path of simd.MatTB).
func taPad8(n int) int { return (n + 7) &^ 7 }

// apply returns the attention weights heads x t x (left + t), each row
// padded with zeros to taPad8(left + t) (the row stride, also returned).
// keys: cached keys (left x heads*qd), updated; masked: key slots to
// ignore (left + t); pe: encodings of the relative positions
// -(left + t - 1) .. t - 1.
func (a *taAttnWeights) apply(x []float32, t int, keys *[]float32, left int, masked []bool, pe []float32) ([]float32, int) {
	h, qd, pd := a.heads, a.qd, a.pd
	y := a.inProj.apply(x, t)
	w := a.inProj.N
	qdim := h * qd
	k := make([]float32, t*qdim)
	for i := 0; i < t; i++ {
		copy(k[i*qdim:(i+1)*qdim], y[i*w+qdim:i*w+2*qdim])
	}
	k = taCatCache(keys, k)
	tk := left + t
	ts := taPad8(tk)
	np := left + 2*t - 1
	p := a.pos.apply(pe, np)
	out := make([]float32, h*t*ts)
	nb := (t + taRowBlock - 1) / taRowBlock
	hp := h * pd
	parallel.For(h*nb, 1, func(lo, hi int) {
		for u := lo; u < hi; u++ {
			hh, i0 := u/nb, (u%nb)*taRowBlock
			i1 := min(i0+taRowBlock, t)
			o := out[hh*t*ts:]
			simd.MatTB(y[i0*w+hh*qd:], w, k[hh*qd:], qdim, o[i0*ts:], ts, i1-i0, tk, qd)
			for i := i0; i < i1; i++ {
				row := o[i*ts : i*ts+tk]
				pq := y[i*w+2*qdim+hh*pd : i*w+2*qdim+(hh+1)*pd]
				pp := p[(t-1-i)*hp+hh*pd:]
				for j := range row {
					s := row[j]
					pj := pp[j*hp : j*hp+pd]
					for c, q := range pq {
						s += q * pj[c]
					}
					row[j] = s
				}
				for j, m := range masked[:tk] {
					if m {
						row[j] = -1000
					}
				}
				taSoftmaxInPlace(row)
			}
		}
	})
	return out, ts
}

// taWeighted: out (t x heads*d), per head the weights (t x tk, rows ts
// apart, zero beyond tk) times the values' head slice (tk x d of rows vd
// wide).
func taWeighted(wts []float32, heads, t, tk, ts int, v []float32, d int) []float32 {
	vd := len(v) / tk
	// values per head transposed (d x ts, zero padded)
	vt := make([]float32, heads*d*ts)
	parallel.For(heads*d, max(1, 4096/(tk+1)), func(lo, hi int) {
		for u := lo; u < hi; u++ {
			hh, c := u/d, u%d
			r := vt[u*ts : u*ts+tk]
			src := v[hh*d+c:]
			for j := range r {
				r[j] = src[j*vd]
			}
		}
	})
	out := make([]float32, t*heads*d)
	nb := (t + taRowBlock - 1) / taRowBlock
	parallel.For(heads*nb, 1, func(lo, hi int) {
		for u := lo; u < hi; u++ {
			hh, i0 := u/nb, (u%nb)*taRowBlock
			i1 := min(i0+taRowBlock, t)
			simd.MatTB(wts[hh*t*ts+i0*ts:], ts, vt[hh*d*ts:], ts, out[i0*heads*d+hh*d:], heads*d, i1-i0, d, ts)
		}
	})
	return out
}

type taSelfAttn struct {
	in, out taLinear
	heads   int
}

func (s *taSelfAttn) addTo(x []float32, t int, wts []float32, tk, ts int, cache *[]float32) {
	v := taCatCache(cache, s.in.apply(x, t))
	d := s.in.N / s.heads
	o := taWeighted(wts, s.heads, t, tk, ts, v, d)
	taAdd(x, s.out.apply(o, t))
}

type taNonlinAttn struct {
	in, out taLinear
	hid     int
}

func (s *taNonlinAttn) addTo(x []float32, t int, wts []float32, tk, ts int, cache *[]float32) {
	hid := s.hid
	z := s.in.apply(x, t)
	xs := make([]float32, t*hid)
	parallel.For(t, max(1, 4096/hid), func(lo, hi int) {
		for i := lo; i < hi; i++ {
			r := z[i*3*hid : (i+1)*3*hid]
			for c := 0; c < hid; c++ {
				xs[i*hid+c] = r[hid+c] * taTanh(r[c])
			}
		}
	})
	xs = taCatCache(cache, xs)
	o := taWeighted(wts[:t*ts], 1, t, tk, ts, xs, hid)
	for i := 0; i < t; i++ {
		zr := z[i*3*hid+2*hid : (i+1)*3*hid]
		row := o[i*hid : (i+1)*hid]
		for c := range row {
			row[c] *= zr[c]
		}
	}
	taAdd(x, s.out.apply(o, t))
}

type taConv struct {
	in, out          taLinear
	causalW, causalB []float32 // dim x half, dim
	chunkW, chunkB   []float32 // dim x kernel, dim
	causalT, chunkT  []float32 // the weights tap-major
	scale            []float32 // 2 x dim x kernel
	dim, kernel      int
}

// addTo: x += Conv(x). cache: the last kernel/2 rows of gated input before
// this chunk (streaming), updated.
func (cv *taConv) addTo(x []float32, t int, cache *[]float32) {
	d, k := cv.dim, cv.kernel
	lp := k / 2
	z := cv.in.apply(x, t)
	g := make([]float32, t*d)
	parallel.For(t, max(1, 4096/d), func(lo, hi int) {
		for i := lo; i < hi; i++ {
			zr := z[i*2*d : (i+1)*2*d]
			for c := 0; c < d; c++ {
				g[i*d+c] = zr[c] * taSigmoid(zr[d+c])
			}
		}
	})
	var pad []float32
	if cache != nil {
		pad = append(append([]float32(nil), *cache...), g...)
		*cache = append([]float32(nil), pad[len(pad)-lp*d:]...)
	} else {
		pad = append(make([]float32, lp*d), g...)
	}
	half := lp + 1
	yo := make([]float32, t*d)
	parallel.For(t, 8, func(lo, hi int) {
		b := make([]float32, d)
		for i := lo; i < hi; i++ {
			a := yo[i*d : (i+1)*d]
			copy(a, cv.causalB)
			for u := 0; u < half; u++ {
				simd.MulAdd(a, cv.causalT[u*d:(u+1)*d], pad[(i+u)*d:(i+u+1)*d])
			}
			u0, u1 := max(lp-i, 0), min(k, t+lp-i)
			copy(b, cv.chunkB)
			for u := u0; u < u1; u++ {
				simd.MulAdd(b, cv.chunkT[u*d:(u+1)*d], g[(i+u-lp)*d:(i+u-lp+1)*d])
			}
			l, r := -1, -1
			if t < k {
				l, r = i, k-t+i
			} else {
				if i < k {
					l = i
				}
				if i >= t-k {
					r = i - (t - k)
				}
			}
			for c := 0; c < d; c++ {
				f := float32(1)
				if l >= 0 {
					f += cv.scale[(0*d+c)*k+l]
				}
				if r >= 0 {
					f += cv.scale[(1*d+c)*k+r]
				}
				if l < 0 && r < 0 {
					a[c] += b[c]
				} else {
					a[c] += b[c] * f
				}
			}
		}
	})
	taSwooshR(yo)
	taAdd(x, cv.out.apply(yo, t))
}

// taLayerState is one layer's streaming state.
type taLayerState struct {
	key, nonlin, val1, val2, conv1, conv2 []float32
}

func (s taLayerState) clone() taLayerState {
	c := func(v []float32) []float32 { return append([]float32(nil), v...) }
	return taLayerState{c(s.key), c(s.nonlin), c(s.val1), c(s.val2), c(s.conv1), c(s.conv2)}
}

type taLayer struct {
	attn              taAttnWeights
	ff1, ff2, ff3     taFF
	nonlin            taNonlinAttn
	sa1, sa2          taSelfAttn
	conv1, conv2      taConv
	norm              taBiasNorm
	bypass, bypassMid []float32
}

func (l *taLayer) forward(x []float32, t int, st *taLayerState, left int, masked []bool, pe []float32) {
	orig := append([]float32(nil), x...)
	tk := left + t
	var key, nl, v1, v2, c1, c2 *[]float32
	if st != nil {
		key, nl, v1, v2, c1, c2 = &st.key, &st.nonlin, &st.val1, &st.val2, &st.conv1, &st.conv2
	}
	w, ts := l.attn.apply(x, t, key, left, masked, pe)
	l.ff1.addTo(x, t)
	l.nonlin.addTo(x, t, w, tk, ts, nl)
	l.sa1.addTo(x, t, w, tk, ts, v1)
	l.conv1.addTo(x, t, c1)
	l.ff2.addTo(x, t)
	taBypass(orig, x, l.bypassMid)
	l.sa2.addTo(x, t, w, tk, ts, v2)
	l.conv2.addTo(x, t, c2)
	l.ff3.addTo(x, t)
	l.norm.apply(x)
	taBypass(orig, x, l.bypass)
}

type taStack struct {
	layers  []taLayer
	dim, ds int
	down    []float32 // softmax of the downsample bias
	combine []float32
}

// taDownsample: SimpleDownsample, a weighted sum of len(w) consecutive rows
// (the last row repeated as padding).
func taDownsample(x []float32, t, d int, w []float32) ([]float32, int) {
	ds := len(w)
	dt := (t + ds - 1) / ds
	out := make([]float32, dt*d)
	for i := 0; i < dt; i++ {
		o := out[i*d : (i+1)*d]
		for k, wk := range w {
			s := min(i*ds+k, t-1)
			src := x[s*d : (s+1)*d]
			for c := range o {
				o[c] += wk * src[c]
			}
		}
	}
	return out, dt
}

// forward runs the stack on x (t x dim) in place. maskedFull: left-context
// slots at 50 Hz (len leftFull) that hold no audio yet.
func (s *taStack) forward(x []float32, t int, st []taLayerState, leftFull int, maskedFull []bool, posDim int) {
	d := s.dim
	left := leftFull / s.ds
	masked := make([]bool, left)
	for j := range masked {
		if j*s.ds < len(maskedFull) {
			masked[j] = maskedFull[j*s.ds]
		}
	}
	if s.ds == 1 {
		masked = append(masked, make([]bool, t)...)
		taRunLayers(s.layers, x, t, st, left, masked, posDim)
		return
	}
	orig := append([]float32(nil), x...)
	y, dt := taDownsample(x, t, d, s.down)
	masked = append(masked, make([]bool, dt)...)
	taRunLayers(s.layers, y, dt, st, left, masked, posDim)
	for i := 0; i < t; i++ {
		copy(x[i*d:(i+1)*d], y[(i/s.ds)*d:(i/s.ds+1)*d])
	}
	taBypass(orig, x, s.combine)
}

func taRunLayers(layers []taLayer, x []float32, t int, st []taLayerState, left int, masked []bool, posDim int) {
	np := left + 2*t - 1
	pe := make([]float32, np*posDim)
	for i := 0; i < np; i++ {
		taRelPE(float32(i)-float32(left+t-1), posDim, pe[i*posDim:(i+1)*posDim])
	}
	for li := range layers {
		var s *taLayerState
		if st != nil {
			s = &st[li]
		}
		layers[li].forward(x, t, s, left, masked, pe)
	}
}

// taEmbed is Conv2dSubsampling + ConvNeXt, channels-last images (t x f x c).
type taEmbed struct {
	c0, c1, c2 taLinear // im2col rows in PyTorch order (ci*9 + a*3 + b)
	dwW, dwB   []float32
	dwT        []float32 // dwW tap-major (49 x 128)
	pw1, pw2   taLinear
	out        taLinear // input order (f, c), permuted at load from PyTorch's (c, f)
	norm       taBiasNorm
}

// taConv3 is a 3x3 convolution of a channels-last image (t x f x cin), no
// time padding and pf frequency padding, then SwooshR; the output has pad
// zero rows before and after.
func taConv3(x []float32, t, f, cin int, lin *taLinear, st, sf, pf, pad int) ([]float32, int, int) {
	to := (t-3)/st + 1
	fo := (f+2*pf-3)/sf + 1
	n := lin.N
	y := make([]float32, (to+2*pad)*fo*n)
	parallel.For(to, max(1, 4096/(fo*cin+1)), func(lo, hi int) {
		col := make([]float32, fo*9*cin)
		for i := lo; i < hi; i++ {
			clear(col)
			for j := 0; j < fo; j++ {
				row := col[j*9*cin : (j+1)*9*cin]
				for a := 0; a < 3; a++ {
					for b := 0; b < 3; b++ {
						tt, ff := i*st+a, j*sf+b-pf
						if ff < 0 || ff >= f {
							continue
						}
						src := x[(tt*f+ff)*cin : (tt*f+ff+1)*cin]
						for ci, v := range src {
							row[ci*9+a*3+b] = v
						}
					}
				}
			}
			yo := y[(pad+i)*fo*n : (pad+i+1)*fo*n]
			lin.applyInto(col, fo, yo)
			taSwooshR(yo)
		}
	})
	return y, to, fo
}

// convs runs the convolutions up to ConvNeXt: features (t x 80) to
// (t' x 19 x 128) with pad zero rows on each side.
func (e *taEmbed) convs(feats []float32, t, pad int) ([]float32, int) {
	x0, t0, f0 := taConv3(feats, t, taBins, 1, &e.c0, 1, 1, 1, 0)
	x1, t1, f1 := taConv3(x0, t0, f0, 8, &e.c1, 2, 2, 0, 0)
	x, t2, _ := taConv3(x1, t1, f1, 32, &e.c2, 1, 2, 0, pad)
	return x, t2
}

// convnext runs ConvNeXt over rows (tIn x 19 x 128), giving rows
// [3, tIn - 3) of the result: the caller supplies 3 rows of context.
func (e *taEmbed) convnext(rows []float32, tIn int) []float32 {
	t := tIn - 6
	row := taFW * taC3
	z := make([]float32, t*row)
	parallel.For(t, 2, func(lo, hi int) {
		y := make([]float32, row)
		for i := lo; i < hi; i++ {
			for f := 0; f < taFW; f++ {
				a := y[f*taC3 : (f+1)*taC3]
				f0, f1 := max(3-f, 0), min(7, taFW+3-f)
				copy(a, e.dwB)
				for dt := 0; dt < 7; dt++ {
					for df := f0; df < f1; df++ {
						ff := f + df - 3
						simd.MulAdd(a, e.dwT[(dt*7+df)*taC3:(dt*7+df+1)*taC3], rows[(i+dt)*row+ff*taC3:(i+dt)*row+(ff+1)*taC3])
					}
				}
			}
			h := e.pw1.apply(y, taFW)
			taSwooshL(h)
			zb := z[i*row : (i+1)*row]
			e.pw2.applyInto(h, taFW, zb)
			taAdd(zb, rows[(3+i)*row:(4+i)*row])
		}
	})
	return z
}

func (e *taEmbed) finish(x []float32, t int) []float32 {
	y := e.out.apply(x, t)
	e.norm.apply(y)
	return y
}

func loadTAEmbed(f *tinyASRFile, d0 int) (taEmbed, error) {
	var e taEmbed
	var err error
	conv := func(k string, cout, cin int) (taLinear, error) {
		return f.linear(k, true, cout, 9*cin)
	}
	if e.c0, err = conv("encoder_embed.conv.0", 8, 1); err != nil {
		return e, err
	}
	if e.c1, err = conv("encoder_embed.conv.4", 32, 8); err != nil {
		return e, err
	}
	if e.c2, err = conv("encoder_embed.conv.7", taC3, 32); err != nil {
		return e, err
	}
	if e.dwW, err = f.vec("encoder_embed.convnext.depthwise_conv.weight", taC3*49); err != nil {
		return e, err
	}
	if e.dwB, err = f.vec("encoder_embed.convnext.depthwise_conv.bias", taC3); err != nil {
		return e, err
	}
	e.dwT = taTranspose(e.dwW, taC3, 49)
	if e.pw1, err = f.linear("encoder_embed.convnext.pointwise_conv1", true, 0, taC3); err != nil {
		return e, err
	}
	if e.pw2, err = f.linear("encoder_embed.convnext.pointwise_conv2", true, taC3, e.pw1.N); err != nil {
		return e, err
	}
	ok := taFW * taC3
	out, err := f.linear("encoder_embed.out", true, d0, ok)
	if err != nil {
		return e, err
	}
	// column f*C3 + c reads PyTorch's c*FW + f
	w := make([]float32, d0*ok)
	for o := 0; o < d0; o++ {
		for p := 0; p < ok; p++ {
			w[o*ok+p] = out.W[o*ok+(p%taC3)*taFW+p/taC3]
		}
	}
	out.W = w
	e.out = out
	if e.norm, err = loadTABiasNorm(f, "encoder_embed.out_norm", d0); err != nil {
		return e, err
	}
	return e, nil
}

func loadTAStacks(f *tinyASRFile) ([]taStack, int, error) {
	ns, err := f.c("n_stacks", 1, 16)
	if err != nil {
		return nil, 0, err
	}
	posDim, err := f.c("pos_dim", 2, 1024)
	if err != nil {
		return nil, 0, err
	}
	var stacks []taStack
	for s := 0; s < ns; s++ {
		g := func(k string, lo, hi int) (int, error) { return f.c(fmt.Sprintf("%s.%d", k, s), lo, hi) }
		var dim, nl, ds, heads, qd, pd, kernel int
		for _, p := range []struct {
			k      string
			v      *int
			lo, hi int
		}{{"encoder_dim", &dim, 4, 4096}, {"num_encoder_layers", &nl, 1, 64}, {"downsampling_factor", &ds, 1, 64},
			{"num_heads", &heads, 1, 64}, {"query_head_dim", &qd, 1, 1024}, {"pos_head_dim", &pd, 1, 1024},
			{"cnn_module_kernel", &kernel, 1, 255}} {
			if *p.v, err = g(p.k, p.lo, p.hi); err != nil {
				return nil, 0, err
			}
		}
		half := kernel/2 + 1
		hid := 3 * dim / 4
		base := fmt.Sprintf("encoder.encoders.%d", s)
		if ds != 1 {
			base += ".encoder"
		}
		st := taStack{dim: dim, ds: ds}
		for l := 0; l < nl; l++ {
			p := fmt.Sprintf("%s.layers.%d.", base, l)
			var ly taLayer
			ff := func(n string) (taFF, error) {
				in, err := f.linear(p+n+".in_proj", true, 0, dim)
				if err != nil {
					return taFF{}, err
				}
				out, err := f.linear(p+n+".out_proj", true, dim, in.N)
				return taFF{in, out}, err
			}
			cv := func(n string) (taConv, error) {
				q := p + n + "."
				c := taConv{dim: dim, kernel: kernel}
				var err error
				if c.scale, err = f.vec(q+"depthwise_conv.chunkwise_conv_scale", 2*dim*kernel); err != nil {
					return c, err
				}
				if c.in, err = f.linear(q+"in_proj", true, 2*dim, dim); err != nil {
					return c, err
				}
				if c.causalW, err = f.vec(q+"depthwise_conv.causal_conv.weight", dim*half); err != nil {
					return c, err
				}
				if c.causalB, err = f.vec(q+"depthwise_conv.causal_conv.bias", dim); err != nil {
					return c, err
				}
				if c.chunkW, err = f.vec(q+"depthwise_conv.chunkwise_conv.weight", dim*kernel); err != nil {
					return c, err
				}
				if c.chunkB, err = f.vec(q+"depthwise_conv.chunkwise_conv.bias", dim); err != nil {
					return c, err
				}
				c.causalT, c.chunkT = taTranspose(c.causalW, dim, half), taTranspose(c.chunkW, dim, kernel)
				c.out, err = f.linear(q+"out_proj", true, dim, dim)
				return c, err
			}
			sa := func(n string) (taSelfAttn, error) {
				in, err := f.linear(p+n+".in_proj", true, 0, dim)
				if err != nil {
					return taSelfAttn{}, err
				}
				if in.N%heads != 0 {
					return taSelfAttn{}, fmt.Errorf("tinyasr: %s.in_proj rows %d not a multiple of %d heads", p+n, in.N, heads)
				}
				out, err := f.linear(p+n+".out_proj", true, dim, in.N)
				return taSelfAttn{in, out, heads}, err
			}
			ly.attn = taAttnWeights{heads: heads, qd: qd, pd: pd}
			if ly.attn.inProj, err = f.linear(p+"self_attn_weights.in_proj", true, 2*heads*qd+heads*pd, dim); err != nil {
				return nil, 0, err
			}
			if ly.attn.pos, err = f.linear(p+"self_attn_weights.linear_pos", false, heads*pd, posDim); err != nil {
				return nil, 0, err
			}
			if ly.ff1, err = ff("feed_forward1"); err != nil {
				return nil, 0, err
			}
			if ly.ff2, err = ff("feed_forward2"); err != nil {
				return nil, 0, err
			}
			if ly.ff3, err = ff("feed_forward3"); err != nil {
				return nil, 0, err
			}
			ly.nonlin.hid = hid
			if ly.nonlin.in, err = f.linear(p+"nonlin_attention.in_proj", true, 3*hid, dim); err != nil {
				return nil, 0, err
			}
			if ly.nonlin.out, err = f.linear(p+"nonlin_attention.out_proj", true, dim, hid); err != nil {
				return nil, 0, err
			}
			if ly.sa1, err = sa("self_attn1"); err != nil {
				return nil, 0, err
			}
			if ly.sa2, err = sa("self_attn2"); err != nil {
				return nil, 0, err
			}
			if ly.conv1, err = cv("conv_module1"); err != nil {
				return nil, 0, err
			}
			if ly.conv2, err = cv("conv_module2"); err != nil {
				return nil, 0, err
			}
			if ly.norm, err = loadTABiasNorm(f, p+"norm", dim); err != nil {
				return nil, 0, err
			}
			if ly.bypass, err = f.vec(p+"bypass.bypass_scale", dim); err != nil {
				return nil, 0, err
			}
			if ly.bypassMid, err = f.vec(p+"bypass_mid.bypass_scale", dim); err != nil {
				return nil, 0, err
			}
			if len(st.layers) > 0 && (ly.sa1.in.N != st.layers[0].sa1.in.N || ly.sa2.in.N != st.layers[0].sa2.in.N) {
				return nil, 0, fmt.Errorf("tinyasr: stack %d layers differ in value width", s)
			}
			st.layers = append(st.layers, ly)
		}
		if ds != 1 {
			b, err := f.vec(fmt.Sprintf("encoder.encoders.%d.downsample.bias", s), ds)
			if err != nil {
				return nil, 0, err
			}
			st.down = taSoftmaxVec(b)
			if st.combine, err = f.vec(fmt.Sprintf("encoder.encoders.%d.out_combiner.bypass_scale", s), dim); err != nil {
				return nil, 0, err
			}
		}
		stacks = append(stacks, st)
	}
	return stacks, posDim, nil
}
