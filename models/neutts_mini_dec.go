package models

import (
	"fmt"
	"math"
	"slices"
)

// NeuTTSMiniDecoder is the release's streaming decoder (GGUF arch
// "minidec"): latents (512 per frame) to an input projection, a 2x
// upsample, a causal sliding-window transformer, and a SEANet of snake
// activations, transposed convolutions and dilated causal residual units
// to audio. It decodes frame by frame with carried state, so a voice warms
// it up before the speech.
type NeuTTSMiniDecoder struct {
	D, Dim, Heads, FF, Window, SPF, SR int
	warmFrames                         int

	winv, wrvq, nmean, nstd []float32
	zr                      int
	inpW, inpB, upW, upB    []float32
	tfNorm                  []float32
	layers                  []ntDecLayer
	conv0, out              ntConv
	outAct                  ntSnake
	stages                  []ntStage
	ropeInv                 []float32
}

type ntDecLayer struct{ n1, n2, qkv, o, w1g, w1u, w2, ls1, ls2 []float32 }

type ntSnake struct{ alpha, inv []float32 }

// ntConv is a causal convolution: w[(tap*cout+o)*cin+c].
type ntConv struct {
	w, b              []float32
	k, dil, cin, cout int
}

type ntResUnit struct {
	a1     ntSnake
	c1     ntConv
	a2     ntSnake
	w2, b2 []float32
}

type ntStage struct {
	act          ntSnake
	w, b         []float32 // transposed conv: w[(j*cout+o)*cin+c], j < 2r
	r, cin, cout int
	res          []ntResUnit
}

// LoadNeuTTSMiniDecoder reads neutts-decoder-q8_0.gguf.
func LoadNeuTTSMiniDecoder(path string) (*NeuTTSMiniDecoder, error) {
	g, fh, err := openNtGGUF(path)
	if err != nil {
		return nil, err
	}
	defer fh.Close()
	if a := g.str("general.architecture"); a != "minidec" {
		return nil, fmt.Errorf("%s: not a NeuTTS Mini decoder (general.architecture %q)", path, a)
	}
	k := func(s string) string { return "minidec." + s }
	d := &NeuTTSMiniDecoder{D: g.u(k("d")), Dim: g.u(k("dim")), Heads: g.u(k("heads")), FF: g.u(k("ff")), Window: g.u(k("window")),
		SPF: g.u(k("samples_per_frame")), SR: g.u(k("sample_rate"))}
	nl := g.u(k("layers"))
	ratios, widths, extra := g.ints(k("ratios")), g.ints(k("widths")), g.ints(k("extra_res"))
	c0 := g.u(k("c0"))
	if g.err != nil {
		return nil, g.err
	}
	if len(ratios) != len(widths) || len(ratios) != len(extra) {
		return nil, fmt.Errorf("%s: bad stage lists", path)
	}
	if d.Window < 1 {
		return nil, fmt.Errorf("%s: an unlimited attention window isn't supported", path)
	}
	d.winv, d.wrvq = g.t("latent.winv"), g.t("latent.w_rvq")
	d.zr = len(d.winv) / 512
	d.nmean, d.nstd = g.t("norm.mean"), g.t("norm.std")
	d.inpW, d.inpB, d.upW, d.upB = g.t("inp.weight"), g.t("inp.bias"), g.t("up.weight"), g.t("up.bias")
	d.tfNorm = g.t("tf.norm")
	for l := 0; l < nl; l++ {
		p := fmt.Sprintf("tf.%d.", l)
		d.layers = append(d.layers, ntDecLayer{g.t(p + "n1"), g.t(p + "n2"), g.t(p + "qkv"), g.t(p + "o"), g.t(p + "w1g"),
			g.t(p + "w1u"), g.t(p + "w2"), g.t(p + "ls1"), g.t(p + "ls2")})
	}
	conv := func(p string, dil int) ntConv {
		dims := g.dims(p + ".weight")
		c := ntConv{w: g.t(p + ".weight"), b: g.t(p + ".bias"), dil: dil}
		if len(dims) == 3 {
			c.cin, c.cout, c.k = dims[0], dims[1], dims[2]
		} else if len(dims) == 2 {
			c.cin, c.cout, c.k = dims[0], dims[1], 1
		}
		return c
	}
	snake := func(p string) ntSnake { return ntSnake{g.t(p + ".alpha"), g.t(p + ".inv")} }
	d.conv0 = conv("conv0", 1)
	cin := c0
	for s := range ratios {
		st := ntStage{act: snake(fmt.Sprintf("st%d.act", s)), w: g.t(fmt.Sprintf("st%d.up.weight", s)), b: g.t(fmt.Sprintf("st%d.up.bias", s)),
			r: ratios[s], cin: cin, cout: widths[s]}
		if dims := g.dims(fmt.Sprintf("st%d.up.weight", s)); g.err == nil && (dims[0] != cin || dims[1] != 2*st.r*st.cout) {
			return nil, fmt.Errorf("%s: bad transposed conv shape", path)
		}
		dil := 1
		for u := 0; u < 1+extra[s]; u, dil = u+1, dil*3 {
			p := fmt.Sprintf("st%d.res%d", s, u)
			st.res = append(st.res, ntResUnit{snake(p + ".a1"), conv(p+".conv1", dil), snake(p + ".a2"), g.t(p + ".conv2.weight"), g.t(p + ".conv2.bias")})
		}
		d.stages = append(d.stages, st)
		cin = widths[s]
	}
	d.outAct = snake("out.act")
	d.out = conv("out.conv", 1)
	if g.err != nil {
		return nil, g.err
	}
	D := float64((d.conv0.k - 1) * d.conv0.dil)
	for _, s := range d.stages {
		D = (D + 1) * float64(s.r)
		for _, r := range s.res {
			D += float64((r.c1.k - 1) * r.c1.dil)
		}
	}
	D += float64((d.out.k - 1) * d.out.dil)
	d.warmFrames = int(math.Ceil(2 * (D/float64(d.SPF) + 1)))
	half := d.Dim / d.Heads / 2
	for i := 0; i < half; i++ {
		d.ropeInv = append(d.ropeInv, float32(math.Pow(10000, float64(-float32(i)/float32(half)))))
	}
	return d, nil
}

// ntDecState is the decoder's carried state.
type ntDecState struct {
	pos    int
	upTail []float32
	k, v   [][]float32 // per layer: the last window-1 positions
	hist   [][]float32 // causal convs' history, in order
	tail   [][]float32 // transposed convs' overlap tails
}

func (d *NeuTTSMiniDecoder) newState() *ntDecState {
	st := &ntDecState{upTail: make([]float32, 2*d.Dim), k: make([][]float32, len(d.layers)), v: make([][]float32, len(d.layers))}
	st.hist = append(st.hist, make([]float32, (d.conv0.k-1)*d.conv0.dil*d.conv0.cin))
	for _, s := range d.stages {
		st.tail = append(st.tail, make([]float32, s.r*s.cout))
		for _, r := range s.res {
			st.hist = append(st.hist, make([]float32, (r.c1.k-1)*r.c1.dil*r.c1.cin))
		}
	}
	st.hist = append(st.hist, make([]float32, (d.out.k-1)*d.out.dil*d.out.cin))
	return st
}

func (st *ntDecState) clone() *ntDecState {
	c := &ntDecState{pos: st.pos, upTail: slices.Clone(st.upTail)}
	for _, v := range st.k {
		c.k = append(c.k, slices.Clone(v))
	}
	for _, v := range st.v {
		c.v = append(c.v, slices.Clone(v))
	}
	for _, v := range st.hist {
		c.hist = append(c.hist, slices.Clone(v))
	}
	for _, v := range st.tail {
		c.tail = append(c.tail, slices.Clone(v))
	}
	return c
}

// latentIn maps latents (n, 512) to the transformer's inputs (n, D).
func (d *NeuTTSMiniDecoder) latentIn(y []float32, n int) []float32 {
	z := make([]float32, n*d.zr)
	ntLinear(z, y, n, 512, d.winv, d.zr, nil)
	in := make([]float32, n*d.D)
	ntLinear(in, z, n, d.zr, d.wrvq, d.D, nil)
	for r := 0; r < n; r++ {
		for o := 0; o < d.D; o++ {
			in[r*d.D+o] = (in[r*d.D+o] - d.nmean[o]) / d.nstd[o]
		}
	}
	return in
}

// transformer runs n frames (2n positions) and returns (2n, dim).
func (d *NeuTTSMiniDecoder) transformer(st *ntDecState, in []float32, n int) []float32 {
	dim, H := d.Dim, d.Heads
	dh := dim / H
	T2 := 2 * n
	x0 := make([]float32, n*dim)
	ntLinear(x0, in, n, d.D, d.inpW, dim, d.inpB)
	// 2x upsample: Z3[t][j][c] = x[t][c]*up[j][c], overlap-added at stride 2.
	x := make([]float32, T2*dim)
	for t := 0; t < n; t++ {
		for i := 0; i < 2; i++ {
			for c := 0; c < dim; c++ {
				f := x0[t*dim+c] * d.upW[i*dim+c]
				var p float32
				if t > 0 {
					p = x0[(t-1)*dim+c] * d.upW[(2+i)*dim+c]
				} else {
					p = st.upTail[i*dim+c]
				}
				x[(2*t+i)*dim+c] = f + p + d.upB[c]
			}
		}
	}
	for i := 0; i < 2; i++ {
		for c := 0; c < dim; c++ {
			st.upTail[i*dim+c] = x0[(n-1)*dim+c] * d.upW[(2+i)*dim+c]
		}
	}
	m := len(st.k[0]) / max(dim, 1)
	if len(d.layers) == 0 {
		m = 0
	}
	L := m + T2
	h := make([]float32, T2*dim)
	qkv := make([]float32, T2*3*dim)
	att := make([]float32, T2*dim)
	tmp := make([]float32, T2*dim)
	g, u := make([]float32, T2*d.FF), make([]float32, T2*d.FF)
	scale := 1 / float32(math.Sqrt(float64(dh)))
	for l, B := range d.layers {
		for i := 0; i < T2; i++ {
			ntRMSNorm(h[i*dim:i*dim+dim], x[i*dim:i*dim+dim], B.n1, 1e-6)
		}
		ntLinear(qkv, h, T2, dim, B.qkv, 3*dim, nil)
		K, V := st.k[l], st.v[l]
		for i := 0; i < T2; i++ {
			r := qkv[i*3*dim:]
			for hh := 0; hh < 2*H; hh++ {
				ntRopeOps(r[hh*dh:hh*dh+dh], d.ropeInv, st.pos+i)
			}
			K = append(K, r[dim:2*dim]...)
			V = append(V, r[2*dim:3*dim]...)
		}
		ntParallel(T2*H, func(job int) {
			i, hh := job/H, job%H
			q := qkv[i*3*dim+hh*dh : i*3*dim+hh*dh+dh]
			qi := m + i // index of this query among the L keys
			j0 := max(0, qi-d.Window+1)
			s := make([]float32, qi-j0+1)
			for j := j0; j <= qi; j++ {
				s[j-j0] = ntDot(q, K[j*dim+hh*dh:j*dim+hh*dh+dh])
			}
			ntSoftmaxRow(s, scale)
			o := att[i*dim+hh*dh : i*dim+hh*dh+dh]
			for c := range o {
				o[c] = 0
			}
			for j := j0; j <= qi; j++ {
				w := s[j-j0]
				vr := V[j*dim+hh*dh : j*dim+hh*dh+dh]
				for c := range o {
					o[c] += w * vr[c]
				}
			}
		})
		keep := min(L, d.Window-1)
		st.k[l] = slices.Clone(K[(L-keep)*dim:])
		st.v[l] = slices.Clone(V[(L-keep)*dim:])
		ntLinear(tmp, att, T2, dim, B.o, dim, nil)
		for i := range x {
			x[i] += tmp[i] * B.ls1[i%dim]
		}
		for i := 0; i < T2; i++ {
			ntRMSNorm(h[i*dim:i*dim+dim], x[i*dim:i*dim+dim], B.n2, 1e-6)
		}
		ntLinear(g, h, T2, dim, B.w1g, d.FF, nil)
		ntLinear(u, h, T2, dim, B.w1u, d.FF, nil)
		for i := range g {
			g[i] = ntSilu(g[i]) * u[i]
		}
		ntLinear(tmp, g, T2, d.FF, B.w2, dim, nil)
		for i := range x {
			x[i] += tmp[i] * B.ls2[i%dim]
		}
	}
	for i := 0; i < T2; i++ {
		ntRMSNorm(x[i*dim:i*dim+dim], x[i*dim:i*dim+dim], d.tfNorm, 1e-6)
	}
	st.pos += T2
	return x
}

// ntRopeOps is the runtime's custom rope (cos and sin in float).
func ntRopeOps(v []float32, inv []float32, p int) {
	half := len(inv)
	fp := float32(p)
	for i := 0; i < half; i++ {
		ang := fp * inv[i]
		c, s := float32(math.Cos(float64(ang))), float32(math.Sin(float64(ang)))
		x1, x2 := v[i], v[i+half]
		v[i] = x1*c - x2*s
		v[i+half] = x1*s + x2*c
	}
}

func ntSnakeApply(x []float32, C int, s ntSnake) []float32 {
	out := make([]float32, len(x))
	for i, v := range x {
		c := i % C
		sn := float32(math.Sin(float64(s.alpha[c] * v)))
		out[i] = v + s.inv[c]*(sn*sn)
	}
	return out
}

// causal runs a causal conv over T rows of x (T, cin) with its history.
func (cv *ntConv) causal(x []float32, T int, hist []float32) []float32 {
	e := append(slices.Clone(hist), x...)
	copy(hist, e[T*cv.cin:])
	y := make([]float32, T*cv.cout)
	ntParallel(T, func(t int) {
		yr := y[t*cv.cout : t*cv.cout+cv.cout]
		for j := 0; j < cv.k; j++ {
			er := e[(t+j*cv.dil)*cv.cin : (t+j*cv.dil)*cv.cin+cv.cin]
			wj := cv.w[j*cv.cout*cv.cin:]
			for o := 0; o < cv.cout; o++ {
				yr[o] += ntDot(er, wj[o*cv.cin:o*cv.cin+cv.cin])
			}
		}
		for o := 0; o < cv.cout; o++ {
			yr[o] += cv.b[o]
		}
	})
	return y
}

// seanet turns transformer rows (T2, dim) into T2/2*spf samples.
func (d *NeuTTSMiniDecoder) seanet(st *ntDecState, xin []float32, T2 int) []float32 {
	hi := 0
	x := d.conv0.causal(xin, T2, st.hist[hi])
	hi++
	T := T2
	for si := range d.stages {
		S := &d.stages[si]
		a := ntSnakeApply(x, S.cin, S.act)
		Z := make([]float32, T*2*S.r*S.cout)
		ntLinear(Z, a, T, S.cin, S.w, 2*S.r*S.cout, nil)
		R := S.r * S.cout
		y := make([]float32, T*R)
		tail := st.tail[si]
		for t := 0; t < T; t++ {
			for i := 0; i < R; i++ {
				f := Z[t*2*R+i]
				var p float32
				if t > 0 {
					p = Z[(t-1)*2*R+R+i]
				} else {
					p = tail[i]
				}
				y[t*R+i] = f + p + S.b[i%S.cout]
			}
		}
		copy(tail, Z[(T-1)*2*R+R:T*2*R])
		x = y
		T *= S.r
		for ri := range S.res {
			Rs := &S.res[ri]
			h := ntSnakeApply(x, S.cout, Rs.a1)
			h = Rs.c1.causal(h, T, st.hist[hi])
			hi++
			h = ntSnakeApply(h, Rs.c1.cout, Rs.a2)
			o := make([]float32, T*S.cout)
			ntLinear(o, h, T, Rs.c1.cout, Rs.w2, S.cout, Rs.b2)
			for i := range x {
				x[i] = o[i] + x[i]
			}
		}
	}
	C := d.stages[len(d.stages)-1].cout
	x = ntSnakeApply(x, C, d.outAct)
	y := d.out.causal(x, T, st.hist[hi])
	for i, v := range y {
		y[i] = max(-1, min(1, float32(math.Tanh(float64(v)))))
	}
	return y
}

// decode runs n frames of transformer inputs and returns n*spf samples.
func (d *NeuTTSMiniDecoder) decode(st *ntDecState, in []float32, n int) []float32 {
	audio := make([]float32, 0, n*d.SPF)
	const chunk = 72
	for f := 0; f < n; f += chunk {
		k := min(chunk, n-f)
		x := d.transformer(st, in[f*d.D:(f+k)*d.D], k)
		audio = append(audio, d.seanet(st, x, 2*k)...)
	}
	return audio
}

// warm is the voice's decoder state: the transformer over the voice's
// last frames (up to 72), the SEANet over the last few of them.
func (d *NeuTTSMiniDecoder) warm(y []float32, frames int) *ntDecState {
	st := d.newState()
	n := min(72, frames)
	if n <= 0 {
		return st
	}
	in := d.latentIn(y[(frames-n)*512:], n)
	x := d.transformer(st, in, n)
	first := max(0, n-d.warmFrames)
	d.seanet(st, x[2*first*d.Dim:], 2*(n-first))
	return st
}
