package models

import (
	"fmt"
	"math"
	"math/bits"

	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// Mirage's decoder: 8 layers over 4 hyper-connection lanes (pre / post
// weights per lane, Sinkhorn-normalised lane mixing), each layer causal
// self-attention whose q / k / v pass a 3-tap causal convolution, gated
// cross-attention over the image memory and a Hadamard MLP; layers 3 and 7
// first add an n-gram hash memory (engram). The output projection is the
// tied embedding.

type mirageDecLayer struct {
	norm, q, k, v, qNorm, kNorm, gate, out, post     *tensor.Tensor
	taps                                             [3][]*tensor.Tensor // q, k, v: one (width,) per tap
	attnGate, crossGate                              float32
	crossNorm, cq, ck, cv, cgate, cout, cqN, ckN, pc *tensor.Tensor
	preHada, condV, condU, w1, w2, w3, d2, b2        *tensor.Tensor
	phi                                              *tensor.Tensor // (n·d, n + n + n·n)
	a                                                [3]float32
	biasPre, biasPost, bRes                          *tensor.Tensor
}

type mirageEngram struct {
	table      *tensor.Tensor // (tables·slots + 1, sub): a zero row last
	key, value *tensor.Tensor
	taps       []*tensor.Tensor
}

type mirageDecoder struct {
	layers    []mirageDecLayer
	engrams   []mirageEngram
	emb, embT *tensor.Tensor // (rows, d), (d, rows)
	final     *tensor.Tensor
	widths    [3]int
}

// mirageMT19937 is the Mersenne Twister as numpy's legacy RandomState
// seeds it from an integer.
type mirageMT19937 struct {
	state [624]uint32
	pos   int
}

func newMirageMT(seed uint32) *mirageMT19937 {
	r := &mirageMT19937{pos: 624}
	r.state[0] = seed
	for i := 1; i < 624; i++ {
		r.state[i] = 1812433253*(r.state[i-1]^(r.state[i-1]>>30)) + uint32(i)
	}
	return r
}

func (r *mirageMT19937) next() uint32 {
	if r.pos >= 624 {
		for i := range 624 {
			y := (r.state[i] & 0x80000000) | (r.state[(i+1)%624] & 0x7fffffff)
			v := r.state[(i+397)%624] ^ (y >> 1)
			if y&1 == 1 {
				v ^= 0x9908b0df
			}
			r.state[i] = v
		}
		r.pos = 0
	}
	y := r.state[r.pos]
	r.pos++
	y ^= y >> 11
	y ^= (y << 7) & 0x9d2c5680
	y ^= (y << 15) & 0xefc60000
	return y ^ (y >> 18)
}

// miragePermutation is numpy.random.RandomState(seed).permutation(n): the
// Hadamard MLP's fixed shuffles (seeds 11 and 13).
func miragePermutation(seed uint32, n int) []int {
	r := newMirageMT(seed)
	x := make([]int, n)
	for i := range x {
		x[i] = i
	}
	for i := n - 1; i > 0; i-- {
		mask := uint32(i)
		for _, s := range []uint{1, 2, 4, 8, 16} {
			mask |= mask >> s
		}
		var j uint32
		for {
			j = r.next() & mask
			if int(j) <= i {
				break
			}
		}
		x[i], x[j] = x[j], x[i]
	}
	return x
}

// foldHadamard folds the MLP's three Kronecker stages, permutations and
// diagonal scales into three (n, n) matrices for x @ W.
func foldHadamard(d [4][]float32, w [3][2][]float32, fa, fb int, perms [2][]int) [3][]float32 {
	n := fa * fb
	kron := func(a, b []float32) []float64 {
		m := make([]float64, n*n)
		for k := range fa {
			for l := range fb {
				for i := range fa {
					for j := range fb {
						m[(k*fb+l)*n+i*fb+j] = float64(a[i*fa+k]) * float64(b[j*fb+l])
					}
				}
			}
		}
		return m
	}
	k1, k2, k3 := kron(w[0][0], w[0][1]), kron(w[1][0], w[1][1]), kron(w[2][0], w[2][1])
	var out [3][]float32
	for i := range out {
		out[i] = make([]float32, n*n)
	}
	// Row o of each folded matrix is an output; store transposed (in, out).
	for o := range n {
		for c := range n {
			out[0][c*n+o] = float32(k1[perms[0][o]*n+c] * float64(d[0][c]))
			out[1][c*n+o] = float32(k2[perms[1][o]*n+c])
			out[2][c*n+o] = float32(k3[o*n+c] * float64(d[2][c]) * float64(d[3][o]))
		}
	}
	return out
}

func (m *Mirage) loadDecoder(l *mirageLoader) {
	c := &m.Cfg
	d, n, L := c.Dim, c.Lanes, c.DecLayers
	heads := c.heads()
	qd, kd, vd := heads*c.QKDim, c.KVHeads*c.QKDim, c.KVHeads*c.VDim
	width := heads * c.VDim
	hn := c.hadamardWidth()
	q := bits.Len(uint(hn)) - 1
	fa, fb := 1<<(q/2), 1<<(q-q/2)
	perms := [2][]int{miragePermutation(11, hn), miragePermutation(13, hn)}
	dec := &m.dec
	dec.widths = [3]int{qd, kd, vd}
	layer := func(name string, unit int) func(int) []float32 {
		all := l.host("stack/layers/block/"+name, L*unit)
		return func(i int) []float32 {
			if all == nil {
				return nil
			}
			return all[i*unit : (i+1)*unit]
		}
	}
	mat := func(name string, in, out int) func(int) []float32 { return layer(name, in*out) }
	get := map[string]func(int) []float32{}
	for _, s := range []struct {
		name    string
		in, out int
	}{
		{"ZCRMSNorm_0/scale", 1, d}, {"self_attn/q_proj/kernel", d, qd}, {"self_attn/k_proj/kernel", d, kd},
		{"self_attn/v_proj/kernel", d, vd}, {"self_attn/q_taps", c.Taps, qd}, {"self_attn/k_taps", c.Taps, kd},
		{"self_attn/v_taps", c.Taps, vd}, {"self_attn/q_norm/scale", 1, c.QKDim}, {"self_attn/k_norm/scale", 1, c.QKDim},
		{"self_attn/gate_proj/kernel", d, width}, {"self_attn/out_proj/kernel", width, d}, {"post_attn_norm/scale", 1, d},
		{"attn_gate", 1, 1}, {"cross_gate", 1, 1}, {"pre_hada_norm/scale", 1, d},
		{"hadamard_mlp/d1", 1, hn}, {"hadamard_mlp/d2", 1, hn}, {"hadamard_mlp/b2", 1, hn}, {"hadamard_mlp/d3", 1, hn}, {"hadamard_mlp/d4", 1, hn},
		{"hadamard_mlp/w1a", fa, fa}, {"hadamard_mlp/w1b", fb, fb}, {"hadamard_mlp/w2a", fa, fa}, {"hadamard_mlp/w2b", fb, fb},
		{"hadamard_mlp/w3a", fa, fa}, {"hadamard_mlp/w3b", fb, fb},
		{"hadamard_mlp/cond_v", d, mirageCondRank}, {"hadamard_mlp/cond_u", mirageCondRank, hn},
		{"cross_norm/scale", 1, d}, {"cross_attn/q_proj/kernel", d, qd}, {"cross_attn/k_proj/kernel", d, qd},
		{"cross_attn/v_proj/kernel", d, width}, {"cross_attn/gate_proj/kernel", d, width}, {"cross_attn/out_proj/kernel", width, d},
		{"cross_attn/q_norm/scale", 1, c.QKDim}, {"cross_attn/k_norm/scale", 1, c.QKDim}, {"post_cross_norm/scale", 1, d},
	} {
		get[s.name] = mat(s.name, s.in, s.out)
	}
	phiPre := l.host("stack/mhc_phi_pre", L*n*d*n)
	phiPost := l.host("stack/mhc_phi_post", L*n*d*n)
	phiRes := l.host("stack/mhc_phi_res", L*n*d*n*n)
	aPre, aPost, aRes := l.host("stack/mhc_a_pre", L), l.host("stack/mhc_a_post", L), l.host("stack/mhc_a_res", L)
	bPre, bPost, bRes := l.host("stack/mhc_b_pre", L*n), l.host("stack/mhc_b_post", L*n), l.host("stack/mhc_b_res", L*n*n)
	if l.err != nil {
		return
	}
	zc := func(v []float32) *tensor.Tensor { return l.up(onePlus(v), len(v)) }
	for i := range L {
		g := func(name string) []float32 { return get[name](i) }
		y := mirageDecLayer{
			norm: zc(g("ZCRMSNorm_0/scale")),
			q:    l.up(g("self_attn/q_proj/kernel"), d, qd), k: l.up(g("self_attn/k_proj/kernel"), d, kd),
			v:     l.up(g("self_attn/v_proj/kernel"), d, vd),
			qNorm: zc(g("self_attn/q_norm/scale")), kNorm: zc(g("self_attn/k_norm/scale")),
			gate: l.up(g("self_attn/gate_proj/kernel"), d, width), out: l.up(g("self_attn/out_proj/kernel"), width, d),
			post:     zc(g("post_attn_norm/scale")),
			attnGate: g("attn_gate")[0], crossGate: g("cross_gate")[0],
			crossNorm: zc(g("cross_norm/scale")),
			cq:        l.up(g("cross_attn/q_proj/kernel"), d, qd), ck: l.up(g("cross_attn/k_proj/kernel"), d, qd),
			cv: l.up(g("cross_attn/v_proj/kernel"), d, width), cgate: l.up(g("cross_attn/gate_proj/kernel"), d, width),
			cout: l.up(g("cross_attn/out_proj/kernel"), width, d),
			cqN:  zc(g("cross_attn/q_norm/scale")), ckN: zc(g("cross_attn/k_norm/scale")),
			pc:      zc(g("post_cross_norm/scale")),
			preHada: zc(g("pre_hada_norm/scale")),
			condV:   l.up(g("hadamard_mlp/cond_v"), d, mirageCondRank),
			condU:   l.up(g("hadamard_mlp/cond_u"), mirageCondRank, hn),
			d2:      l.up(g("hadamard_mlp/d2"), hn), b2: l.up(g("hadamard_mlp/b2"), hn),
			a: [3]float32{aPre[i], aPost[i], aRes[i]},
		}
		for t, name := range []string{"self_attn/q_taps", "self_attn/k_taps", "self_attn/v_taps"} {
			tv, w := g(name), dec.widths[t]
			for j := range c.Taps {
				y.taps[t] = append(y.taps[t], l.up(tv[j*w:(j+1)*w], w))
			}
		}
		f := foldHadamard([4][]float32{g("hadamard_mlp/d1"), g("hadamard_mlp/d2"), g("hadamard_mlp/d3"), g("hadamard_mlp/d4")},
			[3][2][]float32{{g("hadamard_mlp/w1a"), g("hadamard_mlp/w1b")}, {g("hadamard_mlp/w2a"), g("hadamard_mlp/w2b")}, {g("hadamard_mlp/w3a"), g("hadamard_mlp/w3b")}},
			fa, fb, perms)
		y.w1, y.w2, y.w3 = l.up(f[0], hn, hn), l.up(f[1], hn, hn), l.up(f[2], hn, hn)
		// The three lane maps as one (n·d, n + n + n·n) matrix.
		cols := 2*n + n*n
		phi := make([]float32, n*d*cols)
		for r := range n * d {
			copy(phi[r*cols:], phiPre[(i*n*d+r)*n:][:n])
			copy(phi[r*cols+n:], phiPost[(i*n*d+r)*n:][:n])
			copy(phi[r*cols+2*n:], phiRes[(i*n*d+r)*n*n:][:n*n])
		}
		y.phi = l.up(phi, n*d, cols)
		lane := i % n
		pre, post := make([]float32, n), make([]float32, n)
		for j := range n {
			one := float32(0)
			if j == lane {
				one = 1
			}
			pre[j] = bPre[i*n+j] + (8*one - 4)
			post[j] = bPost[i*n+j] + (-4 * (1 - one))
		}
		y.biasPre, y.biasPost = l.up(pre, n), l.up(post, n)
		y.bRes = l.up(bRes[i*n*n:(i+1)*n*n], n, n)
		dec.layers = append(dec.layers, y)
	}
	tables := c.engramTables()
	sub := d / tables
	for s := range c.Sites {
		p := fmt.Sprintf("engrams_%d", s)
		tab := l.host(p+"/embedding", tables*c.Slots*sub)
		e := mirageEngram{
			table: l.up(append(append([]float32(nil), tab...), make([]float32, sub)...), tables*c.Slots+1, sub),
			key:   l.mat(p+"/key_proj/kernel", d, d), value: l.mat(p+"/value_proj/kernel", d, d),
		}
		tp := l.host(p+"/taps", mirageEngramTaps*d)
		for j := range mirageEngramTaps {
			if l.err == nil {
				e.taps = append(e.taps, l.up(tp[j*d:(j+1)*d], d))
			}
		}
		dec.engrams = append(dec.engrams, e)
	}
	rows := c.vocabRows()
	m.emb = l.host("embedding/embedding", rows*d)
	if l.err != nil {
		return
	}
	dec.emb = l.up(m.emb, rows, d)
	embT := make([]float32, rows*d)
	for r := range rows {
		for j := range d {
			embT[j*rows+r] = m.emb[r*d+j]
		}
	}
	dec.embT = l.up(embT, d, rows)
	dec.final = l.zc("stack/final_norm/scale", d)
}

// MirageState is the decoder's incremental state: the tokens so far, the
// self-attention caches, the tap-convolution and engram histories.
// Tensors are never written in place, so Clone is a shallow copy.
type MirageState struct {
	tokens []int
	k, v   []*tensor.Tensor
	raw    [][3]*tensor.Tensor
	eng    []*tensor.Tensor
}

// Clone returns an independent copy (for scoring candidate answers).
func (s *MirageState) Clone() *MirageState {
	c := &MirageState{tokens: append([]int(nil), s.tokens...), k: append([]*tensor.Tensor(nil), s.k...),
		v: append([]*tensor.Tensor(nil), s.v...), raw: append([][3]*tensor.Tensor(nil), s.raw...), eng: append([]*tensor.Tensor(nil), s.eng...)}
	return c
}

// NewState starts an empty decoder state.
func (m *Mirage) NewState() (*MirageState, error) {
	o := &iop{}
	c := &m.Cfg
	s := &MirageState{k: make([]*tensor.Tensor, c.DecLayers), v: make([]*tensor.Tensor, c.DecLayers), raw: make([][3]*tensor.Tensor, c.DecLayers)}
	keep := c.Taps - 1
	for l := range c.DecLayers {
		for t := range 3 {
			s.raw[l][t] = m.upload(o, make([]float32, keep*m.dec.widths[t]), keep, m.dec.widths[t])
		}
	}
	h := mirageEngramDil * (mirageEngramTaps - 1)
	for range c.Sites {
		s.eng = append(s.eng, m.upload(o, make([]float32, h*c.Dim), h, c.Dim))
	}
	return s, o.err
}

// MirageCross is the per-layer cross-attention keys and values of an
// image's memory.
type MirageCross struct{ k, v []*tensor.Tensor }

// Cross projects the memory (rows, d) to every layer's keys and values.
func (m *Mirage) Cross(memory *tensor.Tensor) (*MirageCross, error) {
	o := &iop{}
	cr := &MirageCross{}
	for i := range m.dec.layers {
		ly := &m.dec.layers[i]
		cr.k = append(cr.k, o.zcHeads(o.mm(memory, ly.ck), ly.ckN, m.Cfg.QKDim))
		cr.v = append(cr.v, o.mm(memory, ly.cv))
	}
	return cr, o.err
}

func mirageEngramIndex(c *MirageConfig, tokens []int, t int) []int {
	const seed, prime = 0x9E3779B9, 0x01000193
	var out []int
	for oi, order := range c.Orders {
		for hh := range c.Hashes {
			acc := (uint64(seed) * uint64(oi*c.Hashes+hh+1)) & 0xFFFFFFFF
			for j := range order {
				tok := uint64(0)
				if t >= j {
					tok = uint64(tokens[t-j])
				}
				acc = ((acc ^ tok) * prime) & 0xFFFFFFFF
			}
			acc ^= acc >> 15
			out = append(out, int(acc%uint64(c.Slots)))
		}
	}
	return out
}

// tapConv is a causal convolution over rows with a history of len(taps)-1
// (or dil·(len-1)) rows; it returns the output and the new history.
func (o *iop) tapConv(x, hist *tensor.Tensor, taps []*tensor.Tensor, dil int) (y, next *tensor.Tensor) {
	if o.err != nil {
		return nil, nil
	}
	t, h := x.Dim(0), hist.Dim(0)
	full := o.cat(0, hist, x)
	for j, w := range taps {
		term := o.mul(o.cont(o.narrow(full, 0, h-j*dil, t)), w)
		if y == nil {
			y = term
		} else {
			y = o.add(y, term)
		}
	}
	return y, o.cont(o.narrow(full, 0, t, h))
}

// Forward runs tokens through the decoder from state s (updated) and
// returns the logits (rows, vocab) on the host: every position, or only the
// last when last is set.
func (m *Mirage) Forward(s *MirageState, cr *MirageCross, tokens []int, last bool) ([]float32, error) {
	o := &iop{}
	y := m.forward(o, s, cr, tokens, last)
	return o.toHost(y), o.err
}

func (m *Mirage) forward(o *iop, s *MirageState, cr *MirageCross, tokens []int, last bool) *tensor.Tensor {
	c := &m.Cfg
	d, n := c.Dim, c.Lanes
	t := len(tokens)
	if t == 0 {
		o.err = fmt.Errorf("mirage: forward needs a token")
		return nil
	}
	rows := c.vocabRows()
	idx := make([]int64, t)
	for i, tok := range tokens {
		if tok < 0 || tok >= rows {
			o.err = fmt.Errorf("mirage: token %d outside the %d embedding rows", tok, rows)
			return nil
		}
		idx[i] = int64(tok)
	}
	p0 := len(s.tokens)
	s.tokens = append(append([]int(nil), s.tokens...), tokens...)
	x := o.affine(o.gather(m.dec.emb, m.uploadIdx(o, idx)), float64(float32(math.Sqrt(float64(d)))), 0)
	// Engram rows: one sub-vector per hash table, zero while the n-gram is
	// incomplete.
	tables := c.engramTables()
	type engOut struct{ key, val *tensor.Tensor }
	var engs []engOut
	for si, e := range m.dec.engrams {
		gi := make([]int64, 0, t*tables)
		for r := range t {
			pos := p0 + r
			for tab, slot := range mirageEngramIndex(c, s.tokens, pos) {
				if pos+1 >= c.Orders[tab/c.Hashes] {
					gi = append(gi, int64(tab*c.Slots+slot))
				} else {
					gi = append(gi, int64(tables*c.Slots))
				}
			}
		}
		g := o.reshape(o.gather(e.table, m.uploadIdx(o, gi)), t, d)
		key := o.mm(g, e.key)
		conv, next := o.tapConv(o.mm(g, e.value), s.eng[si], e.taps, mirageEngramDil)
		s.eng = append([]*tensor.Tensor(nil), s.eng...)
		s.eng[si] = next
		engs = append(engs, engOut{key, conv})
	}
	lanes := o.reshape(o.cont(o.do(func() (*tensor.Tensor, error) {
		r := o.reshape(x, t, 1, d)
		if o.err != nil {
			return nil, o.err
		}
		return r.Expand(t, n, d)
	})), t, n, d)
	for l := range m.dec.layers {
		ly := &m.dec.layers[l]
		nx := o.zc(o.reshape(lanes, t, n*d), m.ones(o, n*d))
		phi := o.mm(nx, ly.phi)
		pre, post := o.narrow(phi, 1, 0, n), o.narrow(phi, 1, n, n)
		res := o.reshape(o.cont(o.narrow(phi, 1, 2*n, n*n)), t, n, n)
		hpre := o.sig(o.add(o.affine(pre, float64(ly.a[0]), 0), ly.biasPre))
		u := o.reshape(o.mm(o.reshape(o.cont(hpre), t, 1, n), lanes), t, d)
		var eng *engOut
		for si, site := range c.Sites {
			if site == l {
				eng = &engs[si]
			}
		}
		var ek, ev *tensor.Tensor
		if eng != nil {
			ek, ev = eng.key, eng.val
		}
		y := m.decBlock(o, l, s, cr, u, ek, ev, p0, t)
		hpost := o.affine(o.sig(o.add(o.affine(post, float64(ly.a[1]), 0), ly.biasPost)), 2, 0)
		lg := o.add(o.affine(res, float64(ly.a[2]), 0), ly.bRes)
		for range 20 {
			lg = o.do(func() (*tensor.Tensor, error) { return ops.LogSoftmax(lg, -1) })
			lg = o.cont(o.perm(o.do(func() (*tensor.Tensor, error) { return ops.LogSoftmax(o.cont(o.perm(lg, 0, 2, 1)), -1) }), 0, 2, 1))
		}
		hres := o.un(ops.Exp, lg)
		mixed := o.mm(hres, lanes)
		delta := o.reshape(o.sub(y, u), t, 1, d)
		lanes = o.add(mixed, o.mul(o.reshape(o.cont(hpost), t, n, 1), delta))
	}
	if last {
		lanes = o.narrow(lanes, 0, t-1, 1)
		t = 1
	}
	mean := o.do(func() (*tensor.Tensor, error) { return ops.Mean(lanes, ops.ReduceOptions{Axes: []int{1}}) })
	return o.mm(o.zc(o.reshape(mean, t, d), m.dec.final), m.dec.embT)
}

// ones is a cached all-ones norm weight of width n.
func (m *Mirage) ones(o *iop, n int) *tensor.Tensor {
	if m.onesCache == nil {
		m.onesCache = map[int]*tensor.Tensor{}
	}
	if t, ok := m.onesCache[n]; ok {
		return t
	}
	v := make([]float32, n)
	for i := range v {
		v[i] = 1
	}
	t := m.upload(o, v, n)
	if o.err == nil {
		m.onesCache[n] = t
	}
	return t
}

func (m *Mirage) decBlock(o *iop, l int, s *MirageState, cr *MirageCross, u, ekey, eval *tensor.Tensor, p0, t int) *tensor.Tensor {
	c := &m.Cfg
	d := c.Dim
	ly := &m.dec.layers[l]
	y := u
	if ekey != nil {
		ones := m.ones(o, d)
		dot := o.do(func() (*tensor.Tensor, error) {
			return ops.Sum(o.mul(o.zc(y, ones), o.zc(ekey, ones)), ops.ReduceOptions{Axes: []int{1}, KeepDims: true})
		})
		alpha := o.sig(o.affine(dot, 1/math.Sqrt(float64(d)), 0))
		y = o.add(y, o.mul(alpha, eval))
	}
	heads, kvh, hd, vh := c.heads(), c.KVHeads, c.QKDim, c.VDim
	h := o.zc(y, ly.norm)
	var conv [3]*tensor.Tensor
	raw := s.raw[l]
	for i, w := range []*tensor.Tensor{ly.q, ly.k, ly.v} {
		conv[i], raw[i] = o.tapConv(o.mm(h, w), s.raw[l][i], ly.taps[i], 1)
	}
	s.raw = append([][3]*tensor.Tensor(nil), s.raw...)
	s.raw[l] = raw
	// Decoder RoPE: pairs (i, i + hd/2), frequency base^(-2i/hd).
	half := hd / 2
	cos, sin := make([]float32, t*half), make([]float32, t*half)
	for r := range t {
		pos := float32(p0 + r)
		for i := range half {
			f := 1 / float32(math.Pow(float64(c.Rope), float64(float32(2*i)/float32(hd))))
			sn, cs := math.Sincos(float64(pos * f))
			cos[r*half+i], sin[r*half+i] = float32(cs), float32(sn)
		}
	}
	q := m.ropeHalf(o, o.zcHeads(conv[0], ly.qNorm, hd), heads, hd, cos, sin)
	k := m.ropeHalf(o, o.zcHeads(conv[1], ly.kNorm, hd), kvh, hd, cos, sin)
	s.k = append([]*tensor.Tensor(nil), s.k...)
	s.v = append([]*tensor.Tensor(nil), s.v...)
	if s.k[l] == nil {
		s.k[l], s.v[l] = k, conv[2]
	} else {
		s.k[l], s.v[l] = o.cat(0, s.k[l], k), o.cat(0, s.v[l], conv[2])
	}
	var bias *tensor.Tensor
	if t > 1 {
		T := p0 + t
		b := make([]float32, t*T)
		for r := range t {
			for j := p0 + r + 1; j < T; j++ {
				b[r*T+j] = -1e9
			}
		}
		bias = m.upload(o, b, t, T)
	}
	att := o.attend(q, s.k[l], s.v[l], heads, kvh, hd, vh, bias)
	out := o.mm(o.mul(att, o.sig(o.mm(h, ly.gate))), ly.out)
	y = o.add(y, o.affine(o.zc(out, ly.post), float64(mirageSigmoid(ly.attnGate)), 0))
	h = o.zc(y, ly.crossNorm)
	cq := o.zcHeads(o.mm(h, ly.cq), ly.cqN, hd)
	att = o.attend(cq, cr.k[l], cr.v[l], heads, heads, hd, vh, nil)
	out = o.mm(o.mul(att, o.sig(o.mm(h, ly.cgate))), ly.cout)
	y = o.add(y, o.affine(o.zc(out, ly.pc), float64(mirageSigmoid(ly.crossGate)), 0))
	// Hadamard MLP (folded).
	x := o.zc(y, ly.preHada)
	probs := o.do(func() (*tensor.Tensor, error) { return ops.Softmax(o.mm(x, ly.condV), -1) })
	cond := o.affine(o.mm(probs, ly.condU), 1, 1)
	z := o.silu(o.add(o.mul(o.mul(o.mm(x, ly.w1), cond), ly.d2), ly.b2))
	return o.add(y, o.mm(o.mm(z, ly.w2), ly.w3))
}

// --- generation ---------------------------------------------------------------

// MirageGeneration is a greedy decode: the tokens and their rendering
// (reference tokens as their object or text-line number).
type MirageGeneration struct {
	Tokens []int
	Text   string
	Stop   string // eos, guard, sections or max_tokens
}

// Generate decodes greedily from prompt, never choosing a banned token,
// stopping at the tokenizer's end, maxTokens, or (guard) at a malformed or
// unrequested line of the text protocol.
func (m *Mirage) Generate(cr *MirageCross, prompt, banned []int, maxTokens, maxRank int, guard bool) (*MirageGeneration, error) {
	s, err := m.NewState()
	if err != nil {
		return nil, err
	}
	logits, err := m.Forward(s, cr, prompt, true)
	if err != nil {
		return nil, err
	}
	g := &MirageGeneration{}
	eos := m.Tok.EOS
	for {
		if len(g.Tokens) >= maxTokens {
			g.Stop = "max_tokens"
			break
		}
		for _, b := range banned {
			logits[b] = float32(math.Inf(-1))
		}
		next := 0
		for i, v := range logits {
			if v > logits[next] {
				next = i
			}
		}
		g.Tokens = append(g.Tokens, next)
		if next == eos {
			g.Stop = "eos"
			break
		}
		if guard {
			if stop := mirageGuard(m.render(g.Tokens), maxRank); stop != "" {
				g.Stop = stop
				break
			}
		}
		if logits, err = m.Forward(s, cr, []int{next}, true); err != nil {
			return nil, err
		}
	}
	g.Text = m.render(g.Tokens)
	return g, nil
}

// render decodes text tokens and writes reference tokens as their index.
func (m *Mirage) render(tokens []int) string {
	vocab := m.Tok.VocabSize()
	var out []byte
	var run []int
	flush := func() {
		out = append(out, m.Tok.Decode(run)...)
		run = run[:0]
	}
	for _, t := range tokens {
		if t < vocab {
			run = append(run, t)
			continue
		}
		flush()
		k := t - vocab
		if k >= m.Cfg.Detections {
			k -= m.Cfg.Detections
		}
		out = fmt.Appendf(out, "%d", k)
	}
	flush()
	return string(out)
}

// absentReferences bans the reference tokens of slots with no proposal.
func (m *Mirage) absentReferences(objects, texts int) []int {
	c := &m.Cfg
	base := c.refBase()
	var out []int
	for t := base + objects; t < base+c.Detections; t++ {
		out = append(out, t)
	}
	for t := base + c.Detections + texts; t < base+c.Detections+c.Regions; t++ {
		out = append(out, t)
	}
	return out
}
