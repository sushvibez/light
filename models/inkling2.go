package models

import (
	"fmt"
	"math"
	"sort"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// Inkling2 is Inkling-2-Mini's language model (thinkingmachines/Inkling-2-Mini,
// model_type inkling2_loop, text config inkling2_loop_text), ported from
// transformers' Inkling2LoopTextModel / Inkling2LoopForCausalLM
// (models/inkling2_loop, transformers 5.27.1):
//
//   - an RMS-normed embedding;
//   - sliding-window layers and global layers. Both have a learned per-query
//     relative-position bias (per-head relative states, scaled and L2-clipped,
//     mixing a bank of bias-vs-distance profiles; zero past rel_extent, the
//     window for sliding layers), one attention sink logit per head and token,
//     L2-clipped queries (after a learned scale) and keys, values RMS-normed
//     without a gain, a sigmoid output gate, and short causal convolutions on
//     the keys and values: static depthwise ones in the sliding layers, ones
//     with per-token taps projected from the key / value input in the global
//     layers, which also scale queries and relative states with log(position);
//   - short causal convolutions after the attention and after the MLP;
//   - attention residuals: each sub-layer's input is a softmax mix, per token,
//     of the RMS-normed block snapshots (one every n_layers_per_attn_res_block
//     layers) and the running in-block sum, with learned queries (three for a
//     global layer's query / key / value inputs);
//   - a sigmoid-routed MoE (correction bias, renormalised, route_scale) whose
//     experts use a softcapped SwiGLU, softcap(g)·σ(g)·softcap(u);
//   - the loop: layers loop_start..loop_end-1 run num_passes times, each pass
//     after the first restarting from the pre-loop state and mixing, through a
//     rank-r gate per sub-layer input, messages attended from the previous
//     pass's blocks;
//   - a final attention-residual mix, RMSNorm, the unembedding (its first
//     unpadded_vocab_size rows) and a tanh softcap on the logits.
//
// ForwardWithCache decodes incrementally (Inkling2Cache): each layer and loop
// pass keeps its keys, values and convolution states, as transformers'
// DynamicCache does with its extra loop-pass layers.
type Inkling2 struct {
	Cfg       Inkling2Config
	Embed     *tensor.Tensor // (V, D)
	EmbedNorm *tensor.Tensor
	NormW     *tensor.Tensor
	FinalQ    *tensor.Tensor // (1, D) final_input query
	MsgQ      *tensor.Tensor // (loop layers, 4, D) message queries
	LMHead    *nn.Linear     // (unpadded V, D)
	Layers    []*ink2Layer
	ones      map[int]*tensor.Tensor
	dev       device.Device
}

type ink2Layer struct {
	ID                        int
	Sliding, Loop, Boundary   bool
	AttnQ                     *tensor.Tensor // (nq, D), nil for layer 0
	MLPQ                      *tensor.Tensor // (1, D)
	InNorm                    *tensor.Tensor // sliding layers
	QNorm, KNorm, VNorm       *tensor.Tensor // global layers
	PostNorm                  *tensor.Tensor
	Q, K, V, O, Gate, Rel, Sk *nn.Linear
	QScale, RelScale          *tensor.Tensor // (H, hd), (H, d_rel)
	RelProj                   *tensor.Tensor // (d_rel, extent)
	KTaps, VTaps              []*tensor.Tensor
	KDyn, VDyn                *nn.Linear // global layers: per-token taps
	AttnTaps, MLPTaps         []*tensor.Tensor
	H, KV, HD, Extent         int
	RouterW                   *tensor.Tensor // (E, D)
	RouterBias                []float32
	Experts                   ink2Experts
	Msg                       [4]*ink2MsgGate // query, key, value, mlp
}

type ink2MsgGate struct{ Down, Forget, Gain *nn.Linear }

// ink2Experts is one layer's routed experts, gate rows over up rows: NVFP4
// stacks, MXFP8 matrices per expert (blocks of 1 x 32), or a dense stack.
type ink2Experts struct {
	FP4GU, FP4D *ops.NVFP4Weight
	F8GU, F8D   []ops.F8Weight
	GU, D       *tensor.Tensor // (E, 2I, D), (E, D, I)
}

// Inkling2Cache is the decode state: per layer and loop pass (pass 0 at the
// layer's index, later passes after the model's layers, as transformers
// appends them) the keys and values (B, KV, T, hd) from absolute position
// start (the sliding layers keep their last window-1) and the four short
// convolution states (B, K-1, C): key, value, post-attention, post-MLP.
type Inkling2Cache struct {
	pos   int
	k, v  []*tensor.Tensor
	start []int
	conv  [][4]*tensor.Tensor
}

// NewCache returns an empty decode cache.
func (m *Inkling2) NewCache() *Inkling2Cache {
	n := len(m.Layers) + (m.Cfg.LoopPasses-1)*(m.Cfg.LoopEnd-m.Cfg.LoopStart)
	return &Inkling2Cache{k: make([]*tensor.Tensor, n), v: make([]*tensor.Tensor, n), start: make([]int, n),
		conv: make([][4]*tensor.Tensor, n)}
}

// Pos is the number of tokens the cache has seen.
func (c *Inkling2Cache) Pos() int { return c.pos }

func (m *Inkling2) one(o *iop, d int) *tensor.Tensor {
	if t := m.ones[d]; t != nil {
		return t
	}
	t := o.do(func() (*tensor.Tensor, error) {
		v := make([]float32, d)
		for i := range v {
			v[i] = 1
		}
		return tensor.New(v, []int{d}, m.dev)
	})
	if t != nil {
		m.ones[d] = t
	}
	return t
}

func (m *Inkling2) rms(o *iop, x, w *tensor.Tensor) *tensor.Tensor {
	return o.do(func() (*tensor.Tensor, error) { return ops.RMSNorm(x, w, m.Cfg.RMSNormEps) })
}

// urms is RMSNorm without a gain at eps.
func (m *Inkling2) urms(o *iop, x *tensor.Tensor, eps float64) *tensor.Tensor {
	w := m.one(o, x.Dim(-1))
	return o.do(func() (*tensor.Tensor, error) { return ops.RMSNorm(x, w, eps) })
}

// clip scales each vector along the last axis down to norm th when longer:
// x·min(th/(|x|+1e-6), 1).
func (m *Inkling2) clip(o *iop, x *tensor.Tensor, th float64) *tensor.Tensor {
	sq := o.mul(x, x)
	n := o.do(func() (*tensor.Tensor, error) {
		return ops.Sum(sq, ops.ReduceOptions{Axes: []int{sq.Rank() - 1}, KeepDims: true})
	})
	r := o.un(ops.Recip, o.affine(o.un(ops.Sqrt, n), 1, 1e-6))
	f := o.affine(r, th, 0)
	f = o.do(func() (*tensor.Tensor, error) { return ops.Clamp(f, math.Inf(-1), 1) })
	return o.mul(x, f)
}

// logScale is 1 + α·log(max((p+1)/n_floor, 1)) for positions P..P+S-1, as
// (1, S, 1, 1).
func (m *Inkling2) logScale(o *iop, P, S int) *tensor.Tensor {
	return o.do(func() (*tensor.Tensor, error) {
		v := make([]float32, S)
		for i := range v {
			r := float32(P+i+1) / float32(m.Cfg.LogFloor)
			v[i] = 1 + float32(m.Cfg.LogAlpha)*float32(math.Log(float64(max(r, 1))))
		}
		return tensor.New(v, []int{1, S, 1, 1}, m.dev)
	})
}

// attnRes mixes sources (each (B, S, D), the running sum last) per token with
// a softmax over q·urms(source)/√D for each of q's rows (nq, D), returning
// the nq mixes of the normed sources.
func (m *Inkling2) attnRes(o *iop, sources []*tensor.Tensor, q *tensor.Tensor) []*tensor.Tensor {
	if o.err != nil {
		return nil
	}
	x := sources[len(sources)-1]
	B, S, D := x.Dim(0), x.Dim(1), x.Dim(2)
	n, nq := len(sources), q.Dim(0)
	parts := make([]*tensor.Tensor, n)
	for i, s := range sources {
		parts[i] = o.reshape(s, B*S, 1, D)
	}
	st := m.urms(o, o.cat(1, parts...), 1e-6) // (BS, n, D)
	qT := o.do(func() (*tensor.Tensor, error) {
		t, err := q.Transpose(0, 1)
		if err != nil {
			return nil, err
		}
		return t.Contiguous()
	})
	lg := o.affine(o.matmul(o.reshape(st, B*S*n, D), qT), 1/math.Sqrt(float64(D)), 0)
	// Softmax over the sources on the last axis (the CUDA kernel's only one).
	lg = o.cont(o.perm(o.reshape(lg, B*S, n, nq), 0, 2, 1)) // (BS, nq, n)
	p := o.do(func() (*tensor.Tensor, error) { return ops.Softmax(lg, 2) })
	mix := o.matmul(p, st) // (BS, nq, D)
	out := make([]*tensor.Tensor, nq)
	for j := range out {
		out[j] = o.reshape(o.narrow(mix, 1, j, 1), B, S, D)
	}
	return out
}

// msgGate is (1 − tanh(forget(g)))·h + tanh(gain(g))·msg with g =
// down([urms(h), urms(msg)]).
func (m *Inkling2) msgGate(o *iop, g *ink2MsgGate, h, msg *tensor.Tensor) *tensor.Tensor {
	eps := m.Cfg.RMSNormEps
	z := o.lin(g.Down, o.cat(2, m.urms(o, h, eps), m.urms(o, msg, eps)))
	f := o.un(ops.Tanh, o.lin(g.Forget, z))
	s := o.un(ops.Tanh, o.lin(g.Gain, z))
	return o.add(o.mul(o.affine(f, -1, 1), h), o.mul(s, msg))
}

// shortConv is the static causal depthwise convolution on x (B, S, C) time
// major, out[t] = Σ_j taps[j]·x[t−K+1+j] (taps[K−1] weights the current
// token), plus x, over √(K+1); state holds the K−1 inputs before x.
func (m *Inkling2) shortConv(o *iop, x *tensor.Tensor, taps []*tensor.Tensor, state **tensor.Tensor) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	K := len(taps)
	ctx := m.convCtx(o, x, K, state)
	S := x.Dim(1)
	var acc *tensor.Tensor
	for j, w := range taps {
		y := o.mul(o.narrow(ctx, 1, j, S), w)
		if acc == nil {
			acc = y
		} else {
			acc = o.add(acc, y)
		}
	}
	return o.affine(o.add(acc, x), 1/math.Sqrt(float64(K+1)), 0)
}

// convCtx is x with the K−1 previous inputs before it (zeros, or *state),
// and moves *state (when state is set) to the last K−1 inputs.
func (m *Inkling2) convCtx(o *iop, x *tensor.Tensor, K int, state **tensor.Tensor) *tensor.Tensor {
	B, S, C := x.Dim(0), x.Dim(1), x.Dim(2)
	var prev *tensor.Tensor
	if state != nil && *state != nil {
		prev = *state
	} else {
		prev = o.do(func() (*tensor.Tensor, error) { return tensor.Zeros(x.DType(), []int{B, K - 1, C}, m.dev) })
	}
	ctx := o.cat(1, prev, x)
	if state != nil && o.err == nil {
		*state = o.narrowC(ctx, 1, S, K-1)
	}
	return ctx
}

// dynConv is the global layers' key / value convolution on x (B, S, C):
// tap lag (0 the current token) weighs static[lag] plus the per-token,
// per-head weight dyn(in)[lag], then the residual over √(2K+1).
func (m *Inkling2) dynConv(o *iop, x, in *tensor.Tensor, static []*tensor.Tensor, dyn *nn.Linear, heads int, state **tensor.Tensor) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	K := len(static)
	B, S, C := x.Dim(0), x.Dim(1), x.Dim(2)
	dw := o.reshape(o.lin(dyn, in), B, S, heads, K)
	ctx := m.convCtx(o, x, K, state)
	var acc *tensor.Tensor
	for lag := range K {
		w := o.add(o.reshape(static[lag], heads, C/heads), o.narrow(dw, 3, lag, 1)) // (B, S, heads, C/heads)
		y := o.mul(o.reshape(o.narrow(ctx, 1, K-1-lag, S), B, S, heads, C/heads), w)
		if acc == nil {
			acc = y
		} else {
			acc = o.add(acc, y)
		}
	}
	return o.affine(o.add(o.reshape(acc, B, S, C), x), 1/math.Sqrt(float64(2*K+1)), 0)
}

// attention is the layer's self-attention: queries, relative-position bias,
// sinks and output gate from qh, keys from kh, values from vh (each (B, S,
// D)), at positions P.. with the cache slot's history.
func (m *Inkling2) attention(o *iop, ly *ink2Layer, qh, kh, vh *tensor.Tensor, c *Inkling2Cache, slot, P int) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	cfg := m.Cfg
	B, S := qh.Dim(0), qh.Dim(1)
	H, KV, hd := ly.H, ly.KV, ly.HD
	var conv *[4]*tensor.Tensor
	if c != nil {
		conv = &c.conv[slot]
	} else {
		conv = &[4]*tensor.Tensor{}
	}
	q := m.clip(o, o.mul(o.reshape(o.lin(ly.Q, qh), B, S, H, hd), ly.QScale), cfg.QKClip)
	if !ly.Sliding {
		q = o.mul(q, m.logScale(o, P, S))
	}
	k, v := o.lin(ly.K, kh), o.lin(ly.V, vh)
	if ly.Sliding {
		k = m.shortConv(o, k, ly.KTaps, &conv[0])
		v = m.shortConv(o, v, ly.VTaps, &conv[1])
	} else {
		k = m.dynConv(o, k, kh, ly.KTaps, ly.KDyn, KV, &conv[0])
		v = m.dynConv(o, v, vh, ly.VTaps, ly.VDyn, KV, &conv[1])
	}
	k = m.clip(o, o.reshape(k, B, S, KV, hd), cfg.QKClip)
	v = m.urms(o, o.reshape(v, B, S, KV, hd), cfg.RMSNormEps)
	kh2 := o.reshape(o.perm(k, 0, 2, 1, 3), B, KV, S, hd)
	vh2 := o.reshape(o.perm(v, 0, 2, 1, 3), B, KV, S, hd)
	start := P
	if c != nil {
		if c.k[slot] != nil {
			kh2, vh2 = o.cat(2, c.k[slot], kh2), o.cat(2, c.v[slot], vh2)
			start = c.start[slot]
		}
		ck, cv, cs := kh2, vh2, start
		if keep := cfg.Window - 1; ly.Sliding && o.err == nil && ck.Dim(2) > keep {
			drop := ck.Dim(2) - keep
			ck, cv, cs = o.narrowC(ck, 2, drop, keep), o.narrowC(cv, 2, drop, keep), start+drop
		}
		c.k[slot], c.v[slot], c.start[slot] = ck, cv, cs
	}
	if o.err != nil {
		return nil
	}
	T := kh2.Dim(2)
	G := H / KV
	qg := o.reshape(o.perm(q, 0, 2, 1, 3), B*KV, G*S, hd) // heads kv·G + g
	kT := o.reshape(o.perm(kh2, 0, 1, 3, 2), B*KV, hd, T)
	sc := o.affine(o.reshape(o.matmul(qg, kT), B, H, S, T), 1/math.Sqrt(float64(hd)), 0)

	// Relative-position bias: rel_logits[b, h, s, d] at d = q − k when
	// 0 <= d < extent, else 0; the causal (and window) mask on top.
	rel := m.clip(o, o.mul(o.reshape(o.lin(ly.Rel, qh), B, S, H, cfg.DRel), ly.RelScale), cfg.RelClip)
	if !ly.Sliding {
		rel = o.mul(rel, m.logScale(o, P, S))
	}
	rl := o.matmul(o.reshape(rel, B*S*H, cfg.DRel), ly.RelProj)                               // (BSH, extent)
	rl = o.reshape(o.perm(o.reshape(rl, B, S, H, ly.Extent), 0, 2, 1, 3), B, H, S, ly.Extent) // contiguous
	idx := make([]int64, B*H*S*T)
	in := make([]float32, S*T)
	mask := make([]float32, S*T)
	ninf := float32(math.Inf(-1))
	for s := range S {
		for t := range T {
			d := P + s - (start + t)
			if d >= 0 && d < ly.Extent {
				in[s*T+t] = 1
			}
			if d < 0 || ly.Sliding && d >= cfg.Window {
				mask[s*T+t] = ninf
			}
			ci := int64(min(max(d, 0), ly.Extent-1))
			for bh := range B * H {
				idx[(bh*S+s)*T+t] = ci
			}
		}
	}
	it := o.do(func() (*tensor.Tensor, error) { return tensor.New(idx, []int{B, H, S, T}, m.dev) })
	bias := o.do(func() (*tensor.Tensor, error) { return ops.Gather(rl, it, 3) })
	bias = o.mul(bias, o.do(func() (*tensor.Tensor, error) { return tensor.New(in, []int{S, T}, m.dev) }))
	sc = o.add(o.add(sc, bias), o.do(func() (*tensor.Tensor, error) { return tensor.New(mask, []int{S, T}, m.dev) }))
	sinks := o.reshape(o.perm(o.reshape(o.lin(ly.Sk, qh), B, S, H, 1), 0, 2, 1, 3), B, H, S, 1)
	sc = o.cat(3, sc, sinks)
	p := o.do(func() (*tensor.Tensor, error) { return ops.Softmax(sc, 3) })
	p = o.reshape(o.narrow(p, 3, 0, T), B*KV, G*S, T)
	att := o.reshape(o.matmul(p, o.reshape(vh2, B*KV, T, hd)), B, H, S, hd)
	out := o.reshape(o.perm(att, 0, 2, 1, 3), B, S, H*hd)
	out = o.mul(out, o.un(ops.Sigmoid, o.lin(ly.Gate, qh)))
	return o.lin(ly.O, out)
}

// moe is the routed experts on x (B, S, D).
func (m *Inkling2) moe(o *iop, ly *ink2Layer, x *tensor.Tensor) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	cfg := m.Cfg
	B, S, D := x.Dim(0), x.Dim(1), x.Dim(2)
	T, E, K := B*S, cfg.Experts, cfg.TopK
	flat := o.reshape(x, T, D)
	wT := o.do(func() (*tensor.Tensor, error) {
		t, err := ly.RouterW.Transpose(0, 1)
		if err != nil {
			return nil, err
		}
		return t.Contiguous()
	})
	lv := o.toHost(o.matmul(flat, wT))
	if o.err != nil {
		return nil
	}
	ids := make([]int64, 0, T*K)
	wts := make([]float32, 0, T*K)
	sc, sel := make([]float32, E), make([]float32, E)
	order := make([]int, E)
	for t := range T {
		for e := range E {
			sc[e] = float32(1 / (1 + math.Exp(-float64(lv[t*E+e]))))
			sel[e] = sc[e]
			if ly.RouterBias != nil {
				sel[e] += ly.RouterBias[e]
			}
			order[e] = e
		}
		sort.SliceStable(order, func(a, b int) bool { return sel[order[a]] > sel[order[b]] })
		var sum float32
		for _, e := range order[:K] {
			sum += sc[e]
		}
		for _, e := range order[:K] {
			ids = append(ids, int64(e))
			wts = append(wts, sc[e]/(sum+1e-20)*float32(cfg.RouteScale))
		}
	}
	ex := &ly.Experts
	if ex.F8GU != nil {
		byExpert := make([][]moeHit, E)
		for i, e := range ids {
			byExpert[e] = append(byExpert[e], moeHit{i / K, wts[i]})
		}
		res := make([]int, E)
		for i := range res {
			res[i] = i
		}
		y := moeRun(o, m.dev, flat, byExpert, nil, nil, res, func(e int, xs, wt *tensor.Tensor) *tensor.Tensor {
			gu, dn := ex.F8GU[e], ex.F8D[e]
			h := o.do(func() (*tensor.Tensor, error) { return ops.MatMulF8W(xs, gu.W, gu.Scale, gu.BlockR, gu.BlockC, false) })
			h = m.expertAct(o, h)
			y := o.do(func() (*tensor.Tensor, error) { return ops.MatMulF8W(h, dn.W, dn.Scale, dn.BlockR, dn.BlockC, false) })
			return o.mul(y, wt)
		})
		return o.reshape(y, B, S, D)
	}
	r, err := ops.MoERouteFromIDs(ids, wts, T, K, m.dev)
	if err != nil {
		o.err = err
		return nil
	}
	route := r.Weights
	var h, y *tensor.Tensor
	if ex.FP4GU != nil {
		h = o.do(func() (*tensor.Tensor, error) { return ops.MoEGemmNVFP4(flat, *ex.FP4GU, r, nil, K) })
		h = m.expertAct(o, h)
		y = o.do(func() (*tensor.Tensor, error) { return ops.MoEGemmNVFP4(h, *ex.FP4D, r, route, K) })
	} else {
		h = o.do(func() (*tensor.Tensor, error) { return ops.MoEGemm(flat, ex.GU, r, nil, K) })
		h = m.expertAct(o, h)
		y = o.do(func() (*tensor.Tensor, error) { return ops.MoEGemm(h, ex.D, r, route, K) })
	}
	y = o.do(func() (*tensor.Tensor, error) { return ops.MoECombine(y, K) })
	return o.reshape(y, B, S, D)
}

// expertAct is softcap_g(g)·σ(g)·softcap_u(u) on gate-up rows (M, 2I).
func (m *Inkling2) expertAct(o *iop, gu *tensor.Tensor) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	I := gu.Dim(1) / 2
	g, u := o.narrowC(gu, 1, 0, I), o.narrowC(gu, 1, I, I)
	gc, uc := m.Cfg.GateSoftcap, m.Cfg.UpSoftcap
	a := o.mul(o.affine(o.un(ops.Tanh, o.affine(g, 1/gc, 0)), gc, 0), o.un(ops.Sigmoid, g))
	return o.mul(a, o.affine(o.un(ops.Tanh, o.affine(u, 1/uc, 0)), uc, 0))
}

// layer runs decoder layer ly on the running in-block sum h with the block
// snapshots blocks; msgs are the loop pass's messages (nil in the first
// pass). It returns the new sum and the blocks after the layer.
func (m *Inkling2) layer(o *iop, ly *ink2Layer, h *tensor.Tensor, blocks []*tensor.Tensor, msgs []*tensor.Tensor,
	c *Inkling2Cache, slot, P int) (*tensor.Tensor, []*tensor.Tensor) {
	if o.err != nil {
		return nil, nil
	}
	src := append(append([]*tensor.Tensor(nil), blocks...), h)
	var qh, kh, vh *tensor.Tensor
	if ly.Sliding {
		x := h
		if ly.AttnQ != nil {
			x = m.attnRes(o, src, ly.AttnQ)[0]
		}
		if msgs == nil {
			qh = m.rms(o, x, ly.InNorm)
			kh, vh = qh, qh
		} else {
			qh = m.rms(o, m.msgGate(o, ly.Msg[0], x, msgs[0]), ly.InNorm)
			kh = m.rms(o, m.msgGate(o, ly.Msg[1], x, msgs[1]), ly.InNorm)
			vh = m.rms(o, m.msgGate(o, ly.Msg[2], x, msgs[2]), ly.InNorm)
		}
	} else {
		q, k, v := h, h, h
		if ly.AttnQ != nil {
			r := m.attnRes(o, src, ly.AttnQ)
			if o.err != nil {
				return nil, nil
			}
			q, k, v = r[0], r[1], r[2]
		}
		if msgs != nil {
			q, k, v = m.msgGate(o, ly.Msg[0], q, msgs[0]), m.msgGate(o, ly.Msg[1], k, msgs[1]), m.msgGate(o, ly.Msg[2], v, msgs[2])
		}
		qh, kh, vh = m.rms(o, q, ly.QNorm), m.rms(o, k, ly.KNorm), m.rms(o, v, ly.VNorm)
	}
	var conv *[4]*tensor.Tensor
	if c != nil {
		conv = &c.conv[slot]
	} else {
		conv = &[4]*tensor.Tensor{}
	}
	a := m.attention(o, ly, qh, kh, vh, c, slot, P)
	a = m.shortConv(o, a, ly.AttnTaps, &conv[2])
	res := a
	if ly.Boundary {
		blocks = append(append([]*tensor.Tensor(nil), blocks...), h)
	} else {
		res = o.add(h, a)
	}
	x := m.attnRes(o, append(append([]*tensor.Tensor(nil), blocks...), res), ly.MLPQ)
	if o.err != nil {
		return nil, nil
	}
	y := x[0]
	if msgs != nil {
		y = m.msgGate(o, ly.Msg[3], y, msgs[3])
	}
	y = m.moe(o, ly, m.rms(o, y, ly.PostNorm))
	y = m.shortConv(o, y, ly.MLPTaps, &conv[3])
	return o.add(res, y), blocks
}

// Forward returns the logits (B, S, V) of every position for tokens (B, S).
func (m *Inkling2) Forward(tokens *tensor.Tensor) (*tensor.Tensor, error) {
	return m.ForwardWithCache(tokens, nil)
}

// ForwardWithCache returns the logits (B, S, V) of tokens (B, S) following
// the cache's (nil: none), and extends the cache with them.
func (m *Inkling2) ForwardWithCache(tokens *tensor.Tensor, c *Inkling2Cache) (*tensor.Tensor, error) {
	return m.ForwardWithImages(tokens, c, nil, 0)
}

// ForwardWithImages is ForwardWithCache with image features: the rows of
// feats (N, D), from Inkling2Vision.Encode, replace the embeddings of the N
// tokens equal to imageToken, in order (after the embedding norm, as
// transformers' masked_scatter does). feats nil means text only.
func (m *Inkling2) ForwardWithImages(tokens *tensor.Tensor, c *Inkling2Cache, feats *tensor.Tensor, imageToken int) (*tensor.Tensor, error) {
	o := &iop{}
	cfg := m.Cfg
	if tokens.Rank() != 2 {
		return nil, fmt.Errorf("inkling2: tokens %v, want (B, S)", tokens.Shape())
	}
	B, S := tokens.Dim(0), tokens.Dim(1)
	P := 0
	if c != nil {
		P = c.pos
	}
	flat := o.do(func() (*tensor.Tensor, error) { return tokens.Reshape(B * S) })
	h := o.reshape(o.do(func() (*tensor.Tensor, error) { return ops.IndexSelect(m.Embed, flat) }), B, S, cfg.HiddenSize)
	h = m.rms(o, h, m.EmbedNorm)
	if feats != nil && o.err == nil {
		h = m.scatterImages(o, h, tokens, feats, imageToken)
	}
	var blocks []*tensor.Tensor
	run := func(ly *ink2Layer, msgs []*tensor.Tensor, slot int) {
		h, blocks = m.layer(o, ly, h, blocks, msgs, c, slot, P)
	}
	ls, le := cfg.LoopStart, cfg.LoopEnd
	for _, ly := range m.Layers[:ls] {
		run(ly, nil, ly.ID)
	}
	preH, preBlocks := h, blocks
	for _, ly := range m.Layers[ls:le] {
		run(ly, nil, ly.ID)
	}
	for pass := 1; pass < cfg.LoopPasses; pass++ {
		if o.err != nil {
			break
		}
		// The previous pass's blocks past the one its first layer wrote
		// (the pre-loop state, the same every pass), and its output.
		src := append(append([]*tensor.Tensor(nil), blocks[len(preBlocks)+1:]...), h)
		h, blocks = preH, preBlocks
		for j, ly := range m.Layers[ls:le] {
			q := o.narrow(m.MsgQ, 0, j, 1)
			msgs := m.attnRes(o, src, o.reshape(q, 4, cfg.HiddenSize))
			run(ly, msgs, len(m.Layers)+(pass-1)*(le-ls)+j)
		}
	}
	for _, ly := range m.Layers[le:] {
		run(ly, nil, ly.ID)
	}
	if o.err != nil {
		return nil, o.err
	}
	x := m.attnRes(o, append(append([]*tensor.Tensor(nil), blocks...), h), m.FinalQ)
	if o.err != nil {
		return nil, o.err
	}
	logits := o.lin(m.LMHead, m.rms(o, x[0], m.NormW))
	if cp := cfg.LogitSoftcap; cp > 0 {
		logits = o.affine(o.un(ops.Tanh, o.affine(logits, 1/cp, 0)), cp, 0)
	}
	if o.err != nil {
		return nil, o.err
	}
	if c != nil {
		c.pos += S
	}
	return logits, nil
}

// scatterImages puts the rows of feats in place of the embeddings of h
// (B, S, D) whose token is imageToken, in order.
func (m *Inkling2) scatterImages(o *iop, h, tokens, feats *tensor.Tensor, imageToken int) *tensor.Tensor {
	B, S, D := h.Dim(0), h.Dim(1), h.Dim(2)
	host, err := tokens.To(device.CPU())
	if err != nil {
		o.err = err
		return nil
	}
	ids := tensor.MustSlice[int64](host)
	idx := make([]int64, B*S)
	n := 0
	for i, t := range ids {
		idx[i] = int64(i)
		if t == int64(imageToken) {
			idx[i] = int64(B*S + n)
			n++
		}
	}
	if feats.Rank() != 2 || feats.Dim(0) != n || feats.Dim(1) != D {
		o.err = fmt.Errorf("inkling2: %d image tokens, features %v (want (%d, %d))", n, feats.Shape(), n, D)
		return nil
	}
	idxT := o.do(func() (*tensor.Tensor, error) {
		t, err := tensor.New(idx, []int{B * S}, device.CPU())
		if err != nil {
			return nil, err
		}
		return t.To(m.dev)
	})
	all := o.cat(0, o.reshape(h, B*S, D), feats)
	return o.reshape(o.do(func() (*tensor.Tensor, error) { return ops.IndexSelect(all, idxT) }), B, S, D)
}
