package models

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strconv"

	"github.com/sushvibez/light/autograd"
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// ACE Music's DSpark draft model (backend/pytorch/nanovllm/dspark.py and
// speculative.py): speculative decoding for the looped LM. A round drafts a
// block after the anchor (the last token drawn, not yet run through the
// target) in one forward of five small attention layers, verifies
// [anchor, drafts...] in one target forward, and keeps the drafts the
// target agrees with plus one token of its own.
//
// What the drafter reads: the target's residual stream after five of its
// logical layers (target_layer_ids_by_depth), concatenated, through fc and
// hidden_norm; every layer keeps the keys and values of those features for
// all committed positions (the same normed features enter every layer).
// The block (anchor, then mask tokens, embedded with the target's table
// and hidden_norm) attends to that cache plus the anchor's own key, no
// causal mask; the target's head scores every slot, and a Markov head
// adds markov_w2 · markov_w1[previous token] to slot i, the previous token
// being the one chosen at slot i − 1 (the anchor for slot 0). Norms are
// zero-centred (1 + w); rope covers the whole head at rope_theta.

// AceMusicDrafter is a loaded DSpark drafter bound to its target.
type AceMusicDrafter struct {
	lm    *AceMusicLM
	Taps  []int // logical layers whose outputs it reads, in order
	Mask  int64 // mask_token_id
	Block int   // block_size

	nh, kh, hd int
	theta      float64
	fc         *nn.Linear
	hiddenNorm *nn.RMSNorm
	norm       *nn.RMSNorm
	layers     []dsparkLayer
	markovW1   *nn.Embedding // (V, R)
	markovW2   *nn.Linear    // R → V

	keys, values []*tensor.Tensor // per layer (1, KH, ctx, HD)
	ctx          int

	tapped map[int]*tensor.Tensor // the target's outputs during a forward
}

type dsparkLayer struct {
	inNorm, postNorm, qNorm, kNorm *nn.RMSNorm
	q, k, v, o, gate, up, down     *nn.Linear
}

type dsparkConfig struct {
	HiddenSize       int              `json:"hidden_size"`
	Heads            int              `json:"num_attention_heads"`
	KVHeads          int              `json:"num_key_value_heads"`
	HeadDim          int              `json:"head_dim"`
	Eps              float64          `json:"rms_norm_eps"`
	BlockSize        int              `json:"block_size"`
	MaskTokenID      int64            `json:"mask_token_id"`
	TargetLayerIDs   []int            `json:"target_layer_ids"`
	TargetLayersByDp map[string][]int `json:"target_layer_ids_by_depth"`
	RopeParameters   struct {
		Theta float64 `json:"rope_theta"`
	} `json:"rope_parameters"`
}

// LoadAceMusicDrafter reads a release drafter folder (config.json,
// model.safetensors) for lm. Its copies of the target's embedding and head
// are not loaded: the drafter uses the target's own.
func LoadAceMusicDrafter(dir string, lm *AceMusicLM) (*AceMusicDrafter, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, fmt.Errorf("ace music drafter: %w", err)
	}
	var c dsparkConfig
	if err := json.Unmarshal(raw, &c); err != nil {
		return nil, fmt.Errorf("ace music drafter: config: %w", err)
	}
	taps := c.TargetLayerIDs
	if by, ok := c.TargetLayersByDp[strconv.Itoa(lm.Depth)]; ok {
		taps = by
	} else if len(c.TargetLayersByDp) > 0 {
		return nil, fmt.Errorf("ace music drafter: no taps for loop depth %d", lm.Depth)
	}
	for _, i := range taps {
		if i < 0 || i >= lm.NumLayers() {
			return nil, fmt.Errorf("ace music drafter: tap %d outside the %d logical layers", i, lm.NumLayers())
		}
	}
	D := lm.Cfg.HiddenSize
	if c.HiddenSize != D {
		return nil, fmt.Errorf("ace music drafter: hidden size %d, the target's %d", c.HiddenSize, D)
	}
	if c.HeadDim == 0 {
		c.HeadDim = D / c.Heads
	}
	if c.BlockSize == 0 {
		c.BlockSize = 8
	}
	if c.RopeParameters.Theta == 0 {
		c.RopeParameters.Theta = 1e7
	}
	if c.Eps == 0 {
		c.Eps = 1e-6
	}
	w, _, err := safetensors.LoadFiles([]string{filepath.Join(dir, "model.safetensors")}, device.CPU())
	if err != nil {
		return nil, fmt.Errorf("ace music drafter: %w", err)
	}
	dev, act := lm.TokenEmb.Weight.Device(), lm.act
	get := func(name string) (*tensor.Tensor, error) {
		t := w[name]
		if t == nil {
			return nil, fmt.Errorf("ace music drafter: no %s", name)
		}
		t, err := ops.Cast(t, act)
		if err != nil {
			return nil, err
		}
		return t.To(dev)
	}
	lin := func(name string, out, in int) (*nn.Linear, error) {
		t, err := get(name)
		if err != nil {
			return nil, err
		}
		if t.Rank() != 2 || t.Dim(0) != out || t.Dim(1) != in {
			return nil, fmt.Errorf("ace music drafter: %s is %v, want [%d %d]", name, t.Shape(), out, in)
		}
		return nn.NewLinearTied(t, false, dev)
	}
	// Zero-centred RMSNorm: the weight plus one.
	norm := func(name string, n int) (*nn.RMSNorm, error) {
		t := w[name]
		if t == nil {
			return nil, fmt.Errorf("ace music drafter: no %s", name)
		}
		if t.NumElements() != n {
			return nil, fmt.Errorf("ace music drafter: %s has %d values, want %d", name, t.NumElements(), n)
		}
		f, err := ops.Cast(t, dtype.F32)
		if err != nil {
			return nil, err
		}
		v := append([]float32(nil), tensor.MustSlice[float32](f)...)
		for i := range v {
			v[i]++
		}
		x, err := tensor.New(v, []int{n}, device.CPU())
		if err != nil {
			return nil, err
		}
		if x, err = ops.Cast(x, act); err != nil {
			return nil, err
		}
		if x, err = x.To(dev); err != nil {
			return nil, err
		}
		return &nn.RMSNorm{Weight: x, Eps: c.Eps}, nil
	}
	d := &AceMusicDrafter{lm: lm, Taps: taps, Mask: c.MaskTokenID, Block: c.BlockSize,
		nh: c.Heads, kh: c.KVHeads, hd: c.HeadDim, theta: c.RopeParameters.Theta}
	if d.fc, err = lin("fc.weight", D, len(taps)*D); err != nil {
		return nil, err
	}
	if d.hiddenNorm, err = norm("hidden_norm.weight", D); err != nil {
		return nil, err
	}
	if d.norm, err = norm("norm.weight", D); err != nil {
		return nil, err
	}
	interm := 0
	if g := w["layers.0.mlp.gate_proj.weight"]; g != nil {
		interm = g.Dim(0)
	}
	for i := 0; w[fmt.Sprintf("layers.%d.input_layernorm.weight", i)] != nil; i++ {
		p := fmt.Sprintf("layers.%d.", i)
		var l dsparkLayer
		for _, n := range []struct {
			dst  **nn.RMSNorm
			name string
			size int
		}{{&l.inNorm, "input_layernorm", D}, {&l.postNorm, "post_attention_layernorm", D},
			{&l.qNorm, "self_attn.q_norm", c.HeadDim}, {&l.kNorm, "self_attn.k_norm", c.HeadDim}} {
			if *n.dst, err = norm(p+n.name+".weight", n.size); err != nil {
				return nil, err
			}
		}
		for _, n := range []struct {
			dst     **nn.Linear
			name    string
			out, in int
		}{{&l.q, "self_attn.q_proj", c.Heads * c.HeadDim, D}, {&l.k, "self_attn.k_proj", c.KVHeads * c.HeadDim, D},
			{&l.v, "self_attn.v_proj", c.KVHeads * c.HeadDim, D}, {&l.o, "self_attn.o_proj", D, c.Heads * c.HeadDim},
			{&l.gate, "mlp.gate_proj", interm, D}, {&l.up, "mlp.up_proj", interm, D}, {&l.down, "mlp.down_proj", D, interm}} {
			if *n.dst, err = lin(p+n.name+".weight", n.out, n.in); err != nil {
				return nil, err
			}
		}
		d.layers = append(d.layers, l)
	}
	if len(d.layers) == 0 {
		return nil, fmt.Errorf("ace music drafter: no layers")
	}
	w1, err := get("markov_head.markov_w1.weight")
	if err != nil {
		return nil, err
	}
	V := lm.Cfg.VocabSize
	if w1.Rank() != 2 || w1.Dim(0) != V {
		return nil, fmt.Errorf("ace music drafter: markov_w1 is %v for a vocabulary of %d", w1.Shape(), V)
	}
	if d.markovW1, err = nn.NewEmbeddingFromWeight(w1); err != nil {
		return nil, err
	}
	if d.markovW2, err = lin("markov_head.markov_w2.weight", V, w1.Dim(1)); err != nil {
		return nil, err
	}
	if c.MaskTokenID < 0 || int(c.MaskTokenID) >= V {
		return nil, fmt.Errorf("ace music drafter: mask token %d outside the vocabulary", c.MaskTokenID)
	}
	return d, nil
}

// Reset forgets the features of a finished stage.
func (d *AceMusicDrafter) Reset() {
	d.keys, d.values, d.ctx = nil, nil, 0
}

// Context is the number of positions whose features the drafter holds.
func (d *AceMusicDrafter) Context() int { return d.ctx }

// tap makes the target's next forwards record the drafter's layers.
func (d *AceMusicDrafter) tap() {
	d.tapped = map[int]*tensor.Tensor{}
	want := map[int]bool{}
	for _, i := range d.Taps {
		want[i] = true
	}
	d.lm.afterBlock = func(i int, h *tensor.Tensor) error {
		if want[i] {
			d.tapped[i] = h
		}
		return nil
	}
}

// untap stops recording and returns the features (1, T, taps·D).
func (d *AceMusicDrafter) untap() (*tensor.Tensor, error) {
	d.lm.afterBlock = nil
	parts := make([]*tensor.Tensor, len(d.Taps))
	for j, i := range d.Taps {
		if parts[j] = d.tapped[i]; parts[j] == nil {
			return nil, fmt.Errorf("ace music drafter: the target did not run layer %d", i)
		}
	}
	d.tapped = nil
	return ops.Concat(parts, 2)
}

// rope rotates x (1, H, T, HD) at positions start, start+1, ...
func (d *AceMusicDrafter) rope(x *tensor.Tensor, start int) (*tensor.Tensor, error) {
	pos, err := positions(start, x.Dim(2), x.Device())
	if err != nil {
		return nil, err
	}
	return ops.RoPEPartial(x, pos, d.theta, d.hd)
}

// project is the layer's queries, rotated keys and values for x (1, T, D),
// each (1, heads, T, HD).
func (d *AceMusicDrafter) project(l *dsparkLayer, x *tensor.Tensor, start int, wantQ bool) (q, k, v *tensor.Tensor, err error) {
	T := x.Dim(1)
	if x, err = l.inNorm.Forward(x); err != nil {
		return
	}
	if wantQ {
		if q, err = l.q.Forward(x); err != nil {
			return
		}
		if q, err = headsForward(q, 1, T, d.nh, d.hd); err != nil {
			return
		}
		if q, err = l.qNorm.Forward(q); err != nil {
			return
		}
		if q, err = d.rope(q, start); err != nil {
			return
		}
	}
	if k, err = l.k.Forward(x); err != nil {
		return
	}
	if k, err = headsForward(k, 1, T, d.kh, d.hd); err != nil {
		return
	}
	if k, err = l.kNorm.Forward(k); err != nil {
		return
	}
	if k, err = d.rope(k, start); err != nil {
		return
	}
	if v, err = l.v.Forward(x); err != nil {
		return
	}
	v, err = headsForward(v, 1, T, d.kh, d.hd)
	return
}

// Append writes the features of newly committed positions (1, n, taps·D)
// into every layer's cache.
func (d *AceMusicDrafter) Append(features *tensor.Tensor) error {
	h, err := ops.Cast(features, d.lm.act)
	if err != nil {
		return err
	}
	if h, err = d.fc.Forward(h); err != nil {
		return err
	}
	if h, err = d.hiddenNorm.Forward(h); err != nil {
		return err
	}
	if d.keys == nil {
		d.keys, d.values = make([]*tensor.Tensor, len(d.layers)), make([]*tensor.Tensor, len(d.layers))
	}
	for i := range d.layers {
		_, k, v, err := d.project(&d.layers[i], h, d.ctx, false)
		if err != nil {
			return err
		}
		if d.keys[i] != nil {
			if k, err = ops.Concat([]*tensor.Tensor{d.keys[i], k}, 2); err != nil {
				return err
			}
			if v, err = ops.Concat([]*tensor.Tensor{d.values[i], v}, 2); err != nil {
				return err
			}
		}
		d.keys[i], d.values[i] = k, v
	}
	d.ctx += features.Dim(1)
	return nil
}

// Draft proposes count tokens after anchor. choose picks a token from each
// slot's F32 scores (the block's logits plus the Markov bias of the token
// before the slot); Draft returns the tokens chosen.
func (d *AceMusicDrafter) Draft(anchor int64, count int, choose func(slot int, scores []float32) int64) ([]int64, error) {
	if count <= 0 {
		return nil, nil
	}
	if d.ctx == 0 {
		return nil, fmt.Errorf("ace music drafter: no context")
	}
	dev := d.lm.TokenEmb.Weight.Device()
	ids := make([]int64, count)
	ids[0] = anchor
	for i := 1; i < count; i++ {
		ids[i] = d.Mask
	}
	x, err := tensor.New(ids, []int{1, count}, device.CPU())
	if err != nil {
		return nil, err
	}
	if x, err = x.To(dev); err != nil {
		return nil, err
	}
	h, err := d.lm.TokenEmb.Forward(x)
	if err != nil {
		return nil, err
	}
	if h, err = ops.Cast(h, d.lm.act); err != nil {
		return nil, err
	}
	if h, err = d.hiddenNorm.Forward(h); err != nil {
		return nil, err
	}
	scale := 1 / math.Sqrt(float64(d.hd))
	for i := range d.layers {
		l := &d.layers[i]
		q, k, v, err := d.project(l, h, d.ctx, true)
		if err != nil {
			return nil, err
		}
		// The cached features plus the anchor's own key and value.
		k0, err := narrowContig(k, 2, 0, 1)
		if err != nil {
			return nil, err
		}
		v0, err := narrowContig(v, 2, 0, 1)
		if err != nil {
			return nil, err
		}
		keys, err := ops.Concat([]*tensor.Tensor{d.keys[i], k0}, 2)
		if err != nil {
			return nil, err
		}
		values, err := ops.Concat([]*tensor.Tensor{d.values[i], v0}, 2)
		if err != nil {
			return nil, err
		}
		ctx, err := scoredAttend(q, keys, values, scale, nil)
		if err != nil {
			return nil, err
		}
		if ctx, err = autograd.Reshape(ctx, 1, d.nh, count, d.hd); err != nil {
			return nil, err
		}
		if ctx, err = autograd.Permute(ctx, 0, 2, 1, 3); err != nil {
			return nil, err
		}
		if ctx, err = autograd.Contiguous(ctx); err != nil {
			return nil, err
		}
		if ctx, err = autograd.Reshape(ctx, 1, count, d.nh*d.hd); err != nil {
			return nil, err
		}
		if ctx, err = l.o.Forward(ctx); err != nil {
			return nil, err
		}
		if h, err = ops.Add(h, ctx); err != nil {
			return nil, err
		}
		m, err := l.postNorm.Forward(h)
		if err != nil {
			return nil, err
		}
		g, err := l.gate.Forward(m)
		if err != nil {
			return nil, err
		}
		if g, err = ops.SiLU(g); err != nil {
			return nil, err
		}
		u, err := l.up.Forward(m)
		if err != nil {
			return nil, err
		}
		if g, err = ops.Mul(g, u); err != nil {
			return nil, err
		}
		if m, err = l.down.Forward(g); err != nil {
			return nil, err
		}
		if h, err = ops.Add(h, m); err != nil {
			return nil, err
		}
	}
	if h, err = d.norm.Forward(h); err != nil {
		return nil, err
	}
	logits, err := d.lm.LMHead.Forward(h)
	if err != nil {
		return nil, err
	}
	rows, err := aceHostF32(logits)
	if err != nil {
		return nil, err
	}
	V := len(rows) / count
	out := make([]int64, count)
	prev := anchor
	for i := range count {
		bias, err := d.markovBias(prev)
		if err != nil {
			return nil, err
		}
		scores := make([]float32, V)
		for j := range scores {
			scores[j] = rows[i*V+j] + bias[j]
		}
		out[i] = choose(i, scores)
		prev = out[i]
	}
	return out, nil
}

// markovBias is markov_w2 · markov_w1[prev] over the vocabulary.
func (d *AceMusicDrafter) markovBias(prev int64) ([]float32, error) {
	x, err := tensor.New([]int64{prev}, []int{1}, device.CPU())
	if err != nil {
		return nil, err
	}
	if x, err = x.To(d.lm.TokenEmb.Weight.Device()); err != nil {
		return nil, err
	}
	e, err := d.markovW1.Forward(x)
	if err != nil {
		return nil, err
	}
	if e, err = ops.Cast(e, d.lm.act); err != nil {
		return nil, err
	}
	b, err := d.markovW2.Forward(e)
	if err != nil {
		return nil, err
	}
	return aceHostF32(b)
}

// aceHostF32 copies a tensor to the host as F32 values.
func aceHostF32(x *tensor.Tensor) ([]float32, error) {
	x, err := ops.Cast(x, dtype.F32)
	if err != nil {
		return nil, err
	}
	if x, err = x.To(device.CPU()); err != nil {
		return nil, err
	}
	return append([]float32(nil), tensor.MustSlice[float32](x)...), nil
}

// aceSpecTarget runs the target for speculative rounds on one cache.
type aceSpecTarget struct {
	lm    *AceMusicLM
	d     *AceMusicDrafter
	cache *KVCache
}

// prefill runs ids on a fresh cache, hands their features to the drafter
// and returns the last position's logits.
func (s *aceSpecTarget) prefill(ids []int64) ([]float32, error) {
	s.d.Reset()
	s.d.tap()
	logits, err := s.lm.lastLogits(ids, s.cache)
	feats, ferr := s.d.untap()
	if err != nil {
		return nil, err
	}
	if ferr != nil {
		return nil, ferr
	}
	if err := s.d.Append(feats); err != nil {
		return nil, err
	}
	return logits, nil
}

// verify scores tokens after the cache without keeping them: rows[i] is
// the logits after tokens[:i+1]. keep(n) then commits the first n tokens
// to the cache and their features to the drafter.
func (s *aceSpecTarget) verify(tokens []int64) (rows [][]float32, keep func(n int) error, err error) {
	dev := s.lm.TokenEmb.Weight.Device()
	T := len(tokens)
	x, err := tensor.New(tokens, []int{1, T}, device.CPU())
	if err != nil {
		return nil, nil, err
	}
	if x, err = x.To(dev); err != nil {
		return nil, nil, err
	}
	pos, err := positions(s.cache.Len, T, dev)
	if err != nil {
		return nil, nil, err
	}
	s.d.tap()
	_, logits, pass, err := s.lm.specForward(x, pos, s.cache)
	feats, ferr := s.d.untap()
	if err != nil {
		return nil, nil, err
	}
	if ferr != nil {
		return nil, nil, ferr
	}
	all, err := aceHostF32(logits)
	if err != nil {
		return nil, nil, err
	}
	V := len(all) / T
	rows = make([][]float32, T)
	for i := range rows {
		rows[i] = all[i*V : (i+1)*V]
	}
	keep = func(n int) error {
		if err := s.lm.specCommit(pass, n, s.cache); err != nil {
			return err
		}
		f, err := narrowContig(feats, 1, 0, n)
		if err != nil {
			return err
		}
		return s.d.Append(f)
	}
	return rows, keep, nil
}

// AceMusicRound is what one speculative round did.
type AceMusicRound struct {
	Anchor    int64
	Drafts    []int64
	Accepted  int
	Committed []int64 // the accepted drafts, then the target's own token
}

// aceRound runs one round after anchor with count drafts. pick draws (or
// takes the argmax of) a token from a distribution; probs turns scores
// into the distribution of a slot whose tokens before it are the
// committed ones plus extra; accept decides a draft from the target's
// and the drafter's distributions. Greedy rounds pass nil probs.
func (s *aceSpecTarget) round(anchor int64, count int, sampler aceSpecSampler) (AceMusicRound, error) {
	r := AceMusicRound{Anchor: anchor}
	var q [][]float32
	drafts, err := s.d.Draft(anchor, count, func(slot int, scores []float32) int64 {
		p := sampler.probs(scores, r.Drafts)
		q = append(q, p)
		t := sampler.pick(p)
		r.Drafts = append(r.Drafts, t)
		return t
	})
	if err != nil {
		return r, err
	}
	r.Drafts = drafts
	rows, keep, err := s.verify(append([]int64{anchor}, drafts...))
	if err != nil {
		return r, err
	}
	var next int64
	for i := range drafts {
		p := sampler.probs(rows[i], drafts[:i])
		if !sampler.accept(p, q[i], drafts[i]) {
			next = sampler.residual(p, q[i])
			break
		}
		r.Accepted++
	}
	if r.Accepted == len(drafts) {
		next = sampler.pick(sampler.probs(rows[len(drafts)], drafts))
	}
	r.Committed = append(append([]int64(nil), drafts[:r.Accepted]...), next)
	return r, keep(r.Accepted + 1)
}

// aceSpecSampler is the decoding rule of a round.
type aceSpecSampler interface {
	// probs is the distribution of a slot given its scores and the drafts
	// before it in the block.
	probs(scores []float32, before []int64) []float32
	pick(p []float32) int64
	// accept tests draft t, drawn from q, against the target's p.
	accept(p, q []float32, t int64) bool
	// residual draws the token after a rejected draft.
	residual(p, q []float32) int64
}

// aceGreedy is greedy decoding: a draft is kept when it is the target's
// argmax (speculative.greedy_round).
type aceGreedy struct{}

func (aceGreedy) probs(scores []float32, _ []int64) []float32 { return scores }
func (aceGreedy) pick(p []float32) int64                      { return int64(aceArgmax(p)) }
func (aceGreedy) accept(p, _ []float32, t int64) bool         { return int64(aceArgmax(p)) == t }
func (aceGreedy) residual(p, _ []float32) int64               { return int64(aceArgmax(p)) }

// AceMusicGreedyDraft decodes n tokens greedily after prompt with the
// drafter (count drafts a round): the tokens and the rounds.
func (lm *AceMusicLM) AceMusicGreedyDraft(d *AceMusicDrafter, prompt []int64, n, count int) ([]int64, []AceMusicRound, error) {
	s := &aceSpecTarget{lm: lm, d: d, cache: NewKVCache(lm.NumLayers())}
	logits, err := s.prefill(prompt)
	if err != nil {
		return nil, nil, err
	}
	out := []int64{int64(aceArgmax(logits))}
	var rounds []AceMusicRound
	for len(out) < n {
		r, err := s.round(out[len(out)-1], count, aceGreedy{})
		if err != nil {
			return nil, nil, err
		}
		rounds = append(rounds, r)
		out = append(out, r.Committed...)
	}
	return out[:n], rounds, nil
}

// aceArgmax is the first index of the largest value (torch.argmax).
func aceArgmax(v []float32) int {
	best := 0
	for i, x := range v {
		if x > v[best] {
			best = i
		}
	}
	return best
}
