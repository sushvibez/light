package models

import (
	"fmt"
	"math"
	"slices"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// Causal, streaming Wan (StreamDiffusionV2's CausalWanModel, after CausVid):
// the Wan2.1 DiT run a few latent frames at a time, each frame's queries
// attending to a rolling key / value cache of earlier frames and to itself
// (no mask inside the chunk). The weights are the plain WanTransformer's;
// what differs is the self-attention (ForwardCached) and its cache.

// wanKVEmpty marks an unused cache slot's RoPE frame position.
const wanKVEmpty = -(1 << 30)

// WanKVCache is the per-block key / value cache of a streamed generation:
// Slots latent frames of keys (after RoPE) and values per batch element,
// the first Sinks of them sink frames that stay (unless the adaptive sink
// check replaces one), the rest a ring the newest frames overwrite
// (CausalWanSelfAttention's ring buffer: global / local end indices, the
// evict list, current_step / total_steps). Each batch element (a stream-batch
// slot) has its own cache.
type WanKVCache struct {
	FrameTokens int     // tokens per latent frame (h·w after patching)
	Slots       int     // cached frames (num_kv_cache)
	Sinks       int     // sink frames (num_sink_tokens)
	AdaptSink   float64 // adapt_sink_threshold: refresh a sink frame whose mean key / value cosine similarity to the new frame falls below it (≤ -1: off)
	TotalSteps  int     // denoising steps (total_steps): with one batch element the ring advances once per this many calls

	H, Dh  int
	dev    device.Device
	layers []*wanKVLayer
	rope   map[[4]int][2]*tensor.Tensor

	// Counters since the cache was made: adaptive sink checks and the
	// refreshes they caused, cached frames re-rotated after a RoPE rewind.
	SinkChecks, SinkRefreshes, Realigned int
}

type wanKVLayer struct {
	k, v        []*tensor.Tensor // per batch element (1, H, Slots·FrameTokens, Dh)
	globalEnd   []int
	localEnd    []int
	pos         [][]int // per batch element and slot: the frame's RoPE position (wanKVEmpty: unused)
	evict       [][]int // per batch element: token ends of the slots to overwrite next (nil until first use)
	currentStep int
}

// NewKVCache allocates an empty cache for batch elements of this model.
func (m *WanTransformer) NewKVCache(batch, frameTokens, slots, sinks int, adaptSink float64, totalSteps int, dev device.Device) (*WanKVCache, error) {
	if batch < 1 || frameTokens < 1 || slots < 1 || sinks < 0 || sinks > slots || totalSteps < 1 {
		return nil, fmt.Errorf("wan kv cache: batch %d, %d tokens a frame, %d slots, %d sinks, %d steps", batch, frameTokens, slots, sinks, totalSteps)
	}
	c := &WanKVCache{FrameTokens: frameTokens, Slots: slots, Sinks: sinks, AdaptSink: adaptSink, TotalSteps: totalSteps,
		H: m.Cfg.NumHeads, Dh: m.Cfg.HeadDim, dev: dev, rope: map[[4]int][2]*tensor.Tensor{}}
	for range m.Cfg.NumLayers {
		l := &wanKVLayer{currentStep: totalSteps}
		for range batch {
			k, err := tensor.Zeros(dtype.F32, []int{1, c.H, slots * frameTokens, c.Dh}, dev)
			if err != nil {
				return nil, err
			}
			v, err := tensor.Zeros(dtype.F32, []int{1, c.H, slots * frameTokens, c.Dh}, dev)
			if err != nil {
				return nil, err
			}
			pos := make([]int, slots)
			for i := range pos {
				pos[i] = wanKVEmpty
			}
			l.k, l.v = append(l.k, k), append(l.v, v)
			l.globalEnd, l.localEnd, l.pos = append(l.globalEnd, 0), append(l.localEnd, 0), append(l.pos, pos)
		}
		c.layers = append(c.layers, l)
	}
	return c, nil
}

// Batch is the number of batch elements the cache holds.
func (c *WanKVCache) Batch() int { return len(c.layers[0].k) }

// Expand repeats batch element 0 to batch elements (the stream batch after
// the first chunk: CausalStreamInferencePipeline.prepare repeats the cache,
// its end indices and positions; the evict lists are copied when first used
// at the new size, as the attention module does).
func (c *WanKVCache) Expand(batch int) error {
	for _, l := range c.layers {
		k0, v0 := l.k[0], l.v[0]
		g, lo, p := l.globalEnd[0], l.localEnd[0], l.pos[0]
		l.k, l.v = l.k[:1], l.v[:1]
		l.globalEnd, l.localEnd, l.pos = l.globalEnd[:1], l.localEnd[:1], l.pos[:1]
		for range batch - 1 {
			k, err := ops.Affine(k0, 1, 0)
			if err != nil {
				return err
			}
			v, err := ops.Affine(v0, 1, 0)
			if err != nil {
				return err
			}
			l.k, l.v = append(l.k, k), append(l.v, v)
			l.globalEnd, l.localEnd, l.pos = append(l.globalEnd, g), append(l.localEnd, lo), append(l.pos, slices.Clone(p))
		}
	}
	return nil
}

// ropeAt is the RoPE cos / sin (1, F·h·w, 1, Dh) of F frames from frame f0
// on an h x w grid (causal_rope_apply: temporal positions start_frame..).
func (c *WanKVCache) ropeAt(m *WanTransformer, f0, F, h, w int) (*tensor.Tensor, *tensor.Tensor, error) {
	key := [4]int{f0, F, h, w}
	if t, ok := c.rope[key]; ok {
		return t[0], t[1], nil
	}
	S := F * h * w
	ids := make([]float32, 0, 3*S)
	for i := range F {
		for j := range h {
			for k := range w {
				ids = append(ids, float32(f0+i), float32(j), float32(k))
			}
		}
	}
	cos, sin, err := fluxRoPETables(m.Cfg.ropeAxes(), 10000, m.Cfg.HeadDim, ids, S, c.dev)
	if err != nil {
		return nil, nil, err
	}
	if len(c.rope) > 64 {
		clear(c.rope)
	}
	c.rope[key] = [2]*tensor.Tensor{cos, sin}
	return cos, sin, nil
}

// write puts src (1, T, H, Dh) at tokens [at, at + T) of ring (1, H, Cap, Dh).
func kvWrite(ring, src *tensor.Tensor, at int) error {
	p, err := src.Permute(0, 2, 1, 3)
	if err != nil {
		return err
	}
	return ops.KVRingWrite(ring, p, at)
}

// tokenMeans is the mean over tokens of each of n frames of fsl tokens in x
// (1, H, ≥ n·fsl, Dh) from token 0, as n vectors of H·Dh on the host.
func tokenMeans(x *tensor.Tensor, n, fsl int) ([][]float64, error) {
	H, Dh := x.Dim(1), x.Dim(3)
	r, err := narrowContig(x, 2, 0, n*fsl)
	if err != nil {
		return nil, err
	}
	if r, err = r.Reshape(H, n, fsl, Dh); err != nil {
		return nil, err
	}
	if r, err = ops.Mean(r, ops.ReduceOptions{Axes: []int{2}}); err != nil {
		return nil, err
	}
	if r, err = r.To(device.CPU()); err != nil {
		return nil, err
	}
	if r, err = r.Contiguous(); err != nil {
		return nil, err
	}
	d := tensor.MustSlice[float32](r) // (H, n, Dh)
	out := make([][]float64, n)
	for s := range n {
		out[s] = make([]float64, 0, H*Dh)
		for h := range H {
			for e := range Dh {
				out[s] = append(out[s], float64(d[(h*n+s)*Dh+e]))
			}
		}
	}
	return out, nil
}

// cosSim is torch.cosine_similarity of two vectors (eps 1e-8).
func cosSim(a, b []float64) float64 {
	var ab, aa, bb float64
	for i := range a {
		ab += a[i] * b[i]
		aa += a[i] * a[i]
		bb += b[i] * b[i]
	}
	return ab / math.Sqrt(math.Max(aa*bb, 1e-16))
}

// realign re-rotates element i's cached keys after the caller rewound the
// RoPE position to newPos (_realign_kv_positions): the sink frames stay, the
// other filled slots move by one common offset so the newest lands at
// newPos − 1.
func (c *WanKVCache) realign(m *WanTransformer, l *wanKVLayer, i, newPos int) error {
	var movable []int
	top := math.MinInt
	for s, p := range l.pos[i] {
		if p != wanKVEmpty && !(p >= 0 && p < c.Sinks) {
			movable = append(movable, s)
			top = max(top, p)
		}
	}
	if len(movable) == 0 {
		return nil
	}
	delta := newPos - 1 - top
	if delta == 0 {
		return nil
	}
	cos, sin, err := fluxRoPETables(m.Cfg.ropeAxes(), 10000, m.Cfg.HeadDim, []float32{float32(delta), 0, 0}, 1, c.dev)
	if err != nil {
		return err
	}
	fsl := c.FrameTokens
	for _, s := range movable {
		k, err := narrowContig(l.k[i], 2, s*fsl, fsl) // (1, H, fsl, Dh)
		if err != nil {
			return err
		}
		if k, err = permuteContig(k, 0, 2, 1, 3); err != nil {
			return err
		}
		if k, err = applyFluxRoPE(k, cos, sin); err != nil {
			return err
		}
		if err := kvWrite(l.k[i], k, s*fsl); err != nil {
			return err
		}
		l.pos[i][s] += delta
		c.Realigned++
	}
	return nil
}

// store is CausalWanSelfAttention's cache update for batch element i of
// layer li: new keys k (after RoPE) and values v (1, T, H, Dh) of the frames
// from token start; it returns how many cached tokens the queries attend to.
func (c *WanKVCache) store(m *WanTransformer, li, i int, k, v *tensor.Tensor, start, cacheBatch int) (int, error) {
	l := c.layers[li]
	fsl, capT := c.FrameTokens, c.Slots*c.FrameTokens
	n := k.Dim(1)
	end := start + n
	sinkT := c.Sinks * fsl
	frames, newPos := n/fsl, start/fsl
	// A rewound position (t_refresh): realign the cached keys.
	top, filled := math.MinInt, false
	for _, p := range l.pos[i] {
		if p != wanKVEmpty {
			filled = true
			top = max(top, p)
		}
	}
	if filled && top-(newPos+frames-1) > 2*c.Slots {
		if err := c.realign(m, l, i, newPos); err != nil {
			return 0, err
		}
	}
	// Adaptive sink: a new frame unlike every sink frame replaces the least
	// similar one next.
	if sinkT > 0 && c.AdaptSink > -1 && n <= fsl {
		c.SinkChecks++
		ks, err := tokenMeans(l.k[i], c.Sinks, fsl)
		if err != nil {
			return 0, err
		}
		vs, err := tokenMeans(l.v[i], c.Sinks, fsl)
		if err != nil {
			return 0, err
		}
		kp, err := permuteContig(k, 0, 2, 1, 3)
		if err != nil {
			return 0, err
		}
		vp, err := permuteContig(v, 0, 2, 1, 3)
		if err != nil {
			return 0, err
		}
		kn, err := tokenMeans(kp, 1, fsl)
		if err != nil {
			return 0, err
		}
		vn, err := tokenMeans(vp, 1, fsl)
		if err != nil {
			return 0, err
		}
		best, bi := math.Inf(1), 0
		for s := range c.Sinks {
			a := (cosSim(ks[s], kn[0]) + cosSim(vs[s], vn[0])) / 2
			if a < best {
				best, bi = a, s
			}
		}
		if best < c.AdaptSink {
			l.evict[i] = slices.Insert(l.evict[i], 0, (bi+1)*fsl)
			c.SinkRefreshes++
		}
	}
	var local, at int
	if end > capT || l.localEnd[i] >= capT {
		l.globalEnd[i] = start
		l.localEnd[i] = capT
		if len(l.evict[i]) == 0 {
			return 0, fmt.Errorf("wan kv cache: nothing to evict (%d slots, %d sinks)", c.Slots, c.Sinks)
		}
		target := l.evict[i][0]
		if cacheBatch == 1 && l.currentStep > 1 {
			l.currentStep--
		} else {
			e := l.evict[i][0]
			l.evict[i] = l.evict[i][1:]
			if e > sinkT {
				l.evict[i] = append(l.evict[i], e)
			}
			l.currentStep = c.TotalSteps
		}
		at, local = target-n, capT
	} else {
		local = l.localEnd[i] + end - l.globalEnd[i]
		rolling := end + n
		if rolling > sinkT && rolling <= capT && (len(l.evict[i]) == 0 || l.evict[i][len(l.evict[i])-1] != rolling) {
			l.evict[i] = append(l.evict[i], rolling)
		}
		at = local - n
	}
	if at < 0 || at+n > capT {
		return 0, fmt.Errorf("wan kv cache: write at token %d of %d", at, capT)
	}
	if err := kvWrite(l.k[i], k, at); err != nil {
		return 0, err
	}
	if err := kvWrite(l.v[i], v, at); err != nil {
		return 0, err
	}
	for f := range frames {
		if s := at/fsl + f; s < c.Slots {
			l.pos[i][s] = newPos + f
		}
	}
	l.globalEnd[i], l.localEnd[i] = end, local
	return local, nil
}

// cachedSelfAttn is the causal self-attention of block li: each batch
// element's new keys and values go into its cache, then its queries attend
// to the cache (new frames included, no mask).
func (m *WanTransformer) cachedSelfAttn(a *wanAttention, x *tensor.Tensor, c *WanKVCache, li int, starts []int, F, h, w int) (*tensor.Tensor, error) {
	H, Dh := m.Cfg.NumHeads, m.Cfg.HeadDim
	B := x.Dim(0)
	q, err := wanProject(a.Q, a.NormQ, x, H, Dh)
	if err != nil {
		return nil, err
	}
	k, err := wanProject(a.K, a.NormK, x, H, Dh)
	if err != nil {
		return nil, err
	}
	v, err := wanProject(a.V, nil, x, H, Dh)
	if err != nil {
		return nil, err
	}
	l := c.layers[li]
	if l.evict == nil {
		l.evict = [][]int{{}}
	}
	if len(l.evict) < B {
		e0 := l.evict[0]
		l.evict = make([][]int, B)
		for i := range l.evict {
			l.evict[i] = slices.Clone(e0)
		}
	}
	outs := make([]*tensor.Tensor, B)
	for i := range B {
		pick := func(t *tensor.Tensor) (*tensor.Tensor, error) {
			if B == 1 {
				return t, nil
			}
			return narrowContig(t, 0, i, 1)
		}
		qi, err := pick(q)
		if err != nil {
			return nil, err
		}
		ki, err := pick(k)
		if err != nil {
			return nil, err
		}
		vi, err := pick(v)
		if err != nil {
			return nil, err
		}
		cos, sin, err := c.ropeAt(m, starts[i]/c.FrameTokens, F, h, w)
		if err != nil {
			return nil, err
		}
		if qi, err = applyFluxRoPE(qi, cos, sin); err != nil {
			return nil, err
		}
		if ki, err = applyFluxRoPE(ki, cos, sin); err != nil {
			return nil, err
		}
		if vi, err = vi.Contiguous(); err != nil {
			return nil, err
		}
		n, err := c.store(m, li, i, ki, vi, starts[i], B)
		if err != nil {
			return nil, err
		}
		kc, err := narrowContig(l.k[i], 2, 0, n)
		if err != nil {
			return nil, err
		}
		vc, err := narrowContig(l.v[i], 2, 0, n)
		if err != nil {
			return nil, err
		}
		if kc, err = kc.Permute(0, 2, 1, 3); err != nil {
			return nil, err
		}
		if vc, err = vc.Permute(0, 2, 1, 3); err != nil {
			return nil, err
		}
		if outs[i], err = attendRotated(qi, kc, vc, a.Q.Mixed16); err != nil {
			return nil, err
		}
	}
	o := outs[0]
	if B > 1 {
		if o, err = ops.Concat(outs, 0); err != nil {
			return nil, err
		}
	}
	return a.Out.Forward(o)
}

// WanCrossKV holds every block's cross-attention keys and values for one
// prompt (the crossattn_cache): computed once, reused every chunk.
type WanCrossKV struct {
	k, v [][]*tensor.Tensor // per block, per batch size − 1: (B, H, L, Dh)
}

// NewCrossKV projects text states (1, L, text_dim) — UMT5 states,
// zero-padded to the model's text length — through the text embedding and
// each block's cross-attention key / value layers.
func (m *WanTransformer) NewCrossKV(text *tensor.Tensor) (*WanCrossKV, error) {
	if text.Rank() != 3 || text.Dim(0) != 1 || text.Dim(2) != m.Cfg.TextDim {
		return nil, fmt.Errorf("wan: text %v, want (1, L, %d)", text.Shape(), m.Cfg.TextDim)
	}
	ctx, err := m.TextL1.Forward(text)
	if err != nil {
		return nil, err
	}
	if ctx, err = ops.Gelu(ctx); err != nil {
		return nil, err
	}
	if ctx, err = m.TextL2.Forward(ctx); err != nil {
		return nil, err
	}
	H, Dh := m.Cfg.NumHeads, m.Cfg.HeadDim
	c := &WanCrossKV{k: make([][]*tensor.Tensor, m.Cfg.NumLayers), v: make([][]*tensor.Tensor, m.Cfg.NumLayers)}
	err = m.eachBlock(func(i int, b *wanDiTBlock) error {
		k, err := wanProject(b.Attn2.K, b.Attn2.NormK, ctx, H, Dh)
		if err != nil {
			return err
		}
		if k, err = permuteContig(k, 0, 2, 1, 3); err != nil {
			return err
		}
		v, err := wanProject(b.Attn2.V, nil, ctx, H, Dh)
		if err != nil {
			return err
		}
		if v, err = permuteContig(v, 0, 2, 1, 3); err != nil {
			return err
		}
		c.k[i], c.v[i] = []*tensor.Tensor{k}, []*tensor.Tensor{v}
		return nil
	})
	return c, err
}

// at returns block i's keys and values for batch size B.
func (c *WanCrossKV) at(i, B int) (*tensor.Tensor, *tensor.Tensor, error) {
	for len(c.k[i]) < B {
		n := len(c.k[i]) + 1
		ks := make([]*tensor.Tensor, n)
		vs := make([]*tensor.Tensor, n)
		for j := range n {
			ks[j], vs[j] = c.k[i][0], c.v[i][0]
		}
		k, err := ops.Concat(ks, 0)
		if err != nil {
			return nil, nil, err
		}
		v, err := ops.Concat(vs, 0)
		if err != nil {
			return nil, nil, err
		}
		c.k[i], c.v[i] = append(c.k[i], k), append(c.v[i], v)
	}
	return c.k[i][B-1], c.v[i][B-1], nil
}

// cachedCrossAttn is crossAttn with the keys and values from c.
func (m *WanTransformer) cachedCrossAttn(a *wanAttention, x *tensor.Tensor, c *WanCrossKV, li int) (*tensor.Tensor, error) {
	H, Dh := m.Cfg.NumHeads, m.Cfg.HeadDim
	B, S := x.Dim(0), x.Dim(1)
	k, v, err := c.at(li, B)
	if err != nil {
		return nil, err
	}
	q, err := wanProject(a.Q, a.NormQ, x, H, Dh)
	if err != nil {
		return nil, err
	}
	if q, err = permuteContig(q, 0, 2, 1, 3); err != nil {
		return nil, err
	}
	o, err := nn.SDPA(q, k, v, nil)
	if err != nil {
		return nil, err
	}
	if o, err = permuteContig(o, 0, 2, 1, 3); err != nil {
		return nil, err
	}
	if o, err = o.Reshape(B, S, H*Dh); err != nil {
		return nil, err
	}
	return a.Out.Forward(o)
}

// wanTimestepEmbedding64 is the Wan repo's sinusoidal_embedding_1d: [cos |
// sin] of t · 10000^(−i/half) in float64, rounded to F32.
func wanTimestepEmbedding64(ts []float32, dim int, dev device.Device) (*tensor.Tensor, error) {
	half := dim / 2
	out := make([]float32, len(ts)*dim)
	for b, t := range ts {
		for i := range half {
			a := float64(t) * math.Pow(10000, -float64(i)/float64(half))
			out[b*dim+i] = float32(math.Cos(a))
			out[b*dim+half+i] = float32(math.Sin(a))
		}
	}
	return tensor.New(out, []int{len(ts), dim}, dev)
}

// ForwardCached is CausalWanModel._forward_inference: the flow velocity (B,
// out_channels, F, H, W) of latents (B, in_channels, F, H, W) — B stream
// slots, F new latent frames each — at timesteps (one per batch element, on
// the 0..1000 scale), with the prompt's cross-attention cache and the KV
// cache, batch element b's frames starting at token starts[b] (frame
// starts[b] / FrameTokens for RoPE). The cache must hold B elements.
func (m *WanTransformer) ForwardCached(latents *tensor.Tensor, timesteps []float32, cross *WanCrossKV, c *WanKVCache, starts []int) (*tensor.Tensor, error) {
	if latents.Rank() != 5 || latents.Dim(1) != m.Cfg.InChannels {
		return nil, fmt.Errorf("wan: latents %v, want (B, %d, F, H, W)", latents.Shape(), m.Cfg.InChannels)
	}
	B, F := latents.Dim(0), latents.Dim(2)
	if len(timesteps) != B || len(starts) != B || c.Batch() != B {
		return nil, fmt.Errorf("wan: %d timesteps, %d starts and a cache of %d for a batch of %d", len(timesteps), len(starts), c.Batch(), B)
	}
	return m.forwardCachedWith(latents, timesteps, cross, c.FrameTokens,
		func(i int, a *wanAttention, n *tensor.Tensor, h, w int) (*tensor.Tensor, error) {
			return m.cachedSelfAttn(a, n, c, i, starts, F, h, w)
		})
}

// forwardCachedWith is the cached forward with the self-attention given:
// one timestep per batch element, every token of an element modulated by
// it, cross-attention from cross; frameTokens is the cache's.
func (m *WanTransformer) forwardCachedWith(latents *tensor.Tensor, timesteps []float32, cross *WanCrossKV, frameTokens int,
	self func(i int, a *wanAttention, n *tensor.Tensor, h, w int) (*tensor.Tensor, error)) (*tensor.Tensor, error) {
	cfg := m.Cfg
	if latents.Rank() != 5 || latents.Dim(1) != cfg.InChannels {
		return nil, fmt.Errorf("wan: latents %v, want (B, %d, F, H, W)", latents.Shape(), cfg.InChannels)
	}
	B, F := latents.Dim(0), latents.Dim(2)
	if len(timesteps) != B {
		return nil, fmt.Errorf("wan: %d timesteps for a batch of %d", len(timesteps), B)
	}
	dev := latents.Device()
	D := cfg.inner()
	x, h, w, err := m.patchify(latents)
	if err != nil {
		return nil, err
	}
	if h*w != frameTokens {
		return nil, fmt.Errorf("wan: %d x %d tokens a frame, the cache has %d", h, w, frameTokens)
	}
	if x, err = m.PatchEmbed.Forward(x); err != nil {
		return nil, err
	}
	p, err := wanTimestepEmbedding64(timesteps, cfg.FreqDim, dev)
	if err != nil {
		return nil, err
	}
	temb, err := mlpSiLU(m.TimeL1, m.TimeL2, p) // (B, D)
	if err != nil {
		return nil, err
	}
	act, err := ops.SiLU(temb)
	if err != nil {
		return nil, err
	}
	tproj, err := m.TimeProj.Forward(act)
	if err != nil {
		return nil, err
	}
	if tproj, err = tproj.Reshape(B, 6, D); err != nil {
		return nil, err
	}
	err = m.eachBlock(func(i int, b *wanDiTBlock) error {
		var err error
		x, err = m.blockWith(b, x, tproj,
			func(n *tensor.Tensor) (*tensor.Tensor, error) {
				return self(i, &b.Attn1, n, h, w)
			},
			func(n *tensor.Tensor) (*tensor.Tensor, error) { return m.cachedCrossAttn(&b.Attn2, n, cross, i) })
		if err != nil {
			return fmt.Errorf("wan causal block %d: %w", i, err)
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	te, err := temb.Reshape(B, 1, D)
	if err != nil {
		return nil, err
	}
	so, err := wanChunks(m.OutTable, te, 2)
	if err != nil {
		return nil, err
	}
	if x, err = m.modNorm(x, so[0], so[1]); err != nil {
		return nil, err
	}
	if x, err = m.ProjOut.Forward(x); err != nil {
		return nil, err
	}
	return m.unpatchify(x, F, h, w)
}
