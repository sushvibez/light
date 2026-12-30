package models

import (
	"fmt"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// Bounded, sink-anchored KV cache of Matrix-Game 4.0's causal Wan
// (matrix_game/inference/wan/modules/causal_model.py, CausalWanSelfAttention
// with local_attn_size W and sink_size S): the first S latent frames
// (positions 0..S−1) stay as sinks, the rest of the W frames is a window
// of the most recent ones (the oldest evicted when a new position comes),
// and every query frame attends to the sinks plus the window, itself
// included, without a mask. Rewriting a position already cached (a later
// denoising step of the same frame, or its clean re-run) overwrites it.
//
// The sinks' RoPE follows a policy (sink_policy.py): "absolute" keeps the
// position they were written at; "fixed" rotates their keys to p − W and
// "future" to p + 11 (WanSinkFutureOffset) once the query position p
// passes W, from the keys kept without RoPE. The window frames keep their
// absolute positions.

// WanSinkFutureOffset is sink_policy.FUTURE_SINK_OFFSET.
const WanSinkFutureOffset = 11

// WanWindowCache is the cache of one stream, every block's.
type WanWindowCache struct {
	FrameTokens int    // tokens per latent frame
	Window      int    // local_attn_size: frames attended to, sinks included
	Sinks       int    // sink_size
	SinkRoPE    string // "absolute", "fixed" or "future"

	H, Dh  int
	dev    device.Device
	layers []*wanWinLayer
	rope   map[[4]int][2]*tensor.Tensor
}

type wanWinLayer struct {
	k, v    *tensor.Tensor // (1, H, Window·FrameTokens, Dh): slot s at tokens s·FrameTokens
	sinkRaw *tensor.Tensor // (1, S·FrameTokens, H, Dh): the sinks' keys before RoPE
	pos     []int          // per slot: the frame position (wanKVEmpty: unused)
	sinkAt  int            // the position the sinks' keys in k are rotated to
}

// NewWindowCache allocates an empty cache for this model.
func (m *WanTransformer) NewWindowCache(frameTokens, window, sinks int, sinkRoPE string, dev device.Device) (*WanWindowCache, error) {
	if frameTokens < 1 || window < 2 || sinks < 0 || sinks >= window {
		return nil, fmt.Errorf("wan window cache: %d tokens a frame, window %d, %d sinks", frameTokens, window, sinks)
	}
	switch sinkRoPE {
	case "absolute", "fixed", "future":
	default:
		return nil, fmt.Errorf("wan window cache: sink RoPE %q (absolute, fixed, future)", sinkRoPE)
	}
	c := &WanWindowCache{FrameTokens: frameTokens, Window: window, Sinks: sinks, SinkRoPE: sinkRoPE,
		H: m.Cfg.NumHeads, Dh: m.Cfg.HeadDim, dev: dev, rope: map[[4]int][2]*tensor.Tensor{}}
	for range m.Cfg.NumLayers {
		k, err := tensor.Zeros(dtype.F32, []int{1, c.H, window * frameTokens, c.Dh}, dev)
		if err != nil {
			return nil, err
		}
		v, err := tensor.Zeros(dtype.F32, []int{1, c.H, window * frameTokens, c.Dh}, dev)
		if err != nil {
			return nil, err
		}
		pos := make([]int, window)
		for i := range pos {
			pos[i] = wanKVEmpty
		}
		c.layers = append(c.layers, &wanWinLayer{k: k, v: v, pos: pos})
	}
	return c, nil
}

// SinkPosition is the position the sinks' keys take for a query frame at
// position p (rotated_sink_position; p itself when it keeps them).
func (c *WanWindowCache) SinkPosition(p int) (int, bool) {
	if c.SinkRoPE == "absolute" || p <= c.Window {
		return 0, false
	}
	if c.SinkRoPE == "fixed" {
		return p - c.Window, true
	}
	return p + WanSinkFutureOffset, true
}

// ropeAt is the RoPE cos / sin (1, F·h·w, 1, Dh) of F frames from frame f0.
func (c *WanWindowCache) ropeAt(m *WanTransformer, f0, F, h, w int) (*tensor.Tensor, *tensor.Tensor, error) {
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

// slotFor is the slot frame position p goes to: its sink slot, the slot
// already holding p, a free one, or the oldest window frame's.
func (c *WanWindowCache) slotFor(l *wanWinLayer, p int) int {
	if p < c.Sinks {
		return p
	}
	free, oldest := -1, -1
	for s := c.Sinks; s < c.Window; s++ {
		switch {
		case l.pos[s] == p:
			return s
		case l.pos[s] == wanKVEmpty:
			if free < 0 {
				free = s
			}
		case oldest < 0 || l.pos[s] < l.pos[oldest]:
			oldest = s
		}
	}
	if free >= 0 {
		return free
	}
	return oldest
}

// windowSelfAttn is block li's self-attention for F frames at positions
// p0.. of the single stream x (1, F·h·w, D).
func (m *WanTransformer) windowSelfAttn(a *wanAttention, x *tensor.Tensor, c *WanWindowCache, li, p0, F, h, w int) (*tensor.Tensor, error) {
	H, Dh := m.Cfg.NumHeads, m.Cfg.HeadDim
	fsl := c.FrameTokens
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
	if v, err = v.Contiguous(); err != nil {
		return nil, err
	}
	cos, sin, err := c.ropeAt(m, p0, F, h, w)
	if err != nil {
		return nil, err
	}
	if q, err = applyFluxRoPE(q, cos, sin); err != nil {
		return nil, err
	}
	kr, err := applyFluxRoPE(k, cos, sin)
	if err != nil {
		return nil, err
	}
	l := c.layers[li]
	for f := range F {
		p := p0 + f
		s := c.slotFor(l, p)
		kf, err := narrowContig(kr, 1, f*fsl, fsl)
		if err != nil {
			return nil, err
		}
		vf, err := narrowContig(v, 1, f*fsl, fsl)
		if err != nil {
			return nil, err
		}
		if err := kvWrite(l.k, kf, s*fsl); err != nil {
			return nil, err
		}
		if err := kvWrite(l.v, vf, s*fsl); err != nil {
			return nil, err
		}
		l.pos[s] = p
		if s < c.Sinks {
			// The raw keys of the sink (k_sink_raw), for its later rotations.
			raw, err := narrowContig(k, 1, f*fsl, fsl)
			if err != nil {
				return nil, err
			}
			if l.sinkRaw == nil {
				if l.sinkRaw, err = tensor.Zeros(dtype.F32, []int{1, c.Sinks * fsl, H, Dh}, c.dev); err != nil {
					return nil, err
				}
			}
			if l.sinkRaw, err = writeTokens(l.sinkRaw, raw, s*fsl); err != nil {
				return nil, err
			}
			l.sinkAt = 0
		}
	}
	if c.Sinks > 0 && l.sinkRaw != nil {
		target, moved := c.SinkPosition(p0)
		if !moved {
			target = 0
		}
		if target != l.sinkAt {
			scos, ssin, err := c.ropeAt(m, target, c.Sinks, h, w)
			if err != nil {
				return nil, err
			}
			ks, err := applyFluxRoPE(l.sinkRaw, scos, ssin)
			if err != nil {
				return nil, err
			}
			if err := kvWrite(l.k, ks, 0); err != nil {
				return nil, err
			}
			l.sinkAt = target
		}
	}
	used := 0
	for s, p := range l.pos {
		if p != wanKVEmpty {
			used = s + 1
		}
	}
	kc, err := narrowContig(l.k, 2, 0, used*fsl)
	if err != nil {
		return nil, err
	}
	vc, err := narrowContig(l.v, 2, 0, used*fsl)
	if err != nil {
		return nil, err
	}
	if kc, err = kc.Permute(0, 2, 1, 3); err != nil {
		return nil, err
	}
	if vc, err = vc.Permute(0, 2, 1, 3); err != nil {
		return nil, err
	}
	o, err := attendRotated(q, kc, vc, a.Q.Mixed16)
	if err != nil {
		return nil, err
	}
	return a.Out.Forward(o)
}

// writeTokens returns dst (1, T, H, Dh) with src (1, n, H, Dh) at token at.
func writeTokens(dst, src *tensor.Tensor, at int) (*tensor.Tensor, error) {
	T := dst.Dim(1)
	n := src.Dim(1)
	if at == 0 && n == T {
		return src.Contiguous()
	}
	var parts []*tensor.Tensor
	if at > 0 {
		a, err := narrowContig(dst, 1, 0, at)
		if err != nil {
			return nil, err
		}
		parts = append(parts, a)
	}
	parts = append(parts, src)
	if at+n < T {
		b, err := narrowContig(dst, 1, at+n, T-at-n)
		if err != nil {
			return nil, err
		}
		parts = append(parts, b)
	}
	return ops.Concat(parts, 1)
}

// ForwardWindow is CausalWanModel._forward_inference with the bounded
// sink cache: the flow velocity (1, out_channels, F, H, W) of latents (1,
// in_channels, F, H, W) — F new latent frames at positions p0.. — at
// timestep t (0..1000), with the prompt's cross-attention cache.
func (m *WanTransformer) ForwardWindow(latents *tensor.Tensor, t float32, cross *WanCrossKV, c *WanWindowCache, p0 int) (*tensor.Tensor, error) {
	if latents.Rank() != 5 || latents.Dim(0) != 1 {
		return nil, fmt.Errorf("wan: latents %v, want (1, C, F, H, W)", latents.Shape())
	}
	if p0 < 0 {
		return nil, fmt.Errorf("wan: frame position %d", p0)
	}
	F := latents.Dim(2)
	return m.forwardCachedWith(latents, []float32{t}, cross, c.FrameTokens,
		func(i int, a *wanAttention, n *tensor.Tensor, h, w int) (*tensor.Tensor, error) {
			return m.windowSelfAttn(a, n, c, i, p0, F, h, w)
		})
}
