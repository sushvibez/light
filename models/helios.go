package models

import (
	"fmt"
	"math"
	"slices"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// Helios (diffusers' HeliosTransformer3DModel): Wan2.1's DiT generating a
// chunk of latent frames after a memory of earlier ones. The memory is three
// windows of clean latents, patched more coarsely the older they are
// (patch_short 1x, patch_mid 2x, patch_long 4x the patch in time, height and
// width); their tokens go before the chunk's, take part in self-attention and
// the feed-forward, are modulated for timestep 0 and skip cross-attention.
// The rest is WanTransformer's: weights, loading, streaming and kernels.

// HeliosHistory is the memory and the frame positions of one forward: each
// window (B, C, frames, H, W) with its RoPE frame indices, and the indices of
// the noisy frames. Mid and Long may be nil.
type HeliosHistory struct {
	Short, Mid, Long          *tensor.Tensor
	ShortIdx, MidIdx, LongIdx []int
	Idx                       []int
}

// heliosDefaults checks the history fields of a config (no-op for Wan).
func heliosDefaults(cfg *WanConfig) error {
	if !cfg.HistoryPatches {
		return nil
	}
	if cfg.AmplifyHistory || !cfg.GuidanceCrossAttn || !cfg.ZeroHistoryTime {
		return fmt.Errorf("helios: only guidance_cross_attn and zero_history_timestep without is_amplify_history (the released models) are supported")
	}
	sum := 0
	for _, d := range cfg.RopeDim {
		sum += d
	}
	if len(cfg.RopeDim) > 0 && (len(cfg.RopeDim) != 3 || sum != cfg.HeadDim) {
		return fmt.Errorf("helios: rope_dim %v for a head dim of %d", cfg.RopeDim, cfg.HeadDim)
	}
	return nil
}

// padLast repeats x's last slice along dim up to a multiple of k.
func padLast(x *tensor.Tensor, dim, k int) (*tensor.Tensor, error) {
	n := x.Dim(dim)
	if n%k == 0 {
		return x, nil
	}
	last, err := narrowContig(x, dim, n-1, 1)
	if err != nil {
		return nil, err
	}
	parts := []*tensor.Tensor{x}
	for range k - n%k {
		parts = append(parts, last)
	}
	return ops.Concat(parts, dim)
}

// historyTokens cuts latents (B, C, F, H, W), padded by replication, into
// patches of k times the patch size and returns them as tokens (B, f·h·w,
// C·k·(k·ph)·(k·pw)) in Conv3d weight order.
func (m *WanTransformer) historyTokens(x *tensor.Tensor, k int) (*tensor.Tensor, error) {
	ph, pw := m.Cfg.PatchSize[1]*k, m.Cfg.PatchSize[2]*k
	var err error
	for d, n := range []int{k, ph, pw} {
		if x, err = padLast(x, 2+d, n); err != nil {
			return nil, err
		}
	}
	B, C, F, H, W := x.Dim(0), x.Dim(1), x.Dim(2), x.Dim(3), x.Dim(4)
	f, h, w := F/k, H/ph, W/pw
	parts := make([]*tensor.Tensor, B)
	for b := range B {
		e, err := narrowContig(x, 0, b, 1)
		if err != nil {
			return nil, err
		}
		if e, err = e.Reshape(C, F, h, ph, w, pw); err != nil {
			return nil, err
		}
		if e, err = permuteContig(e, 1, 2, 4, 0, 3, 5); err != nil { // (F, h, w, C, ph, pw)
			return nil, err
		}
		if k > 1 { // gather each patch's k frames inside its channels
			if e, err = e.Reshape(f, k, h*w, C, ph*pw); err != nil {
				return nil, err
			}
			if e, err = permuteContig(e, 0, 2, 3, 1, 4); err != nil {
				return nil, err
			}
		}
		if parts[b], err = e.Reshape(1, f*h*w, C*k*ph*pw); err != nil {
			return nil, err
		}
	}
	if B == 1 {
		return parts[0], nil
	}
	return ops.Concat(parts, 0)
}

// heliosGrid is one window's token grid before pooling: its frame positions,
// h x w cells, and the pooling factor (the tables of a coarse patch are the
// means of the k x k x k cells it covers).
type heliosGrid struct {
	idx     []int
	h, w, k int
}

// heliosRope is the RoPE cos / sin (1, S, 1, Dh) of the windows in order. A
// channel turns with one axis only, so the mean over a patch is the mean over
// that axis' positions (the grid padded by repeating its last one).
func (m *WanTransformer) heliosRope(grids []heliosGrid, dev device.Device) (*tensor.Tensor, *tensor.Tensor, error) {
	key := fmt.Sprint(grids, dev)
	if r, ok := m.histRope[key]; ok {
		return r[0], r[1], nil
	}
	Dh, axes := m.Cfg.HeadDim, m.Cfg.ropeAxes()
	var cs, sn []float32
	for _, g := range grids {
		pos := [3][]int{g.idx, seqFrom(0, g.h), seqFrom(0, g.w)}
		var tc, ts [3][][]float32 // per axis and pooled position: that axis' channels
		for a, d := range axes {
			n := (len(pos[a]) + g.k - 1) / g.k
			for i := range n {
				c, s := make([]float32, d), make([]float32, d)
				for j := range d / 2 {
					f := 1 / math.Pow(10000, float64(2*j)/float64(d))
					var sc, ss float64
					for e := range g.k {
						p := float64(pos[a][min(i*g.k+e, len(pos[a])-1)])
						sc += math.Cos(p * f)
						ss += math.Sin(p * f)
					}
					c[2*j], s[2*j] = float32(sc/float64(g.k)), float32(ss/float64(g.k))
					c[2*j+1], s[2*j+1] = c[2*j], s[2*j]
				}
				tc[a], ts[a] = append(tc[a], c), append(ts[a], s)
			}
		}
		for t := range tc[0] {
			for y := range tc[1] {
				for x := range tc[2] {
					cs = append(append(append(cs, tc[0][t]...), tc[1][y]...), tc[2][x]...)
					sn = append(append(append(sn, ts[0][t]...), ts[1][y]...), ts[2][x]...)
				}
			}
		}
	}
	S := len(cs) / Dh
	c, err := tensor.New(cs, []int{1, S, 1, Dh}, dev)
	if err != nil {
		return nil, nil, err
	}
	s, err := tensor.New(sn, []int{1, S, 1, Dh}, dev)
	if err != nil {
		return nil, nil, err
	}
	if m.histRope == nil || len(m.histRope) >= 8 { // the pyramid's stages, and room for another size
		m.histRope = map[string][2]*tensor.Tensor{}
	}
	m.histRope[key] = [2]*tensor.Tensor{c, s}
	return c, s, nil
}

// ForwardHistory predicts the velocity (B, C, F, h, w) of noisy latents
// after the memory hist, at one timestep for all or one per batch element,
// given text states (B, L, text_dim). The noisy latents may be smaller than
// the memory (Helios' pyramid runs its early stages at a lower resolution).
func (m *WanTransformer) ForwardHistory(latents *tensor.Tensor, timesteps []float32, text *tensor.Tensor, hist HeliosHistory) (*tensor.Tensor, error) {
	cfg := m.Cfg
	if m.PatchShort == nil {
		return nil, fmt.Errorf("helios: this transformer has no history patches")
	}
	if latents.Rank() != 5 || latents.Dim(1) != cfg.InChannels {
		return nil, fmt.Errorf("helios: latents %v, want (B, %d, F, H, W)", latents.Shape(), cfg.InChannels)
	}
	B, F := latents.Dim(0), latents.Dim(2)
	if text.Rank() != 3 || text.Dim(0) != B || text.Dim(2) != cfg.TextDim {
		return nil, fmt.Errorf("helios: text %v, want (%d, L, %d)", text.Shape(), B, cfg.TextDim)
	}
	if len(timesteps) == 1 {
		timesteps = slices.Repeat(timesteps, B)
	}
	if len(timesteps) != B || len(hist.Idx) != F {
		return nil, fmt.Errorf("helios: %d timesteps and %d frame indices for a batch of %d with %d frames", len(timesteps), len(hist.Idx), B, F)
	}
	if hist.Short == nil {
		return nil, fmt.Errorf("helios: the short history is missing")
	}
	dev := latents.Device()
	ph, pw := cfg.PatchSize[1], cfg.PatchSize[2]
	if hist.Short.Dim(3)%ph != 0 || hist.Short.Dim(4)%pw != 0 {
		return nil, fmt.Errorf("helios: history %v not divisible by the patch %d x %d", hist.Short.Shape(), ph, pw)
	}
	H1, W1 := hist.Short.Dim(3)/ph, hist.Short.Dim(4)/pw

	var o iop
	var grids []heliosGrid
	var toks []*tensor.Tensor
	for _, w := range []struct {
		x   *tensor.Tensor
		idx []int
		k   int
	}{{hist.Long, hist.LongIdx, 4}, {hist.Mid, hist.MidIdx, 2}, {hist.Short, hist.ShortIdx, 1}} {
		if w.x == nil {
			continue
		}
		if w.x.Rank() != 5 || w.x.Dim(0) != B || w.x.Dim(1) != cfg.InChannels || w.x.Dim(2) != len(w.idx) {
			return nil, fmt.Errorf("helios: history %v with %d frame indices for a batch of %d", w.x.Shape(), len(w.idx), B)
		}
		l := map[int]func(*tensor.Tensor) (*tensor.Tensor, error){1: m.PatchShort.Forward, 2: m.PatchMid.Forward, 4: m.PatchLong.Forward}[w.k]
		t := o.do(func() (*tensor.Tensor, error) { return m.historyTokens(w.x, w.k) })
		toks = append(toks, o.do(func() (*tensor.Tensor, error) { return l(t) }))
		grids = append(grids, heliosGrid{w.idx, H1, W1, w.k})
	}
	if o.err != nil {
		return nil, o.err
	}
	past, err := ops.Concat(toks, 1)
	if err != nil {
		return nil, err
	}
	x, h, w, err := m.patchify(latents)
	if err != nil {
		return nil, err
	}
	if x, err = m.PatchEmbed.Forward(x); err != nil {
		return nil, err
	}
	cos, sin, err := m.heliosRope(append(grids, heliosGrid{hist.Idx, h, w, 1}), dev)
	if err != nil {
		return nil, err
	}
	temb, tproj, err := m.timeStates(timesteps, dev)
	if err != nil {
		return nil, err
	}
	_, tproj0, err := m.timeStates(make([]float32, B), dev)
	if err != nil {
		return nil, err
	}
	ctx, err := m.textStates(text)
	if err != nil {
		return nil, err
	}
	if dt, ok := m.fusedDType(x); ok {
		x, err = m.heliosFused(dt, past, x, tproj0, tproj, temb, ctx, cos, sin)
	} else {
		x, err = m.heliosBlocks(past, x, tproj0, tproj, temb, ctx, cos, sin)
	}
	if err != nil {
		return nil, err
	}
	if x, err = m.ProjOut.Forward(x); err != nil {
		return nil, err
	}
	return m.unpatchify(x, F, h, w)
}

// heliosBlocks runs the blocks and the output norm op by op. The memory and
// the noisy tokens are kept apart: only self-attention sees them together.
func (m *WanTransformer) heliosBlocks(past, x, tproj0, tproj, temb, ctx, cos, sin *tensor.Tensor) (*tensor.Tensor, error) {
	P, S := past.Dim(1), x.Dim(1)
	// ff is the modulated feed-forward of one stream.
	ff := func(o *iop, b *wanDiTBlock, x *tensor.Tensor, c []*tensor.Tensor) *tensor.Tensor {
		n := o.do(func() (*tensor.Tensor, error) { return m.modNorm(x, c[3], c[4]) })
		n = o.lin(b.FF1, n)
		n = o.do(func() (*tensor.Tensor, error) { return ops.Gelu(n) })
		n = o.lin(b.FF2, n)
		return o.do(func() (*tensor.Tensor, error) { return gateAdd(x, c[5], n) })
	}
	err := m.eachBlock(func(i int, b *wanDiTBlock) error {
		c0, err := wanChunks(b.Table, tproj0, 6)
		if err != nil {
			return err
		}
		c, err := wanChunks(b.Table, tproj, 6)
		if err != nil {
			return err
		}
		var o iop
		n0 := o.do(func() (*tensor.Tensor, error) { return m.modNorm(past, c0[0], c0[1]) })
		n1 := o.do(func() (*tensor.Tensor, error) { return m.modNorm(x, c[0], c[1]) })
		n := o.do(func() (*tensor.Tensor, error) { return ops.Concat([]*tensor.Tensor{n0, n1}, 1) })
		a := o.do(func() (*tensor.Tensor, error) { return m.selfAttn(&b.Attn1, n, cos, sin) })
		a0 := o.do(func() (*tensor.Tensor, error) { return narrowContig(a, 1, 0, P) })
		a1 := o.do(func() (*tensor.Tensor, error) { return narrowContig(a, 1, P, S) })
		past = o.do(func() (*tensor.Tensor, error) { return gateAdd(past, c0[2], a0) })
		x = o.do(func() (*tensor.Tensor, error) { return gateAdd(x, c[2], a1) })
		n1 = x
		if b.Norm2W != nil {
			n1 = o.do(func() (*tensor.Tensor, error) { return ops.LayerNorm(x, b.Norm2W, b.Norm2B, m.Cfg.Eps) })
		}
		x = o.add(x, o.do(func() (*tensor.Tensor, error) { return m.crossAttn(&b.Attn2, n1, ctx) }))
		x = ff(&o, b, x, c)
		if i+1 < m.Cfg.NumLayers { // nothing reads the memory after the last block
			past = ff(&o, b, past, c0)
		}
		if o.err != nil {
			return fmt.Errorf("helios block %d: %w", i, o.err)
		}
		if WanBlockHook != nil {
			WanBlockHook(i, x)
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	te, err := temb.Reshape(temb.Dim(0), 1, temb.Dim(1))
	if err != nil {
		return nil, err
	}
	so, err := wanChunks(m.OutTable, te, 2)
	if err != nil {
		return nil, err
	}
	return m.modNorm(x, so[0], so[1])
}

// heliosFused is heliosBlocks on Wan's fused CUDA kernels (wan_fused.go).
func (m *WanTransformer) heliosFused(dt dtype.DType, past, x, tproj0, tproj, temb, ctx, cos, sin *tensor.Tensor) (*tensor.Tensor, error) {
	f := &wanFused{m: m, dt: dt, cos: cos, sin: sin}
	o := &f.o
	eps, N := m.Cfg.Eps, m.Cfg.NumLayers
	P, S := past.Dim(1), x.Dim(1)
	if dt != dtype.F32 {
		ctx = o.do(func() (*tensor.Tensor, error) { return ops.Cast(ctx, dt) })
	}
	mods := func(tp *tensor.Tensor) []ops.WanMod {
		out := make([]ops.WanMod, N)
		for i := range out {
			out[i] = ops.WanMod{Mod: o.do(func() (*tensor.Tensor, error) { return ops.Add(tp, m.blockTable(i)) })}
		}
		return out
	}
	mod0, mod := mods(tproj0), mods(tproj)
	te := o.do(func() (*tensor.Tensor, error) { return temb.Reshape(temb.Dim(0), 1, temb.Dim(1)) })
	outMod := ops.WanMod{Mod: o.add(te, m.OutTable)}
	res := func(x, y, bias *tensor.Tensor, md ops.WanMod, g int, ln ops.WanLN) (*tensor.Tensor, *tensor.Tensor) {
		if o.err != nil {
			return nil, nil
		}
		if bias != nil {
			bias = m.f32(o, bias)
		}
		xo, n, err := ops.WanResLN(x, y, bias, md, g, ln)
		o.err = err
		return xo, n
	}
	cat := func(a, b *tensor.Tensor) *tensor.Tensor {
		return o.do(func() (*tensor.Tensor, error) { return ops.Concat([]*tensor.Tensor{a, b}, 1) })
	}
	cut := func(t *tensor.Tensor, at, n int) *tensor.Tensor {
		return o.do(func() (*tensor.Tensor, error) { return narrowContig(t, 1, at, n) })
	}
	first := func(md ops.WanMod) ops.WanLN { return ops.WanLN{Mod: md, Scale: 1, Shift: 0, Eps: eps, Out: dt} }
	ffIn := func(md ops.WanMod) ops.WanLN { return ops.WanLN{Mod: md, Scale: 4, Shift: 3, Eps: eps, Out: dt} }
	past, n0 := res(past, nil, nil, ops.WanMod{}, -1, first(mod0[0]))
	x, n1 := res(x, nil, nil, ops.WanMod{}, -1, first(mod[0]))
	err := m.eachBlock(func(i int, b *wanDiTBlock) error {
		n := cat(n0, n1)
		a := f.attention(&b.Attn1, n, n, true)
		var h0, h1 *tensor.Tensor
		past, h0 = res(past, cut(a, 0, P), b.Attn1.Out.B, mod0[i], 2, ffIn(mod0[i]))
		var c *tensor.Tensor
		if b.Norm2W != nil {
			x, c = res(x, cut(a, P, S), b.Attn1.Out.B, mod[i], 2, ops.WanLN{W: b.Norm2W, B: b.Norm2B, Eps: eps, Out: dt})
		} else {
			x, _ = res(x, cut(a, P, S), b.Attn1.Out.B, mod[i], 2, ops.WanLN{Eps: eps, Out: dt})
			c = o.do(func() (*tensor.Tensor, error) { return ops.WanBias(x, nil, false, dt) })
		}
		c = f.attention(&b.Attn2, c, ctx, false)
		x, h1 = res(x, c, b.Attn2.Out.B, mod[i], -1, ffIn(mod[i]))
		last := i+1 == N
		hid := h1
		if !last { // nothing reads the memory after the last block
			hid = cat(h0, h1)
		}
		hid = f.gemm(b.FF1, hid)
		b1 := m.f32(o, b.FF1.B)
		hid = o.do(func() (*tensor.Tensor, error) { return ops.WanBias(hid, b1, true, dt) })
		hid = f.gemm(b.FF2, hid)
		if last {
			x, n1 = res(x, hid, b.FF2.B, mod[i], 5, ops.WanLN{Mod: outMod, Scale: 1, Shift: 0, Eps: eps, Out: dtype.F32})
		} else {
			past, n0 = res(past, cut(hid, 0, P), b.FF2.B, mod0[i], 5, first(mod0[i+1]))
			x, n1 = res(x, cut(hid, P, S), b.FF2.B, mod[i], 5, first(mod[i+1]))
		}
		if WanBlockHook != nil && o.err == nil {
			WanBlockHook(i, x)
		}
		return o.err
	})
	if err != nil {
		return nil, err
	}
	return n1, o.err
}
