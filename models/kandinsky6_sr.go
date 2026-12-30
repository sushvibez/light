package models

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// Kandinsky 6.0 VSR's transformer (diffusers' Kandinsky6SRTransformer3DModel,
// Apache-2.0; weights MIT): a text-free DiT over latent tiles. Input per
// token: the noisy K-VAE latent, the anchor latent and the anchor mask
// (2·64 + 1 channels, patch 1); a time embedding plus a constant pooled
// bias (the empty caption folded in); blocks of AdaLN self-attention (q / k
// RMSNorm, interleaved 3-D RoPE) and a GELU MLP; a modulated output layer
// with n_grid PiFlow predictions per channel.
//
// Attention is NABLA: tokens are grouped into blocks of 8 x 8 spatial
// neighbours of one frame (64 tokens); per head, the query and key blocks'
// means give a block attention map softmax(q̄·k̄ᵀ/√D); a query block keeps
// the key blocks whose ascending cumulative mass reaches 1 − P (the most
// likely ones, covering P), OR-ed with a sliding-tile prior (blocks within
// wT, wH, wW of it). Each query block then attends to every token of its
// kept key blocks (diffusers' flex-attention BlockMask without a mask_mod).
// Light runs that as attention with an additive block mask (0 / −Inf), in
// query chunks; with every block kept (short clips: the prior covers the
// whole tile) it is plain attention.

// Kandinsky6SRConfig is the SR transformer's config: diffusers' names, or
// the release's original keys (attention_params, sr_params).
type Kandinsky6SRConfig struct {
	InVisualDim  int       `json:"in_visual_dim"`
	OutVisualDim int       `json:"out_visual_dim"`
	TimeDim      int       `json:"time_dim"`
	PatchSize    []int     `json:"patch_size"`
	ModelDim     int       `json:"model_dim"`
	FFDim        int       `json:"ff_dim"`
	NumBlocks    int       `json:"num_visual_blocks"`
	AxesDims     []int     `json:"axes_dims"`
	ScaleFactor  []float64 `json:"scale_factor"`
	Threshold    float64   `json:"nabla_threshold"`
	Window       []int     `json:"nabla_window"`
	TileSizes    [][2]int  `json:"tile_sizes"`
}

// K6SRBlock is the NABLA token block's side (8 x 8 tokens of one frame).
const K6SRBlock = 8

// ReadKandinsky6SRConfig reads <dir>/config.json with diffusers' defaults.
func ReadKandinsky6SRConfig(dir string) (Kandinsky6SRConfig, error) {
	c := Kandinsky6SRConfig{InVisualDim: 64, OutVisualDim: 640, TimeDim: 512, PatchSize: []int{1, 1, 1},
		ModelDim: 1792, FFDim: 7168, NumBlocks: 32, AxesDims: []int{16, 24, 24}, ScaleFactor: []float64{1, 2, 2},
		Threshold: 0.8, Window: []int{11, 7, 7}, TileSizes: [][2]int{{512, 512}, {512, 768}, {768, 512}}}
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return c, err
	}
	if err := json.Unmarshal(raw, &c); err != nil {
		return c, fmt.Errorf("kandinsky6 sr config: %w", err)
	}
	// The release's original keys (diffusers ignores them and keeps its
	// defaults, which equal them); read them so a differing bundle fails.
	var orig struct {
		Attn map[string]struct {
			Type string  `json:"type"`
			P    float64 `json:"P"`
			WT   int     `json:"wT"`
			WH   int     `json:"wH"`
			WW   int     `json:"wW"`
		} `json:"attention_params"`
		SR struct {
			Scale map[string][]float64 `json:"scale_factor"`
		} `json:"sr_params"`
	}
	if err := json.Unmarshal(raw, &orig); err == nil {
		for k, a := range orig.Attn {
			if a.Type != "nabla" {
				continue
			}
			if a.P > 0 && a.P != c.Threshold {
				return c, fmt.Errorf("kandinsky6 sr: attention_params[%s].P %g, but diffusers runs %g", k, a.P, c.Threshold)
			}
			if a.WT > 0 && (a.WT != c.Window[0] || a.WH != c.Window[1] || a.WW != c.Window[2]) {
				return c, fmt.Errorf("kandinsky6 sr: attention_params[%s] window %d,%d,%d, but diffusers runs %v", k, a.WT, a.WH, a.WW, c.Window)
			}
		}
		for k, sc := range orig.SR.Scale {
			if len(sc) == 3 && (sc[0] != c.ScaleFactor[0] || sc[1] != c.ScaleFactor[1] || sc[2] != c.ScaleFactor[2]) {
				return c, fmt.Errorf("kandinsky6 sr: sr_params.scale_factor[%s] %v, but diffusers runs %v", k, sc, c.ScaleFactor)
			}
		}
	}
	if len(c.PatchSize) != 3 || c.PatchSize[0] != 1 || c.PatchSize[1] != 1 || c.PatchSize[2] != 1 {
		return c, fmt.Errorf("kandinsky6 sr: patch_size %v (only 1, 1, 1)", c.PatchSize)
	}
	if len(c.AxesDims) != 3 || len(c.ScaleFactor) != 3 || len(c.Window) != 3 {
		return c, fmt.Errorf("kandinsky6 sr: axes_dims %v, scale_factor %v, nabla_window %v", c.AxesDims, c.ScaleFactor, c.Window)
	}
	return c, nil
}

// HeadDim is the attention heads' size (sum of the RoPE axes).
func (c Kandinsky6SRConfig) HeadDim() int { return c.AxesDims[0] + c.AxesDims[1] + c.AxesDims[2] }

type k6srBlock struct {
	Mod  *nn.Linear // time → 6D
	Attn k6Attn
	FF   k6FF
}

// Kandinsky6SRTransformer is the loaded SR transformer.
type Kandinsky6SRTransformer struct {
	Cfg            Kandinsky6SRConfig
	TimeL1, TimeL2 *nn.Linear
	PooledBias     *tensor.Tensor // (1, time_dim)
	PatchIn        *nn.Linear
	Blocks         []*k6srBlock
	OutMod, Out    *nn.Linear
	// OnMask, when set, sees each block's NABLA block mask: per head, nb x
	// nb kept flags (query block-major), nb the token blocks.
	OnMask func(layer int, heads, nb int, keep []bool)
	k6Common
}

// LoadKandinsky6SRTransformer reads a transformer folder (diffusers names).
// Under nn.WithWeightStorage16 the large linears are BF16; the time
// embeddings and modulations stay F32 (_keep_in_fp32_modules).
func LoadKandinsky6SRTransformer(dir string, dev device.Device) (*Kandinsky6SRTransformer, error) {
	cfg, err := ReadKandinsky6SRConfig(dir)
	if err != nil {
		return nil, err
	}
	hf, err := loadCheckpointTensors(dir)
	if err != nil {
		return nil, err
	}
	m := &Kandinsky6SRTransformer{Cfg: cfg}
	var ferr error
	lin := func(name string, f32 bool) *nn.Linear {
		if ferr != nil {
			return nil
		}
		w, ok := hf[name+".weight"]
		if !ok {
			ferr = fmt.Errorf("kandinsky6 sr: missing %s.weight", name)
			return nil
		}
		_, hasB := hf[name+".bias"]
		var l *nn.Linear
		if f32 {
			if l, ferr = nn.NewLinearPlaceholder(w.Dim(1), w.Dim(0), hasB, dev); ferr != nil {
				return nil
			}
			var wt *tensor.Tensor
			if wt, ferr = tensor.Empty(dtype.F32, w.Shape().Dims(), dev); ferr != nil {
				return nil
			}
			if ferr = l.SetWeight(wt); ferr != nil {
				return nil
			}
		} else if l, ferr = nn.NewLinearEmpty(w.Dim(1), w.Dim(0), hasB, dtype.F32, dev); ferr != nil {
			return nil
		}
		if ferr = copyExactCast(l.W, hf, name+".weight"); ferr == nil && hasB {
			ferr = copyExactCast(l.B, hf, name+".bias")
		}
		return l
	}
	vec := func(name string, shape ...int) *tensor.Tensor {
		if ferr != nil {
			return nil
		}
		var t *tensor.Tensor
		if t, ferr = tensor.Empty(dtype.F32, shape, dev); ferr == nil {
			ferr = copyExactCast(t, hf, name)
		}
		return t
	}
	dh := cfg.HeadDim()
	if cfg.ModelDim%dh != 0 {
		return nil, fmt.Errorf("kandinsky6 sr: model_dim %d not a multiple of the head size %d", cfg.ModelDim, dh)
	}
	// query_norm / key_norm run on F32 inputs: torch's default eps is F32's.
	rms := func(name string) *nn.RMSNorm {
		return &nn.RMSNorm{Weight: vec(name+".weight", dh), Eps: 1.1920928955078125e-07}
	}
	m.TimeL1 = lin("time_embeddings.timestep_embedder.linear_1", true)
	m.TimeL2 = lin("time_embeddings.timestep_embedder.linear_2", true)
	if m.PooledBias = vec("pooled_bias", cfg.TimeDim); ferr == nil {
		m.PooledBias, ferr = m.PooledBias.Reshape(1, cfg.TimeDim)
	}
	m.PatchIn = lin("visual_embeddings.in_layer", false)
	for i := range cfg.NumBlocks {
		p := fmt.Sprintf("visual_transformer_blocks.%d.", i)
		a := p + "self_attention"
		m.Blocks = append(m.Blocks, &k6srBlock{Mod: lin(p+"visual_modulation.out_layer", true),
			Attn: k6Attn{Q: lin(a+".to_query", false), K: lin(a+".to_key", false), V: lin(a+".to_value", false),
				Out: lin(a+".out_layer", false), NormQ: rms(a + ".query_norm"), NormK: rms(a + ".key_norm"), Dh: dh},
			FF: k6FF{Up: lin(p+"feed_forward.net.0.proj", false), Down: lin(p+"feed_forward.net.2", false)}})
	}
	m.OutMod, m.Out = lin("out_layer.modulation.out_layer", true), lin("out_layer.out_layer", false)
	if ferr != nil {
		return nil, ferr
	}
	if m.PatchIn.W.Dim(1) != 2*cfg.InVisualDim+1 || m.Out.W.Dim(0) != cfg.OutVisualDim {
		return nil, fmt.Errorf("kandinsky6 sr: in_layer %v / out_layer %v do not match in %d, out %d",
			m.PatchIn.W.Shape(), m.Out.W.Shape(), cfg.InVisualDim, cfg.OutVisualDim)
	}
	for k := range hf {
		return nil, fmt.Errorf("kandinsky6 sr: unused tensor %s", k)
	}
	return m, nil
}

// SlidingTileMask is diffusers' sliding_tile_mask: over a (T, H, W) grid of
// token blocks (frame-major), block i keeps block j when they are within
// window/2 along every axis.
func SlidingTileMask(T, H, W int, window []int) []bool {
	n := T * H * W
	keep := make([]bool, n*n)
	abs := func(a int) int { return max(a, -a) }
	for t1 := range T {
		for h1 := range H {
			for w1 := range W {
				i := (t1*H+h1)*W + w1
				for t2 := range T {
					if abs(t1-t2) > window[0]/2 {
						continue
					}
					for h2 := range H {
						if abs(h1-h2) > window[1]/2 {
							continue
						}
						for w2 := range W {
							if abs(w1-w2) <= window[2]/2 {
								keep[i*n+(t2*H+h2)*W+w2] = true
							}
						}
					}
				}
			}
		}
	}
	return keep
}

// NablaKeep is nabla_block_mask's selection for one head: am the nb x nb
// block attention map (rows sum to 1), sta the prior. A query block keeps
// the key blocks whose cumulative mass in ascending order reaches 1 − thr
// (torch's cumsum over sort(), in F32), OR the prior. keep is written.
func NablaKeep(am []float32, sta []bool, nb int, thr float64, keep []bool) {
	lim := float32(1 - thr)
	idx := make([]int, nb)
	for i := range nb {
		row := am[i*nb : (i+1)*nb]
		for j := range idx {
			idx[j] = j
		}
		sort.SliceStable(idx, func(a, b int) bool { return row[idx[a]] < row[idx[b]] })
		var cum float32
		for _, j := range idx {
			cum += row[j]
			keep[i*nb+j] = cum >= lim || sta[i*nb+j]
		}
	}
}

// timeEmbed is Timesteps(md, flip_sin_to_cos, shift 0) then the MLP and
// the pooled bias.
func (m *Kandinsky6SRTransformer) timeEmbed(t float32, dev device.Device) (*tensor.Tensor, error) {
	e, err := k6TimeEmbed(t, m.Cfg.ModelDim, dev)
	if err != nil {
		return nil, err
	}
	if e, err = m.TimeL1.Forward(e); err != nil {
		return nil, err
	}
	if e, err = ops.SiLU(e); err != nil {
		return nil, err
	}
	if e, err = m.TimeL2.Forward(e); err != nil {
		return nil, err
	}
	return ops.Add(e, m.PooledBias)
}

// Forward runs the transformer on x (1, T, H, W, 2·in + 1): the noisy
// latent, the anchor latent and the anchor mask channel-last, H and W
// multiples of 8; t on [0, 1000]. It returns (1, T, H, W, out_visual_dim).
func (m *Kandinsky6SRTransformer) Forward(x *tensor.Tensor, t float32) (*tensor.Tensor, error) {
	cfg := m.Cfg
	dev := x.Device()
	if x.Rank() != 5 || x.Dim(0) != 1 || x.Dim(4) != 2*cfg.InVisualDim+1 {
		return nil, fmt.Errorf("kandinsky6 sr: input %v, want (1, T, H, W, %d)", x.Shape(), 2*cfg.InVisualDim+1)
	}
	T, H, W, C := x.Dim(1), x.Dim(2), x.Dim(3), x.Dim(4)
	const B = K6SRBlock
	if H%B != 0 || W%B != 0 {
		return nil, fmt.Errorf("kandinsky6 sr: NABLA attention needs the token grid %dx%d to be divisible by %d", H, W, B)
	}
	Hb, Wb := H/B, W/B
	S, D := T*H*W, cfg.ModelDim
	temb, err := m.timeEmbed(t, dev)
	if err != nil {
		return nil, err
	}
	// Tokens in NABLA's order: frame, block row, block column, then the 8 x
	// 8 tokens of the block.
	h, err := x.Reshape(T, Hb, B, Wb, B, C)
	if err != nil {
		return nil, err
	}
	if h, err = permuteContig(h, 0, 1, 3, 2, 4, 5); err != nil {
		return nil, err
	}
	if h, err = h.Reshape(1, S, C); err != nil {
		return nil, err
	}
	if h, err = m.PatchIn.Forward(h); err != nil {
		return nil, err
	}
	ids := make([]float32, 0, 3*S)
	for f := range T {
		for by := range Hb {
			for bx := range Wb {
				for iy := range B {
					for ix := range B {
						ids = append(ids, float32(f)/float32(cfg.ScaleFactor[0]),
							float32(by*B+iy)/float32(cfg.ScaleFactor[1]), float32(bx*B+ix)/float32(cfg.ScaleFactor[2]))
					}
				}
			}
		}
	}
	rc, rs, err := k6RoPE(cfg.AxesDims, ids, S, dev)
	if err != nil {
		return nil, err
	}
	rope := &k6Rope{rc, rs}
	sta := SlidingTileMask(T, Hb, Wb, cfg.Window)
	for i, b := range m.Blocks {
		if h, err = m.block(i, b, h, temb, rope, sta, T*Hb*Wb); err != nil {
			return nil, fmt.Errorf("kandinsky6 sr block %d: %w", i, err)
		}
	}
	p, err := k6Mod(m.OutMod, temb, D, D)
	if err != nil {
		return nil, err
	}
	if h, err = m.modulated(h, p[1], p[0]); err != nil {
		return nil, err
	}
	if h, err = m.Out.Forward(h); err != nil {
		return nil, err
	}
	Co := cfg.OutVisualDim
	if h, err = h.Reshape(T, Hb, Wb, B, B, Co); err != nil {
		return nil, err
	}
	if h, err = permuteContig(h, 0, 1, 3, 2, 4, 5); err != nil {
		return nil, err
	}
	return h.Reshape(1, T, H, W, Co)
}

func (m *Kandinsky6SRTransformer) block(layer int, b *k6srBlock, x, temb *tensor.Tensor, rope *k6Rope, sta []bool, nb int) (*tensor.Tensor, error) {
	D := m.Cfg.ModelDim
	p, err := k6Mod(b.Mod, temb, k6Same(6, D)...)
	if err != nil {
		return nil, err
	}
	h, err := m.modulated(x, p[1], p[0])
	if err != nil {
		return nil, err
	}
	if h, err = m.nabla(layer, &b.Attn, h, rope, sta, nb); err != nil {
		return nil, err
	}
	if x, err = k6Gate(x, h, p[2]); err != nil {
		return nil, err
	}
	if h, err = m.modulated(x, p[4], p[3]); err != nil {
		return nil, err
	}
	if h, err = b.FF.forward(h); err != nil {
		return nil, err
	}
	return k6Gate(x, h, p[5])
}

// k6srMaskBytes bounds one query chunk's additive mask.
const k6srMaskBytes = 256 << 20

// nabla is the NABLA self-attention of x (1, S, D), tokens in block order.
func (m *Kandinsky6SRTransformer) nabla(layer int, a *k6Attn, x *tensor.Tensor, rope *k6Rope, sta []bool, nb int) (*tensor.Tensor, error) {
	S := x.Dim(1)
	Dh := a.Dh
	head := func(l *nn.Linear, n *nn.RMSNorm, r *k6Rope) (*tensor.Tensor, error) {
		y, err := l.Forward(x)
		if err != nil {
			return nil, err
		}
		if y, err = y.Reshape(1, S, y.Dim(2)/Dh, Dh); err != nil {
			return nil, err
		}
		if n != nil {
			if y, err = n.Forward(y); err != nil {
				return nil, err
			}
		}
		if r == nil {
			return y, nil
		}
		return applyFluxRoPE(y, r.cos, r.sin)
	}
	q, err := head(a.Q, a.NormQ, rope)
	if err != nil {
		return nil, err
	}
	k, err := head(a.K, a.NormK, rope)
	if err != nil {
		return nil, err
	}
	v, err := head(a.V, nil, nil)
	if err != nil {
		return nil, err
	}
	NH := q.Dim(2)
	bs := K6SRBlock * K6SRBlock
	// Block means of q and k: (nb, NH·Dh) each, on the host.
	mean := func(y *tensor.Tensor) ([]float32, error) {
		r, err := y.Reshape(nb, bs, NH*Dh)
		if err != nil {
			return nil, err
		}
		if r, err = ops.Mean(r, ops.ReduceOptions{Axes: []int{1}}); err != nil {
			return nil, err
		}
		if r, err = r.To(device.CPU()); err != nil {
			return nil, err
		}
		if r, err = r.Contiguous(); err != nil {
			return nil, err
		}
		return tensor.ToSlice[float32](r)
	}
	qa, err := mean(q)
	if err != nil {
		return nil, err
	}
	ka, err := mean(k)
	if err != nil {
		return nil, err
	}
	keep := make([]bool, NH*nb*nb)
	am := make([]float32, nb*nb)
	scale := float32(1 / math.Sqrt(float64(Dh)))
	all := true
	for hh := range NH {
		for i := range nb {
			row := am[i*nb : (i+1)*nb]
			mx := float32(math.Inf(-1))
			for j := range nb {
				var s float32
				qi, kj := qa[i*NH*Dh+hh*Dh:][:Dh], ka[j*NH*Dh+hh*Dh:][:Dh]
				for d := range Dh {
					s += qi[d] * kj[d]
				}
				row[j] = s * scale
				mx = max(mx, row[j])
			}
			var sum float32
			for j := range row {
				row[j] = float32(math.Exp(float64(row[j] - mx)))
				sum += row[j]
			}
			for j := range row {
				row[j] /= sum
			}
		}
		kh := keep[hh*nb*nb : (hh+1)*nb*nb]
		NablaKeep(am, sta, nb, m.Cfg.Threshold, kh)
		for _, kk := range kh {
			all = all && kk
		}
	}
	if m.OnMask != nil {
		m.OnMask(layer, NH, nb, keep)
	}
	perm := func(t *tensor.Tensor) (*tensor.Tensor, error) { return permuteContig(t, 0, 2, 1, 3) }
	if q, err = perm(q); err != nil {
		return nil, err
	}
	if k, err = perm(k); err != nil {
		return nil, err
	}
	if v, err = perm(v); err != nil {
		return nil, err
	}
	var o *tensor.Tensor
	if all {
		if o, err = nn.SDPA(q, k, v, nil); err != nil {
			return nil, err
		}
	} else {
		// Query chunks of whole blocks, each with its additive mask
		// (1, NH, rows, S) upsampled on the device from the block flags.
		rows := max(1, int(k6srMaskBytes/(int64(NH)*int64(S)*4*int64(bs))))
		var parts []*tensor.Tensor
		ninf := float32(math.Inf(-1))
		for r0 := 0; r0 < nb; r0 += rows {
			n := min(rows, nb-r0)
			bm := make([]float32, NH*n*nb)
			for hh := range NH {
				for i := range n {
					for j := range nb {
						if !keep[(hh*nb+r0+i)*nb+j] {
							bm[(hh*n+i)*nb+j] = ninf
						}
					}
				}
			}
			mk, err := tensor.New(bm, []int{1, NH, n, nb}, device.CPU())
			if err == nil {
				mk, err = mk.To(q.Device())
			}
			if err == nil {
				mk, err = ops.UpsampleNearest(mk, [2]int{bs, bs})
			}
			if err != nil {
				return nil, err
			}
			qc, err := narrowContig(q, 2, r0*bs, n*bs)
			if err != nil {
				return nil, err
			}
			oc, err := nn.SDPA(qc, k, v, mk)
			if err != nil {
				return nil, err
			}
			parts = append(parts, oc)
		}
		if len(parts) == 1 {
			o = parts[0]
		} else if o, err = ops.Concat(parts, 2); err != nil {
			return nil, err
		}
	}
	if o, err = perm(o); err != nil {
		return nil, err
	}
	if o, err = o.Reshape(1, S, NH*Dh); err != nil {
		return nil, err
	}
	return a.Out.Forward(o)
}
