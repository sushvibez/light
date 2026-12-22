package models

import (
	"encoding/json"
	"fmt"
	"image"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// CatV2TON is Zheng-Chong's video (and image) virtual try-on (weights
// zhengchong/CatV2TON, CC BY-NC-ND 4.0: non-commercial, no derivatives;
// its code CC BY-NC-SA 4.0;
// trained on ViViD and VVT, research datasets). It is EasyAnimate V4
// (alibaba-pai/EasyAnimateV4-XL-2-InP: a 40-block HunyuanDiT whose
// self-attention runs over every frame's tokens at once, a MagViT VAE)
// without its text: the garment's latent is frame 0 of the DiT's sequence
// (temporal concatenation), the masked person video's latents the frames
// after it, the mask's latents and the masked video's as inpainting
// channels. CatV2TON retrains every block's self-attention and adds a
// one-block PoseNet on the DensePose video's latents, its output added
// after block 0. Classifier-free guidance drops the garment (a zero latent
// in its frame); DDPM with v prediction. Long videos run in overlapping
// clips of SliceFrames: each clip's first PreFrames frames are the previous
// clip's result, and the new clip is shifted to the previous one's
// per-channel statistics over the overlap (AdaCN).
type CatV2TON struct {
	VAE   *MagvitVAE
	DiT   *hunyuanDiT
	Pose  *hunyuanDiT // nil when loaded without the PoseNet
	sched catv2tonSched
	dev   device.Device
}

const (
	CatV2TONBase = "alibaba-pai/EasyAnimateV4-XL-2-InP"
	CatV2TONRepo = "zhengchong/CatV2TON"
)

// CatV2TONLoadOptions name the checkpoints.
type CatV2TONLoadOptions struct {
	// Base is EasyAnimate V4 (a repo or a folder with transformer/, vae/,
	// scheduler/), default CatV2TONBase.
	Base string
	// Finetuned is CatV2TON's repo or a folder; Version its subfolder
	// with attention/ and posenet/: 512-64K (default; ViViD, 512 x 384)
	// or 256-128K (VVT, 256 x 192). An empty Version with a folder reads
	// attention/ and posenet/ from the folder itself.
	Finetuned, Version string
	NoPose             bool
}

// hunyuanDiT is EasyAnimate's HunyuanTransformer3DModel as CatV2TON runs
// it (no text, image or temporal attention), or with one block and no
// output layers, CatV2TON's PoseNet.
type hunyuanDiT struct {
	D, heads, patch, inC, outC, layers int
	patchW, patchB                     *tensor.Tensor
	tLin1, tLin2, ex1, ex2             *nn.Linear
	style, pooled                      *tensor.Tensor // (1, D), (1, pooled)
	blocks                             []*hdBlock
	normOut, projOut                   *nn.Linear // nil in the PoseNet
	ones, zeros                        *tensor.Tensor
	dev                                device.Device
	rope                               map[[3]int][2]*tensor.Tensor
}

type hdBlock struct {
	skipNW, skipNB     *tensor.Tensor
	skip               *nn.Linear
	pe                 []float32 // (max_len, D) time position encoding, nil if none
	n1W, n1B, n3W, n3B *tensor.Tensor
	n1                 *nn.Linear
	q, k, v, o         *nn.Linear
	qnW, qnB, knW, knB *tensor.Tensor
	ff0, ff2           *nn.Linear
	peCache            map[int]*tensor.Tensor
}

// hunyuanDiTConfig is the transformer's config.json (the fields used).
type hunyuanDiTConfig struct {
	Heads                int     `json:"num_attention_heads"`
	HeadDim              int     `json:"attention_head_dim"`
	Hidden               int     `json:"hidden_size"`
	InChannels           int     `json:"in_channels"`
	OutChannels          *int    `json:"out_channels"`
	Patch                int     `json:"patch_size"`
	Layers               int     `json:"num_layers"`
	LearnSigma           bool    `json:"learn_sigma"`
	TimePositionEncoding bool    `json:"time_position_encoding"`
	AfterNorm            bool    `json:"after_norm"`
	BasicBlockType       string  `json:"basic_block_type"`
	MLPRatio             float64 `json:"mlp_ratio"`
	ActivationFn         string  `json:"activation_fn"`
}

func catv2tonFile(repo, file string) (string, error) {
	if st, err := os.Stat(repo); err == nil && st.IsDir() {
		p := filepath.Join(repo, filepath.FromSlash(file))
		if _, err := os.Stat(p); err != nil {
			return "", err
		}
		return p, nil
	}
	return hub.Download(repo, "main", file)
}

// LoadCatV2TON loads EasyAnimate V4's transformer, VAE and scheduler and
// CatV2TON's attention and PoseNet weights (F32).
func LoadCatV2TON(o CatV2TONLoadOptions, dev device.Device) (*CatV2TON, error) {
	if o.Base == "" {
		o.Base = CatV2TONBase
	}
	if o.Finetuned == "" {
		o.Finetuned = CatV2TONRepo
		if o.Version == "" {
			o.Version = "512-64K"
		}
	}
	sub := func(f string) string {
		if o.Version == "" {
			return f
		}
		return o.Version + "/" + f
	}
	get := func(repo, f string) (string, error) {
		p, err := catv2tonFile(repo, f)
		if err != nil {
			return "", fmt.Errorf("catv2ton: %s: %w", f, err)
		}
		return p, nil
	}
	tcPath, err := get(o.Base, "transformer/config.json")
	if err != nil {
		return nil, err
	}
	raw, err := os.ReadFile(tcPath)
	if err != nil {
		return nil, err
	}
	cfg := hunyuanDiTConfig{Heads: 16, HeadDim: 88, Hidden: 1152, Layers: 28, LearnSigma: true, MLPRatio: 4,
		BasicBlockType: "basic", ActivationFn: "gelu-approximate"}
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return nil, fmt.Errorf("catv2ton transformer config: %w", err)
	}
	switch {
	case cfg.BasicBlockType != "basic" || cfg.AfterNorm:
		return nil, fmt.Errorf("catv2ton: transformer blocks %q (after_norm %v); only EasyAnimate V4's basic blocks are supported", cfg.BasicBlockType, cfg.AfterNorm)
	case cfg.ActivationFn != "gelu-approximate":
		return nil, fmt.Errorf("catv2ton: activation %q", cfg.ActivationFn)
	case cfg.Heads*cfg.HeadDim != cfg.Hidden || cfg.HeadDim%4 != 0:
		return nil, fmt.Errorf("catv2ton: %d heads of %d for hidden size %d", cfg.Heads, cfg.HeadDim, cfg.Hidden)
	case cfg.Layers%2 != 0 || cfg.Layers < 2:
		return nil, fmt.Errorf("catv2ton: %d layers (the long skips need an even count)", cfg.Layers)
	}
	outC := cfg.InChannels
	if cfg.LearnSigma {
		outC *= 2
	}
	if cfg.OutChannels != nil {
		outC = *cfg.OutChannels
	}
	tw, err := get(o.Base, "transformer/diffusion_pytorch_model.safetensors")
	if err != nil {
		return nil, err
	}
	aw, err := get(o.Finetuned, sub("attention/model.safetensors"))
	if err != nil {
		return nil, err
	}
	hf, _, err := safetensors.LoadFiles([]string{tw}, device.CPU())
	if err != nil {
		return nil, err
	}
	at, _, err := safetensors.LoadFiles([]string{aw}, device.CPU())
	if err != nil {
		return nil, err
	}
	// The attention checkpoint is a ModuleList over every module named
	// "...attn1..." (attn1 and its children), so block i's attn1 is item
	// stride·i (9 in the real file): its keys' indices in order.
	idx := map[int]bool{}
	for k := range at {
		n, err := strconv.Atoi(strings.SplitN(k, ".", 2)[0])
		if err != nil {
			return nil, fmt.Errorf("catv2ton: attention key %s", k)
		}
		idx[n] = true
	}
	order := make([]int, 0, len(idx))
	for n := range idx {
		order = append(order, n)
	}
	sort.Ints(order)
	if len(order) != cfg.Layers {
		return nil, fmt.Errorf("catv2ton: attention weights for %d blocks, the transformer has %d", len(order), cfg.Layers)
	}
	for i, n := range order {
		p := strconv.Itoa(n) + "."
		for k, t := range at {
			if strings.HasPrefix(k, p) {
				hf[fmt.Sprintf("blocks.%d.attn1.%s", i, strings.TrimPrefix(k, p))] = t
			}
		}
	}
	m := &CatV2TON{dev: dev}
	if m.DiT, err = loadHunyuanDiT(hf, cfg, outC, false, dev); err != nil {
		return nil, err
	}
	if !o.NoPose {
		pw, err := get(o.Finetuned, sub("posenet/model.safetensors"))
		if err != nil {
			return nil, err
		}
		ph, _, err := safetensors.LoadFiles([]string{pw}, device.CPU())
		if err != nil {
			return nil, err
		}
		pc := cfg
		pc.InChannels = 4
		if m.Pose, err = loadHunyuanDiT(ph, pc, 0, true, dev); err != nil {
			return nil, fmt.Errorf("catv2ton posenet: %w", err)
		}
	}
	vc, err := get(o.Base, "vae/config.json")
	if err != nil {
		return nil, err
	}
	if _, err := get(o.Base, "vae/diffusion_pytorch_model.safetensors"); err != nil {
		return nil, err
	}
	if m.VAE, err = LoadMagvitVAE(filepath.Dir(vc), dev); err != nil {
		return nil, err
	}
	if m.VAE.Cfg.LatentChannels*3 != cfg.InChannels || m.VAE.Cfg.LatentChannels*2 != outC {
		return nil, fmt.Errorf("catv2ton: %d latent channels for a transformer of %d in, %d out", m.VAE.Cfg.LatentChannels, cfg.InChannels, outC)
	}
	if m.Pose != nil && m.Pose.inC != m.VAE.Cfg.LatentChannels {
		return nil, fmt.Errorf("catv2ton: the PoseNet takes %d channels", m.Pose.inC)
	}
	sc, err := get(o.Base, "scheduler/scheduler_config.json")
	if err != nil {
		return nil, err
	}
	if m.sched, err = loadCatV2TONSched(sc); err != nil {
		return nil, err
	}
	return m, nil
}

func loadHunyuanDiT(hf map[string]*tensor.Tensor, cfg hunyuanDiTConfig, outC int, pose bool, dev device.Device) (*hunyuanDiT, error) {
	l := &idolLoader{hf: hf, dev: dev}
	m := &hunyuanDiT{D: cfg.Hidden, heads: cfg.Heads, patch: cfg.Patch, inC: cfg.InChannels, outC: outC, dev: dev,
		rope: map[[3]int][2]*tensor.Tensor{}}
	m.patchW, m.patchB = l.param("pos_embed.proj.weight"), l.param("pos_embed.proj.bias")
	if l.err == nil && (m.patchW.Dim(1) != cfg.InChannels || m.patchW.Dim(2) != cfg.Patch) {
		return nil, fmt.Errorf("catv2ton: pos_embed.proj.weight %v for %d channels, patch %d", m.patchW.Shape(), cfg.InChannels, cfg.Patch)
	}
	te := "time_extra_emb."
	m.tLin1, m.tLin2 = l.linear(te+"timestep_embedder.linear_1"), l.linear(te+"timestep_embedder.linear_2")
	m.ex1, m.ex2 = l.linear(te+"extra_embedder.linear_1"), l.linear(te+"extra_embedder.linear_2")
	m.style = l.param(te + "style_embedder.weight")
	if l.err == nil {
		if m.style.Dim(0) < 1 {
			return nil, fmt.Errorf("catv2ton: empty style embedding")
		}
		st := m.style
		m.style = l.do(func() (*tensor.Tensor, error) { return narrowContig(st, 0, 0, 1) })
	}
	// The text pooler sees an all-zero T5 input (CatV2TON has no text): its
	// tokens are its positional embedding alone, so its output is fixed.
	pool := func() *tensor.Tensor {
		pe := l.param(te + "pooler.positional_embedding")
		q, k, v, c := l.linear(te+"pooler.q_proj"), l.linear(te+"pooler.k_proj"), l.linear(te+"pooler.v_proj"), l.linear(te+"pooler.c_proj")
		if l.err != nil {
			return nil
		}
		o := &iop{}
		L, Dt := pe.Dim(0), pe.Dim(1)
		const heads = 8 // HunyuanCombinedTimestepTextSizeStyleEmbedding's
		if Dt%heads != 0 {
			l.err = fmt.Errorf("catv2ton: pooler width %d", Dt)
			return nil
		}
		x := o.reshape(pe, 1, L, Dt)
		hd := Dt / heads
		qq := o.reshape(o.perm(o.reshape(o.lin(q, o.narrow(x, 1, 0, 1)), 1, 1, heads, hd), 0, 2, 1, 3), 1, heads, 1, hd)
		kk := o.reshape(o.perm(o.reshape(o.lin(k, x), 1, L, heads, hd), 0, 2, 1, 3), 1, heads, L, hd)
		vv := o.reshape(o.perm(o.reshape(o.lin(v, x), 1, L, heads, hd), 0, 2, 1, 3), 1, heads, L, hd)
		y := o.do(func() (*tensor.Tensor, error) { return nn.SDPA(qq, kk, vv, nil) })
		y = o.lin(c, o.reshape(o.perm(y, 0, 2, 1, 3), 1, Dt))
		l.err = o.err
		return y
	}
	m.pooled = pool()
	prefix := func(i int) string {
		if pose {
			return "block."
		}
		return fmt.Sprintf("blocks.%d.", i)
	}
	n := cfg.Layers
	if pose {
		n = 1
	} else {
		m.layers = cfg.Layers
	}
	for i := range n {
		p := prefix(i)
		b := &hdBlock{n1: l.linear(p + "norm1.linear"), n1W: l.param(p + "norm1.norm.weight"), n1B: l.param(p + "norm1.norm.bias"),
			n3W: l.param(p + "norm3.weight"), n3B: l.param(p + "norm3.bias"),
			q: l.linear(p + "attn1.to_q"), k: l.linear(p + "attn1.to_k"), v: l.linear(p + "attn1.to_v"), o: l.linear(p + "attn1.to_out.0"),
			qnW: l.param(p + "attn1.norm_q.weight"), qnB: l.param(p + "attn1.norm_q.bias"),
			knW: l.param(p + "attn1.norm_k.weight"), knB: l.param(p + "attn1.norm_k.bias"),
			ff0: l.linear(p + "ff.net.0.proj"), ff2: l.linear(p + "ff.net.2"), peCache: map[int]*tensor.Tensor{}}
		if !pose && i > cfg.Layers/2 {
			b.skip = l.linear(p + "skip_linear")
			b.skipNW, b.skipNB = l.param(p+"skip_norm.weight"), l.param(p+"skip_norm.bias")
		}
		if cfg.TimePositionEncoding {
			// PositionalEncoding's buffer when the checkpoint has it
			// (EasyAnimate's is BF16-rounded), else its formula.
			if _, ok := hf[p+"t_embed.pe"]; ok {
				b.pe = l.host(p + "t_embed.pe")
			} else {
				b.pe = sinusoidPE(512, cfg.Hidden)
			}
			if l.err == nil && len(b.pe)%cfg.Hidden != 0 {
				return nil, fmt.Errorf("catv2ton: %st_embed.pe has %d values", p, len(b.pe))
			}
		}
		m.blocks = append(m.blocks, b)
	}
	if !pose {
		m.normOut, m.projOut = l.linear("norm_out.linear"), l.linear("proj_out")
	}
	if l.err != nil {
		return nil, fmt.Errorf("catv2ton: %w", l.err)
	}
	var err error
	if m.ones, err = tensor.Ones(dtype.F32, []int{cfg.Hidden}, dev); err != nil {
		return nil, err
	}
	if m.zeros, err = tensor.Zeros(dtype.F32, []int{cfg.Hidden}, dev); err != nil {
		return nil, err
	}
	return m, nil
}

// sinusoidPE is PositionalEncoding's pe: sin at even, cos at odd channels.
func sinusoidPE(n, d int) []float32 {
	pe := make([]float32, n*d)
	for p := range n {
		for i := 0; i < d; i += 2 {
			div := float32(math.Exp(float64(i) * (-math.Log(10000) / float64(d))))
			a := float64(float32(p) * div)
			pe[p*d+i] = float32(math.Sin(a))
			if i+1 < d {
				pe[p*d+i+1] = float32(math.Cos(a))
			}
		}
	}
	return pe
}

// cond is HunyuanCombinedTimestepTextSizeStyleEmbedding without text: the
// timestep's MLP plus the extra embedder on (pooled zero text, image meta
// size (1024, 1024, height, width, 0, 0) as sinusoids, style 0).
func (m *hunyuanDiT) cond(o *iop, t float32, height, width int) *tensor.Tensor {
	te := o.do(func() (*tensor.Tensor, error) { return TimestepEmbedding([]float32{t}, 256, 10000, m.dev) })
	te = o.lin(m.tLin2, o.un(ops.SiLU, o.lin(m.tLin1, te)))
	meta := o.do(func() (*tensor.Tensor, error) {
		return TimestepEmbedding([]float32{1024, 1024, float32(height), float32(width), 0, 0}, 256, 10000, m.dev)
	})
	extra := o.cat(1, m.pooled, o.reshape(meta, 1, 6*256), m.style)
	return o.add(te, o.lin(m.ex2, o.un(ops.SiLU, o.lin(m.ex1, extra))))
}

// ropeFor is get_2d_rotary_pos_embed(head_dim, crop region of the gh x gw
// grid in a 32 x 32 base grid, (gh, gw)) for each of F frames: interleaved
// cos and signed sin tables (F·gh·gw, 1, head_dim). The first half of
// the pairs turns with the column coordinate, the second with the row.
func (m *hunyuanDiT) ropeFor(F, gh, gw int) ([2]*tensor.Tensor, error) {
	key := [3]int{F, gh, gw}
	if r, ok := m.rope[key]; ok {
		return r, nil
	}
	hd := m.D / m.heads
	base := 512 / 8 / m.patch
	// get_resize_crop_region_for_grid, with Python's round (half to even).
	var rh, rw int
	if float64(gh)/float64(gw) > 1 {
		rh, rw = base, int(math.RoundToEven(float64(base)/float64(gh)*float64(gw)))
	} else {
		rw, rh = base, int(math.RoundToEven(float64(base)/float64(gw)*float64(gh)))
	}
	top, left := int(math.RoundToEven(float64(base-rh)/2)), int(math.RoundToEven(float64(base-rw)/2))
	lin := func(start, stop float64, n int) []float32 { // torch.linspace(start, stop·(n−1)/n, n), float32
		s := make([]float32, n)
		end := stop * float64(n-1) / float64(n)
		if n == 1 {
			s[0] = float32(start)
			return s
		}
		s0, s1 := float32(start), float32(end)
		step := (s1 - s0) / float32(n-1)
		for i := range n {
			if i < n/2 {
				s[i] = s0 + step*float32(i)
			} else {
				s[i] = s1 - step*float32(n-1-i)
			}
		}
		return s
	}
	ys, xs := lin(float64(top), float64(top+rh), gh), lin(float64(left), float64(left+rw), gw)
	half := hd / 2 // each axis: get_1d_rotary_pos_embed(hd/2): hd/4 frequencies
	nf := half / 2
	freq := make([]float32, nf)
	for i := range nf {
		freq[i] = float32(1 / math.Pow(10000, float64(float32(2*i)/float32(half))))
	}
	n := gh * gw
	cs, sn := make([]float32, F*n*hd), make([]float32, F*n*hd)
	for y := range gh {
		for x := range gw {
			l := y*gw + x
			for j := range hd / 2 {
				pos := xs[x]
				if j >= nf {
					pos = ys[y]
				}
				a := float64(pos * freq[j%nf])
				c, s := float32(math.Cos(a)), float32(math.Sin(a))
				cs[l*hd+2*j], cs[l*hd+2*j+1] = c, c
				sn[l*hd+2*j], sn[l*hd+2*j+1] = -s, s
			}
		}
	}
	for f := 1; f < F; f++ {
		copy(cs[f*n*hd:(f+1)*n*hd], cs[:n*hd])
		copy(sn[f*n*hd:(f+1)*n*hd], sn[:n*hd])
	}
	var out [2]*tensor.Tensor
	var err error
	if out[0], err = tensor.New(cs, []int{F * n, 1, hd}, m.dev); err != nil {
		return out, err
	}
	if out[1], err = tensor.New(sn, []int{F * n, 1, hd}, m.dev); err != nil {
		return out, err
	}
	m.rope[key] = out
	return out, nil
}

// embed is PatchEmbed per frame: (B, C, F, h, w) → tokens (B, F·h/p·w/p, D)
// in (frame, row, column) order.
func (m *hunyuanDiT) embed(o *iop, x *tensor.Tensor) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	B, C, F, h, w := x.Dim(0), x.Dim(1), x.Dim(2), x.Dim(3), x.Dim(4)
	p := m.patch
	fr := o.reshape(o.perm(x, 0, 2, 1, 3, 4), B*F, C, h, w)
	y := o.do(func() (*tensor.Tensor, error) { return ops.Conv2d(fr, m.patchW, m.patchB, [2]int{p, p}, [2]int{0, 0}) })
	return o.reshape(o.perm(y, 0, 2, 3, 1), B, F*(h/p)*(w/p), m.D)
}

// block is HunyuanDiTBlock without cross-attention: the long skip, the time
// position encoding on frames 1.. (not the garment's frame 0), the
// AdaLayerNormShift self-attention with QK LayerNorm and 2D RoPE over all
// frames, the feed-forward.
func (m *hunyuanDiT) block(o *iop, b *hdBlock, x, c *tensor.Tensor, rope [2]*tensor.Tensor, skip *tensor.Tensor, F, HW int) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	B, L, D := x.Dim(0), x.Dim(1), m.D
	if b.skip != nil {
		x = o.lin(b.skip, o.ln(o.cat(2, x, skip), b.skipNW, b.skipNB, 1e-6))
	}
	if F != 1 && b.pe != nil {
		pe, ok := b.peCache[F]
		if !ok {
			if (F-1)*D > len(b.pe) {
				o.err = fmt.Errorf("catv2ton: %d frames, the time position encoding has %d", F, len(b.pe)/D)
				return nil
			}
			v := make([]float32, F*D)
			copy(v[D:], b.pe[:(F-1)*D])
			pe = o.do(func() (*tensor.Tensor, error) { return tensor.New(v, []int{F, 1, D}, m.dev) })
			b.peCache[F] = pe
		}
		x = o.reshape(o.add(o.reshape(x, B, F, HW, D), pe), B, L, D)
	}
	shift := o.reshape(o.lin(b.n1, o.un(ops.SiLU, c)), 1, 1, D)
	n := o.add(o.ln(x, b.n1W, b.n1B, 1e-6), shift)
	x = o.add(x, m.attend(o, b, n, rope))
	f := o.lin(b.ff2, o.un(ops.Gelu, o.lin(b.ff0, o.ln(x, b.n3W, b.n3B, 1e-6))))
	return o.add(x, f)
}

func (m *hunyuanDiT) attend(o *iop, b *hdBlock, x *tensor.Tensor, rope [2]*tensor.Tensor) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	B, L := x.Dim(0), x.Dim(1)
	H := m.heads
	hd := m.D / H
	head := func(l *nn.Linear, nw, nb *tensor.Tensor) *tensor.Tensor {
		y := o.reshape(o.lin(l, x), B, L, H, hd)
		if nw != nil {
			y = o.ln(y, nw, nb, 1e-6)
			sw := o.do(func() (*tensor.Tensor, error) { return ops.Flip(o.reshape(y, B, L, H, hd/2, 2), -1) })
			y = o.add(o.mul(y, rope[0]), o.mul(o.reshape(sw, B, L, H, hd), rope[1]))
		}
		return o.reshape(o.perm(y, 0, 2, 1, 3), B, H, L, hd)
	}
	q, k, v := head(b.q, b.qnW, b.qnB), head(b.k, b.knW, b.knB), head(b.v, nil, nil)
	y := o.do(func() (*tensor.Tensor, error) { return ops.FlashAttention(q, k, v, false) })
	y = o.reshape(o.perm(y, 0, 2, 1, 3), B, L, m.D)
	return o.lin(b.o, y)
}

// forward runs the transformer on x (B, inC, F, h, w) with the condition c
// (1, D); pose (B, L, D) or nil is added after block 0. Returns (B, outC,
// F, h, w).
func (m *hunyuanDiT) forward(o *iop, x, c, pose *tensor.Tensor) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	B, F, h, w := x.Dim(0), x.Dim(2), x.Dim(3), x.Dim(4)
	p := m.patch
	gh, gw := h/p, w/p
	rope, err := m.ropeFor(F, gh, gw)
	if err != nil {
		o.err = err
		return nil
	}
	t := m.embed(o, x)
	var skips []*tensor.Tensor
	for i, b := range m.blocks {
		var skip *tensor.Tensor
		if i > m.layers/2 {
			skip = skips[len(skips)-1]
			skips = skips[:len(skips)-1]
		}
		t = m.block(o, b, t, c, rope, skip, F, gh*gw)
		if i < m.layers/2-1 {
			skips = append(skips, t)
		}
		if pose != nil && i == 0 {
			t = o.add(t, pose)
		}
	}
	if m.normOut == nil {
		return t
	}
	e := o.lin(m.normOut, o.un(ops.SiLU, c))
	scale := o.reshape(o.narrow(e, 1, 0, m.D), 1, 1, m.D)
	shift := o.reshape(o.narrow(e, 1, m.D, m.D), 1, 1, m.D)
	t = o.add(o.mul(o.ln(t, m.ones, m.zeros, 1e-6), o.affine(scale, 1, 1)), shift)
	t = o.lin(m.projOut, t)
	t = o.reshape(t, B, F, gh, gw, p, p, m.outC)
	t = o.reshape(o.perm(t, 0, 6, 1, 2, 4, 3, 5), B, m.outC, F, h, w)
	return t
}

// catv2tonSched is diffusers' DDPMScheduler as EasyAnimate V4 configures
// it: scaled-linear betas, leading timesteps with steps_offset,
// fixed_small variance, v or epsilon prediction.
type catv2tonSched struct {
	ac     []float64
	offset int
	vPred  bool
}

func loadCatV2TONSched(path string) (catv2tonSched, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return catv2tonSched{}, err
	}
	c := struct {
		Train      int     `json:"num_train_timesteps"`
		BetaStart  float64 `json:"beta_start"`
		BetaEnd    float64 `json:"beta_end"`
		Schedule   string  `json:"beta_schedule"`
		Prediction string  `json:"prediction_type"`
		Offset     int     `json:"steps_offset"`
		Spacing    string  `json:"timestep_spacing"`
		Variance   string  `json:"variance_type"`
		Clip       bool    `json:"clip_sample"`
		Threshold  bool    `json:"thresholding"`
		ZeroSNR    bool    `json:"rescale_betas_zero_snr"`
	}{Train: 1000, BetaStart: 0.0001, BetaEnd: 0.02, Schedule: "linear", Prediction: "epsilon", Spacing: "leading", Variance: "fixed_small"}
	if err := json.Unmarshal(raw, &c); err != nil {
		return catv2tonSched{}, fmt.Errorf("catv2ton scheduler: %w", err)
	}
	if c.Schedule != "scaled_linear" || c.Spacing != "leading" || c.Variance != "fixed_small" || c.Clip || c.Threshold || c.ZeroSNR ||
		(c.Prediction != "v_prediction" && c.Prediction != "epsilon") {
		return catv2tonSched{}, fmt.Errorf("catv2ton scheduler: unsupported %+v", c)
	}
	// torch: betas = linspace(√b0, √b1, N, float32)², ᾱ = cumprod(1 − β) in float32.
	s := catv2tonSched{ac: make([]float64, c.Train), offset: c.Offset, vPred: c.Prediction == "v_prediction"}
	a, b := float32(math.Sqrt(c.BetaStart)), float32(math.Sqrt(c.BetaEnd))
	step := (b - a) / float32(c.Train-1)
	cum := float32(1)
	for i := range c.Train {
		var r float32
		if i < c.Train/2 {
			r = a + step*float32(i)
		} else {
			r = b - step*float32(c.Train-1-i)
		}
		cum *= 1 - r*r
		s.ac[i] = float64(cum)
	}
	return s, nil
}

func (s catv2tonSched) timesteps(n int) []int {
	ratio := len(s.ac) / n
	ts := make([]int, n)
	for i := range n {
		ts[i] = (n-1-i)*ratio + s.offset
	}
	return ts
}

// step is DDPMScheduler.step from t to prev (−1 after the last: ᾱ = 1).
func (s catv2tonSched) step(t, prev int, x, out, z []float32) []float32 {
	at := s.ac[t]
	ap := 1.0
	if prev >= 0 {
		ap = s.ac[prev]
	}
	bt := 1 - at
	ca := at / ap
	cb := 1 - ca
	cx0 := math.Sqrt(ap) * cb / bt
	cxt := math.Sqrt(ca) * (1 - ap) / bt
	sigma := 0.0
	if t > 0 {
		sigma = math.Sqrt(math.Max((1-ap)/(1-at)*cb, 1e-20))
	}
	r := make([]float32, len(x))
	for i := range x {
		var x0 float64
		if s.vPred {
			x0 = math.Sqrt(at)*float64(x[i]) - math.Sqrt(bt)*float64(out[i])
		} else {
			x0 = (float64(x[i]) - math.Sqrt(bt)*float64(out[i])) / math.Sqrt(at)
		}
		r[i] = float32(cx0*x0 + cxt*float64(x[i]) + sigma*float64(z[i]))
	}
	return r
}

// CatV2TONOptions control one video try-on.
type CatV2TONOptions struct {
	// Frames is the person video, all at one size, a multiple of 16 on
	// each side (512 x 384 for 512-64K, 256 x 192 for 256-128K).
	Frames []image.Image
	// Masks mark each frame's pixels to repaint (true), row-major.
	Masks [][]bool
	// Pose is the DensePose video (the part-index visualisation CatV2TON's
	// AutoMasker makes with detectron2's DensePose and the VIRIDIS colour
	// map), one image per frame at the frames' size; nil runs without the
	// PoseNet.
	Pose []image.Image
	// Garment is fitted on white to the frames' size when it differs.
	Garment image.Image
	Steps   int // default 20
	// Guidance is classifier-free guidance on the garment (default 3,
	// CatV2TON's evaluation; 1 turns it off).
	Guidance float32
	// SliceFrames and PreFrames are the clip length and its overlap with
	// the previous clip, in frames (default 24 and 8; multiples of 4).
	SliceFrames, PreFrames int
	// NoAdaCN turns off the overlap and AdaCN (clips back to back).
	NoAdaCN bool
	// Repaint pastes the result into the person through the mask, its
	// edges softened by a box blur of width/50 (CatV2TON's --repaint).
	Repaint bool
	Seed    uint64
	// Inits and Noises replace the random starting latents of each clip and
	// the per-step DDPM noise (in order over all clips), to match a
	// reference run.
	Inits, Noises [][]float32
	OnStep        func(clip, step, steps int)

	// Test hooks: the masked video's latents (scaled), each clip's guided
	// predictions, the joined latents before decoding.
	onMasked  func(lat)
	onPred    func(clip, step int, pred []float32)
	onLatents func(lat)
}

// CatV2TONResult is the try-on video.
type CatV2TONResult struct {
	// Video is (T, H, W, 3) in [0, 1], F32 on the CPU: the repainted one
	// when Repaint is set; Unpainted the model's own output.
	Video, Unpainted *tensor.Tensor
	Clips            int
}

// Generate runs one video try-on.
func (m *CatV2TON) Generate(o CatV2TONOptions) (*CatV2TONResult, error) {
	if o.Steps == 0 {
		o.Steps = 20
	}
	if o.Guidance == 0 {
		o.Guidance = 3
	}
	if o.SliceFrames == 0 {
		o.SliceFrames = 24
	}
	if o.PreFrames == 0 && !o.NoAdaCN {
		o.PreFrames = 8
	}
	n := len(o.Frames)
	if n == 0 || len(o.Masks) != n {
		return nil, fmt.Errorf("catv2ton: %d frames and %d masks", n, len(o.Masks))
	}
	if o.Pose != nil && len(o.Pose) != n {
		return nil, fmt.Errorf("catv2ton: %d pose frames for %d frames", len(o.Pose), n)
	}
	if o.Pose != nil && m.Pose == nil {
		return nil, fmt.Errorf("catv2ton: a pose video, but the PoseNet was not loaded")
	}
	b0 := o.Frames[0].Bounds()
	W, H := b0.Dx(), b0.Dy()
	if q := m.VAE.Factor() * m.DiT.patch; W%q != 0 || H%q != 0 {
		return nil, fmt.Errorf("catv2ton: %d x %d is not a multiple of %d", W, H, q)
	}
	// The frames padded to a multiple of 4 with the last one (as
	// CatV2TON's evaluation does), then cut back.
	T := (n + 3) / 4 * 4
	HW := H * W
	src, mask, pose := make([]float32, 3*T*HW), make([]float32, 3*T*HW), []float32(nil)
	if o.Pose != nil {
		pose = make([]float32, 3*T*HW)
	}
	for t := range T {
		i := min(t, n-1)
		if b := o.Frames[i].Bounds(); b.Dx() != W || b.Dy() != H {
			return nil, fmt.Errorf("catv2ton: frame %d is %d x %d, frame 0 %d x %d", i, b.Dx(), b.Dy(), W, H)
		}
		if len(o.Masks[i]) != HW {
			return nil, fmt.Errorf("catv2ton: mask %d has %d values for %d x %d", i, len(o.Masks[i]), W, H)
		}
		rgb, _, _ := rgbBytes(o.Frames[i])
		var prgb []uint8
		if pose != nil {
			if b := o.Pose[i].Bounds(); b.Dx() != W || b.Dy() != H {
				return nil, fmt.Errorf("catv2ton: pose frame %d is %d x %d", i, b.Dx(), b.Dy())
			}
			prgb, _, _ = rgbBytes(o.Pose[i])
		}
		for p := range HW {
			mv := float32(0)
			if o.Masks[i][p] {
				mv = 1
			}
			for c := range 3 {
				k := (c*T+t)*HW + p
				src[k] = float32(rgb[3*p+c])/255*2 - 1
				mask[k] = mv
				if pose != nil {
					pose[k] = float32(prgb[3*p+c])/255*2 - 1
				}
			}
		}
	}
	gb := o.Garment.Bounds()
	grgb, _, _ := rgbBytes(o.Garment)
	if gb.Dx() != W || gb.Dy() != H {
		grgb = catvtonPad(grgb, gb.Dx(), gb.Dy(), W, H)
	}
	garment := make([]float32, 3*HW)
	for p := range HW {
		for c := range 3 {
			garment[c*HW+p] = (float32(grgb[3*p+c])/255 - 0.5) / 0.5
		}
	}
	out, clips, err := m.tryOn(src, mask, garment, pose, T, H, W, o)
	if err != nil {
		return nil, err
	}
	res := &CatV2TONResult{Clips: clips}
	toVideo := func(v []float32) (*tensor.Tensor, error) { // (3, T, H, W) in [−1, 1] → (n, H, W, 3) in [0, 1]
		r := make([]float32, n*HW*3)
		for t := range n {
			for p := range HW {
				for c := range 3 {
					r[(t*HW+p)*3+c] = v[(c*T+t)*HW+p]*0.5 + 0.5
				}
			}
		}
		return tensor.New(r, []int{n, H, W, 3}, device.CPU())
	}
	if res.Unpainted, err = toVideo(out); err != nil {
		return nil, err
	}
	res.Video = res.Unpainted
	if o.Repaint {
		if res.Video, err = toVideo(catv2tonRepaint(src, mask, out, T, H, W)); err != nil {
			return nil, err
		}
	}
	return res, nil
}

// CatV2TONSize is the frame size (width, height) a CatV2TON version was
// trained at: 384 x 512 for 512-64K, 192 x 256 for 256-128K.
func CatV2TONSize(version string) (int, int, error) {
	switch version {
	case "", "512-64K":
		return 384, 512, nil
	case "256-128K":
		return 192, 256, nil
	}
	return 0, 0, fmt.Errorf("catv2ton: version %q: 512-64K or 256-128K", version)
}

// CatV2TONCrop centre-crops img to w:h and resizes it (Lanczos) to w x h,
// as CatV2TON's evaluation prepares its frames.
func CatV2TONCrop(img image.Image, w, h int) image.Image {
	rgb, iw, ih := rgbBytes(img)
	c := catvtonCrop(rgb, iw, ih, w, h)
	im := image.NewRGBA(image.Rect(0, 0, w, h))
	for i := range w * h {
		copy(im.Pix[4*i:4*i+3], c[3*i:3*i+3])
		im.Pix[4*i+3] = 255
	}
	return im
}

// catv2tonRepaint is the evaluation's repaint: person·(1 − m) + result·m,
// m the mask box-blurred over k = W/50 (odd) pixels with zero padding
// (avg_pool2d counting the padding).
func catv2tonRepaint(person, mask, result []float32, T, H, W int) []float32 {
	k := W / 50
	if k%2 == 0 {
		k++
	}
	r := k / 2
	out := make([]float32, len(result))
	HW := H * W
	for ct := range 3 * T {
		m := mask[ct*HW : (ct+1)*HW]
		for y := range H {
			for x := range W {
				var s float32
				for dy := -r; dy <= r; dy++ {
					for dx := -r; dx <= r; dx++ {
						if yy, xx := y+dy, x+dx; yy >= 0 && yy < H && xx >= 0 && xx < W {
							s += m[yy*W+xx]
						}
					}
				}
				a := s / float32(k*k)
				i := ct*HW + y*W + x
				out[i] = person[i]*(1-a) + result[i]*a
			}
		}
	}
	return out
}

// lat is a latent video on the host: (C, T, h, w).
type lat struct {
	v          []float32
	C, T, h, w int
}

func (a lat) frames(start, n int) lat {
	r := lat{make([]float32, a.C*n*a.h*a.w), a.C, n, a.h, a.w}
	hw := a.h * a.w
	for c := range a.C {
		copy(r.v[c*n*hw:(c+1)*n*hw], a.v[(c*a.T+start)*hw:(c*a.T+start+n)*hw])
	}
	return r
}

func (a lat) set(start int, b lat) {
	hw := a.h * a.w
	for c := range a.C {
		copy(a.v[(c*a.T+start)*hw:(c*a.T+start+b.T)*hw], b.v[c*b.T*hw:(c+1)*b.T*hw])
	}
}

func catT(parts ...lat) lat {
	T := 0
	for _, p := range parts {
		T += p.T
	}
	a := parts[0]
	r := lat{make([]float32, a.C*T*a.h*a.w), a.C, T, a.h, a.w}
	t := 0
	for _, p := range parts {
		r.set(t, p)
		t += p.T
	}
	return r
}

func (m *CatV2TON) encode(v []float32, T, H, W int) (lat, error) {
	x, err := tensor.New(v, []int{1, 3, T, H, W}, m.dev)
	if err != nil {
		return lat{}, err
	}
	e, err := m.VAE.EncodeMean(x)
	if err != nil {
		return lat{}, err
	}
	h, err := toF32Host(e)
	if err != nil {
		return lat{}, err
	}
	s := float32(m.VAE.Cfg.ScalingFactor)
	for i := range h {
		h[i] *= s
	}
	return lat{h, e.Dim(1), e.Dim(2), e.Dim(3), e.Dim(4)}, nil
}

// tryOn is V2TONPipeline.video_try_on on (3, T, H, W) tensors in [−1, 1]
// (the mask in [0, 1]); returns the video (3, T, H, W) in [−1, 1].
func (m *CatV2TON) tryOn(src, mask, garment, pose []float32, T, H, W int, o CatV2TONOptions) ([]float32, int, error) {
	masked := make([]float32, len(src))
	for i, v := range src {
		if mask[i] < 0.5 {
			masked[i] = v
		} else {
			masked[i] = -1
		}
	}
	srcLat, err := m.encode(masked, T, H, W)
	if err != nil {
		return nil, 0, err
	}
	if o.onMasked != nil {
		o.onMasked(srcLat.frames(0, srcLat.T))
	}
	maskLat, err := m.encode(mask, T, H, W)
	if err != nil {
		return nil, 0, err
	}
	condMask, err := m.encode(make([]float32, 3*H*W), 1, H, W)
	if err != nil {
		return nil, 0, err
	}
	cond, err := m.encode(garment, 1, H, W)
	if err != nil {
		return nil, 0, err
	}
	var poseLat lat
	if pose != nil {
		if poseLat, err = m.encode(pose, T, H, W); err != nil {
			return nil, 0, err
		}
	}
	pre := o.PreFrames
	if o.NoAdaCN {
		pre = 0
	}
	total, slice := srcLat.T, o.SliceFrames/4
	pre /= 4
	if slice <= 0 || pre >= slice {
		return nil, 0, fmt.Errorf("catv2ton: clips of %d frames overlapping by %d", o.SliceFrames, o.PreFrames)
	}
	if !o.NoAdaCN && pre == 0 {
		return nil, 0, fmt.Errorf("catv2ton: AdaCN needs an overlap of at least 4 frames")
	}
	rng := rand.New(rand.NewPCG(o.Seed, o.Seed^0x9e3779b97f4a7c15))
	normal := func(n int) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(rng.NormFloat64())
		}
		return v
	}
	noiseAt := 0
	var out lat
	have := false
	start, end := 0, min(slice, total)
	clip := 0
	for end <= total {
		n := end - start
		srcS, maskS := srcLat.frames(start, n), maskLat.frames(start, n)
		var poseS *lat
		if pose != nil {
			p := poseLat.frames(start, n)
			poseS = &p
		}
		if start > 0 && pre > 0 {
			// The clip's first frames are the previous clip's result, kept
			// (mask latent of the garment frame's: zeros encoded); written
			// back into the whole video's latents, as the original slices
			// views of them.
			srcS.set(0, out.frames(start, pre))
			for t := range pre {
				maskS.set(t, condMask)
			}
			srcLat.set(start, srcS.frames(0, pre))
			maskLat.set(start, maskS.frames(0, pre))
		}
		var init []float32
		if clip < len(o.Inits) {
			init = o.Inits[clip]
		} else {
			init = normal(srcS.C * (n + 1) * srcS.h * srcS.w)
		}
		noise := func(k int) []float32 {
			if noiseAt < len(o.Noises) {
				noiseAt++
				return o.Noises[noiseAt-1]
			}
			return normal(k)
		}
		res, err := m.denoise(srcS, maskS, cond, condMask, poseS, init, noise, o, clip)
		if err != nil {
			return nil, 0, err
		}
		if have {
			if !o.NoAdaCN {
				ov := out.T - start
				if ov <= 0 || ov > res.T {
					return nil, 0, fmt.Errorf("catv2ton: clip %d overlaps by %d frames", clip, ov)
				}
				or := res.frames(0, ov)
				oo := out.frames(out.T-ov, ov)
				hw := res.h * res.w
				for c := range res.C {
					cm, cs := meanStd(or.v[c*ov*hw : (c+1)*ov*hw])
					sm, ss := meanStd(oo.v[c*ov*hw : (c+1)*ov*hw])
					norm := func(v []float32) {
						for i := range v {
							v[i] = (v[i]-cm)/cs*ss + sm
						}
					}
					norm(or.v[c*ov*hw : (c+1)*ov*hw])
					norm(res.v[(c*res.T+ov)*hw : (c+1)*res.T*hw])
				}
				out = catT(out.frames(0, out.T-ov), or, res.frames(ov, res.T-ov))
			} else if out.T > start {
				out = catT(out, res.frames(out.T-start, res.T-(out.T-start)))
			} else {
				out = catT(out, res)
			}
		} else {
			out, have = res, true
		}
		clip++
		if end == total {
			break
		}
		start, end = start+slice-pre, end+slice-pre
		if end > total && start < total {
			end = total
			start = total - slice
		}
	}
	if o.onLatents != nil {
		o.onLatents(out)
	}
	video, err := m.decodeLatents(out)
	if err != nil {
		return nil, 0, err
	}
	return video, clip, nil
}

// meanStd is a channel's mean and √(unbiased variance + 1e-5) (adacn_params).
func meanStd(v []float32) (float32, float32) {
	var s float64
	for _, a := range v {
		s += float64(a)
	}
	mu := s / float64(len(v))
	var q float64
	for _, a := range v {
		q += (float64(a) - mu) * (float64(a) - mu)
	}
	return float32(mu), float32(math.Sqrt(q/float64(len(v)-1) + 1e-5))
}

// decodeLatents is V2TONPipeline.decode_latents: decode, clamp, and when
// there are more latent frames than mini_batch_encoder, smooth_output:
// the frames between the first mbe/2 and the last mbe − mbe/2 encoded
// (mean) and decoded again and averaged in; clamped again.
func (m *CatV2TON) decodeLatents(z lat) ([]float32, error) {
	inv := float32(1 / m.VAE.Cfg.ScalingFactor) // 1 / scaling_factor * latents
	zv := make([]float32, len(z.v))
	for i, a := range z.v {
		zv[i] = inv * a
	}
	zt, err := tensor.New(zv, []int{1, z.C, z.T, z.h, z.w}, m.dev)
	if err != nil {
		return nil, err
	}
	d, err := m.VAE.Decode(zt)
	if err != nil {
		return nil, err
	}
	T, H, W := d.Dim(2), d.Dim(3), d.Dim(4)
	video, err := toF32Host(d)
	if err != nil {
		return nil, err
	}
	clamp := func(v []float32) {
		for i, a := range v {
			v[i] = max(-1, min(1, a))
		}
	}
	clamp(video)
	mbe := m.VAE.Cfg.MiniBatchEncoder
	if z.T > mbe && T > mbe {
		b, a := mbe/2, mbe-mbe/2
		mid := lat{video, 3, T, H, W}.frames(b, T-b-a)
		x, err := tensor.New(mid.v, []int{1, 3, mid.T, H, W}, m.dev)
		if err != nil {
			return nil, err
		}
		e, err := m.VAE.EncodeMean(x)
		if err != nil {
			return nil, err
		}
		dd, err := m.VAE.Decode(e)
		if err != nil {
			return nil, err
		}
		if dd.Dim(2) != mid.T {
			return nil, fmt.Errorf("catv2ton: smoothing decoded %d frames for %d", dd.Dim(2), mid.T)
		}
		mv, err := toF32Host(dd)
		if err != nil {
			return nil, err
		}
		for i := range mid.v {
			mid.v[i] = (mid.v[i] + mv[i]) / 2
		}
		lat{video, 3, T, H, W}.set(b, mid)
		clamp(video)
	}
	return video, nil
}

// denoise is V2TONPipeline.denoising for one clip: the garment frame in
// front of the clip's latents (its mask latent: encoded zeros), the
// unconditional batch with a zero garment latent, DDPM from init.
func (m *CatV2TON) denoise(masked, mask, cond, condMask lat, pose *lat, init []float32, noise func(int) []float32, o CatV2TONOptions, clip int) (lat, error) {
	cfg := o.Guidance > 1
	F, h, w, C := masked.T+1, masked.h, masked.w, masked.C
	maskedCat, maskCat := catT(cond, masked), catT(condMask, mask)
	n := C * F * h * w
	if len(init) != n {
		return lat{}, fmt.Errorf("catv2ton: clip %d starts from %d values, want %d", clip, len(init), n)
	}
	inpaint := append(append([]float32(nil), maskCat.v...), maskedCat.v...) // (8, F, h, w)
	B := 1
	if cfg {
		zero := lat{make([]float32, len(cond.v)), C, 1, h, w}
		un := catT(zero, masked)
		inpaint = append(append(append([]float32(nil), maskCat.v...), un.v...), inpaint...)
		B = 2
	}
	ip, err := tensor.New(inpaint, []int{B, 2 * C, F, h, w}, m.dev)
	if err != nil {
		return lat{}, err
	}
	var pin *tensor.Tensor
	if pose != nil {
		if pin, err = tensor.New(catT(condMask, *pose).v, []int{1, C, F, h, w}, m.dev); err != nil {
			return lat{}, err
		}
	}
	x := append([]float32(nil), init...)
	ts := m.sched.timesteps(o.Steps)
	for i, t := range ts {
		op := &iop{}
		c := m.DiT.cond(op, float32(t), h*8, w*8)
		var pe *tensor.Tensor
		if pin != nil {
			pc := m.Pose.cond(op, float32(t), h*8, w*8)
			pe = m.Pose.forward(op, pin, pc, nil)
			if cfg {
				pe = op.cat(0, pe, pe)
			}
		}
		xt := op.do(func() (*tensor.Tensor, error) { return tensor.New(x, []int{1, C, F, h, w}, m.dev) })
		if cfg {
			xt = op.cat(0, xt, xt)
		}
		y := m.DiT.forward(op, op.cat(1, xt, ip), c, pe)
		y = op.do(func() (*tensor.Tensor, error) { return narrowContig(y, 1, 0, C) })
		if op.err != nil {
			return lat{}, fmt.Errorf("catv2ton clip %d step %d: %w", clip, i, op.err)
		}
		pred, err := toF32Host(y)
		if err != nil {
			return lat{}, err
		}
		if cfg {
			u, cc := pred[:n], pred[n:]
			g := o.Guidance
			for j := range u {
				u[j] = u[j] + g*(cc[j]-u[j])
			}
			pred = u
		}
		if o.onPred != nil {
			o.onPred(clip, i, pred)
		}
		prev := -1
		if i+1 < len(ts) {
			prev = ts[i+1]
		}
		z := noise(n)
		if len(z) != n {
			return lat{}, fmt.Errorf("catv2ton: step noise of %d values, want %d", len(z), n)
		}
		x = m.sched.step(t, prev, x, pred, z)
		if o.OnStep != nil {
			o.OnStep(clip, i, len(ts))
		}
	}
	return lat{x, C, F, h, w}.frames(1, F-1), nil
}
