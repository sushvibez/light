package models

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// CogVideoXConfig is diffusers' CogVideoXTransformer3DModel config
// (zai-org/CogVideoX-5b).
type CogVideoXConfig struct {
	NumHeads         int     `json:"num_attention_heads"`
	HeadDim          int     `json:"attention_head_dim"`
	InChannels       int     `json:"in_channels"`
	OutChannels      int     `json:"out_channels"`
	FlipSinToCos     *bool   `json:"flip_sin_to_cos"`
	FreqShift        float64 `json:"freq_shift"`
	TimeEmbedDim     int     `json:"time_embed_dim"`
	OfsEmbedDim      *int    `json:"ofs_embed_dim"`
	TextDim          int     `json:"text_embed_dim"`
	NumLayers        int     `json:"num_layers"`
	AttentionBias    *bool   `json:"attention_bias"`
	SampleWidth      int     `json:"sample_width"`
	SampleHeight     int     `json:"sample_height"`
	SampleFrames     int     `json:"sample_frames"`
	PatchSize        int     `json:"patch_size"`
	PatchSizeT       *int    `json:"patch_size_t"`
	MaxTextLen       int     `json:"max_text_seq_length"`
	Activation       string  `json:"activation_fn"`
	TimestepAct      string  `json:"timestep_activation_fn"`
	ElementwiseAff   *bool   `json:"norm_elementwise_affine"`
	NormEps          float64 `json:"norm_eps"`
	RotaryPos        bool    `json:"use_rotary_positional_embeddings"`
	LearnedPos       bool    `json:"use_learned_positional_embeddings"`
	PatchBias        *bool   `json:"patch_bias"`
	TemporalCompress int     `json:"temporal_compression_ratio"`
	SpatialInterp    float64 `json:"spatial_interpolation_scale"`
	TemporalInterp   float64 `json:"temporal_interpolation_scale"`
}

func (c CogVideoXConfig) inner() int { return c.NumHeads * c.HeadDim }

// PatchT is the temporal patch size: patch_size_t (CogVideoX 1.5), else 1.
func (c CogVideoXConfig) PatchT() int {
	if c.PatchSizeT == nil {
		return 1
	}
	return *c.PatchSizeT
}

// Ofs reports whether the transformer has the ofs embedding (CogVideoX
// 1.5's image to video).
func (c CogVideoXConfig) Ofs() bool { return c.OfsEmbedDim != nil && *c.OfsEmbedDim > 0 }

// ReadCogVideoXConfig reads dir/config.json and checks what is supported:
// per-frame patches with RoPE (CogVideoX-5B), RoPE plus the learned
// position table (CogVideoX-5B-I2V, whose in_channels are doubled for the
// image latents) or the sin-cos position table (CogVideoX-2B); and
// CogVideoX 1.5's temporal patches (patch_size_t, a Linear patch
// embedding) with RoPE over the patch grid and, for its image to video,
// the ofs embedding.
func ReadCogVideoXConfig(dir string) (CogVideoXConfig, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return CogVideoXConfig{}, err
	}
	c := CogVideoXConfig{NumHeads: 30, HeadDim: 64, InChannels: 16, OutChannels: 16, TimeEmbedDim: 512,
		TextDim: 4096, NumLayers: 30, SampleWidth: 90, SampleHeight: 60, SampleFrames: 49, PatchSize: 2,
		MaxTextLen: 226, Activation: "gelu-approximate", TimestepAct: "silu", NormEps: 1e-5, TemporalCompress: 4,
		SpatialInterp: 1.875, TemporalInterp: 1}
	if err := json.Unmarshal(raw, &c); err != nil {
		return c, fmt.Errorf("cogvideox config.json: %w", err)
	}
	f := func(p *bool) bool { return p == nil || *p }
	switch {
	case !c.RotaryPos && c.LearnedPos:
		return c, fmt.Errorf("cogvideox: learned positional embeddings need RoPE")
	case !c.RotaryPos && (c.HeadDim*c.NumHeads)%16 != 0:
		return c, fmt.Errorf("cogvideox: sin-cos positions need an inner dim divisible by 16")
	case c.PatchSizeT != nil && (*c.PatchSizeT < 1 || !c.RotaryPos || c.LearnedPos):
		// diffusers' 1.5 code paths: RoPE over the patch grid, no position table
		return c, fmt.Errorf("cogvideox: patch_size_t %d needs RoPE without a learned position table", *c.PatchSizeT)
	case c.Activation != "gelu-approximate" || c.TimestepAct != "silu":
		return c, fmt.Errorf("cogvideox: activations %q / %q not supported", c.Activation, c.TimestepAct)
	// patch_bias only reaches the 1.0 Conv2d; 1.5's Linear always has a bias.
	case !f(c.FlipSinToCos) || c.FreqShift != 0 || !f(c.ElementwiseAff) || !f(c.AttentionBias) || (!f(c.PatchBias) && c.PatchSizeT == nil):
		return c, fmt.Errorf("cogvideox: unsupported config %+v", c)
	case c.HeadDim%8 != 0 || c.NumHeads < 1 || c.PatchSize < 1 || c.SampleWidth < c.PatchSize || c.SampleHeight < c.PatchSize:
		return c, fmt.Errorf("cogvideox: unsupported config %+v", c)
	}
	return c, nil
}

// cogLN is a LayerNorm's weight and bias.
type cogLN struct{ W, B *tensor.Tensor }

// cogBlock is CogVideoXBlock: the expert adaptive LayerNorm
// (CogVideoXLayerNormZero: one LayerNorm, separate timestep shift, scale
// and gate for the video and the text tokens) before full attention over
// [text; video] and before the shared GELU MLP.
type cogBlock struct {
	Mod1, Mod2   *nn.Linear // norm{1,2}.linear: time_embed_dim -> 6D
	Norm1, Norm2 cogLN
	Q, K, V, Out *nn.Linear
	NormQ, NormK cogLN // per-head LayerNorm (eps 1e-6)
	FF1, FF2     *nn.Linear
	numHeads     int
}

// CogVideoXTransformer is CogVideoX's diffusion transformer
// (CogVideoXTransformer3DModel): a p x p patch embedding of each latent
// frame and a projection of the T5 states, a sinusoidal timestep embedding,
// blocks of full 3D attention over [text; video] with a 3-axis RoPE
// (frames, rows, columns over a grid fitted to the training resolution) on
// the video queries and keys, then a final LayerNorm, the timestep-modulated
// output norm and unpatchify. CogVideoX 1.5 patches pt frames at once
// (a Linear over pt·p·p·C) and places RoPE on the patch grid's integer
// positions.
type CogVideoXTransformer struct {
	Cfg            CogVideoXConfig
	PatchEmbed     *nn.Linear // Conv2d with kernel = stride as (D, C·p·p)
	TextProj       *nn.Linear
	TimeL1, TimeL2 *nn.Linear
	// OfsL1, OfsL2 are CogVideoX 1.5 image to video's ofs embedding (nil
	// without one), added to the timestep embedding for the value Ofs (2,
	// as CogVideoXImageToVideoPipeline passes it).
	OfsL1, OfsL2 *nn.Linear
	Ofs          float32
	Blocks       []*cogBlock
	NormFinal    cogLN
	OutMod       *nn.Linear // norm_out.linear: time_embed_dim -> 2D (shift, scale)
	NormOut      cogLN
	ProjOut      *nn.Linear
	// PosEmbed is the learned position table (1, max_text_seq_length +
	// patches, D) of CogVideoX-5B-I2V (patch_embed.pos_embedding), nil
	// without one.
	PosEmbed *tensor.Tensor
	rope     *wanRoPE
	sincos   *cogSinCos
}

// cogSinCos caches the sin-cos position table of one grid.
type cogSinCos struct {
	f, h, w int
	dev     device.Device
	t       *tensor.Tensor
}

// LoadCogVideoXTransformer loads a CogVideoXTransformer3DModel folder
// (config.json and safetensors shards). Weights are stored as
// nn.WeightStorage says (F32, or 16-bit under nn.WithWeightStorage16*); the
// timestep embedder, the modulation linears and the norms stay F32.
func LoadCogVideoXTransformer(dir string, dev device.Device) (*CogVideoXTransformer, error) {
	cfg, err := ReadCogVideoXConfig(dir)
	if err != nil {
		return nil, err
	}
	hf, err := loadCheckpointTensors(dir)
	if err != nil {
		return nil, err
	}
	D, p, pt := cfg.inner(), cfg.PatchSize, cfg.PatchT()
	wdt, mixed := nn.WeightStorage(D)
	var lerr error
	lin := func(name string, in, out int, keep32 bool) *nn.Linear {
		if lerr != nil {
			return nil
		}
		l, e := nn.NewLinearPlaceholder(in, out, true, dev)
		if e != nil {
			lerr = e
			return nil
		}
		w, mx := wdt, mixed
		if keep32 {
			w, mx = dtype.F32, false
		}
		if e := wanLinear(l, hf, name, dev, w, mx, false, true); e != nil {
			lerr = fmt.Errorf("%s: %w", name, e)
			return nil
		}
		return l
	}
	vec := func(name string, n int) *tensor.Tensor {
		if lerr != nil {
			return nil
		}
		t, e := tensor.Zeros(dtype.F32, []int{n}, dev)
		if e == nil {
			if src, ok := hf[name]; !ok || src.NumElements() != n {
				e = fmt.Errorf("missing or mis-sized tensor %q", name)
			} else {
				e = copyExactCast(t, hf, name)
			}
		}
		if e != nil {
			lerr = e
		}
		return t
	}
	ln := func(name string, n int) cogLN { return cogLN{vec(name+".weight", n), vec(name+".bias", n)} }
	if w, ok := hf["patch_embed.proj.weight"]; ok && w.Rank() == 4 {
		if hf["patch_embed.proj.weight"], err = w.Reshape(w.Dim(0), w.NumElements()/w.Dim(0)); err != nil {
			return nil, err
		}
	}
	m := &CogVideoXTransformer{Cfg: cfg}
	m.PatchEmbed = lin("patch_embed.proj", cfg.InChannels*pt*p*p, D, false)
	m.TextProj = lin("patch_embed.text_proj", cfg.TextDim, D, false)
	m.TimeL1 = lin("time_embedding.linear_1", D, cfg.TimeEmbedDim, true)
	m.TimeL2 = lin("time_embedding.linear_2", cfg.TimeEmbedDim, cfg.TimeEmbedDim, true)
	if cfg.Ofs() {
		od := *cfg.OfsEmbedDim
		m.OfsL1 = lin("ofs_embedding.linear_1", od, od, true)
		m.OfsL2 = lin("ofs_embedding.linear_2", od, od, true)
		m.Ofs = 2
	}
	ff := 4 * D
	for i := range cfg.NumLayers {
		pre := fmt.Sprintf("transformer_blocks.%d.", i)
		m.Blocks = append(m.Blocks, &cogBlock{
			Mod1: lin(pre+"norm1.linear", cfg.TimeEmbedDim, 6*D, true), Norm1: ln(pre+"norm1.norm", D),
			Mod2: lin(pre+"norm2.linear", cfg.TimeEmbedDim, 6*D, true), Norm2: ln(pre+"norm2.norm", D),
			Q: lin(pre+"attn1.to_q", D, D, false), K: lin(pre+"attn1.to_k", D, D, false),
			V: lin(pre+"attn1.to_v", D, D, false), Out: lin(pre+"attn1.to_out.0", D, D, false),
			NormQ: ln(pre+"attn1.norm_q", cfg.HeadDim), NormK: ln(pre+"attn1.norm_k", cfg.HeadDim),
			FF1: lin(pre+"ff.net.0.proj", D, ff, false), FF2: lin(pre+"ff.net.2", ff, D, false),
			numHeads: cfg.NumHeads,
		})
	}
	m.NormFinal = ln("norm_final", D)
	m.OutMod = lin("norm_out.linear", cfg.TimeEmbedDim, 2*D, true)
	m.NormOut = ln("norm_out.norm", D)
	m.ProjOut = lin("proj_out", D, cfg.OutChannels*pt*p*p, false)
	if cfg.LearnedPos && lerr == nil {
		pe, ok := hf["patch_embed.pos_embedding"]
		F := (cfg.SampleFrames-1)/cfg.TemporalCompress + 1
		n := cfg.MaxTextLen + F*(cfg.SampleHeight/p)*(cfg.SampleWidth/p)
		if !ok || pe.NumElements() != n*D {
			return nil, fmt.Errorf("LoadCogVideoXTransformer: patch_embed.pos_embedding missing or not (1, %d, %d)", n, D)
		}
		if m.PosEmbed, err = tensor.Zeros(dtype.F32, []int{1, n, D}, dev); err != nil {
			return nil, err
		}
		if err := copyExactCast(m.PosEmbed, hf, "patch_embed.pos_embedding"); err != nil {
			return nil, err
		}
	}
	if lerr != nil {
		return nil, fmt.Errorf("LoadCogVideoXTransformer: %w", lerr)
	}
	return m, nil
}

// torchLinspace32 is torch.linspace(start, end, n) at float32: start +
// step·i in the first half, end − step·(n − 1 − i) in the second.
func torchLinspace32(start, end float32, n int) []float32 {
	out := make([]float32, n)
	if n == 1 {
		out[0] = start
		return out
	}
	step := float32((end - start) / float32(n-1))
	for i := range n {
		if i < n/2 {
			out[i] = start + float32(step*float32(i))
		} else {
			out[i] = end - float32(step*float32(n-1-i))
		}
	}
	return out
}

// pyRound is Python's round to an int (half to even).
func pyRound(x float64) int { return int(math.RoundToEven(x)) }

// CogVideoXRoPEPositions are the frame, row and column positions the
// pipeline's _prepare_rotary_positional_embeddings gives a grid of f x h x w
// patches: rows and columns spread over the part of the training grid
// (sample_height / p x sample_width / p) the grid's aspect ratio fills,
// get_resize_crop_region_for_grid and get_3d_rotary_pos_embed's linspace.
// CogVideoX 1.5 (patch_size_t) takes the grid's integer positions
// (grid_type="slice"), f counting temporal patches.
func (c CogVideoXConfig) CogVideoXRoPEPositions(f, h, w int) (pt, ph, pw []float32) {
	bw, bh := c.SampleWidth/c.PatchSize, c.SampleHeight/c.PatchSize
	if c.PatchSizeT != nil {
		ar := func(n int) []float32 {
			out := make([]float32, n)
			for i := range out {
				out[i] = float32(i)
			}
			return out
		}
		return ar(f), ar(h), ar(w)
	}
	var rh, rw int
	if float64(h)/float64(w) > float64(bh)/float64(bw) {
		rh, rw = bh, pyRound(float64(bh)/float64(h)*float64(w))
	} else {
		rw, rh = bw, pyRound(float64(bw)/float64(w)*float64(h))
	}
	top, left := pyRound(float64(bh-rh)/2), pyRound(float64(bw-rw)/2)
	stopH, stopW := float64(top+rh), float64(left+rw)
	ph = torchLinspace32(float32(top), float32(stopH*float64(h-1)/float64(h)), h)
	pw = torchLinspace32(float32(left), float32(stopW*float64(w-1)/float64(w)), w)
	pt = torchLinspace32(0, float32(float64(f)*float64(f-1)/float64(f)), f)
	return pt, ph, pw
}

// ropeTables are the cos / sin (1, f·h·w, 1, Dh) of get_3d_rotary_pos_embed:
// Dh/4 dims for the frame, 3Dh/8 each for the row and the column, θ =
// 10000, computed at float32 as diffusers does, each angle's cos and sin
// repeated for the interleaved pair it rotates.
func (m *CogVideoXTransformer) ropeTables(f, h, w int, dev device.Device) (*tensor.Tensor, *tensor.Tensor, error) {
	if r := m.rope; r != nil && r.f == f && r.h == h && r.w == w && r.dev.SameAs(dev) {
		return r.cos, r.sin, nil
	}
	Dh := m.Cfg.HeadDim
	if bh, bw := m.Cfg.SampleHeight/m.Cfg.PatchSize, m.Cfg.SampleWidth/m.Cfg.PatchSize; m.Cfg.PatchSizeT != nil && (h > bh || w > bw) {
		// diffusers slices the training grid's tables, which then do not cover the grid
		return nil, nil, fmt.Errorf("cogvideox: a %d x %d patch grid exceeds the training grid %d x %d (%d x %d pixels)",
			w, h, bw, bh, 8*m.Cfg.SampleWidth, 8*m.Cfg.SampleHeight)
	}
	dims := [3]int{Dh / 4, Dh / 8 * 3, Dh / 8 * 3}
	pt, ph, pw := m.Cfg.CogVideoXRoPEPositions(f, h, w)
	axis := func(pos []float32, d int) (cs, sn []float32) {
		cs, sn = make([]float32, len(pos)*d), make([]float32, len(pos)*d)
		for i, p := range pos {
			for j := range d / 2 {
				e := float32(float32(2*j) / float32(d))
				fr := float32(1) / float32(math.Pow(10000, float64(e)))
				a := float64(float32(p * fr))
				c, s := float32(math.Cos(a)), float32(math.Sin(a))
				cs[i*d+2*j], cs[i*d+2*j+1] = c, c
				sn[i*d+2*j], sn[i*d+2*j+1] = s, s
			}
		}
		return cs, sn
	}
	tc, ts := axis(pt, dims[0])
	hc, hs := axis(ph, dims[1])
	wc, ws := axis(pw, dims[2])
	S := f * h * w
	cs, sn := make([]float32, 0, S*Dh), make([]float32, 0, S*Dh)
	for i := range f {
		for j := range h {
			for k := range w {
				cs = append(cs, tc[i*dims[0]:(i+1)*dims[0]]...)
				cs = append(cs, hc[j*dims[1]:(j+1)*dims[1]]...)
				cs = append(cs, wc[k*dims[2]:(k+1)*dims[2]]...)
				sn = append(sn, ts[i*dims[0]:(i+1)*dims[0]]...)
				sn = append(sn, hs[j*dims[1]:(j+1)*dims[1]]...)
				sn = append(sn, ws[k*dims[2]:(k+1)*dims[2]]...)
			}
		}
	}
	cos, err := tensor.New(cs, []int{1, S, 1, Dh}, dev)
	if err != nil {
		return nil, nil, err
	}
	sin, err := tensor.New(sn, []int{1, S, 1, Dh}, dev)
	if err != nil {
		return nil, nil, err
	}
	m.rope = &wanRoPE{f: f, h: h, w: w, dev: dev, cos: cos, sin: sin}
	return cos, sin, nil
}

// CogVideoXSinCos is get_3d_sincos_pos_embed's table (f·h·w, D) at float64,
// as CogVideoXPatchEmbed builds it for a grid of f x h x w patches: per
// patch, the frame's 1D table over D/4 dims, then over 3D/8 dims each the
// column's and the row's, positions divided by the interpolation scales
// at float32. A 1D table over d dims is [sin(p·ω) | cos(p·ω)], ω_k =
// 10000^(−k/(d/2)).
func (c CogVideoXConfig) CogVideoXSinCos(f, h, w int) []float64 {
	D := c.inner()
	dt, ds := D/4, 3*D/4/2
	one := func(out []float64, d int, p float32) {
		for k := range d / 2 {
			om := 1 / math.Pow(10000, float64(k)/(float64(d)/2))
			a := float64(p) * om
			out[k], out[d/2+k] = math.Sin(a), math.Cos(a)
		}
	}
	si, ti := float32(c.SpatialInterp), float32(c.TemporalInterp)
	tab := make([]float64, f*h*w*D)
	for t := range f {
		for i := range h {
			for j := range w {
				row := tab[((t*h+i)*w+j)*D:][:D]
				one(row[:dt], dt, float32(t)/ti)
				one(row[dt:dt+ds], ds, float32(j)/si)
				one(row[dt+ds:], ds, float32(i)/si)
			}
		}
	}
	return tab
}

// addPositions adds CogVideoXPatchEmbed's position table to the projected
// video tokens hx (1, F·h·w, D) and text tokens c (1, L, D) of a latent
// clip of F frames of H x W (h x w patches): none with RoPE alone; with a
// learned table (CogVideoX-5B-I2V) its text and video rows when the clip
// has the training frame count, else, as diffusers does, the sin-cos
// table, which also serves the 2B (no text rows).
func (m *CogVideoXTransformer) addPositions(hx, c *tensor.Tensor, F, h, w, H, W int) (*tensor.Tensor, *tensor.Tensor, error) {
	cfg := m.Cfg
	if cfg.RotaryPos && !cfg.LearnedPos {
		return hx, c, nil
	}
	if cfg.LearnedPos && (H != cfg.SampleHeight || W != cfg.SampleWidth) {
		return nil, nil, fmt.Errorf("cogvideox: the learned position table fixes the latent size to %d x %d (%d x %d pixels), not %d x %d",
			cfg.SampleWidth, cfg.SampleHeight, 8*cfg.SampleWidth, 8*cfg.SampleHeight, W, H)
	}
	dev := hx.Device()
	var err error
	if cfg.LearnedPos && (F-1)*cfg.TemporalCompress+1 == cfg.SampleFrames {
		L := c.Dim(1)
		if L != cfg.MaxTextLen {
			return nil, nil, fmt.Errorf("cogvideox: the learned position table needs %d text tokens, not %d", cfg.MaxTextLen, L)
		}
		pt, err := narrowContig(m.PosEmbed, 1, 0, L)
		if err != nil {
			return nil, nil, err
		}
		pv, err := narrowContig(m.PosEmbed, 1, L, F*h*w)
		if err != nil {
			return nil, nil, err
		}
		if c, err = ops.Add(c, pt); err != nil {
			return nil, nil, err
		}
		hx, err = ops.Add(hx, pv)
		return hx, c, err
	}
	sc := m.sincos
	if sc == nil || sc.f != F || sc.h != h || sc.w != w || !sc.dev.SameAs(dev) {
		tab := cfg.CogVideoXSinCos(F, h, w)
		t32 := make([]float32, len(tab))
		for i, v := range tab {
			t32[i] = float32(v)
		}
		t, err := tensor.New(t32, []int{1, F * h * w, cfg.inner()}, dev)
		if err != nil {
			return nil, nil, err
		}
		sc = &cogSinCos{f: F, h: h, w: w, dev: dev, t: t}
		m.sincos = sc
	}
	if hx, err = ops.Add(hx, sc.t); err != nil {
		return nil, nil, err
	}
	return hx, c, nil
}

// adaNorm is LayerNorm(x) · (1 + scale) + shift.
func adaNorm(x *tensor.Tensor, n cogLN, eps float64, shift, scale *tensor.Tensor) (*tensor.Tensor, error) {
	y, err := ops.LayerNorm(x, n.W, n.B, eps)
	if err != nil {
		return nil, err
	}
	s1, err := ops.Affine(scale, 1, 1)
	if err != nil {
		return nil, err
	}
	if y, err = ops.Mul(y, s1); err != nil {
		return nil, err
	}
	return ops.Add(y, shift)
}

// headsLN projects x (1, S, D) with l to (1, S, H, Dh), LayerNorm-ed per
// head when n is set.
func headsLN(l *nn.Linear, n *cogLN, x *tensor.Tensor, H int) (*tensor.Tensor, error) {
	y, err := l.Forward(x)
	if err != nil {
		return nil, err
	}
	if y, err = y.Reshape(x.Dim(0), x.Dim(1), H, x.Dim(2)/H); err != nil {
		return nil, err
	}
	if n == nil {
		return y, nil
	}
	return ops.LayerNorm(y, n.W, n.B, 1e-6)
}

// attn is CogVideoXAttnProcessor2_0 over j = [text; video] (L text tokens):
// RoPE on the video queries and keys only (none when cos is nil: the 2B).
func (b *cogBlock) attn(j *tensor.Tensor, L int, cos, sin *tensor.Tensor) (*tensor.Tensor, error) {
	rope := func(t *tensor.Tensor) (*tensor.Tensor, error) {
		S := t.Dim(1)
		txt, err := narrowContig(t, 1, 0, L)
		if err != nil {
			return nil, err
		}
		vid, err := narrowContig(t, 1, L, S-L)
		if err != nil {
			return nil, err
		}
		if vid, err = applyFluxRoPE(vid, cos, sin); err != nil {
			return nil, err
		}
		return ops.Concat([]*tensor.Tensor{txt, vid}, 1)
	}
	q, err := headsLN(b.Q, &b.NormQ, j, b.numHeads)
	if err != nil {
		return nil, err
	}
	k, err := headsLN(b.K, &b.NormK, j, b.numHeads)
	if err != nil {
		return nil, err
	}
	if cos != nil {
		if q, err = rope(q); err != nil {
			return nil, err
		}
		if k, err = rope(k); err != nil {
			return nil, err
		}
	}
	v, err := headsLN(b.V, nil, j, b.numHeads)
	if err != nil {
		return nil, err
	}
	if b.Q.Mixed16 && b.Q.W.DType() == dtype.F16 && device.IsCUDA(q.Device()) {
		// FP16 weights (the 2B): attention on FP16 tensor cores as diffusers
		// runs it, not BF16 (3 mantissa bits fewer)
		if o, ok, err := attendF16(q, k, v); err != nil || ok {
			if err != nil {
				return nil, err
			}
			return b.Out.Forward(o)
		}
	}
	o, err := attendRotated(q, k, v, b.Q.Mixed16)
	if err != nil {
		return nil, err
	}
	return b.Out.Forward(o)
}

// attendF16 is attendRotated for (B, S, H, Dh) q, k and v on FP16 tensor
// cores: cast, ops.FlashAttentionF16SeqMajor, back to (B, S, H·Dh) F32. ok
// is false (and nothing is done) where the kernel does not apply.
func attendF16(q, k, v *tensor.Tensor) (*tensor.Tensor, bool, error) {
	B, S, H, Dh := q.Dim(0), q.Dim(1), q.Dim(2), q.Dim(3)
	var x [3]*tensor.Tensor
	for i, t := range []*tensor.Tensor{q, k, v} {
		c, err := ops.Cast(t, dtype.F16)
		if err != nil {
			return nil, false, err
		}
		x[i] = c
	}
	if !ops.FlashAttentionF16OK(x[0], x[1], x[2]) {
		return nil, false, nil
	}
	o, err := ops.FlashAttentionF16SeqMajor(x[0], x[1], x[2], false)
	if err == nil {
		o, err = ops.Cast(o, dtype.F32)
	}
	if err == nil {
		o, err = o.Reshape(B, S, H*Dh)
	}
	return o, err == nil, err
}

// forward runs one block on the text c (1, L, D) and video x (1, S, D)
// tokens with the timestep embedding temb (1, E).
func (b *cogBlock) forward(x, c, temb, cos, sin *tensor.Tensor, eps float64) (*tensor.Tensor, *tensor.Tensor, error) {
	L, D := c.Dim(1), x.Dim(2)
	st, err := ops.SiLU(temb)
	if err != nil {
		return nil, nil, err
	}
	half := func(mod *nn.Linear, n cogLN, x, c *tensor.Tensor) (*tensor.Tensor, []*tensor.Tensor, error) {
		mv, err := mod.Forward(st)
		if err != nil {
			return nil, nil, err
		}
		if mv, err = mv.Reshape(1, 6, D); err != nil {
			return nil, nil, err
		}
		v, err := chunks(mv, 6) // shift, scale, gate; text shift, scale, gate
		if err != nil {
			return nil, nil, err
		}
		nx, err := adaNorm(x, n, eps, v[0], v[1])
		if err != nil {
			return nil, nil, err
		}
		nc, err := adaNorm(c, n, eps, v[3], v[4])
		if err != nil {
			return nil, nil, err
		}
		j, err := ops.Concat([]*tensor.Tensor{nc, nx}, 1)
		return j, v, err
	}
	split := func(y *tensor.Tensor) (*tensor.Tensor, *tensor.Tensor, error) {
		yc, err := narrowContig(y, 1, 0, L)
		if err != nil {
			return nil, nil, err
		}
		yx, err := narrowContig(y, 1, L, y.Dim(1)-L)
		return yx, yc, err
	}
	j, v, err := half(b.Mod1, b.Norm1, x, c)
	if err != nil {
		return nil, nil, err
	}
	a, err := b.attn(j, L, cos, sin)
	if err != nil {
		return nil, nil, err
	}
	ax, ac, err := split(a)
	if err != nil {
		return nil, nil, err
	}
	if x, err = gated(x, v[2], ax); err != nil {
		return nil, nil, err
	}
	if c, err = gated(c, v[5], ac); err != nil {
		return nil, nil, err
	}
	if j, v, err = half(b.Mod2, b.Norm2, x, c); err != nil {
		return nil, nil, err
	}
	f, err := pan2MLP(b.FF1, b.FF2, j)
	if err != nil {
		return nil, nil, err
	}
	fx, fc, err := split(f)
	if err != nil {
		return nil, nil, err
	}
	if x, err = gated(x, v[2], fx); err != nil {
		return nil, nil, err
	}
	if c, err = gated(c, v[5], fc); err != nil {
		return nil, nil, err
	}
	return x, c, nil
}

// cogTimestepEmbedding is diffusers' Timesteps(dim, flip_sin_to_cos=True,
// downscale_freq_shift=0) for one timestep: [cos | sin] (an odd dim gets a
// zero last entry).
func cogTimestepEmbedding(t float32, dim int, dev device.Device) (*tensor.Tensor, error) {
	if dim%2 == 0 {
		return wanTimestepEmbedding([]float32{t}, dim, dev)
	}
	e, err := wanTimestepEmbedding([]float32{t}, dim-1, dev)
	if err != nil {
		return nil, err
	}
	return ops.Pad(e, 1, 0, 1)
}

// Forward predicts (1, F, out_channels, H, W) in F32, the latent layout
// diffusers' CogVideoX uses, for x (1, F, in_channels, H, W) at timestep t
// in [0, 1000) with the T5 states ctx (1, L, text_embed_dim).
func (m *CogVideoXTransformer) Forward(x *tensor.Tensor, t float32, ctx *tensor.Tensor) (*tensor.Tensor, error) {
	cfg := m.Cfg
	if x.Rank() != 5 || x.Dim(0) != 1 || x.Dim(2) != cfg.InChannels {
		return nil, fmt.Errorf("cogvideox: input %v, want (1, F, %d, H, W)", x.Shape(), cfg.InChannels)
	}
	if ctx.Rank() != 3 || ctx.Dim(0) != 1 || ctx.Dim(2) != cfg.TextDim {
		return nil, fmt.Errorf("cogvideox: text states %v, want (1, L, %d)", ctx.Shape(), cfg.TextDim)
	}
	p, pt := cfg.PatchSize, cfg.PatchT()
	F, C, H, W := x.Dim(1), x.Dim(2), x.Dim(3), x.Dim(4)
	if H%p != 0 || W%p != 0 {
		return nil, fmt.Errorf("cogvideox: latent %d x %d not divisible by the patch %d", H, W, p)
	}
	if F%pt != 0 {
		return nil, fmt.Errorf("cogvideox: %d latent frames not divisible by the temporal patch %d", F, pt)
	}
	h, w, Ft := H/p, W/p, F/pt
	dev := m.ProjOut.W.Device()
	var err error
	if x, err = toF32Dev(x, dev); err != nil {
		return nil, err
	}
	if ctx, err = toF32Dev(ctx, dev); err != nil {
		return nil, err
	}
	// (Ft, pt, C, h, p, w, p) -> (Ft, h, w, C, pt, p, p)
	tok, err := x.Contiguous()
	if err != nil {
		return nil, err
	}
	if tok, err = tok.Reshape(Ft, pt, C, h, p, w, p); err != nil {
		return nil, err
	}
	if tok, err = permuteContig(tok, 0, 3, 5, 2, 1, 4, 6); err != nil {
		return nil, err
	}
	if tok, err = tok.Reshape(1, Ft*h*w, C*pt*p*p); err != nil {
		return nil, err
	}
	hx, err := m.PatchEmbed.Forward(tok)
	if err != nil {
		return nil, err
	}
	c, err := m.TextProj.Forward(ctx)
	if err != nil {
		return nil, err
	}
	if hx, c, err = m.addPositions(hx, c, Ft, h, w, H, W); err != nil {
		return nil, err
	}
	var cos, sin *tensor.Tensor
	if cfg.RotaryPos {
		if cos, sin, err = m.ropeTables(Ft, h, w, dev); err != nil {
			return nil, err
		}
	}
	te, err := cogTimestepEmbedding(t, cfg.inner(), dev)
	if err != nil {
		return nil, err
	}
	if te, err = m.TimeL1.Forward(te); err != nil {
		return nil, err
	}
	if te, err = ops.SiLU(te); err != nil {
		return nil, err
	}
	if te, err = m.TimeL2.Forward(te); err != nil {
		return nil, err
	}
	if m.OfsL1 != nil {
		oe, err := cogTimestepEmbedding(m.Ofs, *cfg.OfsEmbedDim, dev)
		if err != nil {
			return nil, err
		}
		if oe, err = m.OfsL1.Forward(oe); err != nil {
			return nil, err
		}
		if oe, err = ops.SiLU(oe); err != nil {
			return nil, err
		}
		if oe, err = m.OfsL2.Forward(oe); err != nil {
			return nil, err
		}
		if te, err = ops.Add(te, oe); err != nil {
			return nil, err
		}
	}
	for i, b := range m.Blocks {
		if hx, c, err = b.forward(hx, c, te, cos, sin, cfg.NormEps); err != nil {
			return nil, fmt.Errorf("cogvideox block %d: %w", i, err)
		}
	}
	if hx, err = ops.LayerNorm(hx, m.NormFinal.W, m.NormFinal.B, cfg.NormEps); err != nil {
		return nil, err
	}
	st, err := ops.SiLU(te)
	if err != nil {
		return nil, err
	}
	om, err := m.OutMod.Forward(st)
	if err != nil {
		return nil, err
	}
	if om, err = om.Reshape(1, 2, cfg.inner()); err != nil {
		return nil, err
	}
	o, err := chunks(om, 2) // shift, scale
	if err != nil {
		return nil, err
	}
	if hx, err = adaNorm(hx, m.NormOut, cfg.NormEps, o[0], o[1]); err != nil {
		return nil, err
	}
	if hx, err = m.ProjOut.Forward(hx); err != nil {
		return nil, err
	}
	// (Ft, h, w, C, pt, p, p) -> (Ft, pt, C, h, p, w, p)
	Co := cfg.OutChannels
	if hx, err = hx.Reshape(Ft, h, w, Co, pt, p, p); err != nil {
		return nil, err
	}
	if hx, err = permuteContig(hx, 0, 4, 3, 1, 5, 2, 6); err != nil {
		return nil, err
	}
	return hx.Reshape(1, F, Co, H, W)
}
