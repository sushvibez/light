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

// Kandinsky 6.0 Video's transformer (diffusers' Kandinsky6Transformer3DModel,
// Apache-2.0; weights MIT): video and audio denoised together. Per modality a
// text branch (Qwen2.5-VL tokens through a linear + LayerNorm, then text
// blocks of AdaLN self-attention and a GELU MLP) and a time embedding plus the
// pooled CLIP projection; then fused blocks, each a video and an audio decoder
// block (self-attention with RoPE, cross-attention to its text, MLP) joined by
// video↔audio cross-attention (RoPE on both sides, cross gates). Attention:
// q / k RMSNorm per head, interleaved RoPE (rotation of pairs (2i, 2i+1)).
// AdaLN: x·(1 + scale) + shift, residual x + gate·f. Distilled checkpoints'
// outputs carry n_grid PiFlow predictions per latent channel.

// Kandinsky6Config is transformer/config.json.
type Kandinsky6Config struct {
	InVisualDim    int       `json:"in_visual_dim"`
	OutVisualDim   int       `json:"out_visual_dim"`
	InTextDim      int       `json:"in_text_dim"`
	InTextDim2     int       `json:"in_text_dim2"`
	TimeDim        int       `json:"time_dim"`
	PatchSize      []int     `json:"patch_size"`
	ModelDim       int       `json:"model_dim"`
	FFDim          int       `json:"ff_dim"`
	NumTextBlocks  int       `json:"num_text_blocks"`
	NumBlocks      int       `json:"num_visual_blocks"`
	AxesDims       []int     `json:"axes_dims"`
	VisualCond     bool      `json:"visual_cond"`
	InAudioDim     int       `json:"in_audio_dim"`
	OutAudioDim    int       `json:"out_audio_dim"`
	ModelDimA      int       `json:"model_dim_a"`
	TimeDimA       int       `json:"time_dim_a"`
	FFDimA         int       `json:"ff_dim_a"`
	AxesDimsA      []int     `json:"axes_dims_a"`
	AudioFreqScale float64   `json:"audio_freqs_scaling"`
	ScaleFactor    []float64 `json:"scale_factor"`
	CARoPE         bool      `json:"ca_rope"`
	CrossGates     bool      `json:"cross_gates"`
	FixModulation  bool      `json:"fix_modulation"`
	TokenTypes     int       `json:"visual_token_type_num_embeddings"`
}

// ReadKandinsky6Config reads <dir>/config.json with diffusers' defaults.
func ReadKandinsky6Config(dir string) (Kandinsky6Config, error) {
	c := Kandinsky6Config{InVisualDim: 16, OutVisualDim: 16, InTextDim: 3584, InTextDim2: 768, TimeDim: 1024,
		PatchSize: []int{1, 2, 2}, ModelDim: 4096, FFDim: 16384, NumTextBlocks: 4, NumBlocks: 60,
		AxesDims: []int{32, 48, 48}, VisualCond: true, InAudioDim: 20, OutAudioDim: 20, AudioFreqScale: 1,
		ScaleFactor: []float64{1, 2, 2}}
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return c, err
	}
	if err := json.Unmarshal(raw, &c); err != nil {
		return c, fmt.Errorf("kandinsky6 config: %w", err)
	}
	if c.ModelDimA == 0 {
		c.ModelDimA = c.ModelDim
	}
	if c.TimeDimA == 0 {
		c.TimeDimA = c.TimeDim
	}
	if c.FFDimA == 0 {
		c.FFDimA = c.FFDim
	}
	if len(c.AxesDimsA) == 0 {
		c.AxesDimsA = c.AxesDims
	}
	if len(c.PatchSize) != 3 || len(c.AxesDims) != 3 || len(c.ScaleFactor) != 3 {
		return c, fmt.Errorf("kandinsky6: patch_size %v, axes_dims %v, scale_factor %v", c.PatchSize, c.AxesDims, c.ScaleFactor)
	}
	if !c.CrossGates || !c.FixModulation {
		return c, fmt.Errorf("kandinsky6: only the released variant (cross_gates, fix_modulation) is supported")
	}
	return c, nil
}

// HeadDim is the video heads' size (sum of the RoPE axes).
func (c Kandinsky6Config) HeadDim() int { return c.AxesDims[0] + c.AxesDims[1] + c.AxesDims[2] }

// HeadDimA is the audio heads' size.
func (c Kandinsky6Config) HeadDimA() int { return c.AxesDimsA[0] + c.AxesDimsA[1] + c.AxesDimsA[2] }

type k6Attn struct {
	Q, K, V, Out *nn.Linear
	NormQ, NormK *nn.RMSNorm
	Dh           int
}

type k6FF struct{ Up, Down *nn.Linear } // GELU (erf), no biases

type k6TextBlock struct {
	Mod  *nn.Linear // time → 6D
	Attn k6Attn
	FF   k6FF
}

type k6Dec struct {
	Mod         *nn.Linear // time → 9D
	Self, Cross k6Attn
	FF          k6FF
}

type k6Block struct {
	Video, Audio k6Dec
	VA, AV       k6Attn     // video ← audio, audio ← video
	VAMod, AVMod *nn.Linear // time → 2Dv + Da, 2Da + Dv
}

type k6TextEmbed struct {
	In   *nn.Linear
	Norm *nn.LayerNorm
}

type k6Branch struct {
	TimeL1, TimeL2 *nn.Linear
	Text, Pooled   k6TextEmbed
	TextBlocks     []*k6TextBlock
}

// Kandinsky6Transformer is the loaded model.
type Kandinsky6Transformer struct {
	Cfg          Kandinsky6Config
	PatchIn      *nn.Linear
	TokenType    *tensor.Tensor // (types, Dv), nil without
	Video, Audio k6Branch
	AudioIn      k6TextEmbed
	Blocks       []*k6Block
	OutMod, Out  *nn.Linear // video: time → 2Dv; Dv → p·out
	AOutMod      *nn.Linear
	AOut         *nn.Linear
	// QKEps is the q / k RMSNorm epsilon: nn.RMSNorm(eps=None) uses the
	// input dtype's machine epsilon (F32 1.19e-7; BF16 runs 2^-7).
	QKEps float64
	k6Common
}

// k6Common is what the Kandinsky transformers' attention and AdaLN share.
type k6Common struct {
	mixed bool
	// roundQK rounds q / k to BF16 after RoPE in F32 runs, as Kandinsky 5's
	// attention processor does (apply_rotary returns BF16).
	roundQK bool
	unit    map[int][2]*tensor.Tensor // LayerNorm ones / zeros per width
}

// LoadKandinsky6Transformer reads a transformer folder (diffusers names).
// Under nn.WithWeightStorage16Mixed the large linears are BF16; the time
// embeddings and modulations stay F32 (_keep_in_fp32_modules).
func LoadKandinsky6Transformer(dir string, dev device.Device) (*Kandinsky6Transformer, error) {
	cfg, err := ReadKandinsky6Config(dir)
	if err != nil {
		return nil, err
	}
	hf, err := loadCheckpointTensors(dir)
	if err != nil {
		return nil, err
	}
	return kandinsky6FromTensors(cfg, hf, dev)
}

func kandinsky6FromTensors(cfg Kandinsky6Config, hf map[string]*tensor.Tensor, dev device.Device) (*Kandinsky6Transformer, error) {
	m := &Kandinsky6Transformer{Cfg: cfg, QKEps: 1.1920928955078125e-07}
	if _, mixed := nn.WeightStorage(2); mixed {
		m.mixed, m.QKEps = true, 0.0078125
	}
	var ferr error
	lin := func(name string, f32 bool) *nn.Linear {
		if ferr != nil {
			return nil
		}
		w, ok := hf[name+".weight"]
		if !ok {
			ferr = fmt.Errorf("kandinsky6: missing %s.weight", name)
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
	vec := func(name string, n int) *tensor.Tensor {
		if ferr != nil {
			return nil
		}
		var t *tensor.Tensor
		if t, ferr = tensor.Empty(dtype.F32, []int{n}, dev); ferr == nil {
			ferr = copyExactCast(t, hf, name)
		}
		return t
	}
	rms := func(name string, n int) *nn.RMSNorm {
		w := vec(name+".weight", n)
		return &nn.RMSNorm{Weight: w, Eps: m.QKEps}
	}
	ln := func(name string, n int) *nn.LayerNorm {
		return &nn.LayerNorm{Gamma: vec(name+".weight", n), Beta: vec(name+".bias", n), Eps: 1e-5}
	}
	attn := func(p string, dh int) k6Attn {
		return k6Attn{Q: lin(p+".to_query", false), K: lin(p+".to_key", false), V: lin(p+".to_value", false),
			Out: lin(p+".out_layer", false), NormQ: rms(p+".query_norm", dh), NormK: rms(p+".key_norm", dh), Dh: dh}
	}
	ff := func(p string) k6FF {
		return k6FF{Up: lin(p+".net.0.proj", false), Down: lin(p+".net.2", false)}
	}
	text := func(p string, d int) k6TextEmbed {
		return k6TextEmbed{In: lin(p+".in_layer", false), Norm: ln(p+".norm", d)}
	}
	branch := func(name string, md, td, dh int) k6Branch {
		b := k6Branch{TimeL1: lin(name+"_time_embeddings.timestep_embedder.linear_1", true),
			TimeL2: lin(name+"_time_embeddings.timestep_embedder.linear_2", true),
			Text:   text(name+"_text_embeddings", md), Pooled: text(name+"_pooled_text_embeddings", td)}
		for i := range cfg.NumTextBlocks {
			p := fmt.Sprintf("%s_text_transformer_blocks.%d.", name, i)
			b.TextBlocks = append(b.TextBlocks, &k6TextBlock{Mod: lin(p+"text_modulation.out_layer", true),
				Attn: attn(p+"attn", dh), FF: ff(p + "feed_forward")})
		}
		return b
	}
	Dv, Da := cfg.ModelDim, cfg.ModelDimA
	dh, dha := cfg.HeadDim(), cfg.HeadDimA()
	m.PatchIn = lin("visual_embeddings.in_layer", false)
	if cfg.TokenTypes > 0 {
		var t *tensor.Tensor
		if ferr == nil {
			if t, ferr = tensor.Empty(dtype.F32, []int{cfg.TokenTypes, Dv}, dev); ferr == nil {
				ferr = copyExactCast(t, hf, "visual_token_type_embeddings.weight")
			}
		}
		m.TokenType = t
	}
	m.Video = branch("video", Dv, cfg.TimeDim, dh)
	m.Audio = branch("audio", Da, cfg.TimeDimA, dha)
	m.AudioIn = text("audio_embeddings", Da)
	dec := func(p string, dh int) k6Dec {
		return k6Dec{Mod: lin(p+".visual_modulation.out_layer", true), Self: attn(p+".self_attention", dh),
			Cross: attn(p+".cross_attention", dh), FF: ff(p + ".feed_forward")}
	}
	for i := range cfg.NumBlocks {
		p := fmt.Sprintf("visual_transformer_blocks.%d.", i)
		m.Blocks = append(m.Blocks, &k6Block{Video: dec(p+"video_dec_block", dh), Audio: dec(p+"audio_dec_block", dha),
			VA: attn(p+"va_cross_attention", dh), AV: attn(p+"av_cross_attention", dha),
			VAMod: lin(p+"va_modulation.out_layer", true), AVMod: lin(p+"av_modulation.out_layer", true)})
	}
	m.OutMod, m.Out = lin("out_layer.modulation.out_layer", true), lin("out_layer.out_layer", false)
	m.AOutMod, m.AOut = lin("audio_out_layer.modulation.out_layer", true), lin("audio_out_layer.out_layer", false)
	if ferr != nil {
		return nil, ferr
	}
	for k := range hf {
		return nil, fmt.Errorf("kandinsky6: unused tensor %s", k)
	}
	return m, nil
}

// Kandinsky6Inputs is one forward's conditioning.
type Kandinsky6Inputs struct {
	Text   *tensor.Tensor // (1, N, in_text_dim): Qwen2.5-VL states of the unpadded prompt
	Pooled *tensor.Tensor // (1, in_text_dim2): CLIP pooled
	T      float32        // timestep on [0, 1000]
	// RopeT are the latent frames' temporal RoPE positions (nil: 0..T−1);
	// TokenTypes their token type ids (nil: none).
	RopeT, TokenTypes []int
}

// k6TimeEmbed is Timesteps(md, flip_sin_to_cos, shift 0): [cos, sin] of
// t·10000^(−i/(md/2)).
func k6TimeEmbed(t float32, md int, dev device.Device) (*tensor.Tensor, error) {
	half := md / 2
	e := make([]float32, md)
	for i := range half {
		f := float32(math.Exp(-math.Log(10000) * float64(i) / float64(half)))
		a := float64(t * f)
		e[i], e[half+i] = float32(math.Cos(a)), float32(math.Sin(a))
	}
	return tensor.New(e, []int{1, md}, dev)
}

// k6RoPE is cos / sin tables (1, S, 1, Dh), interleaved pairs, for S
// positions with len(axes) coordinates each (already divided by the axis
// scale): angle = pos · 10000^(−2j/d) per axis, in F32 as torch.
func k6RoPE(axes []int, ids []float32, S int, dev device.Device) (*tensor.Tensor, *tensor.Tensor, error) {
	Dh := 0
	for _, d := range axes {
		Dh += d
	}
	na := len(axes)
	cs, sn := make([]float32, S*Dh), make([]float32, S*Dh)
	for s := range S {
		off := 0
		for a, d := range axes {
			for j := range d / 2 {
				f := float32(math.Exp(-math.Log(10000) * float64(j) / float64(d/2)))
				ang := ids[s*na+a] * f
				c, si := float32(math.Cos(float64(ang))), float32(math.Sin(float64(ang)))
				cs[s*Dh+off+2*j], cs[s*Dh+off+2*j+1] = c, c
				sn[s*Dh+off+2*j], sn[s*Dh+off+2*j+1] = si, si
			}
			off += d
		}
	}
	c, err := tensor.New(cs, []int{1, S, 1, Dh}, dev)
	if err != nil {
		return nil, nil, err
	}
	s, err := tensor.New(sn, []int{1, S, 1, Dh}, dev)
	return c, s, err
}

type k6Rope struct{ cos, sin *tensor.Tensor }

// attend is a's attention: queries from x (1, S, D), keys / values from kv
// (x when nil); RoPE on the queries with rq, on the keys with rk.
func (m *k6Common) attend(a *k6Attn, x, kv *tensor.Tensor, rq, rk *k6Rope) (*tensor.Tensor, error) {
	if kv == nil {
		kv = x
	}
	head := func(l *nn.Linear, n *nn.RMSNorm, in *tensor.Tensor, r *k6Rope) (*tensor.Tensor, error) {
		y, err := l.Forward(in)
		if err != nil {
			return nil, err
		}
		if y, err = y.Reshape(1, in.Dim(1), y.Dim(2)/a.Dh, a.Dh); err != nil {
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
		if y, err = applyFluxRoPE(y, r.cos, r.sin); err != nil || !m.roundQK || m.mixed {
			return y, err
		}
		if y, err = ops.Cast(y, dtype.BF16); err != nil {
			return nil, err
		}
		return ops.Cast(y, dtype.F32)
	}
	q, err := head(a.Q, a.NormQ, x, rq)
	if err != nil {
		return nil, err
	}
	k, err := head(a.K, a.NormK, kv, rk)
	if err != nil {
		return nil, err
	}
	v, err := head(a.V, nil, kv, nil)
	if err != nil {
		return nil, err
	}
	o, err := attendRotated(q, k, v, m.mixed)
	if err != nil {
		return nil, err
	}
	return a.Out.Forward(o)
}

func (f *k6FF) forward(x *tensor.Tensor) (*tensor.Tensor, error) {
	h, err := f.Up.Forward(x)
	if err != nil {
		return nil, err
	}
	if h, err = ops.GeluErf(h); err != nil {
		return nil, err
	}
	return f.Down.Forward(h)
}

// k6Mod is out(silu(temb)) cut into chunks of the given widths, each
// (1, 1, w).
func k6Mod(l *nn.Linear, temb *tensor.Tensor, widths ...int) ([]*tensor.Tensor, error) {
	s, err := ops.SiLU(temb)
	if err != nil {
		return nil, err
	}
	e, err := l.Forward(s)
	if err != nil {
		return nil, err
	}
	out := make([]*tensor.Tensor, len(widths))
	off := 0
	for i, w := range widths {
		c, err := e.Narrow(1, off, w)
		if err != nil {
			return nil, err
		}
		if c, err = c.Contiguous(); err != nil {
			return nil, err
		}
		if out[i], err = c.Reshape(1, 1, w); err != nil {
			return nil, err
		}
		off += w
	}
	return out, nil
}

func k6Same(n, d int) []int {
	w := make([]int, n)
	for i := range w {
		w[i] = d
	}
	return w
}

// norm is LayerNorm without affine parameters (eps 1e-5) of x (1, S, D).
func (m *k6Common) norm(x *tensor.Tensor) (*tensor.Tensor, error) {
	d := x.Dim(-1)
	if m.unit == nil {
		m.unit = map[int][2]*tensor.Tensor{}
	}
	u, ok := m.unit[d]
	if !ok || !u[0].Device().SameAs(x.Device()) {
		one, err := tensor.Ones(dtype.F32, []int{d}, x.Device())
		if err != nil {
			return nil, err
		}
		zero, err := tensor.Zeros(dtype.F32, []int{d}, x.Device())
		if err != nil {
			return nil, err
		}
		u = [2]*tensor.Tensor{one, zero}
		m.unit[d] = u
	}
	return ops.LayerNorm(x, u[0], u[1], 1e-5)
}

// k6ScaleShift is norm·(1 + scale) + shift.
func k6ScaleShift(n, scale, shift *tensor.Tensor) (*tensor.Tensor, error) {
	s1, err := ops.Affine(scale, 1, 1)
	if err != nil {
		return nil, err
	}
	y, err := ops.Mul(n, s1)
	if err != nil {
		return nil, err
	}
	return ops.Add(y, shift)
}

// k6Gate is x + gate·f.
func k6Gate(x, f, gate *tensor.Tensor) (*tensor.Tensor, error) {
	g, err := ops.Mul(f, gate)
	if err != nil {
		return nil, err
	}
	return ops.Add(x, g)
}

// modulated is k6ScaleShift(LayerNorm(x), scale, shift).
func (m *k6Common) modulated(x, scale, shift *tensor.Tensor) (*tensor.Tensor, error) {
	n, err := m.norm(x)
	if err != nil {
		return nil, err
	}
	return k6ScaleShift(n, scale, shift)
}

func (e *k6TextEmbed) forward(x *tensor.Tensor) (*tensor.Tensor, error) {
	y, err := e.In.Forward(x)
	if err != nil {
		return nil, err
	}
	return e.Norm.Forward(y)
}

// textBranch runs one modality's text embedding and blocks; returns the
// text states (1, N, D) and the time embedding (1, td).
func (m *Kandinsky6Transformer) textBranch(b *k6Branch, in *Kandinsky6Inputs, md int, rope *k6Rope) (*tensor.Tensor, *tensor.Tensor, error) {
	dev := in.Text.Device()
	te, err := k6TimeEmbed(in.T, md, dev)
	if err != nil {
		return nil, nil, err
	}
	if te, err = b.TimeL1.Forward(te); err != nil {
		return nil, nil, err
	}
	if te, err = ops.SiLU(te); err != nil {
		return nil, nil, err
	}
	if te, err = b.TimeL2.Forward(te); err != nil {
		return nil, nil, err
	}
	pe, err := b.Pooled.forward(in.Pooled)
	if err != nil {
		return nil, nil, err
	}
	temb, err := ops.Add(te, pe)
	if err != nil {
		return nil, nil, err
	}
	x, err := b.Text.forward(in.Text)
	if err != nil {
		return nil, nil, err
	}
	for _, blk := range b.TextBlocks {
		p, err := k6Mod(blk.Mod, temb, k6Same(6, md)...)
		if err != nil {
			return nil, nil, err
		}
		h, err := m.modulated(x, p[1], p[0])
		if err != nil {
			return nil, nil, err
		}
		if h, err = m.attend(&blk.Attn, h, nil, rope, rope); err != nil {
			return nil, nil, err
		}
		if x, err = k6Gate(x, h, p[2]); err != nil {
			return nil, nil, err
		}
		if h, err = m.modulated(x, p[4], p[3]); err != nil {
			return nil, nil, err
		}
		if h, err = blk.FF.forward(h); err != nil {
			return nil, nil, err
		}
		if x, err = k6Gate(x, h, p[5]); err != nil {
			return nil, nil, err
		}
	}
	return x, temb, nil
}

// Forward predicts the video (1, T, H, W, out_visual_dim) and, with audio
// (1, L, in_audio_dim), the audio (1, L, out_audio_dim) outputs for video
// (1, T, H, W, C) latents (C: in_visual_dim, or 2·in + 1 with visual_cond).
func (m *Kandinsky6Transformer) Forward(video, audio *tensor.Tensor, in *Kandinsky6Inputs) (*tensor.Tensor, *tensor.Tensor, error) {
	cfg := m.Cfg
	dev := video.Device()
	Dv, Da := cfg.ModelDim, cfg.ModelDimA
	N := in.Text.Dim(1)
	textRope := func(axes []int) (*k6Rope, error) {
		ids := make([]float32, N)
		for i := range ids {
			ids[i] = float32(i)
		}
		c, s, err := k6RoPE([]int{axes[0] + axes[1] + axes[2]}, ids, N, dev)
		return &k6Rope{c, s}, err
	}
	vtr, err := textRope(cfg.AxesDims)
	if err != nil {
		return nil, nil, err
	}
	vText, vTemb, err := m.textBranch(&m.Video, in, Dv, vtr)
	if err != nil {
		return nil, nil, err
	}
	var aText, aTemb *tensor.Tensor
	atr, err := textRope(cfg.AxesDimsA)
	if err != nil {
		return nil, nil, err
	}
	if aText, aTemb, err = m.textBranch(&m.Audio, in, Da, atr); err != nil {
		return nil, nil, err
	}

	// Video patches: (T/pt, H/ph, W/pw) tokens of (pt, ph, pw, C).
	T, H, W, C := video.Dim(1), video.Dim(2), video.Dim(3), video.Dim(4)
	pt, ph, pw := cfg.PatchSize[0], cfg.PatchSize[1], cfg.PatchSize[2]
	t, h, w := T/pt, H/ph, W/pw
	x, err := video.Reshape(t, pt, h, ph, w, pw, C)
	if err != nil {
		return nil, nil, err
	}
	if x, err = permuteContig(x, 0, 2, 4, 1, 3, 5, 6); err != nil {
		return nil, nil, err
	}
	if x, err = x.Reshape(1, t*h*w, pt*ph*pw*C); err != nil {
		return nil, nil, err
	}
	if x, err = m.PatchIn.Forward(x); err != nil {
		return nil, nil, err
	}
	if in.TokenTypes != nil {
		if m.TokenType == nil || len(in.TokenTypes) != t {
			return nil, nil, fmt.Errorf("kandinsky6: %d token types for %d frames", len(in.TokenTypes), t)
		}
		rows := make([]*tensor.Tensor, t)
		for f, ty := range in.TokenTypes {
			r, err := m.TokenType.Narrow(0, ty, 1)
			if err == nil {
				r, err = r.Contiguous()
			}
			if err != nil {
				return nil, nil, err
			}
			if rows[f], err = r.Reshape(1, 1, Dv); err != nil {
				return nil, nil, err
			}
		}
		x4, err := x.Reshape(t, h*w, Dv)
		if err != nil {
			return nil, nil, err
		}
		tt, err := ops.Concat(rows, 0)
		if err != nil {
			return nil, nil, err
		}
		if x4, err = ops.Add(x4, tt); err != nil {
			return nil, nil, err
		}
		if x, err = x4.Reshape(1, t*h*w, Dv); err != nil {
			return nil, nil, err
		}
	}
	// Video RoPE: (t, h, w) positions divided by scale_factor.
	ids := make([]float32, 0, 3*t*h*w)
	for f := range t {
		pf := float32(f)
		if in.RopeT != nil {
			pf = float32(in.RopeT[f])
		}
		for y := range h {
			for xx := range w {
				ids = append(ids, pf/float32(cfg.ScaleFactor[0]), float32(y)/float32(cfg.ScaleFactor[1]), float32(xx)/float32(cfg.ScaleFactor[2]))
			}
		}
	}
	vc, vs, err := k6RoPE(cfg.AxesDims, ids, t*h*w, dev)
	if err != nil {
		return nil, nil, err
	}
	vRope := &k6Rope{vc, vs}

	var a *tensor.Tensor
	var aRope *k6Rope
	if audio != nil {
		if a, err = m.AudioIn.forward(audio); err != nil {
			return nil, nil, err
		}
		L := audio.Dim(1)
		aids := make([]float32, L)
		for i := range aids {
			aids[i] = float32(i) * float32(cfg.AudioFreqScale)
		}
		ac, as, err := k6RoPE([]int{cfg.HeadDimA()}, aids, L, dev)
		if err != nil {
			return nil, nil, err
		}
		aRope = &k6Rope{ac, as}
	}
	for _, b := range m.Blocks {
		if x, a, err = m.block(b, x, a, vText, aText, vTemb, aTemb, vRope, aRope); err != nil {
			return nil, nil, err
		}
	}
	// Video out: modulated norm, linear to (C_out, pt, ph, pw) per token.
	p, err := k6Mod(m.OutMod, vTemb, Dv, Dv)
	if err != nil {
		return nil, nil, err
	}
	if x, err = m.modulated(x, p[1], p[0]); err != nil {
		return nil, nil, err
	}
	if x, err = m.Out.Forward(x); err != nil {
		return nil, nil, err
	}
	Co := cfg.OutVisualDim
	if x, err = x.Reshape(t, h, w, Co, pt, ph, pw); err != nil {
		return nil, nil, err
	}
	if x, err = permuteContig(x, 0, 4, 1, 5, 2, 6, 3); err != nil {
		return nil, nil, err
	}
	if x, err = x.Reshape(1, T, H, W, Co); err != nil {
		return nil, nil, err
	}
	if a == nil {
		return x, nil, nil
	}
	// Audio out: modulated norm, a second plain LayerNorm, linear.
	q, err := k6Mod(m.AOutMod, aTemb, Da, Da)
	if err != nil {
		return nil, nil, err
	}
	if a, err = m.modulated(a, q[1], q[0]); err != nil {
		return nil, nil, err
	}
	if a, err = m.norm(a); err != nil {
		return nil, nil, err
	}
	if a, err = m.AOut.Forward(a); err != nil {
		return nil, nil, err
	}
	return x, a, nil
}

// block is one fused video / audio block (the released variant:
// ca_rope, cross_gates, fix_modulation). a may be nil (video only).
func (m *Kandinsky6Transformer) block(b *k6Block, x, a, vText, aText, vT, aT *tensor.Tensor, vr, ar *k6Rope) (*tensor.Tensor, *tensor.Tensor, error) {
	Dv, Da := m.Cfg.ModelDim, m.Cfg.ModelDimA
	pv, err := k6Mod(b.Video.Mod, vT, k6Same(9, Dv)...)
	if err != nil {
		return nil, nil, err
	}
	h, err := m.modulated(x, pv[1], pv[0])
	if err != nil {
		return nil, nil, err
	}
	if h, err = m.attend(&b.Video.Self, h, nil, vr, vr); err != nil {
		return nil, nil, err
	}
	if x, err = k6Gate(x, h, pv[2]); err != nil {
		return nil, nil, err
	}
	vPre, err := m.modulated(x, pv[4], pv[3])
	if err != nil {
		return nil, nil, err
	}
	vOut, err := m.attend(&b.Video.Cross, vPre, vText, nil, nil)
	if err != nil {
		return nil, nil, err
	}
	if a != nil {
		pa, err := k6Mod(b.Audio.Mod, aT, k6Same(9, Da)...)
		if err != nil {
			return nil, nil, err
		}
		h, err := m.modulated(a, pa[1], pa[0])
		if err != nil {
			return nil, nil, err
		}
		if h, err = m.attend(&b.Audio.Self, h, nil, ar, ar); err != nil {
			return nil, nil, err
		}
		if a, err = k6Gate(a, h, pa[2]); err != nil {
			return nil, nil, err
		}
		aPre, err := m.modulated(a, pa[4], pa[3])
		if err != nil {
			return nil, nil, err
		}
		aOut, err := m.attend(&b.Audio.Cross, aPre, aText, nil, nil)
		if err != nil {
			return nil, nil, err
		}
		if a, err = k6Gate(a, aOut, pa[5]); err != nil {
			return nil, nil, err
		}
		// fix_modulation: the video side's from the video time, the audio
		// side's from the audio time; cross gates: each side's gate comes
		// from the other's projection.
		va, err := k6Mod(b.VAMod, vT, Dv, Dv, Da)
		if err != nil {
			return nil, nil, err
		}
		av, err := k6Mod(b.AVMod, aT, Da, Da, Dv)
		if err != nil {
			return nil, nil, err
		}
		if x, err = k6Gate(x, vOut, pv[5]); err != nil {
			return nil, nil, err
		}
		vq, err := m.modulated(x, va[1], va[0])
		if err != nil {
			return nil, nil, err
		}
		aq, err := m.modulated(a, av[1], av[0])
		if err != nil {
			return nil, nil, err
		}
		fromA, err := m.attend(&b.VA, vq, aPre, vr, ar)
		if err != nil {
			return nil, nil, err
		}
		fromV, err := m.attend(&b.AV, aq, vPre, ar, vr)
		if err != nil {
			return nil, nil, err
		}
		if x, err = k6Gate(x, fromA, av[2]); err != nil {
			return nil, nil, err
		}
		if a, err = k6Gate(a, fromV, va[2]); err != nil {
			return nil, nil, err
		}
		if h, err = m.modulated(a, pa[7], pa[6]); err != nil {
			return nil, nil, err
		}
		if h, err = b.Audio.FF.forward(h); err != nil {
			return nil, nil, err
		}
		if a, err = k6Gate(a, h, pa[8]); err != nil {
			return nil, nil, err
		}
	} else if x, err = k6Gate(x, vOut, pv[5]); err != nil {
		return nil, nil, err
	}
	if h, err = m.modulated(x, pv[7], pv[6]); err != nil {
		return nil, nil, err
	}
	if h, err = b.Video.FF.forward(h); err != nil {
		return nil, nil, err
	}
	if x, err = k6Gate(x, h, pv[8]); err != nil {
		return nil, nil, err
	}
	return x, a, nil
}
