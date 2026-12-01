package models

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"

	"light/device"
	"light/dtype"
	"light/nn"
	"light/ops"
	"light/tensor"
)

// MiniMaxH3Config is diffusers' MiniMaxH3Transformer3DModel config.
type MiniMaxH3Config struct {
	NumHeads      int     `json:"num_attention_heads"`
	HeadDim       int     `json:"attention_head_dim"`
	Hidden        int     `json:"hidden_size"`
	NumLayers     int     `json:"num_layers"`
	NumRefiner    int     `json:"num_refiner_layers"`
	FFNDim        int     `json:"ffn_dim"`
	InChannels    int     `json:"in_channels"`
	AudioChannels int     `json:"audio_in_channels"`
	PatchSize     []int   `json:"patch_size"`
	TextDim       int     `json:"text_dim"`
	FreqDim       int     `json:"freq_dim"`
	TimeHidden    int     `json:"time_embed_hidden_dim"`
	TimeDim       int     `json:"time_embed_dim"`
	RopeFreqDim   int     `json:"rope_freq_dim"`
	RopeTheta     float64 `json:"rope_theta"`
	NormEps       float64 `json:"norm_eps"`
	QKNormEps     float64 `json:"qk_norm_eps"`
	FinalNormEps  float64 `json:"final_norm_eps"`
}

// PatchDim is the width of one video row: in_channels times the patch volume.
func (c MiniMaxH3Config) PatchDim() int {
	return c.InChannels * c.PatchSize[0] * c.PatchSize[1] * c.PatchSize[2]
}

// MiniMaxH3 modality tags of the packed sequence (the AdaLN table column).
const (
	MiniMaxH3TagVideo = 0
	MiniMaxH3TagText  = 1
	MiniMaxH3TagAudio = 2
	minimaxH3Mods     = 3
)

type h3Attn struct {
	Q, K, V, Out *nn.Linear
	NormQ, NormK *nn.RMSNorm // per head (over head_dim)
}

// h3FF is diffusers' SwiGLU FeedForward with its fused projection split:
// Down(Up(x) · silu(Gate(x))).
type h3FF struct{ Up, Gate, Down *nn.Linear }

type h3Block struct {
	Norm1, Norm2 *nn.RMSNorm
	Attn         h3Attn
	FF           h3FF
	AdaLN        *nn.Linear // time_embed_dim → 6 · 3 · hidden (nil in the token refiner)
}

// MiniMaxH3Transformer is MiniMax-H3's 33B "Omni" DiT (diffusers'
// MiniMaxH3Transformer3DModel): one packed sequence of text, conditioning
// and generated video rows and stereo audio rows under full self-attention
// (no cross-attention). Per-row modality tags (video / text / audio) pick
// the AdaLN modulation column, per-row timestep indices its row: one
// forward serves rows at different noise levels. The text rows pass a
// token refiner first; the video and audio rows have their own input and
// output projections. RoPE is 3-axis (t, h, w) rotate-half over the first
// 6 · rope_freq_dim channels of each head; q / k are RMS-normed per head;
// the MLP is SwiGLU. Note heads · head_dim (7168) exceeds hidden (5376).
type MiniMaxH3Transformer struct {
	Cfg                   MiniMaxH3Config
	ProjIn, AudioProjIn   *nn.Linear // F32 in the checkpoint
	ContextEmbedder       *nn.Linear
	Time1, Time2          *nn.Linear // F32 in the checkpoint
	Refiner               []*h3Block
	RefinerNorm           *nn.RMSNorm
	Blocks                []*h3Block
	NormOut               *nn.RMSNorm
	NormOutLin            *nn.Linear // time_embed_dim → 2 · hidden: shift, scale
	ProjOut, AudioProjOut *nn.Linear // F32 in the checkpoint
	mixed                 bool       // 16-bit compute on CUDA (BF16 attention)
	ropeKey               *MiniMaxH3Layout
	ropeDev               device.Device
	ropeCos, ropeSin      *tensor.Tensor
}

// MiniMaxH3Layout describes one packed sequence of S rows (diffusers'
// structural transformer arguments, batch 1): the distinct timesteps (t in
// [0, 1], 1 clean), each row's index into them, its modality tag, its
// (t, h, w) rotary coordinate and where the video, audio and text rows sit.
type MiniMaxH3Layout struct {
	Timesteps   []float32
	TimestepIdx []int
	Tags        []int
	Pos         [][3]float64
	VideoIdx    []int
	AudioIdx    []int
	TextIdx     []int
}

// S is the sequence length.
func (l *MiniMaxH3Layout) S() int { return len(l.Tags) }

// h3Run is a stretch [Start, Start+N) of rows sharing one table row.
type h3Run struct{ Start, N, Row int }

func h3Runs(rowOf func(i int) int, S int) []h3Run {
	var runs []h3Run
	for i := 0; i < S; i++ {
		r := rowOf(i)
		if n := len(runs); n > 0 && runs[n-1].Row == r && runs[n-1].Start+runs[n-1].N == i {
			runs[n-1].N++
			continue
		}
		runs = append(runs, h3Run{Start: i, N: 1, Row: r})
	}
	return runs
}

// ReadMiniMaxH3Config reads <dir>/config.json with diffusers' defaults.
func ReadMiniMaxH3Config(dir string) (MiniMaxH3Config, error) {
	cfg := MiniMaxH3Config{NumHeads: 56, HeadDim: 128, Hidden: 5376, NumLayers: 50, NumRefiner: 2, FFNDim: 14336,
		InChannels: 24, AudioChannels: 32, PatchSize: []int{1, 2, 2}, TextDim: 5120, FreqDim: 256, TimeHidden: 5376,
		TimeDim: 2688, RopeFreqDim: 16, RopeTheta: 10000, NormEps: 1e-5, QKNormEps: 1e-5, FinalNormEps: 1e-5}
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return cfg, err
	}
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return cfg, fmt.Errorf("minimax-h3 config: %w", err)
	}
	if len(cfg.PatchSize) != 3 {
		return cfg, fmt.Errorf("minimax-h3: patch_size %v", cfg.PatchSize)
	}
	if 6*cfg.RopeFreqDim > cfg.HeadDim {
		return cfg, fmt.Errorf("minimax-h3: rope_freq_dim %d rotates more than head_dim %d", cfg.RopeFreqDim, cfg.HeadDim)
	}
	return cfg, nil
}

// LoadMiniMaxH3Transformer loads a diffusers MiniMaxH3Transformer3DModel
// folder on dev. The checkpoint's F32 modules (patch projections, timestep
// MLP, output heads) stay F32; under nn.WithWeightStorage16 the rest keep
// 16-bit storage (BF16 compute on CUDA under the Mixed scope).
func LoadMiniMaxH3Transformer(dir string, dev device.Device) (*MiniMaxH3Transformer, error) {
	cfg, err := ReadMiniMaxH3Config(dir)
	if err != nil {
		return nil, err
	}
	hf, err := loadCheckpointTensors(dir)
	if err != nil {
		return nil, err
	}
	m := &MiniMaxH3Transformer{Cfg: cfg}
	D, inner := cfg.Hidden, cfg.NumHeads*cfg.HeadDim
	wdt, mixed := nn.WeightStorage(D)
	m.mixed = mixed && wdt != dtype.F32
	var lerr error
	lin := func(name string, in, out int, bias, f32 bool) *nn.Linear {
		if lerr != nil {
			return nil
		}
		l, err := nn.NewLinearPlaceholder(in, out, bias, dev)
		if err != nil {
			lerr = err
			return nil
		}
		w, mx := wdt, mixed
		if f32 {
			w, mx = dtype.F32, false
		}
		if err := wanLinear(l, hf, name, dev, w, mx, false, true); err != nil {
			lerr = fmt.Errorf("minimax-h3 %s: %w", name, err)
		}
		return l
	}
	rms := func(name string, n int, eps float64) *nn.RMSNorm {
		if lerr != nil {
			return nil
		}
		r, err := nn.NewRMSNormWithDType(n, eps, dtype.F32, dev)
		if err == nil {
			err = copyExactCastKeep(r.Weight, hf, name)
		}
		if err != nil {
			lerr = fmt.Errorf("minimax-h3 %s: %w", name, err)
		}
		return r
	}
	// split ff.net.0.proj (2·ffn, D) into its hidden and gate halves.
	splitFF := func(p string) {
		if lerr != nil {
			return
		}
		w, ok := hf[p+".net.0.proj.weight"]
		if !ok {
			lerr = fmt.Errorf("minimax-h3: missing %s.net.0.proj.weight", p)
			return
		}
		F := w.Dim(0) / 2
		for i, n := range []string{".up.weight", ".gate.weight"} {
			h, err := w.Narrow(0, i*F, F)
			if err == nil {
				h, err = h.Contiguous()
			}
			if err != nil {
				lerr = err
				return
			}
			hf[p+n] = h
		}
		delete(hf, p+".net.0.proj.weight")
	}
	block := func(p string, adaln bool) *h3Block {
		splitFF(p + ".ff")
		b := &h3Block{
			Norm1: rms(p+".norm1.weight", D, cfg.NormEps),
			Norm2: rms(p+".norm2.weight", D, cfg.NormEps),
			Attn: h3Attn{
				Q: lin(p+".attn.to_q", D, inner, false, false), K: lin(p+".attn.to_k", D, inner, false, false),
				V: lin(p+".attn.to_v", D, inner, false, false), Out: lin(p+".attn.to_out.0", inner, D, false, false),
				NormQ: rms(p+".attn.norm_q.weight", cfg.HeadDim, cfg.QKNormEps),
				NormK: rms(p+".attn.norm_k.weight", cfg.HeadDim, cfg.QKNormEps),
			},
			FF: h3FF{Up: lin(p+".ff.up", D, cfg.FFNDim, false, false), Gate: lin(p+".ff.gate", D, cfg.FFNDim, false, false),
				Down: lin(p+".ff.net.2", cfg.FFNDim, D, false, false)},
		}
		if adaln {
			b.AdaLN = lin(p+".adaln_proj.linear", cfg.TimeDim, 6*minimaxH3Mods*D, true, false)
		}
		return b
	}
	m.ProjIn = lin("proj_in", cfg.PatchDim(), D, true, true)
	m.AudioProjIn = lin("audio_proj_in", cfg.AudioChannels, D, true, true)
	m.ContextEmbedder = lin("context_embedder", cfg.TextDim, D, true, false)
	m.Time1 = lin("time_embedder.linear_1", cfg.FreqDim, cfg.TimeHidden, true, true)
	m.Time2 = lin("time_embedder.linear_2", cfg.TimeHidden, cfg.TimeDim, true, true)
	for i := range cfg.NumRefiner {
		m.Refiner = append(m.Refiner, block(fmt.Sprintf("token_refiner.refiner_blocks.%d", i), false))
	}
	m.RefinerNorm = rms("token_refiner.final_norm.weight", D, cfg.FinalNormEps)
	for i := range cfg.NumLayers {
		m.Blocks = append(m.Blocks, block(fmt.Sprintf("transformer_blocks.%d", i), true))
	}
	m.NormOut = rms("norm_out.norm.weight", D, cfg.FinalNormEps)
	m.NormOutLin = lin("norm_out.linear", cfg.TimeDim, 2*D, true, false)
	m.ProjOut = lin("proj_out", D, cfg.PatchDim(), true, true)
	m.AudioProjOut = lin("audio_proj_out", D, cfg.AudioChannels, true, true)
	if lerr != nil {
		return nil, lerr
	}
	return m, nil
}

// ropeTables returns the (1, S, 1, 6F) cos / sin of a layout:
// MiniMaxH3RotaryPosEmbed in F32 (the coordinates rounded to F32, one
// inv_freq of F frequencies shared by the three axes, [t | h | w] then
// duplicated for rotate_half), cached for the last layout.
func (m *MiniMaxH3Transformer) ropeTables(l *MiniMaxH3Layout, dev device.Device) (*tensor.Tensor, *tensor.Tensor, error) {
	if m.ropeKey == l && m.ropeDev != nil && m.ropeDev.SameAs(dev) {
		return m.ropeCos, m.ropeSin, nil
	}
	F := m.Cfg.RopeFreqDim
	inv := make([]float32, F)
	for j := range F {
		e := float32(2*j) / float32(2*F)
		inv[j] = 1 / float32(math.Pow(m.Cfg.RopeTheta, float64(e)))
	}
	S, R := l.S(), 6*F
	cs, sn := make([]float32, S*R), make([]float32, S*R)
	for s := range S {
		for a := range 3 {
			p := float32(l.Pos[s][a])
			for j := range F {
				ang := float64(p * inv[j])
				c, si := float32(math.Cos(ang)), float32(math.Sin(ang))
				for _, o := range []int{a*F + j, 3*F + a*F + j} {
					cs[s*R+o], sn[s*R+o] = c, si
				}
			}
		}
	}
	c, err := tensor.New(cs, []int{1, S, 1, R}, dev)
	if err != nil {
		return nil, nil, err
	}
	si, err := tensor.New(sn, []int{1, S, 1, R}, dev)
	if err != nil {
		return nil, nil, err
	}
	m.ropeKey, m.ropeDev, m.ropeCos, m.ropeSin = l, dev, c, si
	return c, si, nil
}

// h3PerRun applies f to each run's rows of x (S, D) with that run's table
// row and concatenates the results.
func h3PerRun(x *tensor.Tensor, runs []h3Run, f func(seg *tensor.Tensor, row int) (*tensor.Tensor, error)) (*tensor.Tensor, error) {
	if len(runs) == 1 {
		return f(x, runs[0].Row)
	}
	parts := make([]*tensor.Tensor, len(runs))
	for i, r := range runs {
		seg, err := x.Narrow(0, r.Start, r.N)
		if err != nil {
			return nil, err
		}
		if parts[i], err = f(seg, r.Row); err != nil {
			return nil, err
		}
	}
	return ops.Concat(parts, 0)
}

// h3Rows is a (R, D) modulation table split into its rows (1, D).
func h3Rows(t *tensor.Tensor) ([]*tensor.Tensor, error) {
	rows := make([]*tensor.Tensor, t.Dim(0))
	for i := range rows {
		r, err := t.Narrow(0, i, 1)
		if err != nil {
			return nil, err
		}
		if rows[i], err = r.Contiguous(); err != nil {
			return nil, err
		}
	}
	return rows, nil
}

// h3Modulate is x · (1 + scale[row]) + shift[row] over the runs; onePlus
// holds 1 + scale.
func h3Modulate(x *tensor.Tensor, runs []h3Run, shift, onePlus []*tensor.Tensor) (*tensor.Tensor, error) {
	return h3PerRun(x, runs, func(seg *tensor.Tensor, row int) (*tensor.Tensor, error) {
		y, err := ops.Mul(seg, onePlus[row])
		if err != nil {
			return nil, err
		}
		return ops.Add(y, shift[row])
	})
}

// adaTables splits a modulation projection (T, n·M·D) into n chunk tables
// of M·T rows (row t·M + m), as diffusers' view(-1, n·D).chunk(n); with
// onePlus the scale tables (indices in scales) get 1 added.
func h3AdaTables(proj *tensor.Tensor, n, D int, scales ...int) ([][]*tensor.Tensor, error) {
	rows := proj.NumElements() / (n * D)
	p, err := proj.Contiguous()
	if err != nil {
		return nil, err
	}
	if p, err = p.Reshape(rows, n*D); err != nil {
		return nil, err
	}
	out := make([][]*tensor.Tensor, n)
	for i := range n {
		c, err := p.Narrow(1, i*D, D)
		if err != nil {
			return nil, err
		}
		if c, err = c.Contiguous(); err != nil {
			return nil, err
		}
		for _, s := range scales {
			if s == i {
				if c, err = ops.Affine(c, 1, 1); err != nil {
					return nil, err
				}
			}
		}
		if out[i], err = h3Rows(c); err != nil {
			return nil, err
		}
	}
	return out, nil
}

// attention runs a's self-attention over x (S, D); with cos / sin, RoPE on
// the first cos.Dim(3) channels of each head.
func (m *MiniMaxH3Transformer) attention(a *h3Attn, x, cos, sin *tensor.Tensor) (*tensor.Tensor, error) {
	H, Dh := m.Cfg.NumHeads, m.Cfg.HeadDim
	S := x.Dim(0)
	head := func(l *nn.Linear, n *nn.RMSNorm) (*tensor.Tensor, error) {
		y, err := l.Forward(x)
		if err != nil {
			return nil, err
		}
		if y, err = y.Reshape(1, S, H, Dh); err != nil {
			return nil, err
		}
		if n != nil {
			if y, err = n.Forward(y); err != nil {
				return nil, err
			}
		}
		if n == nil || cos == nil {
			return y, nil
		}
		return h3RoPE(y, cos, sin)
	}
	q, err := head(a.Q, a.NormQ)
	if err != nil {
		return nil, err
	}
	k, err := head(a.K, a.NormK)
	if err != nil {
		return nil, err
	}
	v, err := head(a.V, nil)
	if err != nil {
		return nil, err
	}
	o, err := h3Attend(q, k, v, m.mixed)
	if err != nil {
		return nil, err
	}
	if o, err = o.Reshape(S, H*Dh); err != nil {
		return nil, err
	}
	return a.Out.Forward(o)
}

// h3RoPE rotates the first R = cos.Dim(3) channels of x (1, S, H, Dh)
// rotate-half style and passes the rest through.
func h3RoPE(x, cos, sin *tensor.Tensor) (*tensor.Tensor, error) {
	R, Dh := cos.Dim(3), x.Dim(3)
	if R == Dh {
		return rotateHalfLast(x, cos, sin)
	}
	r, err := x.Narrow(3, 0, R)
	if err != nil {
		return nil, err
	}
	if r, err = r.Contiguous(); err != nil {
		return nil, err
	}
	if r, err = rotateHalfLast(r, cos, sin); err != nil {
		return nil, err
	}
	p, err := x.Narrow(3, R, Dh-R)
	if err != nil {
		return nil, err
	}
	if p, err = p.Contiguous(); err != nil {
		return nil, err
	}
	return ops.Concat([]*tensor.Tensor{r, p}, 3)
}

// h3Attend is full attention over (1, S, H, Dh) q / k / v (already
// rotated) → (1, S, H·Dh); BF16 flash attention where it applies when
// bf16.
func h3Attend(q, k, v *tensor.Tensor, bf16 bool) (*tensor.Tensor, error) {
	B, S, H, Dh := q.Dim(0), q.Dim(1), q.Dim(2), q.Dim(3)
	if bf16 {
		if o, ok, err := attendBF16(q, k, v); err != nil || ok {
			return o, err
		}
	}
	perm := func(t *tensor.Tensor) (*tensor.Tensor, error) { return permuteContig(t, 0, 2, 1, 3) }
	var err error
	if q, err = perm(q); err != nil {
		return nil, err
	}
	if k, err = perm(k); err != nil {
		return nil, err
	}
	if v, err = perm(v); err != nil {
		return nil, err
	}
	o, err := nn.SDPA(q, k, v, nil)
	if err != nil {
		return nil, err
	}
	if o, err = permuteContig(o, 0, 2, 1, 3); err != nil {
		return nil, err
	}
	return o.Reshape(B, S, H*Dh)
}

func (m *MiniMaxH3Transformer) feedForward(f *h3FF, x *tensor.Tensor) (*tensor.Tensor, error) {
	u, err := f.Up.Forward(x)
	if err != nil {
		return nil, err
	}
	g, err := f.Gate.Forward(x)
	if err != nil {
		return nil, err
	}
	if g, err = ops.SiLU(g); err != nil {
		return nil, err
	}
	if u, err = ops.Mul(u, g); err != nil {
		return nil, err
	}
	return f.Down.Forward(u)
}

// refine runs the token refiner over the projected text (Nt, D).
func (m *MiniMaxH3Transformer) refine(x *tensor.Tensor) (*tensor.Tensor, error) {
	for _, b := range m.Refiner {
		n, err := b.Norm1.Forward(x)
		if err != nil {
			return nil, err
		}
		a, err := m.attention(&b.Attn, n, nil, nil)
		if err != nil {
			return nil, err
		}
		if x, err = ops.Add(x, a); err != nil {
			return nil, err
		}
		if n, err = b.Norm2.Forward(x); err != nil {
			return nil, err
		}
		f, err := m.feedForward(&b.FF, n)
		if err != nil {
			return nil, err
		}
		if x, err = ops.Add(x, f); err != nil {
			return nil, err
		}
	}
	return m.RefinerNorm.Forward(x)
}

func (m *MiniMaxH3Transformer) block(b *h3Block, x, stemb, cos, sin *tensor.Tensor, runs []h3Run) (*tensor.Tensor, error) {
	D := m.Cfg.Hidden
	proj, err := b.AdaLN.Forward(stemb)
	if err != nil {
		return nil, err
	}
	// shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp
	t, err := h3AdaTables(proj, 6, D, 1, 4)
	if err != nil {
		return nil, err
	}
	gated := func(x, y *tensor.Tensor, gate []*tensor.Tensor) (*tensor.Tensor, error) {
		g, err := h3PerRun(y, runs, func(seg *tensor.Tensor, row int) (*tensor.Tensor, error) { return ops.Mul(seg, gate[row]) })
		if err != nil {
			return nil, err
		}
		return ops.Add(x, g)
	}
	n, err := b.Norm1.Forward(x)
	if err != nil {
		return nil, err
	}
	if n, err = h3Modulate(n, runs, t[0], t[1]); err != nil {
		return nil, err
	}
	a, err := m.attention(&b.Attn, n, cos, sin)
	if err != nil {
		return nil, err
	}
	if x, err = gated(x, a, t[2]); err != nil {
		return nil, err
	}
	if n, err = b.Norm2.Forward(x); err != nil {
		return nil, err
	}
	if n, err = h3Modulate(n, runs, t[3], t[4]); err != nil {
		return nil, err
	}
	f, err := m.feedForward(&b.FF, n)
	if err != nil {
		return nil, err
	}
	return gated(x, f, t[5])
}

func h3Index(idx []int, dev device.Device) (*tensor.Tensor, error) {
	v := make([]int64, len(idx))
	for i, x := range idx {
		v[i] = int64(x)
	}
	return tensor.New(v, []int{len(v)}, dev)
}

// h3Rows2D views x (1, N, C) or (N, C) as (N, C).
func h3Flat(x *tensor.Tensor) (*tensor.Tensor, error) {
	if x.Rank() == 3 {
		if x.Dim(0) != 1 {
			return nil, fmt.Errorf("minimax-h3: batch %d (one packed sequence only)", x.Dim(0))
		}
		c, err := x.Contiguous()
		if err != nil {
			return nil, err
		}
		return c.Reshape(x.Dim(1), x.Dim(2))
	}
	if x.Rank() != 2 {
		return nil, fmt.Errorf("minimax-h3: rows %v, want (1, N, C) or (N, C)", x.Shape())
	}
	return x, nil
}

// Forward predicts the velocities of the video rows (Nv, patch dim) and
// audio rows (Na, audio channels) — in VideoIdx / AudioIdx order, the
// conditioning rows included — given the text states (Nt, text_dim) and
// the layout. Rows may be (1, N, C) or (N, C); outputs are (1, N, C). The
// velocity is data-ward (x0 = x_t + (1 − t)·v).
func (m *MiniMaxH3Transformer) Forward(video, audio, text *tensor.Tensor, l *MiniMaxH3Layout) (*tensor.Tensor, *tensor.Tensor, error) {
	cfg := m.Cfg
	S := l.S()
	if len(l.TimestepIdx) != S || len(l.Pos) != S {
		return nil, nil, fmt.Errorf("minimax-h3: layout of %d rows has %d timestep indices, %d positions", S, len(l.TimestepIdx), len(l.Pos))
	}
	var err error
	if video, err = h3Flat(video); err != nil {
		return nil, nil, err
	}
	if audio, err = h3Flat(audio); err != nil {
		return nil, nil, err
	}
	if text, err = h3Flat(text); err != nil {
		return nil, nil, err
	}
	nv, na, nt := video.Dim(0), audio.Dim(0), text.Dim(0)
	if nv != len(l.VideoIdx) || na != len(l.AudioIdx) || nt != len(l.TextIdx) || nv+na+nt != S {
		return nil, nil, fmt.Errorf("minimax-h3: %d / %d / %d video / audio / text rows for a layout of %d / %d / %d (S %d)",
			nv, na, nt, len(l.VideoIdx), len(l.AudioIdx), len(l.TextIdx), S)
	}
	dev := video.Device()
	ve, err := m.ProjIn.Forward(video)
	if err != nil {
		return nil, nil, err
	}
	ae, err := m.AudioProjIn.Forward(audio)
	if err != nil {
		return nil, nil, err
	}
	te, err := m.ContextEmbedder.Forward(text)
	if err != nil {
		return nil, nil, err
	}
	if te, err = m.refine(te); err != nil {
		return nil, nil, err
	}
	// Scatter: row s of the sequence is row src[s] of [text | video | audio].
	src := make([]int, S)
	for i, s := range l.TextIdx {
		src[s] = i
	}
	for i, s := range l.VideoIdx {
		src[s] = nt + i
	}
	for i, s := range l.AudioIdx {
		src[s] = nt + nv + i
	}
	x, err := ops.Concat([]*tensor.Tensor{te, ve, ae}, 0)
	if err != nil {
		return nil, nil, err
	}
	ident := true
	for i, v := range src {
		ident = ident && i == v
	}
	if !ident {
		idx, err := h3Index(src, dev)
		if err != nil {
			return nil, nil, err
		}
		if x, err = ops.IndexSelect(x, idx); err != nil {
			return nil, nil, err
		}
	}
	cos, sin, err := m.ropeTables(l, dev)
	if err != nil {
		return nil, nil, err
	}
	p, err := wanTimestepEmbedding(l.Timesteps, cfg.FreqDim, dev)
	if err != nil {
		return nil, nil, err
	}
	temb, err := mlpSiLU(m.Time1, m.Time2, p)
	if err != nil {
		return nil, nil, err
	}
	stemb, err := ops.SiLU(temb)
	if err != nil {
		return nil, nil, err
	}
	runs := h3Runs(func(i int) int { return l.TimestepIdx[i]*minimaxH3Mods + l.Tags[i] }, S)
	for i, b := range m.Blocks {
		if x, err = m.block(b, x, stemb, cos, sin, runs); err != nil {
			return nil, nil, fmt.Errorf("minimax-h3 block %d: %w", i, err)
		}
	}
	proj, err := m.NormOutLin.Forward(stemb)
	if err != nil {
		return nil, nil, err
	}
	so, err := h3AdaTables(proj, 2, cfg.Hidden, 1) // shift, 1 + scale; one row per timestep
	if err != nil {
		return nil, nil, err
	}
	if x, err = m.NormOut.Forward(x); err != nil {
		return nil, nil, err
	}
	if x, err = h3Modulate(x, h3Runs(func(i int) int { return l.TimestepIdx[i] }, S), so[0], so[1]); err != nil {
		return nil, nil, err
	}
	head := func(idx []int, out *nn.Linear) (*tensor.Tensor, error) {
		it, err := h3Index(idx, dev)
		if err != nil {
			return nil, err
		}
		rows, err := ops.IndexSelect(x, it)
		if err != nil {
			return nil, err
		}
		y, err := out.Forward(rows)
		if err != nil {
			return nil, err
		}
		return y.Reshape(1, len(idx), y.Dim(1))
	}
	vo, err := head(l.VideoIdx, m.ProjOut)
	if err != nil {
		return nil, nil, err
	}
	ao, err := head(l.AudioIdx, m.AudioProjOut)
	if err != nil {
		return nil, nil, err
	}
	return vo, ao, nil
}
