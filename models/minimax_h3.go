package models

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// MiniMaxH3Config is diffusers' MiniMaxH3Transformer3DModel config, or
// MiniMaxH3ImageTransformer2DModel's (no audio, one output head per step).
type MiniMaxH3Config struct {
	Class         string  `json:"_class_name"`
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
	StepHeads     int     `json:"num_pdd_heads"` // MiniMax-H3-Image: output heads, one per sampling step
}

// MiniMaxH3ImageClass is MiniMax-H3-Image's transformer class.
const MiniMaxH3ImageClass = "MiniMaxH3ImageTransformer2DModel"

// Image reports MiniMax-H3-Image's transformer.
func (c MiniMaxH3Config) Image() bool { return c.Class == MiniMaxH3ImageClass }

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
	// StepHeads are MiniMax-H3-Image's output heads, one per sampling step
	// (F32); it has no ProjOut and no audio projections.
	StepHeads []*nn.Linear
	// FFRows is how many rows the feed-forward runs at a time, whose
	// activations are the widest (the output is the same): 0 picks it
	// (ffRowsFused, ffRowsDefault), negative is the whole sequence.
	FFRows           int
	mixed            bool // 16-bit compute on CUDA (BF16 attention)
	ropeKey          *MiniMaxH3Layout
	ropeDev          device.Device
	ropeCos, ropeSin *tensor.Tensor
	stream           *h3Stream    // nil: every block is in Blocks
	hostAda          *h3HostAdaLN // nil: each block has its AdaLN linear
	loras            []h3LoRAUse  // applied adapters (minimax_h3_lora.go)
	pi               *h3Pi        // an applied pi-H3 adapter
	anyflow          *h3AnyFlow   // an applied AnyFlow adapter's output heads
	scratch          *h3Scratch   // the fused path's buffers, kept between steps
	attn8PV          ops.Attn8PV  // 8-bit attention's P·V format (tests pick one)
}

// DropBuffers frees the working buffers Forward keeps for the next step
// (2.9 GiB at 1344x768x124); the next Forward makes new ones.
func (m *MiniMaxH3Transformer) DropBuffers() { m.scratch = nil }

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
	if cfg.Image() {
		if cfg.StepHeads <= 0 {
			return cfg, fmt.Errorf("minimax-h3-image: num_pdd_heads %d", cfg.StepHeads)
		}
		cfg.AudioChannels = 0
	}
	if 6*cfg.RopeFreqDim > cfg.HeadDim {
		return cfg, fmt.Errorf("minimax-h3: rope_freq_dim %d rotates more than head_dim %d", cfg.RopeFreqDim, cfg.HeadDim)
	}
	return cfg, nil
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

// h3FFSliceBytes bounds one F32 activation (rows, ffn) of the unfused
// feed-forward, which has up to four of them live: 9216 rows for the real
// model. The whole sequence's would be 2.2 GB each at 1344x768x124, more
// than many WebGPU adapters bind as one buffer.
const h3FFSliceBytes = 512 << 20

// ffRowsDefault is the unfused path's slice when FFRows is 0.
func ffRowsDefault(ffn int) int { return max(h3FFSliceBytes/(4*ffn)/1024, 1) * 1024 }

// feedForward is Down(Up(x) · silu(Gate(x))) over x (S, D), in row slices.
func (m *MiniMaxH3Transformer) feedForward(f *h3FF, x *tensor.Tensor) (*tensor.Tensor, error) {
	S, rows := x.Dim(0), m.FFRows
	if rows == 0 {
		rows = ffRowsDefault(m.Cfg.FFNDim)
	}
	if rows < 0 || rows >= S {
		return feedForwardRows(f, x)
	}
	var parts []*tensor.Tensor
	for r := 0; r < S; r += rows {
		in, err := x.Narrow(0, r, min(rows, S-r))
		if err == nil {
			in, err = in.Contiguous()
		}
		if err != nil {
			return nil, err
		}
		y, err := feedForwardRows(f, in)
		if err != nil {
			return nil, err
		}
		parts = append(parts, y)
	}
	return ops.Concat(parts, 0)
}

func feedForwardRows(f *h3FF, x *tensor.Tensor) (*tensor.Tensor, error) {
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

func (m *MiniMaxH3Transformer) block(i int, b *h3Block, x, stemb, cos, sin *tensor.Tensor, runs []h3Run, l *MiniMaxH3Layout) (*tensor.Tensor, error) {
	D := m.Cfg.Hidden
	proj, err := m.adaProj(i, b, stemb, l)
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
	if m.Cfg.Image() {
		return nil, nil, fmt.Errorf("minimax-h3: an image transformer runs ForwardImage")
	}
	return m.forward(video, audio, text, l, m.ProjOut)
}

// ForwardImage predicts MiniMax-H3-Image's velocities of the image rows
// (1, Ni, patch dim), in VideoIdx order, with the output head of sampling
// step: Forward without audio rows.
func (m *MiniMaxH3Transformer) ForwardImage(image, text *tensor.Tensor, l *MiniMaxH3Layout, step int) (*tensor.Tensor, error) {
	if !m.Cfg.Image() {
		return nil, fmt.Errorf("minimax-h3: ForwardImage needs MiniMax-H3-Image's transformer, not %s", m.Cfg.Class)
	}
	if step < 0 || step >= len(m.StepHeads) {
		return nil, fmt.Errorf("minimax-h3-image: step %d of a transformer with %d output heads", step, len(m.StepHeads))
	}
	if len(l.AudioIdx) != 0 {
		return nil, fmt.Errorf("minimax-h3-image: the layout has %d audio rows", len(l.AudioIdx))
	}
	v, _, err := m.forward(image, nil, text, l, m.StepHeads[step])
	return v, err
}

// forward runs the packed sequence; audio is nil when there is none, out
// the video rows' output head.
func (m *MiniMaxH3Transformer) forward(video, audio, text *tensor.Tensor, l *MiniMaxH3Layout, out *nn.Linear) (*tensor.Tensor, *tensor.Tensor, error) {
	cfg := m.Cfg
	S := l.S()
	if len(l.TimestepIdx) != S || len(l.Pos) != S {
		return nil, nil, fmt.Errorf("minimax-h3: layout of %d rows has %d timestep indices, %d positions", S, len(l.TimestepIdx), len(l.Pos))
	}
	var err error
	if video, err = h3Flat(video); err != nil {
		return nil, nil, err
	}
	na := 0
	if audio != nil {
		if audio, err = h3Flat(audio); err != nil {
			return nil, nil, err
		}
		na = audio.Dim(0)
	}
	if text, err = h3Flat(text); err != nil {
		return nil, nil, err
	}
	nv, nt := video.Dim(0), text.Dim(0)
	if nv != len(l.VideoIdx) || na != len(l.AudioIdx) || nt != len(l.TextIdx) || nv+na+nt != S {
		return nil, nil, fmt.Errorf("minimax-h3: %d / %d / %d video / audio / text rows for a layout of %d / %d / %d (S %d)",
			nv, na, nt, len(l.VideoIdx), len(l.AudioIdx), len(l.TextIdx), S)
	}
	dev := video.Device()
	ve, err := m.ProjIn.Forward(video)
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
	parts := []*tensor.Tensor{te, ve}
	if audio != nil {
		ae, err := m.AudioProjIn.Forward(audio)
		if err != nil {
			return nil, nil, err
		}
		parts = append(parts, ae)
	}
	x, err := ops.Concat(parts, 0)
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
	if m.fusedOK(x) {
		if err := m.forwardFused(x, stemb, cos, sin, l); err != nil {
			return nil, nil, err
		}
	} else {
		runs := h3Runs(func(i int) int { return l.TimestepIdx[i]*minimaxH3Mods + l.Tags[i] }, S)
		if err = m.eachBlock(func(i int, b *h3Block) error {
			var err error
			if x, err = m.block(i, b, x, stemb, cos, sin, runs, l); err != nil {
				return fmt.Errorf("minimax-h3 block %d: %w", i, err)
			}
			return nil
		}); err != nil {
			return nil, nil, err
		}
	}
	var proj *tensor.Tensor
	if m.pi != nil {
		proj, err = m.pi.normOut(l.Timesteps)
	} else {
		proj, err = m.NormOutLin.Forward(stemb)
	}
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
	vo, err := head(l.VideoIdx, out)
	if err != nil || audio == nil {
		return vo, nil, err
	}
	ao, err := head(l.AudioIdx, m.AudioProjOut)
	if err != nil {
		return nil, nil, err
	}
	return vo, ao, nil
}
