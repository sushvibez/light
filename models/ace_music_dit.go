package models

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// AceMusicDiT is ACE Music V1 Flash's flow-matching DiT (dit/): two causal
// Qwen3.5 text towers (caption prompt and lyrics, 1024 wide) and a 24-layer
// Qwen3.5 backbone (2048 wide) run bidirectionally, whose full-attention
// layers drop the causal mask and whose odd Gated DeltaNet layers scan the
// sequence backwards. Layers 18-23 also read a learned 16-row "refiner"
// with the audio rows' own queries. FlowText2Music packs [prompt, lyrics,
// null vocal reference, timestep token, audio] and predicts the velocity of
// the 128-channel, 25 Hz audio latent, one row per music token.
type AceMusicDiT struct {
	act   dtype.DType
	dev   device.Device
	shift float64

	prompt, lyric aceTextEncoder
	tower         *Qwen35
	refiner       map[int]*aceRefiner

	targetProj, srcProj, projIn, projOut *nn.Linear
	promptProj, lyricProj, flowHead      *nn.Linear
	tMLP0, tMLP2, musicProj              *nn.Linear
	maskEmb, timeEmb, musicEmb           *nn.Embedding
	nullToken                            *tensor.Tensor // (1, 1, H)
	silence                              []float32      // rows × 128
	hidden                               int
	traced                               int // Velocity calls, for LIGHT_PROFILE_GPU
}

type aceTextEncoder struct {
	emb *nn.Embedding // host table
	m   *Qwen35
}

// aceRefiner is one layer's learned keys and values, (1, heads, 16, width).
type aceRefiner struct {
	k, v  *tensor.Tensor
	scale float64
	heads int
	width int
}

type aceDiTConfig struct {
	PatchSize int             `json:"patch_size"`
	Tower     json.RawMessage `json:"tower"`
	TextTower json.RawMessage `json:"text_tower"`
	Sampler   struct {
		Shift float64 `json:"shift"`
	} `json:"sampler"`
}

// LoadAceMusicDiT reads dit/config.json and dit/weights.safetensors from dir
// at the activation dtype act (F32, or BF16 on CUDA).
func LoadAceMusicDiT(dir string, dev device.Device, act dtype.DType) (*AceMusicDiT, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, err
	}
	var cfg aceDiTConfig
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return nil, fmt.Errorf("ace music dit config: %w", err)
	}
	if cfg.PatchSize != 1 {
		return nil, fmt.Errorf("ace music dit: patch_size %d, Flash's DiT has 1", cfg.PatchSize)
	}
	hf, _, err := safetensors.LoadFiles([]string{filepath.Join(dir, "weights.safetensors")}, device.CPU())
	if err != nil {
		return nil, err
	}
	d := &AceMusicDiT{act: act, dev: dev, shift: cfg.Sampler.Shift, refiner: map[int]*aceRefiner{}}
	if d.shift == 0 {
		d.shift = 1
	}
	take := func(name string) (*tensor.Tensor, error) {
		t, ok := hf[name]
		if !ok {
			return nil, fmt.Errorf("ace music dit: missing %s", name)
		}
		delete(hf, name)
		return t, nil
	}
	place := func(t *tensor.Tensor, dt dtype.DType, on device.Device) (*tensor.Tensor, error) {
		var err error
		if t, err = t.Contiguous(); err != nil {
			return nil, err
		}
		if t.DType() != dt {
			if t, err = ops.Cast(t, dt); err != nil {
				return nil, err
			}
		}
		return t.To(on)
	}

	tower := func(raw json.RawMessage, prefix, norm string, bidirectional bool) (*Qwen35, error) {
		c, err := parseQwen35Config(raw)
		if err != nil {
			return nil, err
		}
		c.WeightDType = act
		c.lazyWeights = true
		c.TieEmbed = false
		m, err := NewQwen35(c, dev)
		if err != nil {
			return nil, err
		}
		m.bidirectional = bidirectional
		r := newQwen35Reader(m.Cfg, hf, nil, dev)
		for i, b := range m.Blocks {
			if err := r.block(b, prefix+"layers."+strconv.Itoa(i)+"."); err != nil {
				return nil, err
			}
		}
		if err := r.normPlusOne(&m.FinalNorm.Weight, norm); err != nil {
			return nil, err
		}
		return m, nil
	}
	for _, e := range []struct {
		enc  *aceTextEncoder
		name string
	}{{&d.prompt, "prompt_encoder"}, {&d.lyric, "lyrics_encoder"}} {
		if e.enc.m, err = tower(cfg.TextTower, e.name+".transformer.", e.name+".norm.weight", false); err != nil {
			return nil, err
		}
		w, err := take(e.name + ".embed_tokens.weight")
		if err != nil {
			return nil, err
		}
		// The table stays on the host in its stored dtype; a lookup ships
		// only its rows.
		if e.enc.emb, err = nn.NewEmbeddingFromWeight(w); err != nil {
			return nil, err
		}
	}
	if d.tower, err = tower(cfg.Tower, "model.transformer.", "model.final_norm.weight", true); err != nil {
		return nil, err
	}
	tc := d.tower.Cfg
	d.hidden = tc.HiddenSize
	for i := range tc.NumLayers {
		p := "model.transformer.layers." + strconv.Itoa(i) + "."
		if _, ok := hf[p+"refiner_key"]; !ok {
			continue
		}
		heads, width := tc.NumHeads, tc.HeadDim
		if tc.LinearLayers[i] {
			heads, width = tc.LinearKHeads, tc.LinearKDim
		}
		if heads*width != tc.HiddenSize {
			return nil, fmt.Errorf("ace music dit: layer %d's refiner reads %d×%d queries into a %d-wide residual", i, heads, width, tc.HiddenSize)
		}
		ref := &aceRefiner{heads: heads, width: width}
		for _, kv := range []struct {
			dst  **tensor.Tensor
			name string
		}{{&ref.k, "refiner_key"}, {&ref.v, "refiner_value"}} {
			t, err := take(p + kv.name)
			if err != nil {
				return nil, err
			}
			rows := t.Dim(0)
			if t, err = t.Reshape(rows, heads, width); err != nil {
				return nil, err
			}
			if t, err = t.Permute(1, 0, 2); err != nil {
				return nil, err
			}
			if t, err = place(t, act, dev); err != nil {
				return nil, err
			}
			if *kv.dst, err = t.Reshape(1, heads, rows, width); err != nil {
				return nil, err
			}
		}
		s, err := take(p + "refiner_scale")
		if err != nil {
			return nil, err
		}
		if s, err = place(s, dtype.F32, device.CPU()); err != nil {
			return nil, err
		}
		ref.scale = float64(tensor.MustSlice[float32](s)[0])
		d.refiner[i] = ref
	}

	linear := func(name string, bias bool, w2 func(*tensor.Tensor) (*tensor.Tensor, error)) (*nn.Linear, error) {
		w, err := take("model." + name + ".weight")
		if err != nil {
			return nil, err
		}
		if w2 != nil {
			if w, err = w2(w); err != nil {
				return nil, err
			}
		}
		if w, err = place(w, act, dev); err != nil {
			return nil, err
		}
		l, err := nn.NewLinearTied(w, false, dev)
		if err != nil {
			return nil, err
		}
		if bias {
			b, err := take("model." + name + ".bias")
			if err != nil {
				return nil, err
			}
			if l.B, err = place(b, act, dev); err != nil {
				return nil, err
			}
		}
		return l, nil
	}
	// Conv1d (out, in, 1) → (out, in); ConvTranspose1d (in, out, 1) → (out, in).
	conv1 := func(t *tensor.Tensor) (*tensor.Tensor, error) { return t.Reshape(t.Dim(0), t.Dim(1)) }
	convT1 := func(t *tensor.Tensor) (*tensor.Tensor, error) {
		r, err := t.Reshape(t.Dim(0), t.Dim(1))
		if err != nil {
			return nil, err
		}
		return r.Transpose(0, 1)
	}
	for _, l := range []struct {
		dst  **nn.Linear
		name string
		bias bool
		w2   func(*tensor.Tensor) (*tensor.Tensor, error)
	}{
		{&d.targetProj, "target_proj", true, nil},
		{&d.srcProj, "src_proj", true, nil},
		{&d.projIn, "proj_in", true, conv1},
		{&d.projOut, "proj_out", true, convT1},
		{&d.promptProj, "prompt_proj", true, nil},
		{&d.lyricProj, "lyric_proj", true, nil},
		{&d.flowHead, "flow_head", true, nil},
		{&d.tMLP0, "t_embed.mlp.0", true, nil},
		{&d.tMLP2, "t_embed.mlp.2", true, nil},
		{&d.musicProj, "embeddings.ace_music_token_proj", false, nil},
	} {
		if *l.dst, err = linear(l.name, l.bias, l.w2); err != nil {
			return nil, err
		}
	}
	for _, e := range []struct {
		dst  **nn.Embedding
		name string
	}{{&d.maskEmb, "mask_embed"}, {&d.timeEmb, "time_embed"}, {&d.musicEmb, "ace_music_token_embed"}} {
		w, err := take("model.embeddings." + e.name + ".weight")
		if err != nil {
			return nil, err
		}
		if w, err = place(w, act, dev); err != nil {
			return nil, err
		}
		if *e.dst, err = nn.NewEmbeddingFromWeight(w); err != nil {
			return nil, err
		}
	}
	nt, err := take("model.vocal_ref_encoder.null_token")
	if err != nil {
		return nil, err
	}
	if d.nullToken, err = place(nt, act, dev); err != nil {
		return nil, err
	}
	sil, err := take("silence_latents")
	if err != nil {
		return nil, err
	}
	if sil, err = place(sil, dtype.F32, device.CPU()); err != nil {
		return nil, err
	}
	d.silence = tensor.MustSlice[float32](sil)
	// The empty-text embeddings serve guidance; Flash runs at guidance scale one.
	delete(hf, "prompt_null_emb")
	delete(hf, "lyrics_null_emb")
	if len(hf) > 0 {
		var left []string
		for k := range hf {
			left = append(left, k)
		}
		if len(left) > 5 {
			left = left[:5]
		}
		return nil, fmt.Errorf("ace music dit: %d unread tensors, e.g. %s", len(hf), strings.Join(left, ", "))
	}
	return d, nil
}

func (d *AceMusicDiT) positions(T int) (*tensor.Tensor, error) {
	p := make([]int64, T)
	for i := range p {
		p[i] = int64(i)
	}
	return tensor.New(p, []int{T}, d.dev)
}

// EncodePrompt and EncodeLyrics run the caption and lyrics towers on token
// ids and return their final-norm hidden states (1, T, 1024).
func (d *AceMusicDiT) EncodePrompt(ids []int64) (*tensor.Tensor, error) {
	return d.encode(d.prompt, ids)
}

func (d *AceMusicDiT) EncodeLyrics(ids []int64) (*tensor.Tensor, error) {
	return d.encode(d.lyric, ids)
}

func (d *AceMusicDiT) encode(e aceTextEncoder, ids []int64) (*tensor.Tensor, error) {
	if len(ids) == 0 {
		return nil, fmt.Errorf("ace music dit: empty text")
	}
	idx, err := tensor.New(ids, []int{1, len(ids)}, device.CPU())
	if err != nil {
		return nil, err
	}
	h, err := e.emb.Forward(idx)
	if err != nil {
		return nil, err
	}
	if h.DType() != d.act {
		if h, err = ops.Cast(h, d.act); err != nil {
			return nil, err
		}
	}
	if h, err = h.To(d.dev); err != nil {
		return nil, err
	}
	return d.run(e.m, h, -1)
}

// run is a tower's layers and final norm over h (1, T, D). audioStart ≥ 0
// marks the audio rows for the refiner layers (backbone only).
func (d *AceMusicDiT) run(m *Qwen35, h *tensor.Tensor, audioStart int) (*tensor.Tensor, error) {
	T := h.Dim(1)
	pos, err := d.positions(T)
	if err != nil {
		return nil, err
	}
	for i, blk := range m.Blocks {
		reverse := m.bidirectional && blk.linear && i%2 == 1
		if ref := d.refiner[i]; ref != nil && m == d.tower {
			h, err = d.refinerLayer(m, blk, ref, i, h, pos, audioStart, reverse)
		} else if reverse {
			// Only the DeltaNet mixes positions; the norms and the MLP are
			// position-wise, so the whole layer runs in scan order.
			if h, err = ops.Flip(h, 1); err != nil {
				return nil, err
			}
			if h, err = m.runBlockMasked(blk, h, 1, T, 0, pos, d.dev, nil, i, nil); err != nil {
				return nil, err
			}
			h, err = ops.Flip(h, 1)
		} else {
			h, err = m.runBlockMasked(blk, h, 1, T, 0, pos, d.dev, nil, i, nil)
		}
		if err != nil {
			return nil, fmt.Errorf("ace music dit layer %d: %w", i, err)
		}
	}
	return m.FinalNorm.Forward(h)
}

// refinerLayer is a backbone layer whose audio rows also attend to the
// layer's learned refiner rows with the mixer's own queries (the rotated
// attention query, or the DeltaNet's post-conv query), scaled and added to
// the mixer output before the residual.
func (d *AceMusicDiT) refinerLayer(m *Qwen35, blk *qwen35Block, ref *aceRefiner, layer int, x, pos *tensor.Tensor, audioStart int, reverse bool) (*tensor.Tensor, error) {
	if audioStart < 0 {
		return nil, fmt.Errorf("refiner layers need the audio start")
	}
	T := x.Dim(1)
	n, err := blk.InNorm.Forward(x)
	if err != nil {
		return nil, err
	}
	var mixed, q *tensor.Tensor // q: (1, heads, T, width)
	// The mixer's own query, as it computed it (aceReprojectQuery: again).
	reuse := !aceReprojectQuery
	m.keepQuery, m.keptQuery = reuse, nil
	defer func() { m.keepQuery, m.keptQuery = false, nil }()
	if !blk.linear {
		if mixed, err = m.attention(blk, n, 1, T, pos, d.dev, nil, layer, nil, false); err != nil {
			return nil, err
		}
		if reuse && m.keptQuery != nil {
			q = m.keptQuery
		} else if q, err = d.attentionQuery(m, blk, n, pos); err != nil {
			return nil, err
		}
	} else {
		scan := n
		if reverse {
			if scan, err = ops.Flip(n, 1); err != nil {
				return nil, err
			}
		}
		if mixed, err = m.deltaNet(blk, scan, 1, T, nil, layer); err != nil {
			return nil, err
		}
		if reuse && m.keptQuery != nil {
			kd := m.Cfg.LinearKHeads * m.Cfg.LinearKDim
			if q, err = narrowContig(m.keptQuery, 2, 0, kd); err == nil {
				q, err = headsForward(q, 1, T, m.Cfg.LinearKHeads, m.Cfg.LinearKDim)
			}
		} else {
			q, err = d.deltaQuery(m, blk, scan)
		}
		if err != nil {
			return nil, err
		}
		if reverse {
			if mixed, err = ops.Flip(mixed, 1); err != nil {
				return nil, err
			}
			if q, err = ops.Flip(q, 2); err != nil {
				return nil, err
			}
		}
	}
	A := T - audioStart
	if q, err = narrowContig(q, 2, audioStart, A); err != nil {
		return nil, err
	}
	if q.DType() != ref.k.DType() {
		if q, err = ops.Cast(q, ref.k.DType()); err != nil {
			return nil, err
		}
	}
	upd, err := scoredAttend(q, ref.k, ref.v, 1/math.Sqrt(float64(ref.width)), nil)
	if err != nil {
		return nil, err
	}
	if upd, err = upd.Reshape(1, ref.heads, A, ref.width); err != nil {
		return nil, err
	}
	if upd, err = transposeContig(upd, 1, 2); err != nil {
		return nil, err
	}
	if upd, err = upd.Reshape(1, A, ref.heads*ref.width); err != nil {
		return nil, err
	}
	if upd.DType() != dtype.F32 {
		if upd, err = ops.Cast(upd, dtype.F32); err != nil {
			return nil, err
		}
	}
	if upd, err = ops.Affine(upd, ref.scale, 0); err != nil {
		return nil, err
	}
	if upd.DType() != mixed.DType() {
		if upd, err = ops.Cast(upd, mixed.DType()); err != nil {
			return nil, err
		}
	}
	head, err := narrowContig(mixed, 1, 0, audioStart)
	if err != nil {
		return nil, err
	}
	tail, err := narrowContig(mixed, 1, audioStart, A)
	if err != nil {
		return nil, err
	}
	if tail, err = ops.Add(tail, upd); err != nil {
		return nil, err
	}
	if mixed, err = ops.Concat([]*tensor.Tensor{head, tail}, 1); err != nil {
		return nil, err
	}
	res, err := ops.Add(x, mixed)
	if err != nil {
		return nil, err
	}
	p, err := blk.PostNorm.Forward(res)
	if err != nil {
		return nil, err
	}
	mlp, err := m.feedForward(blk, p)
	if err != nil {
		return nil, err
	}
	return ops.Add(res, mlp)
}

// attentionQuery is a full-attention layer's normalized, rotated query.
func (d *AceMusicDiT) attentionQuery(m *Qwen35, blk *qwen35Block, n, pos *tensor.Tensor) (*tensor.Tensor, error) {
	cfg := m.Cfg
	T, NH, HD := n.Dim(1), cfg.NumHeads, cfg.HeadDim
	q, err := blk.QProj.Forward(n)
	if err != nil {
		return nil, err
	}
	if cfg.AttnOutputGate {
		if q, err = q.Reshape(1, T, NH, 2*HD); err != nil {
			return nil, err
		}
		if q, err = narrowContig(q, 3, 0, HD); err != nil {
			return nil, err
		}
	}
	if q, err = headsForward(q, 1, T, NH, HD); err != nil {
		return nil, err
	}
	if q, err = blk.QNorm.Forward(q); err != nil {
		return nil, err
	}
	return m.rope(q, pos)
}

// deltaQuery is a Gated DeltaNet layer's query after the short conv and
// SiLU, before its L2 norm: (1, key heads, T, key dim), F32.
func (d *AceMusicDiT) deltaQuery(m *Qwen35, blk *qwen35Block, scan *tensor.Tensor) (*tensor.Tensor, error) {
	cfg := m.Cfg
	T, Hk, dk := scan.Dim(1), cfg.LinearKHeads, cfg.LinearKDim
	kd := Hk * dk
	qkv, err := blk.InQKV.Forward(scan)
	if err != nil {
		return nil, err
	}
	q, err := narrowContig(qkv, 2, 0, kd)
	if err != nil {
		return nil, err
	}
	if q.DType() != dtype.F32 {
		if q, err = ops.Cast(q, dtype.F32); err != nil {
			return nil, err
		}
	}
	if q, err = transposeContig(q, 1, 2); err != nil {
		return nil, err
	}
	w, err := narrowContig(blk.ConvW, 0, 0, kd)
	if err != nil {
		return nil, err
	}
	if q, _, err = ops.CausalConv1dDepthwise(q, w, nil, true); err != nil {
		return nil, err
	}
	if q, err = transposeContig(q, 1, 2); err != nil {
		return nil, err
	}
	return headsForward(q, 1, T, Hk, dk)
}

// AceMusicWindow is one window's step-invariant inputs (prepare_window).
type AceMusicWindow struct {
	frames               int
	source               []float32 // frames × 128
	mask                 []int64   // 1 = generated row; 0 rows keep the source
	prefix, tail, musicH *tensor.Tensor
}

// PrepareWindow builds a window of frames rows from the source latents
// (frames × 128), the chunk mask (1 = generated row), the music tokens and
// the encoded prompt and lyrics (1, T, 1024).
func (d *AceMusicDiT) PrepareWindow(source []float32, mask []int64, music []int64, prompt, lyric *tensor.Tensor) (*AceMusicWindow, error) {
	L := len(music)
	if len(source) != L*128 || len(mask) != L {
		return nil, fmt.Errorf("ace music dit: %d music tokens, %d source values, %d mask rows", L, len(source), len(mask))
	}
	w := &AceMusicWindow{frames: L, source: source, mask: mask}
	src, err := tensor.New(source, []int{1, L, 128}, d.dev)
	if err != nil {
		return nil, err
	}
	if src, err = ops.Cast(src, d.act); err != nil {
		return nil, err
	}
	srcEmb, err := d.srcProj.Forward(src)
	if err != nil {
		return nil, err
	}
	ids := func(v []int64) (*tensor.Tensor, error) { return tensor.New(v, []int{1, len(v)}, d.dev) }
	mk, err := ids(mask)
	if err != nil {
		return nil, err
	}
	maskEmb, err := d.maskEmb.Forward(mk)
	if err != nil {
		return nil, err
	}
	// Time ids mark every fifth frame (1-based, clamped to the table).
	rows := d.timeEmb.Weight.Dim(0)
	marks := make([]int64, L)
	for p := range marks {
		if p%5 == 0 {
			marks[p] = int64(min(p/5+1, rows-1))
		}
	}
	mt, err := ids(marks)
	if err != nil {
		return nil, err
	}
	timeEmb, err := d.timeEmb.Forward(mt)
	if err != nil {
		return nil, err
	}
	if w.tail, err = ops.Concat([]*tensor.Tensor{srcEmb, maskEmb, timeEmb}, 2); err != nil {
		return nil, err
	}
	mu, err := ids(music)
	if err != nil {
		return nil, err
	}
	me, err := d.musicEmb.Forward(mu)
	if err != nil {
		return nil, err
	}
	if w.musicH, err = d.musicProj.Forward(me); err != nil {
		return nil, err
	}
	ph, err := d.promptProj.Forward(prompt)
	if err != nil {
		return nil, err
	}
	lh, err := d.lyricProj.Forward(lyric)
	if err != nil {
		return nil, err
	}
	if w.prefix, err = ops.Concat([]*tensor.Tensor{ph, lh, d.nullToken}, 1); err != nil {
		return nil, err
	}
	return w, nil
}

// timestepFeatures is TimestepEmbedding's 256 sinusoid features of t, with
// the reference's float32 arithmetic.
func timestepFeatures(t float64) []float32 {
	const half = 128
	lg := float32(math.Log(10000))
	t32 := float32(t)
	out := make([]float32, 2*half)
	for k := range half {
		e := float32(-lg*float32(k)) / half
		a := t32 * float32(math.Exp(float64(e)))
		out[k] = float32(math.Cos(float64(a)))
		out[half+k] = float32(math.Sin(float64(a)))
	}
	return out
}

// Velocity runs the network at ODE time t on value (frames × 128) and
// returns the predicted velocity (frames × 128).
func (d *AceMusicDiT) Velocity(w *AceMusicWindow, value []float32, t float64) ([]float32, error) {
	defer aceGPUTrace(fmt.Sprintf("DiT velocity (%d frames)", w.frames), &d.traced, d.dev)()
	L := w.frames
	x, err := tensor.New(value, []int{1, L, 128}, d.dev)
	if err != nil {
		return nil, err
	}
	if x, err = ops.Cast(x, d.act); err != nil {
		return nil, err
	}
	target, err := d.targetProj.Forward(x)
	if err != nil {
		return nil, err
	}
	a4, err := ops.Concat([]*tensor.Tensor{target, w.tail}, 2)
	if err != nil {
		return nil, err
	}
	audioH, err := d.projIn.Forward(a4)
	if err != nil {
		return nil, err
	}
	if audioH, err = ops.Add(audioH, w.musicH); err != nil {
		return nil, err
	}
	tf, err := tensor.New(timestepFeatures(t), []int{1, 1, 256}, d.dev)
	if err != nil {
		return nil, err
	}
	if tf, err = ops.Cast(tf, d.act); err != nil {
		return nil, err
	}
	th, err := d.tMLP0.Forward(tf)
	if err != nil {
		return nil, err
	}
	if th, err = ops.SiLU(th); err != nil {
		return nil, err
	}
	if th, err = d.tMLP2.Forward(th); err != nil {
		return nil, err
	}
	packed, err := ops.Concat([]*tensor.Tensor{w.prefix, th, audioH}, 1)
	if err != nil {
		return nil, err
	}
	start := packed.Dim(1) - L
	h, err := d.run(d.tower, packed, start)
	if err != nil {
		return nil, err
	}
	if h, err = narrowContig(h, 1, start, L); err != nil {
		return nil, err
	}
	if h, err = d.projOut.Forward(h); err != nil {
		return nil, err
	}
	if h, err = d.flowHead.Forward(h); err != nil {
		return nil, err
	}
	if h.DType() != dtype.F32 {
		if h, err = ops.Cast(h, dtype.F32); err != nil {
			return nil, err
		}
	}
	if h, err = h.To(device.CPU()); err != nil {
		return nil, err
	}
	if h, err = h.Contiguous(); err != nil {
		return nil, err
	}
	return tensor.ToSlice[float32](h)
}

// SilenceSource is the training silence prefix repeated to frames rows.
func (d *AceMusicDiT) SilenceSource(frames int) []float32 {
	rows := len(d.silence) / 128
	out := make([]float32, frames*128)
	for f := range frames {
		copy(out[f*128:(f+1)*128], d.silence[(f%rows)*128:])
	}
	return out
}

// AceMusicSampleOptions sets up one window's flow sampling.
type AceMusicSampleOptions struct {
	Steps   int    // solver intervals (16 by default)
	Sampler string // "midpoint" (default) or "euler"
	// Noise is the state at t = 1, frames × 128.
	Noise []float32
	// Reference continues earlier latents: its first len/128 − Redo rows
	// are kept, the last Redo rows blended into the new ones.
	Reference []float32
	Redo      int
}

// euler_times: u = linspace(1, 0, n + 1) and t = shift·u / (1 + (shift − 1)·u),
// in float32 as torch computes them.
func aceEulerTimes(n int, shift float64) []float64 {
	steps := n + 1
	step := float32(0-1) / float32(steps-1)
	half := steps / 2
	s32 := float32(shift)
	out := make([]float64, steps)
	for i := range steps {
		var u float32
		if i < half {
			u = 1 + step*float32(i)
		} else {
			u = 0 - step*float32(steps-i-1)
		}
		out[i] = float64(s32 * u / (1 + (s32-1)*u))
	}
	return out
}

// Sample integrates the flow ODE for one window from t = 1 to 0 with the
// (x0, eps) state pair of the reference solvers, holding reference rows
// as the release does, and returns the latents (frames × 128).
func (d *AceMusicDiT) Sample(w *AceMusicWindow, o AceMusicSampleOptions) ([]float32, error) {
	L := w.frames
	n := L * 128
	if len(o.Noise) != n {
		return nil, fmt.Errorf("ace music dit: noise has %d values, want %d", len(o.Noise), n)
	}
	refRows := len(o.Reference) / 128
	if o.Redo < 0 || o.Redo > refRows || (refRows > 0 && refRows >= L) {
		return nil, fmt.Errorf("ace music dit: reference of %d rows with redo %d for %d frames", refRows, o.Redo, L)
	}
	if o.Steps == 0 {
		o.Steps = 16
	}
	locked := (refRows - o.Redo) * 128
	predict := func(x0, eps []float32, t float64) ([]float32, error) {
		a, b := float32(1-t), float32(t)
		state := make([]float32, n)
		for i := range state {
			state[i] = a*x0[i] + b*eps[i]
		}
		for i := range locked {
			state[i] = a*o.Reference[i] + b*o.Noise[i]
		}
		// Rows outside the mask (full-song padding) hold the source.
		for r, m := range w.mask {
			if m == 0 {
				copy(state[r*128:(r+1)*128], w.source[r*128:])
			}
		}
		return d.Velocity(w, state, t)
	}
	x0 := make([]float32, n)
	eps := append([]float32(nil), o.Noise...)
	pair := func(state, v []float32, t float64) {
		a, b := float32(t), float32(1-t)
		for i := range state {
			x0[i] = state[i] - a*v[i]
			eps[i] = state[i] + b*v[i]
		}
	}
	mix := func(t float64) []float32 {
		a, b := float32(1-t), float32(t)
		s := make([]float32, n)
		for i := range s {
			s[i] = a*x0[i] + b*eps[i]
		}
		return s
	}
	switch o.Sampler {
	case "", "midpoint":
		times := aceEulerTimes(o.Steps, d.shift)
		for i := 0; i+1 < len(times); i++ {
			start, end := times[i], times[i+1]
			state := mix(start)
			first, err := predict(x0, eps, start)
			if err != nil {
				return nil, err
			}
			a, b := float32(start), float32(1-start)
			hx0, heps := make([]float32, n), make([]float32, n)
			for j := range state {
				hx0[j] = state[j] - a*first[j]
				heps[j] = state[j] + b*first[j]
			}
			middle, err := predict(hx0, heps, (start+end)/2)
			if err != nil {
				return nil, err
			}
			pair(state, middle, start)
		}
	case "euler":
		times := aceEulerTimes(o.Steps, d.shift)
		for i := 0; i+1 < len(times); i++ {
			t := times[i]
			v, err := predict(x0, eps, t)
			if err != nil {
				return nil, err
			}
			pair(mix(t), v, t)
		}
	default:
		return nil, fmt.Errorf("ace music dit: sampler %q (midpoint or euler)", o.Sampler)
	}
	out := x0
	copy(out[:locked], o.Reference[:locked])
	for r := range o.Redo {
		wgt := float32(0)
		if o.Redo > 1 {
			wgt = float32(r) / float32(o.Redo-1)
		}
		row := refRows - o.Redo + r
		for c := range 128 {
			i := row*128 + c
			ref := o.Reference[i]
			out[i] = ref + wgt*(out[i]-ref)
		}
	}
	return out, nil
}

// aceReprojectQuery makes the refiner layers project their queries again
// (attentionQuery, deltaQuery) instead of taking the mixer's (tests: the two
// are the same values).
var aceReprojectQuery = false
