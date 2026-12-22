package models

// Vidu S3 Avatar Mini (shengshu-ai/Vidu-S3, GensPI/Vidu-S3): a talking
// video from a portrait and a voice. The backbone is Editing Mini's dense
// DiT (vidu_s3.go) with an audio stream: per chunk, the voice's DAC latents
// (48 kHz audio VAE, 50 tokens/s) and wav2vec2 features (aligned to them)
// are embedded and run through every layer next to the caption and up to
// three reference images; the video tokens attend to all of them and to a
// KV cache of earlier frames. What differs from Editing:
//
//   - The first chunk (prefill) is the portrait's latent itself, written to
//     the cache at t = 0 with 8 audio tokens; every later chunk denoises
//     three latent frames (12 video frames, 0.5 s) with 25 audio tokens, in
//     Euler steps over 1, 0.953125, 0.75, 0.
//   - Every cached key is stored unrotated and re-rotated from position 0
//     on each chunk (video and audio), with a 4-frame sink (the head and the
//     first body chunk, re-encoded clean at t = 0) and a 15-frame window.
//   - RoPE base 256 as 2^(−16i/W) ("exp2"); the audio rotation covers the
//     first quarter of each head, at position / rope_interpolate_factor.
//   - Learned identity embeddings (r_embed) mark the video (row 0) and each
//     reference image (rows 1..3) on queries and keys.

import (
	"fmt"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// Avatar's audio token counts: 8 with the head frame, 25 per chunk of 3
// latent frames.
const (
	ViduS3AvatarHeadAudio   = 8
	ViduS3AvatarChunkAudio  = 25
	ViduS3AvatarChunkFrames = 3
)

type viduAvatarBlock struct {
	xqkv, xproj, aqkv, aproj, cqkv, cproj *viduLin // cproj nil on the last block
	qn, kn, aqn, akn, cqn, ckn            *tensor.Tensor
	xmlp, amlp, cmlp                      viduMLP // cmlp.fc1 nil on the last block
	xmod                                  [][4]*tensor.Tensor
	amod, cmod                            [4]*tensor.Tensor
	ident                                 []*tensor.Tensor // r_embed rows (1, 1, Dh)
}

// ViduS3AvatarBackbone is ViduS3DenseBackbone (Mini) for Avatar.
type ViduS3AvatarBackbone struct {
	Cfg ViduS3Config
	// Timesteps are the Euler schedule, increasing from 0 to 1.
	Timesteps []float64
	// SinkChunks and WindowChunks size the KV cache in chunks: the first
	// SinkChunks stay (Vidu: 2, the head and one body chunk = 4 frames),
	// then the last WindowChunks (5 = 15 frames).
	SinkChunks, WindowChunks int
	// SinkClean re-encodes each sink chunk's denoised frames at t = 0 for
	// the cache (Vidu's sink_clean, on for Avatar).
	SinkClean bool

	dev        device.Device
	bf16       bool
	patch      *viduLin
	patchNorm  *tensor.Tensor
	aEmbed     *viduLin
	aNorm      *tensor.Tensor
	cEmbed     *viduLin
	blocks     []*viduAvatarBlock
	final      *viduLin
	finalScale []*tensor.Tensor
	onesD      *tensor.Tensor
}

// LoadViduS3AvatarBackbone loads an Avatar Mini backbone folder
// (config.json + safetensors, the bf16 or quantized export) on dev;
// storage16 keeps the linear weights at BF16.
func LoadViduS3AvatarBackbone(dir string, dev device.Device, storage16 bool) (*ViduS3AvatarBackbone, error) {
	cfg, err := readViduS3Config(dir)
	if err != nil {
		return nil, err
	}
	if !cfg.avatar() || cfg.TextDim <= 0 || cfg.SpeechChannels <= 0 {
		return nil, fmt.Errorf("vidu s3: %s is not an Avatar backbone", dir)
	}
	if cfg.ReferenceEmbeddings != 0 && cfg.ReferenceEmbeddings < 4 {
		return nil, fmt.Errorf("vidu s3: %d reference embeddings (the video and three references need 4)", cfg.ReferenceEmbeddings)
	}
	hf, err := loadCheckpointTensors(dir)
	if err != nil {
		return nil, err
	}
	m := &ViduS3AvatarBackbone{Cfg: cfg, Timesteps: []float64{0, 0.75, 0.953125, 1},
		SinkChunks: 2, WindowChunks: 5, SinkClean: true, dev: dev, bf16: storage16}
	l := viduLoader{idolLoader: &idolLoader{hf: hf, dev: dev}, bf16: storage16}
	m.patch = l.lin("patch_embed.0")
	m.patchNorm = l.param("patch_embed.1.weight")
	m.aEmbed = l.lin("a_embed.0")
	m.aNorm = l.param("a_embed.1.weight")
	m.cEmbed = l.lin("c_embed.y_proj")
	t1, t2 := l.linear("timestep_embed.linear1"), l.linear("timestep_embed.linear2")
	finalMod := l.linear("final_layer.adaln_modulation.1")
	m.final = l.lin("final_layer.linear")
	type pending struct{ x, a, c *nn.Linear }
	var mods []pending
	Dh := cfg.headDim()
	for i := range cfg.NumLayers {
		p := fmt.Sprintf("vidu_blocks.%d.", i)
		a := p + "self_attention."
		b := &viduAvatarBlock{
			xqkv: l.lin(a + "x_qkv"), xproj: l.lin(a + "x_proj"),
			aqkv: l.lin(a + "a_qkv"), aproj: l.lin(a + "a_proj"), cqkv: l.lin(a + "c_qkv"),
			qn: l.param(a + "q_layernorm.weight"), kn: l.param(a + "k_layernorm.weight"),
			aqn: l.param(a + "a_q_layernorm.weight"), akn: l.param(a + "a_k_layernorm.weight"),
			cqn: l.param(a + "c_q_layernorm.weight"), ckn: l.param(a + "c_k_layernorm.weight"),
			xmlp: l.mlp(p + "x_mlp"), amlp: l.mlp(p + "a_mlp"),
		}
		if i != cfg.NumLayers-1 {
			b.cproj = l.lin(a + "c_proj")
			b.cmlp = l.mlp(p + "c_mlp")
		}
		if cfg.ReferenceEmbeddings > 0 {
			rows := l.host(a + "r_embed.weight")
			if l.err == nil && len(rows) != cfg.ReferenceEmbeddings*Dh {
				l.err = fmt.Errorf("vidu s3: %sr_embed.weight has %d values, want %d x %d", a, len(rows), cfg.ReferenceEmbeddings, Dh)
			}
			for r := range cfg.ReferenceEmbeddings {
				if l.err != nil {
					break
				}
				var t *tensor.Tensor
				if t, l.err = tensor.New(rows[r*Dh:(r+1)*Dh], []int{1, 1, Dh}, dev); l.err == nil {
					b.ident = append(b.ident, t)
				}
			}
		}
		mods = append(mods, pending{l.linear(p + "x_adamod.modulate_proj"), l.linear(p + "a_adamod.modulate_proj"),
			l.linear(p + "c_adamod.modulate_proj")})
		m.blocks = append(m.blocks, b)
	}
	if l.err != nil {
		return nil, fmt.Errorf("vidu s3 avatar backbone: %w", l.err)
	}
	// AdaLN precomputed per timestep; audio and caption always at t = 0.
	o := &iop{}
	var embs []*tensor.Tensor
	for _, t := range m.Timesteps {
		embs = append(embs, viduTimeEmbed(o, t1, t2, t, dev))
	}
	for i, b := range m.blocks {
		for _, e := range embs {
			b.xmod = append(b.xmod, viduAdaLN(o, mods[i].x, e))
		}
		b.amod = viduAdaLN(o, mods[i].a, embs[0])
		b.cmod = viduAdaLN(o, mods[i].c, embs[0])
	}
	for _, e := range embs {
		m.finalScale = append(m.finalScale, o.affine(o.lin(finalMod, o.un(ops.SiLU, e)), 1, 1))
	}
	if o.err != nil {
		return nil, fmt.Errorf("vidu s3 avatar backbone: %w", o.err)
	}
	if m.onesD, err = tensor.Ones(dtype.F32, []int{cfg.HiddenSize}, dev); err != nil {
		return nil, err
	}
	return m, nil
}

func (m *ViduS3AvatarBackbone) rms(o *iop, x *tensor.Tensor) *tensor.Tensor {
	return o.do(func() (*tensor.Tensor, error) { return ops.RMSNorm(x, m.onesD, 1e-6) })
}

// viduAvatarKV is one chunk's cached keys and values per layer, unrotated.
type viduAvatarKV struct{ video, audio []viduKV }

// ViduS3AvatarState is an avatar session: the caption and the KV cache of
// the chunks made so far.
type ViduS3AvatarState struct {
	cache   []viduAvatarKV
	chunk   int
	h, w    int
	caption *tensor.Tensor
}

// Chunks is the number of chunks made so far (the head included).
func (s *ViduS3AvatarState) Chunks() int { return s.chunk }

// ViduS3AvatarInput is one chunk's conditioning.
type ViduS3AvatarInput struct {
	// Prompt is T5Gemma's encoder output (1, L, text_dim) and Mask its
	// attention mask (nil: all rows). Required on the prefill; later nil
	// keeps the previous caption.
	Prompt *tensor.Tensor
	Mask   []float32
	// DAC (1, dac_channels, n) and Speech (1, speech_channels, n) are this
	// chunk's audio tokens: n = 8 on the prefill, 25 after.
	DAC, Speech *tensor.Tensor
	// References are zero to three latent images (1, C, 1, h, w).
	References []*tensor.Tensor
}

// PILBicubicRGB resizes row-major RGB bytes from (w, h) to (ow, oh) as
// Pillow's Image.resize(BICUBIC) does (Vidu's load_image).
func PILBicubicRGB(src []uint8, w, h, ow, oh int) []uint8 { return pilResizeRGB(src, w, h, ow, oh) }

// viduTokensT turns latent frames (1, C, T, h, w) into (T·h·w, C) tokens.
func viduTokensT(o *iop, x *tensor.Tensor) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	C := x.Dim(1)
	n := x.NumElements() / C
	return o.reshape(o.perm(o.reshape(x, C, n), 1, 0), n, C)
}

// viduHost reads a tensor at F32, contiguous, on the host.
func viduHost(t *tensor.Tensor) ([]float32, error) {
	c, err := t.To(device.CPU())
	if err != nil {
		return nil, err
	}
	if c.DType() != dtype.F32 {
		if c, err = ops.Cast(c, dtype.F32); err != nil {
			return nil, err
		}
	}
	if c, err = c.Contiguous(); err != nil {
		return nil, err
	}
	return tensor.MustSlice[float32](c), nil
}

// viduCaption keeps the prompt rows where mask is set, (n, D) on dev.
func viduCaption(prompt *tensor.Tensor, mask []float32, D, capacity int, dev device.Device) (*tensor.Tensor, error) {
	pv, err := viduHost(prompt)
	if err != nil {
		return nil, err
	}
	L := len(pv) / D
	if len(pv) != L*D {
		return nil, fmt.Errorf("vidu s3: prompt %v is not (1, L, %d)", prompt.Shape(), D)
	}
	var rows []float32
	for i := range L {
		if mask == nil || (i < len(mask) && mask[i] != 0) {
			rows = append(rows, pv[i*D:(i+1)*D]...)
		}
	}
	n := len(rows) / D
	if n == 0 || (capacity > 0 && n > capacity) {
		return nil, fmt.Errorf("vidu s3: %d caption tokens (capacity %d)", n, capacity)
	}
	return tensor.New(rows, []int{n, D}, dev)
}

// audioTokens embeds [DAC | speech] (n, dac + speech).
func (m *ViduS3AvatarBackbone) audioTokens(o *iop, in ViduS3AvatarInput, n int) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	for _, c := range []struct {
		t  *tensor.Tensor
		ch int
	}{{in.DAC, m.Cfg.DACChannels}, {in.Speech, m.Cfg.SpeechChannels}} {
		if c.t == nil || c.t.Rank() != 3 || c.t.Dim(0) != 1 || c.t.Dim(1) != c.ch || c.t.Dim(2) != n {
			var s any = "nil"
			if c.t != nil {
				s = c.t.Shape()
			}
			o.err = fmt.Errorf("vidu s3 avatar: audio features %v, want (1, %d, %d)", s, c.ch, n)
			return nil
		}
	}
	dacT := o.perm(o.reshape(o.do(func() (*tensor.Tensor, error) { return in.DAC.To(m.dev) }), m.Cfg.DACChannels, n), 1, 0)
	spT := o.perm(o.reshape(o.do(func() (*tensor.Tensor, error) { return in.Speech.To(m.dev) }), m.Cfg.SpeechChannels, n), 1, 0)
	x := o.cat(1, o.reshape(dacT, n, m.Cfg.DACChannels), o.reshape(spT, n, m.Cfg.SpeechChannels))
	if o.err == nil && x.DType() != dtype.F32 {
		x = o.do(func() (*tensor.Tensor, error) { return ops.Cast(x, dtype.F32) })
	}
	return viduHeadNorm(o, m.aEmbed.forward(o, x), m.aNorm)
}

// viduAvatarCond is one layer's conditioning K/V for a chunk: references
// (nil k when none), the chunk's audio (rotated) and the caption.
type viduAvatarCond struct{ ref, audio, caption viduKV }

// viduAvatarPos are one chunk's rotation tables.
type viduAvatarPos struct {
	video, history, audio, audioHist *viduRope
}

func (m *ViduS3AvatarBackbone) temporalRope(start, n int) (*viduRope, error) {
	Dh := m.Cfg.headDim()
	inv := float32(1 / m.Cfg.RopeInterpolate)
	return newViduRope(n, Dh, [][2]int{{0, Dh / 4}}, "exp2", func(tok, _ int) float32 {
		return float32(start+tok) * inv
	}, m.dev)
}

// conditions runs the caption, audio and reference streams through every
// layer (prepare_conditions) and returns each layer's K/V and the chunk's
// raw audio K/V for the cache.
func (m *ViduS3AvatarBackbone) conditions(o *iop, st *ViduS3AvatarState, in ViduS3AvatarInput, nAudio int, pos viduAvatarPos) ([]viduAvatarCond, []viduKV) {
	H, Dh, C := m.Cfg.NumHeads, m.Cfg.headDim(), m.Cfg.VideoChannels
	if len(in.References) > 3 {
		o.err = fmt.Errorf("vidu s3 avatar: at most three references, got %d", len(in.References))
		return nil, nil
	}
	cp := m.cEmbed.forward(o, st.caption)
	au := m.audioTokens(o, in, nAudio)
	var ref *tensor.Tensor
	var refRopes []*viduRope
	var refLens []int
	for _, r := range in.References {
		if r.Rank() != 5 || r.Dim(0) != 1 || r.Dim(1) != C || r.Dim(2) != 1 {
			o.err = fmt.Errorf("vidu s3 avatar: reference %v, want (1, %d, 1, h, w)", r.Shape(), C)
			return nil, nil
		}
		rp, err := viduVideoRope([]viduGrid{{T: 1, H: r.Dim(3), W: r.Dim(4)}}, Dh, "exp2", m.dev)
		if err != nil {
			o.err = err
			return nil, nil
		}
		refRopes = append(refRopes, rp)
		refLens = append(refLens, r.Dim(3)*r.Dim(4))
		t := viduTokensT(o, o.do(func() (*tensor.Tensor, error) { return r.To(m.dev) }))
		if ref == nil {
			ref = t
		} else {
			ref = o.cat(0, ref, t)
		}
	}
	if ref != nil {
		ref = m.embed(o, ref)
	}
	// rotateRefs rotates each reference's rows with its own grid (all at
	// T = 0) and adds its identity row.
	rotateRefs := func(b *viduAvatarBlock, x *tensor.Tensor) *tensor.Tensor {
		var parts []*tensor.Tensor
		off := 0
		for i, n := range refLens {
			p := refRopes[i].apply(o, o.narrow(x, 0, off, n))
			if len(b.ident) > 0 {
				p = o.add(p, b.ident[i+1])
			}
			parts = append(parts, p)
			off += n
		}
		return o.cat(0, parts...)
	}
	conds := make([]viduAvatarCond, len(m.blocks))
	raws := make([]viduKV, len(m.blocks))
	for i, b := range m.blocks {
		cs, cg, cms, cmg := b.cmod[0], b.cmod[1], b.cmod[2], b.cmod[3]
		as, ag, ams, amg := b.amod[0], b.amod[1], b.amod[2], b.amod[3]
		// Caption: self-attention only.
		cq, ck, cv := viduQKV(o, b.cqkv.forward(o, o.mul(m.rms(o, cp), cs)), H, Dh)
		cq, ck = viduHeadNorm(o, cq, b.cqn), viduHeadNorm(o, ck, b.ckn)
		var cx *tensor.Tensor
		if b.cproj != nil {
			cx = b.cproj.forward(o, viduAttend(o, cq, ck, cv, m.bf16))
		}
		// Audio: the cached audio (re-rotated from 0), itself, the caption.
		aq, ak, av := viduQKV(o, b.aqkv.forward(o, o.mul(m.rms(o, au), as)), H, Dh)
		aq, ak = viduHeadNorm(o, aq, b.aqn), viduHeadNorm(o, ak, b.akn)
		raws[i] = viduKV{ak, av}
		aq, ak = pos.audio.apply(o, aq), pos.audio.apply(o, ak)
		var keys, vals []*tensor.Tensor
		if len(st.cache) > 0 {
			var hk, hv []*tensor.Tensor
			for _, c := range st.cache {
				hk, hv = append(hk, c.audio[i].k), append(hv, c.audio[i].v)
			}
			keys, vals = append(keys, pos.audioHist.apply(o, o.cat(0, hk...))), append(vals, o.cat(0, hv...))
		}
		keys, vals = append(keys, ak, ck), append(vals, av, cv)
		ax := b.aproj.forward(o, viduAttend(o, aq, o.cat(0, keys...), o.cat(0, vals...), m.bf16))
		conds[i] = viduAvatarCond{audio: viduKV{ak, av}, caption: viduKV{ck, cv}}
		// References: self-attention, with the video stream's weights at t = 0.
		var rx *tensor.Tensor
		if ref != nil {
			rq, rk, rv := viduQKV(o, b.xqkv.forward(o, o.mul(m.rms(o, ref), b.xmod[0][0])), H, Dh)
			rq = rotateRefs(b, viduHeadNorm(o, rq, b.qn))
			rk = rotateRefs(b, viduHeadNorm(o, rk, b.kn))
			conds[i].ref = viduKV{rk, rv}
			rx = b.xproj.forward(o, viduAttend(o, rq, rk, rv, m.bf16))
		}
		if b.cmlp.fc1 != nil {
			cp = o.add(cp, o.mul(m.rms(o, cx), cg))
			cp = o.add(cp, o.mul(m.rms(o, b.cmlp.forward(o, o.mul(m.rms(o, cp), cms))), cmg))
		}
		au = o.add(au, o.mul(m.rms(o, ax), ag))
		au = o.add(au, o.mul(m.rms(o, b.amlp.forward(o, o.mul(m.rms(o, au), ams))), amg))
		if ref != nil {
			rg, rms, rmg := b.xmod[0][1], b.xmod[0][2], b.xmod[0][3]
			ref = o.add(ref, o.mul(m.rms(o, rx), rg))
			ref = o.add(ref, o.mul(m.rms(o, b.xmlp.forward(o, o.mul(m.rms(o, ref), rms))), rmg))
		}
		if o.err != nil {
			return nil, nil
		}
	}
	return conds, raws
}

func (m *ViduS3AvatarBackbone) embed(o *iop, x *tensor.Tensor) *tensor.Tensor {
	return viduHeadNorm(o, m.patch.forward(o, x), m.patchNorm)
}

// forward is one velocity evaluation of the video tokens x (n, C) at
// Timesteps[step]; it returns the chunk's per-layer unrotated K/V.
func (m *ViduS3AvatarBackbone) forward(o *iop, st *ViduS3AvatarState, x *tensor.Tensor, step int, conds []viduAvatarCond, pos viduAvatarPos) (*tensor.Tensor, []viduKV) {
	H, Dh := m.Cfg.NumHeads, m.Cfg.headDim()
	tg := m.embed(o, x)
	saved := make([]viduKV, len(m.blocks))
	for i, b := range m.blocks {
		xs, xg, xms, xmg := b.xmod[step][0], b.xmod[step][1], b.xmod[step][2], b.xmod[step][3]
		q, k, v := viduQKV(o, b.xqkv.forward(o, o.mul(m.rms(o, tg), xs)), H, Dh)
		q, k = viduHeadNorm(o, q, b.qn), viduHeadNorm(o, k, b.kn)
		saved[i] = viduKV{k, v}
		q, k = pos.video.apply(o, q), pos.video.apply(o, k)
		var id *tensor.Tensor
		if len(b.ident) > 0 {
			id = b.ident[0]
			q, k = o.add(q, id), o.add(k, id)
		}
		var keys, vals []*tensor.Tensor
		if c := conds[i].ref; c.k != nil {
			keys, vals = append(keys, c.k), append(vals, c.v)
		}
		if len(st.cache) > 0 {
			var hk, hv []*tensor.Tensor
			for _, c := range st.cache {
				hk, hv = append(hk, c.video[i].k), append(hv, c.video[i].v)
			}
			h := pos.history.apply(o, o.cat(0, hk...))
			if id != nil {
				h = o.add(h, id)
			}
			keys, vals = append(keys, h), append(vals, o.cat(0, hv...))
		}
		keys = append(keys, k, conds[i].audio.k, conds[i].caption.k)
		vals = append(vals, v, conds[i].audio.v, conds[i].caption.v)
		a := b.xproj.forward(o, viduAttend(o, q, o.cat(0, keys...), o.cat(0, vals...), m.bf16))
		tg = o.add(tg, o.mul(m.rms(o, a), xg))
		tg = o.add(tg, o.mul(m.rms(o, b.xmlp.forward(o, o.mul(m.rms(o, tg), xms))), xmg))
		if o.err != nil {
			return nil, nil
		}
	}
	return m.final.forward(o, o.mul(m.rms(o, tg), m.finalScale[step])), saved
}

// positions builds a chunk's tables for frames new latent frames and
// nAudio new audio tokens after what the cache holds.
func (m *ViduS3AvatarBackbone) positions(st *ViduS3AvatarState, frames, nAudio int) (viduAvatarPos, error) {
	Dh := m.Cfg.headDim()
	hw := st.h * st.w
	histFrames, histAudio := 0, 0
	for _, c := range st.cache {
		histFrames += c.video[0].k.Dim(0) / hw
		histAudio += c.audio[0].k.Dim(0)
	}
	var p viduAvatarPos
	var err error
	if p.video, err = viduVideoRope([]viduGrid{{T: frames, H: st.h, W: st.w, T0: histFrames}}, Dh, "exp2", m.dev); err != nil {
		return p, err
	}
	if histFrames > 0 {
		if p.history, err = viduVideoRope([]viduGrid{{T: histFrames, H: st.h, W: st.w}}, Dh, "exp2", m.dev); err != nil {
			return p, err
		}
	}
	if p.audio, err = m.temporalRope(histAudio, nAudio); err != nil {
		return p, err
	}
	if histAudio > 0 {
		if p.audioHist, err = m.temporalRope(0, histAudio); err != nil {
			return p, err
		}
	}
	return p, nil
}

// push adds a chunk's K/V to the cache and evicts past the window.
func (m *ViduS3AvatarBackbone) push(st *ViduS3AvatarState, video, audio []viduKV) {
	st.cache = append(st.cache, viduAvatarKV{video, audio})
	if len(st.cache) > m.SinkChunks+m.WindowChunks {
		keep := append([]viduAvatarKV{}, st.cache[:m.SinkChunks]...)
		st.cache = append(keep, st.cache[len(st.cache)-m.WindowChunks:]...)
	}
	st.chunk++
}

// Prefill starts a video with the portrait's latent head (1, C, 1, h, w):
// it is cached at t = 0 with the first 8 audio tokens; the video's first
// frame is the head itself.
func (m *ViduS3AvatarBackbone) Prefill(head *tensor.Tensor, in ViduS3AvatarInput) (*ViduS3AvatarState, error) {
	C := m.Cfg.VideoChannels
	if head == nil || head.Rank() != 5 || head.Dim(0) != 1 || head.Dim(1) != C || head.Dim(2) != 1 {
		return nil, fmt.Errorf("vidu s3 avatar: head latent must be (1, %d, 1, h, w)", C)
	}
	if in.Prompt == nil {
		return nil, fmt.Errorf("vidu s3 avatar: the prefill needs a prompt")
	}
	st := &ViduS3AvatarState{h: head.Dim(3), w: head.Dim(4)}
	var err error
	if st.caption, err = viduCaption(in.Prompt, in.Mask, m.Cfg.TextDim, m.Cfg.CaptionLength, m.dev); err != nil {
		return nil, err
	}
	pos, err := m.positions(st, 1, ViduS3AvatarHeadAudio)
	if err != nil {
		return nil, err
	}
	o := &iop{}
	conds, rawAudio := m.conditions(o, st, in, ViduS3AvatarHeadAudio, pos)
	x := viduTokensT(o, o.do(func() (*tensor.Tensor, error) { return head.To(m.dev) }))
	_, kv := m.forward(o, st, x, 0, conds, pos)
	if o.err != nil {
		return nil, o.err
	}
	m.push(st, kv, rawAudio)
	return st, nil
}

// Chunk makes the next three latent frames (1, C, 3, h, w) from unit noise
// of that shape, with len(Timesteps) − 1 Euler steps, and adds them to the
// KV cache.
func (m *ViduS3AvatarBackbone) Chunk(st *ViduS3AvatarState, noise *tensor.Tensor, in ViduS3AvatarInput) (*tensor.Tensor, error) {
	C, F := m.Cfg.VideoChannels, ViduS3AvatarChunkFrames
	if st == nil || st.chunk == 0 {
		return nil, fmt.Errorf("vidu s3 avatar: Chunk before Prefill")
	}
	if noise == nil || noise.Rank() != 5 || noise.Dim(0) != 1 || noise.Dim(1) != C || noise.Dim(2) != F ||
		noise.Dim(3) != st.h || noise.Dim(4) != st.w {
		return nil, fmt.Errorf("vidu s3 avatar: noise must be (1, %d, %d, %d, %d)", C, F, st.h, st.w)
	}
	if in.Prompt != nil {
		c, err := viduCaption(in.Prompt, in.Mask, m.Cfg.TextDim, m.Cfg.CaptionLength, m.dev)
		if err != nil {
			return nil, err
		}
		st.caption = c
	}
	pos, err := m.positions(st, F, ViduS3AvatarChunkAudio)
	if err != nil {
		return nil, err
	}
	o := &iop{}
	conds, rawAudio := m.conditions(o, st, in, ViduS3AvatarChunkAudio, pos)
	x := viduTokensT(o, o.do(func() (*tensor.Tensor, error) { return noise.To(m.dev) }))
	if o.err == nil && x.DType() != dtype.F32 {
		x = o.do(func() (*tensor.Tensor, error) { return ops.Cast(x, dtype.F32) })
	}
	clean := m.SinkClean && st.chunk < m.SinkChunks
	var current []viduKV
	ts := m.Timesteps
	for step := len(ts) - 1; step > 0; step-- {
		v, kv := m.forward(o, st, x, step, conds, pos)
		x = o.add(x, o.affine(v, ts[step-1]-ts[step], 0))
		if step == 1 {
			current = kv
		}
		if o.err != nil {
			return nil, o.err
		}
	}
	if clean {
		_, current = m.forward(o, st, x, 0, conds, pos)
	}
	if o.err != nil {
		return nil, o.err
	}
	m.push(st, current, rawAudio)
	out := o.reshape(o.perm(o.reshape(x, F, st.h, st.w, C), 3, 0, 1, 2), 1, C, F, st.h, st.w)
	return out, o.err
}
