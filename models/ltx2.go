package models

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"hash/fnv"
	"math"
	"os"
	"path/filepath"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// LTX2Config is diffusers' LTX2VideoTransformer3DModel config: LTX-2's
// joint audio-video DiT. The LTX-2.3 / 2.5 switches (gated attention,
// prompt AdaLN, perturbed attention, per-modality text projections in the
// connectors, the keyframe embedding) are read; check says what is
// supported.
type LTX2Config struct {
	InChannels             int     `json:"in_channels"`
	OutChannels            int     `json:"out_channels"`
	PatchSize              int     `json:"patch_size"`
	PatchSizeT             int     `json:"patch_size_t"`
	NumHeads               int     `json:"num_attention_heads"`
	HeadDim                int     `json:"attention_head_dim"`
	CrossAttentionDim      int     `json:"cross_attention_dim"`
	VAEScaleFactors        []int   `json:"vae_scale_factors"`
	PosEmbedMaxPos         int     `json:"pos_embed_max_pos"`
	BaseHeight             int     `json:"base_height"`
	BaseWidth              int     `json:"base_width"`
	AudioInChannels        int     `json:"audio_in_channels"`
	AudioOutChannels       int     `json:"audio_out_channels"`
	AudioPatchSize         int     `json:"audio_patch_size"`
	AudioPatchSizeT        int     `json:"audio_patch_size_t"`
	AudioNumHeads          int     `json:"audio_num_attention_heads"`
	AudioHeadDim           int     `json:"audio_attention_head_dim"`
	AudioCrossAttentionDim int     `json:"audio_cross_attention_dim"`
	AudioScaleFactor       int     `json:"audio_scale_factor"`
	AudioPosEmbedMaxPos    int     `json:"audio_pos_embed_max_pos"`
	AudioSamplingRate      int     `json:"audio_sampling_rate"`
	AudioHopLength         int     `json:"audio_hop_length"`
	NumLayers              int     `json:"num_layers"`
	ActivationFn           string  `json:"activation_fn"`
	QKNorm                 string  `json:"qk_norm"`
	NormElementwiseAffine  bool    `json:"norm_elementwise_affine"`
	NormEps                float64 `json:"norm_eps"`
	CaptionChannels        int     `json:"caption_channels"`
	AttentionBias          bool    `json:"attention_bias"`
	AttentionOutBias       bool    `json:"attention_out_bias"`
	RopeTheta              float64 `json:"rope_theta"`
	CausalOffset           int     `json:"causal_offset"`
	TimestepScale          float64 `json:"timestep_scale_multiplier"`
	CrossAttnTimestepScale float64 `json:"cross_attn_timestep_scale_multiplier"`
	RopeType               string  `json:"rope_type"`

	GatedAttn           bool  `json:"gated_attn"`
	CrossAttnMod        bool  `json:"cross_attn_mod"`
	AudioGatedAttn      bool  `json:"audio_gated_attn"`
	AudioCrossAttnMod   bool  `json:"audio_cross_attn_mod"`
	PerturbedAttn       bool  `json:"perturbed_attn"`
	UsePromptEmbeddings *bool `json:"use_prompt_embeddings"`
	FFBias              *bool `json:"ff_bias"`
	AudioFFBias         *bool `json:"audio_ff_bias"`
	KeyframesAbsPos     bool  `json:"use_keyframes_abs_pos_embedding"`
	// UsePromptAdaLNSingle false (LTX-2.5) makes the prompt keys / values'
	// modulation the static per-block table (no prompt_adaln MLP).
	UsePromptAdaLNSingle *bool `json:"use_prompt_adaln_single"`
}

func ltx2ConfigDefaults() LTX2Config {
	return LTX2Config{InChannels: 128, PatchSize: 1, PatchSizeT: 1, NumHeads: 32, HeadDim: 128,
		CrossAttentionDim: 4096, VAEScaleFactors: []int{8, 32, 32}, PosEmbedMaxPos: 20, BaseHeight: 2048,
		BaseWidth: 2048, AudioInChannels: 128, AudioPatchSize: 1, AudioPatchSizeT: 1, AudioNumHeads: 32,
		AudioHeadDim: 64, AudioCrossAttentionDim: 2048, AudioScaleFactor: 4, AudioPosEmbedMaxPos: 20,
		AudioSamplingRate: 16000, AudioHopLength: 160, NumLayers: 48, ActivationFn: "gelu-approximate",
		QKNorm: "rms_norm_across_heads", NormEps: 1e-6, CaptionChannels: 3840, AttentionBias: true,
		AttentionOutBias: true, RopeTheta: 10000, CausalOffset: 1, TimestepScale: 1000,
		CrossAttnTimestepScale: 1000, RopeType: "interleaved"}
}

func (c LTX2Config) inner() int      { return c.NumHeads * c.HeadDim }
func (c LTX2Config) audioInner() int { return c.AudioNumHeads * c.AudioHeadDim }

func ltx2True(b *bool) bool { return b == nil || *b }

// PromptEmbeddings reports whether the DiT projects the text states itself
// (caption_projection, LTX-2) rather than taking the connectors' per-stream
// states (LTX-2.3 / 2.5).
func (c LTX2Config) PromptEmbeddings() bool { return ltx2True(c.UsePromptEmbeddings) }

// Perturbed reports whether the blocks have STG's perturbed self-attention
// (LTX-2.3 / 2.5): without it an STG pass is a plain conditional one.
func (c LTX2Config) Perturbed() bool { return c.PerturbedAttn }

// promptMod: the prompt cross-attention's keys / values are modulated
// (LTX-2.3 / 2.5); promptAdaLN: by a timestep MLP plus the table (2.3),
// else by the table alone (2.5).
func (c LTX2Config) promptMod() bool   { return c.CrossAttnMod || c.AudioCrossAttnMod }
func (c LTX2Config) promptAdaLN() bool { return c.promptMod() && ltx2True(c.UsePromptAdaLNSingle) }

func ltx2ModRows(crossMod bool) int {
	if crossMod {
		return 9
	}
	return 6
}

// check validates what this port supports: LTX-2's, LTX-2.3's and
// LTX-2.5's DiTs (the keyframe position embedding is not applied: only
// diffusers' DFR pipelines pass a keyframes mask; keyframe conditions
// are LTX2Inputs.KeyframeTimes).
func (c *LTX2Config) check() error {
	if c.OutChannels == 0 {
		c.OutChannels = c.InChannels
	}
	if c.AudioOutChannels == 0 {
		c.AudioOutChannels = c.AudioInChannels
	}
	switch {
	case c.PatchSize != 1 || c.PatchSizeT != 1 || c.AudioPatchSize != 1 || c.AudioPatchSizeT != 1:
		return fmt.Errorf("ltx2: patch sizes other than 1 are not supported")
	case c.RopeType != "split":
		return fmt.Errorf("ltx2: rope_type %q not supported (split)", c.RopeType)
	case c.ActivationFn != "gelu-approximate" || c.QKNorm != "rms_norm_across_heads" || c.NormElementwiseAffine:
		return fmt.Errorf("ltx2: activation %q / qk_norm %q / affine norms not supported", c.ActivationFn, c.QKNorm)
	case c.CrossAttentionDim != c.inner() || c.AudioCrossAttentionDim != c.audioInner():
		return fmt.Errorf("ltx2: cross_attention_dim %d / %d must equal the stream widths %d / %d",
			c.CrossAttentionDim, c.AudioCrossAttentionDim, c.inner(), c.audioInner())
	case len(c.VAEScaleFactors) != 3:
		return fmt.Errorf("ltx2: vae_scale_factors %v, want 3", c.VAEScaleFactors)
	case c.HeadDim%2 != 0 || c.AudioHeadDim%2 != 0:
		return fmt.Errorf("ltx2: odd head dims")
	}
	return nil
}

// ltx2Attn is LTX2Attention: q / k / v / out projections and RMSNorms over
// the whole q and k width (rms_norm_across_heads).
type ltx2Attn struct {
	Q, K, V, Out *nn.Linear
	NormQ, NormK *nn.RMSNorm
	Gate         *nn.Linear // to_gate_logits (gated attention, LTX-2.3): per-head 2·sigmoid gates
	heads        int
	// f32 keeps the self-attention at F32 where 16-bit linears would take
	// the BF16 flash kernel (LTX2TransformerLoadOptions.F32Attention).
	f32 bool
}

// ltx2Block is LTX2VideoTransformerBlock.
type ltx2Block struct {
	Attn1, AudioAttn1 ltx2Attn // self-attention
	Attn2, AudioAttn2 ltx2Attn // prompt cross-attention
	A2V, V2A          ltx2Attn // audio-to-video (q video) and video-to-audio (q audio)
	FF1, FF2          *nn.Linear
	AudioFF1          *nn.Linear
	AudioFF2          *nn.Linear
	Table             *tensor.Tensor // scale_shift_table (6, D); 9 rows with cross_attn_mod
	AudioTable        *tensor.Tensor // (6 or 9, Da)
	VideoCATable      *tensor.Tensor // video_a2v_cross_attn_scale_shift_table (5, D)
	AudioCATable      *tensor.Tensor // (5, Da)
	PromptTable       *tensor.Tensor // prompt_scale_shift_table (2, D) with cross_attn_mod
	AudioPromptTable  *tensor.Tensor // (2, Da)
}

// ltx2AdaLN is LTX2AdaLayerNormSingle: the sinusoidal timestep through a
// two-layer SiLU MLP (the embedding), then linear(silu(·)) to n·D.
type ltx2AdaLN struct {
	L1, L2, Lin *nn.Linear
}

// LTX2Transformer is LTX-2's audio-video DiT (diffusers'
// LTX2VideoTransformer3DModel): a video stream (D = heads·head_dim) and an
// audio stream (Da) of AdaLN blocks with RMSNorm, self-attention (split
// RoPE over frame / row / column in the video, time in the audio),
// cross-attention to the projected text states, audio-to-video and
// video-to-audio cross-attention (time RoPE, their own modulation) and
// tanh-GELU MLPs; then a shift / scale LayerNorm and a projection per
// stream.
type LTX2Transformer struct {
	Cfg                  LTX2Config
	ProjIn, AudioProjIn  *nn.Linear
	Caption1, Caption2   *nn.Linear // caption_projection
	ACaption1, ACaption2 *nn.Linear // audio_caption_projection
	TimeEmbed            ltx2AdaLN  // 6 · D
	AudioTimeEmbed       ltx2AdaLN  // 6 · Da
	CAVideo, CAAudio     ltx2AdaLN  // av_cross_attn_{video,audio}_scale_shift: 4 · D, 4 · Da
	CAVideoGate          ltx2AdaLN  // av_cross_attn_video_a2v_gate: D
	CAAudioGate          ltx2AdaLN  // av_cross_attn_audio_v2a_gate: Da
	PromptAdaLN          *ltx2AdaLN // prompt_adaln: 2 · D (LTX-2.3)
	AudioPromptAdaLN     *ltx2AdaLN // audio_prompt_adaln: 2 · Da
	OutTable, AudioOut   *tensor.Tensor
	// KeyframesAbsPos (1, D) marks single-pixel-frame tokens (LTX-2.5:
	// use_keyframes_abs_pos_embedding; LTX2Inputs.KeyframeMarks).
	KeyframesAbsPos    *tensor.Tensor
	ProjOut, AudioProj *nn.Linear
	Blocks             []*ltx2Block

	// OnBlock (diagnostics, nil otherwise) sees the video and audio hidden
	// states (B, S, D), (B, A, Da) after every block of a Forward; they are
	// the forward's own tensors, valid during the call.
	OnBlock func(i int, x, ax *tensor.Tensor)

	stream               *ltx2Stream
	ones, aones          *tensor.Tensor
	zeros, azeros        *tensor.Tensor
	ropeKey              string
	rope                 [4][2]*tensor.Tensor // video, audio, video cross, audio cross: cos, sin
	firstStreamed, total int
}

// LTX2TransformerLoadOptions adjust LoadLTX2TransformerOpts.
type LTX2TransformerLoadOptions struct {
	// KeepFP8 keeps an FP8 folder's F8E4M3 weights at 8 bits (widened per
	// matmul); otherwise they are widened at load.
	KeepFP8 bool
	// Stream keeps the first Resident blocks loaded and builds the rest
	// from the (memory-mapped) checkpoint per forward pass, Slots at a time.
	Stream          bool
	Resident, Slots int
	// F32Attention runs the self-attention at F32 (SDPA) instead of the
	// BF16 flash kernel that 16-bit linears on CUDA otherwise take.
	// ExactLinears also keeps the linears' F32 inputs unrounded (the 16-bit
	// weights widened in the matmul: Linear.Mixed16 off) and implies
	// F32Attention. Both are for parity checks against diffusers run with
	// F32 activations; they are slower.
	F32Attention, ExactLinears bool
}

// ltx2Stream streams blocks from the host checkpoint.
type ltx2Stream struct {
	hf    map[string]*tensor.Tensor
	dev   device.Device
	wdt   dtype.DType
	mixed bool
	keep8 bool
	cache *nn.ExpertCache[*ltx2Block]
}

// Streamed reports whether some blocks are streamed per forward pass.
func (m *LTX2Transformer) Streamed() bool { return m.stream != nil }

type ltx2Builder struct {
	dev  device.Device
	err  error
	lin  func(in, out int, bias bool) *nn.Linear
	vec  func(shape ...int) *tensor.Tensor
	norm func(dim int) *nn.RMSNorm
}

// newLTX2Builder returns constructors whose linears are placeholders (the
// loader installs the weights) and whose tables and norms are F32.
func newLTX2Builder(eps float64, dev device.Device) *ltx2Builder {
	b := &ltx2Builder{dev: dev}
	b.lin = func(in, out int, bias bool) *nn.Linear {
		if b.err != nil {
			return nil
		}
		l, err := nn.NewLinearPlaceholder(in, out, bias, dev)
		b.err = err
		return l
	}
	b.vec = func(shape ...int) *tensor.Tensor {
		if b.err != nil {
			return nil
		}
		t, err := tensor.Zeros(dtype.F32, shape, dev)
		b.err = err
		return t
	}
	b.norm = func(dim int) *nn.RMSNorm {
		if b.err != nil {
			return nil
		}
		n, err := nn.NewRMSNormWithDType(dim, eps, dtype.F32, dev)
		b.err = err
		return n
	}
	return b
}

func (b *ltx2Builder) attn(qDim, kvDim, heads, headDim int, bias, outBias bool) ltx2Attn {
	inner := heads * headDim
	return ltx2Attn{Q: b.lin(qDim, inner, bias), K: b.lin(kvDim, inner, bias), V: b.lin(kvDim, inner, bias),
		Out: b.lin(inner, qDim, outBias), NormQ: b.norm(inner), NormK: b.norm(inner), heads: heads}
}

// gatedAttn is attn with to_gate_logits when gated.
func (b *ltx2Builder) gatedAttn(gated bool, qDim, kvDim, heads, headDim int, bias, outBias bool) ltx2Attn {
	a := b.attn(qDim, kvDim, heads, headDim, bias, outBias)
	if gated {
		a.Gate = b.lin(qDim, heads, true)
	}
	return a
}

func (b *ltx2Builder) adaLN(D, n int) ltx2AdaLN {
	return ltx2AdaLN{L1: b.lin(256, D, true), L2: b.lin(D, D, true), Lin: b.lin(D, n*D, true)}
}

func (b *ltx2Builder) block(c LTX2Config) *ltx2Block {
	D, Da := c.inner(), c.audioInner()
	ab, ob := c.AttentionBias, c.AttentionOutBias
	vg, ag := c.GatedAttn, c.AudioGatedAttn
	fb, afb := ltx2True(c.FFBias), ltx2True(c.AudioFFBias)
	blk := &ltx2Block{
		Attn1:        b.gatedAttn(vg, D, D, c.NumHeads, c.HeadDim, ab, ob),
		AudioAttn1:   b.gatedAttn(ag, Da, Da, c.AudioNumHeads, c.AudioHeadDim, ab, ob),
		Attn2:        b.gatedAttn(vg, D, c.CrossAttentionDim, c.NumHeads, c.HeadDim, ab, ob),
		AudioAttn2:   b.gatedAttn(ag, Da, c.AudioCrossAttentionDim, c.AudioNumHeads, c.AudioHeadDim, ab, ob),
		A2V:          b.gatedAttn(vg, D, Da, c.AudioNumHeads, c.AudioHeadDim, ab, ob),
		V2A:          b.gatedAttn(ag, Da, D, c.AudioNumHeads, c.AudioHeadDim, ab, ob),
		FF1:          b.lin(D, 4*D, fb),
		FF2:          b.lin(4*D, D, fb),
		AudioFF1:     b.lin(Da, 4*Da, afb),
		AudioFF2:     b.lin(4*Da, Da, afb),
		Table:        b.vec(ltx2ModRows(c.CrossAttnMod), D),
		AudioTable:   b.vec(ltx2ModRows(c.AudioCrossAttnMod), Da),
		VideoCATable: b.vec(5, D),
		AudioCATable: b.vec(5, Da),
	}
	if c.promptMod() {
		blk.PromptTable, blk.AudioPromptTable = b.vec(2, D), b.vec(2, Da)
	}
	return blk
}

// setF32Attention marks every attention of the block F32 (see
// LTX2TransformerLoadOptions.F32Attention).
func (b *ltx2Block) setF32Attention(on bool) {
	for _, a := range []*ltx2Attn{&b.Attn1, &b.AudioAttn1, &b.Attn2, &b.AudioAttn2, &b.A2V, &b.V2A} {
		a.f32 = on
	}
}

// loadLTX2Block fills block i's weights.
func loadLTX2Block(b *ltx2Block, i int, lin func(*nn.Linear, string), vec func(*tensor.Tensor, string), norm func(*nn.RMSNorm, string)) {
	p := fmt.Sprintf("transformer_blocks.%d.", i)
	attn := func(a *ltx2Attn, name string) {
		lin(a.Q, p+name+".to_q")
		lin(a.K, p+name+".to_k")
		lin(a.V, p+name+".to_v")
		lin(a.Out, p+name+".to_out.0")
		norm(a.NormQ, p+name+".norm_q")
		norm(a.NormK, p+name+".norm_k")
		if a.Gate != nil {
			lin(a.Gate, p+name+".to_gate_logits")
		}
	}
	attn(&b.Attn1, "attn1")
	attn(&b.AudioAttn1, "audio_attn1")
	attn(&b.Attn2, "attn2")
	attn(&b.AudioAttn2, "audio_attn2")
	attn(&b.A2V, "audio_to_video_attn")
	attn(&b.V2A, "video_to_audio_attn")
	lin(b.FF1, p+"ff.net.0.proj")
	lin(b.FF2, p+"ff.net.2")
	lin(b.AudioFF1, p+"audio_ff.net.0.proj")
	lin(b.AudioFF2, p+"audio_ff.net.2")
	vec(b.Table, p+"scale_shift_table")
	vec(b.AudioTable, p+"audio_scale_shift_table")
	vec(b.VideoCATable, p+"video_a2v_cross_attn_scale_shift_table")
	vec(b.AudioCATable, p+"audio_a2v_cross_attn_scale_shift_table")
	if b.PromptTable != nil {
		vec(b.PromptTable, p+"prompt_scale_shift_table")
		vec(b.AudioPromptTable, p+"audio_prompt_scale_shift_table")
	}
}

// LoadLTX2Transformer loads a diffusers LTX2VideoTransformer3DModel folder
// at F32 on dev (16-bit linears under nn.WithWeightStorage16[Mixed]).
func LoadLTX2Transformer(dir string, dev device.Device) (*LTX2Transformer, error) {
	return LoadLTX2TransformerOpts(dir, dev, LTX2TransformerLoadOptions{})
}

// ReadLTX2Config reads a transformer folder's config.json.
func ReadLTX2Config(dir string) (LTX2Config, error) {
	cfg := ltx2ConfigDefaults()
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return cfg, err
	}
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return cfg, fmt.Errorf("ltx2 config: %w", err)
	}
	return cfg, cfg.check()
}

// LoadLTX2TransformerOpts is LoadLTX2Transformer with options. A weight-only
// FP8 folder (scripts/verify/make_ltx2_fp8_real.py: F8E4M3 block weights
// with per-tensor weight_scale) is widened at load unless KeepFP8.
func LoadLTX2TransformerOpts(dir string, dev device.Device, o LTX2TransformerLoadOptions) (*LTX2Transformer, error) {
	cfg, err := ReadLTX2Config(dir)
	if err != nil {
		return nil, err
	}
	hf, err := loadCheckpointTensors(dir)
	if err != nil {
		return nil, err
	}
	m, err := newLTX2Transformer(cfg, dev)
	if err != nil {
		return nil, err
	}
	nres := cfg.NumLayers
	if o.Stream {
		nres = max(0, min(o.Resident, cfg.NumLayers))
	}
	wdt, mixed := nn.WeightStorage(cfg.inner())
	if o.ExactLinears {
		mixed = false
	}
	f32 := o.F32Attention || o.ExactLinears
	ld := &ltx2Loader{hf: hf, dev: dev, wdt: wdt, mixed: mixed, keep8: o.KeepFP8, keep: o.Stream}
	b := newLTX2Builder(cfg.NormEps, dev)
	for i := range nres {
		blk := b.block(cfg)
		if b.err != nil {
			return nil, b.err
		}
		loadLTX2Block(blk, i, ld.linear, ld.vec, ld.norm)
		if ld.err != nil {
			return nil, fmt.Errorf("ltx2 block %d: %w", i, ld.err)
		}
		blk.setF32Attention(f32)
		m.Blocks = append(m.Blocks, blk)
	}
	ld.linear(m.ProjIn, "proj_in")
	ld.linear(m.AudioProjIn, "audio_proj_in")
	if cfg.PromptEmbeddings() {
		ld.linear(m.Caption1, "caption_projection.linear_1")
		ld.linear(m.Caption2, "caption_projection.linear_2")
		ld.linear(m.ACaption1, "audio_caption_projection.linear_1")
		ld.linear(m.ACaption2, "audio_caption_projection.linear_2")
	}
	type namedAdaLN struct {
		a    *ltx2AdaLN
		name string
	}
	adas := []namedAdaLN{{&m.TimeEmbed, "time_embed"}, {&m.AudioTimeEmbed, "audio_time_embed"},
		{&m.CAVideo, "av_cross_attn_video_scale_shift"}, {&m.CAAudio, "av_cross_attn_audio_scale_shift"},
		{&m.CAVideoGate, "av_cross_attn_video_a2v_gate"}, {&m.CAAudioGate, "av_cross_attn_audio_v2a_gate"}}
	if m.PromptAdaLN != nil {
		adas = append(adas, namedAdaLN{m.PromptAdaLN, "prompt_adaln"}, namedAdaLN{m.AudioPromptAdaLN, "audio_prompt_adaln"})
	}
	for _, a := range adas {
		ld.linear(a.a.L1, a.name+".emb.timestep_embedder.linear_1")
		ld.linear(a.a.L2, a.name+".emb.timestep_embedder.linear_2")
		ld.linear(a.a.Lin, a.name+".linear")
	}
	ld.vec(m.OutTable, "scale_shift_table")
	ld.vec(m.AudioOut, "audio_scale_shift_table")
	if m.KeyframesAbsPos != nil {
		ld.vec(m.KeyframesAbsPos, "keyframes_abs_pos_embedding")
	}
	ld.linear(m.ProjOut, "proj_out")
	ld.linear(m.AudioProj, "audio_proj_out")
	if ld.err != nil {
		return nil, fmt.Errorf("ltx2 transformer: %w", ld.err)
	}
	if nres < cfg.NumLayers {
		slots := o.Slots
		if slots <= 0 {
			slots = 2
		}
		s := &ltx2Stream{hf: hf, dev: dev, wdt: wdt, mixed: mixed, keep8: o.KeepFP8}
		s.cache, err = nn.NewExpertCache(slots, func(i int) (*ltx2Block, error) {
			bb := newLTX2Builder(cfg.NormEps, dev)
			blk := bb.block(cfg)
			if bb.err != nil {
				return nil, bb.err
			}
			l := &ltx2Loader{hf: hf, dev: dev, wdt: wdt, mixed: mixed, keep8: o.KeepFP8, keep: true}
			loadLTX2Block(blk, i, l.linear, l.vec, l.norm)
			if l.err != nil {
				return nil, fmt.Errorf("ltx2 block %d: %w", i, l.err)
			}
			blk.setF32Attention(f32)
			return blk, nil
		})
		if err != nil {
			return nil, err
		}
		m.stream = s
	}
	m.firstStreamed = nres
	return m, nil
}

// newLTX2Transformer builds the model without blocks (the loader adds them).
func newLTX2Transformer(cfg LTX2Config, dev device.Device) (*LTX2Transformer, error) {
	if err := cfg.check(); err != nil {
		return nil, err
	}
	D, Da := cfg.inner(), cfg.audioInner()
	b := newLTX2Builder(cfg.NormEps, dev)
	m := &LTX2Transformer{Cfg: cfg, total: cfg.NumLayers,
		ProjIn: b.lin(cfg.InChannels, D, true), AudioProjIn: b.lin(cfg.AudioInChannels, Da, true),
		TimeEmbed: b.adaLN(D, ltx2ModRows(cfg.CrossAttnMod)), AudioTimeEmbed: b.adaLN(Da, ltx2ModRows(cfg.AudioCrossAttnMod)),
		CAVideo: b.adaLN(D, 4), CAAudio: b.adaLN(Da, 4), CAVideoGate: b.adaLN(D, 1), CAAudioGate: b.adaLN(Da, 1),
		OutTable: b.vec(2, D), AudioOut: b.vec(2, Da),
		ProjOut: b.lin(D, cfg.OutChannels, true), AudioProj: b.lin(Da, cfg.AudioOutChannels, true)}
	if cfg.PromptEmbeddings() {
		m.Caption1, m.Caption2 = b.lin(cfg.CaptionChannels, D, true), b.lin(D, D, true)
		m.ACaption1, m.ACaption2 = b.lin(cfg.CaptionChannels, Da, true), b.lin(Da, Da, true)
	}
	if cfg.KeyframesAbsPos {
		m.KeyframesAbsPos = b.vec(1, D)
	}
	if cfg.promptAdaLN() {
		pv, pa := b.adaLN(D, 2), b.adaLN(Da, 2)
		m.PromptAdaLN, m.AudioPromptAdaLN = &pv, &pa
	}
	m.zeros = b.vec(D)
	m.azeros = b.vec(Da)
	if b.err != nil {
		return nil, b.err
	}
	var err error
	if m.ones, err = tensor.Ones(dtype.F32, []int{D}, dev); err != nil {
		return nil, err
	}
	if m.aones, err = tensor.Ones(dtype.F32, []int{Da}, dev); err != nil {
		return nil, err
	}
	return m, nil
}

// ltx2Loader installs checkpoint tensors into placeholder layers; the first
// error sticks. keep leaves hf's entries in place (streamed blocks).
type ltx2Loader struct {
	hf    map[string]*tensor.Tensor
	dev   device.Device
	wdt   dtype.DType
	mixed bool
	keep8 bool
	keep  bool
	err   error
}

func (l *ltx2Loader) copy(dst *tensor.Tensor, name string) {
	if l.err != nil {
		return
	}
	if l.keep {
		l.err = copyExactCastKeep(dst, l.hf, name)
	} else {
		l.err = copyExactCast(dst, l.hf, name)
	}
}

func (l *ltx2Loader) vec(dst *tensor.Tensor, name string) { l.copy(dst, name) }

func (l *ltx2Loader) norm(n *nn.RMSNorm, name string) { l.copy(n.Weight, name+".weight") }

// scale is FP8 weight name's per-tensor scale (1 without one).
func (l *ltx2Loader) scale(name string) (float32, error) {
	base := name[:len(name)-len(".weight")]
	for _, k := range []string{base + ".weight_scale", base + ".scale_weight"} {
		s, ok := l.hf[k]
		if !ok {
			continue
		}
		if s.NumElements() != 1 {
			return 0, fmt.Errorf("%s: only per-tensor FP8 scales are supported", k)
		}
		s32, err := ops.Cast(s, dtype.F32)
		if err != nil {
			return 0, err
		}
		if s32, err = s32.Contiguous(); err != nil {
			return 0, err
		}
		if !l.keep {
			delete(l.hf, k)
		}
		return tensor.MustSlice[float32](s32)[0], nil
	}
	return 1, nil
}

// linear installs name.weight / name.bias into a placeholder Linear: 16-bit
// (or F32) storage per the weight-storage scope recorded at load, FP8 kept
// at 8 bits with KeepFP8, else widened (times its scale).
func (l *ltx2Loader) linear(lin *nn.Linear, name string) {
	if l.err != nil {
		return
	}
	wn := name + ".weight"
	src, ok := l.hf[wn]
	if !ok {
		l.err = fmt.Errorf("missing tensor %q", wn)
		return
	}
	if src.Rank() != 2 || src.Dim(0) != lin.OutFeatures() || src.Dim(1) != lin.InFeatures() {
		l.err = fmt.Errorf("%s: shape %v, want (%d, %d)", wn, src.Shape(), lin.OutFeatures(), lin.InFeatures())
		return
	}
	wdt, mixed := l.wdt, l.mixed
	if lin.InFeatures()%2 != 0 {
		wdt, mixed = dtype.F32, false
	}
	if src.DType() == dtype.F8E4M3 {
		sc, err := l.scale(wn)
		if err != nil {
			l.err = err
			return
		}
		if l.keep8 {
			w, err := tensor.Zeros(dtype.F8E4M3, src.Shape().Dims(), l.dev)
			if err == nil {
				err = lin.SetWeight(w)
			}
			if err != nil {
				l.err = err
				return
			}
			lin.F8WeightOnly, lin.WScale, lin.Mixed16 = true, sc, l.mixed
			l.copy(lin.W, wn)
		} else {
			w, err := ops.Cast(src, dtype.F32)
			if err == nil && sc != 1 {
				w, err = ops.Affine(w, float64(sc), 0)
			}
			if err == nil && wdt != dtype.F32 {
				w, err = ops.Cast(w, wdt)
			}
			if err == nil {
				w, err = w.To(l.dev)
			}
			if err == nil {
				err = lin.SetWeight(w)
			}
			if err != nil {
				l.err = fmt.Errorf("%s: %w", wn, err)
				return
			}
			lin.Mixed16 = mixed && wdt != dtype.F32
			if !l.keep {
				delete(l.hf, wn)
			}
		}
	} else {
		w, err := tensor.Empty(wdt, src.Shape().Dims(), l.dev)
		if err == nil {
			err = lin.SetWeight(w)
		}
		if err != nil {
			l.err = err
			return
		}
		lin.Mixed16 = mixed && wdt != dtype.F32
		l.copy(lin.W, wn)
	}
	if lin.B != nil {
		l.copy(lin.B, name+".bias")
	}
}

// eachBlock runs f over the blocks in order: the resident ones, then the
// streamed ones (prefetched Slots ahead).
func (m *LTX2Transformer) eachBlock(f func(i int, b *ltx2Block) error) error {
	s := m.stream
	if s != nil {
		s.cache.Prefetch(ltx2Seq(m.firstStreamed, min(m.total, m.firstStreamed+s.cache.Slots)))
	}
	for i, b := range m.Blocks {
		if err := f(i, b); err != nil {
			return err
		}
	}
	if s == nil {
		return nil
	}
	return s.cache.Each(ltx2Seq(m.firstStreamed, m.total), f)
}

func ltx2Seq(a, b int) []int {
	out := make([]int, 0, max(0, b-a))
	for i := a; i < b; i++ {
		out = append(out, i)
	}
	return out
}

// ---------------------------------------------------------------- RoPE

// ltx2Linspace01 is torch.linspace(0, 1, n) in F64.
func ltx2Linspace01(n int) []float64 {
	out := make([]float64, n)
	if n == 1 {
		return out
	}
	step := 1 / float64(n-1)
	for i := range n {
		if i < n/2 {
			out[i] = float64(i) * step
		} else {
			out[i] = 1 - float64(n-1-i)*step
		}
	}
	return out
}

// LTX2SplitRoPE builds LTX-2's "split" RoPE tables for S tokens with npd
// position coordinates each (grid, row-major (S, npd), already divided by
// the maximum positions): per frequency k (dim / (2·npd) of them,
// θ^linspace(0, 1) · π/2 in F64 rounded to F32) and axis a the angle
// (2·grid − 1) · f_k at index k·npd + a, the first dim/2 − npd·nf entries
// padded (cos 1, sin 0); laid out (1, S, heads, dim / (2·heads)).
func LTX2SplitRoPE(grid []float32, npd, S, dim, heads int, theta float64, dev device.Device) (*tensor.Tensor, *tensor.Tensor, error) {
	nf := dim / (2 * npd)
	half := dim / 2
	pad := half - nf*npd
	if half%heads != 0 || len(grid) != S*npd {
		return nil, nil, fmt.Errorf("ltx2 rope: dim %d, %d heads, %d grid values for %d x %d", dim, heads, len(grid), S, npd)
	}
	freqs := make([]float32, nf)
	for k, e := range ltx2Linspace01(nf) {
		freqs[k] = float32(math.Pow(theta, e) * math.Pi / 2)
	}
	cs, sn := make([]float32, S*half), make([]float32, S*half)
	for s := range S {
		row := s * half
		for i := range pad {
			cs[row+i] = 1
		}
		for a := range npd {
			g := float32(float32(grid[s*npd+a]*2) - 1)
			for k := range nf {
				v := float64(float32(g * freqs[k]))
				cs[row+pad+k*npd+a] = float32(math.Cos(v))
				sn[row+pad+k*npd+a] = float32(math.Sin(v))
			}
		}
	}
	c, err := tensor.New(cs, []int{1, S, heads, half / heads}, dev)
	if err != nil {
		return nil, nil, err
	}
	sv, err := tensor.New(sn, []int{1, S, heads, half / heads}, dev)
	return c, sv, err
}

// videoGrid is the video tokens' RoPE grid (S × 3): per latent frame / row
// / column the midpoint of its pixel-space span (frames shifted for the
// causal first frame, clamped at 0, in seconds at fps), divided by
// (pos_embed_max_pos, base_height, base_width). timeOnly keeps the frame
// axis (cross-attention), its divisor maxT.
func (c LTX2Config) videoGrid(F, H, W int, fps float64, timeOnly bool, maxT int) []float32 {
	st, sh, sw := float32(c.VAEScaleFactors[0]), float32(c.VAEScaleFactors[1]), float32(c.VAEScaleFactors[2])
	off := float32(c.CausalOffset)
	fp := float32(fps)
	tcoord := func(f int) float32 {
		s := max(float32(float32(f)*st)+off-st, 0) / fp
		e := max(float32(float32(f+1)*st)+off-st, 0) / fp
		return float32(s+e) / 2
	}
	npd := 3
	if timeOnly {
		npd = 1
	}
	out := make([]float32, 0, F*H*W*npd)
	for f := range F {
		t := tcoord(f) / float32(maxT)
		for h := range H {
			hc := float32(float32(float32(h)*sh)+float32(float32(h+1)*sh)) / 2 / float32(c.BaseHeight)
			for w := range W {
				if timeOnly {
					out = append(out, t)
					continue
				}
				wc := float32(float32(float32(w)*sw)+float32(float32(w+1)*sw)) / 2 / float32(c.BaseWidth)
				out = append(out, t, hc, wc)
			}
		}
	}
	return out
}

// keyframeGrid appends the RoPE grid of appended keyframe latent frames
// (each H·W tokens on the video's spatial grid) at the given time
// midpoints in seconds, divided by maxT, to a video grid.
func (c LTX2Config) keyframeGrid(grid, kf []float32, H, W int, timeOnly bool, maxT int) []float32 {
	if len(kf) == 0 {
		return grid
	}
	sh, sw := float32(c.VAEScaleFactors[1]), float32(c.VAEScaleFactors[2])
	for _, t := range kf {
		t /= float32(maxT)
		for h := range H {
			hc := float32(float32(float32(h)*sh)+float32(float32(h+1)*sh)) / 2 / float32(c.BaseHeight)
			for w := range W {
				if timeOnly {
					grid = append(grid, t)
					continue
				}
				wc := float32(float32(float32(w)*sw)+float32(float32(w+1)*sw)) / 2 / float32(c.BaseWidth)
				grid = append(grid, t, hc, wc)
			}
		}
	}
	return grid
}

// audioGrid is the audio tokens' RoPE grid: each latent frame's span in
// seconds (mel frames ·scale, shifted for the causal first frame, clamped
// at 0, · hop / sample rate), its midpoint divided by maxT.
func (c LTX2Config) audioGrid(n int, maxT int) []float32 {
	sc := float32(c.AudioScaleFactor)
	off := float32(c.CausalOffset)
	hop, sr := float32(c.AudioHopLength), float32(c.AudioSamplingRate)
	out := make([]float32, n)
	for f := range n {
		s := max(float32(float32(f)*sc)+off-sc, 0)
		e := max(float32(float32(f+1)*sc)+off-sc, 0)
		s = float32(s*hop) / sr
		e = float32(e*hop) / sr
		out[f] = float32(s+e) / 2 / float32(maxT)
	}
	return out
}

// ropeTables returns the (video, audio, video cross, audio cross) tables
// for a latent grid and audio length, cached for the last one.
func (m *LTX2Transformer) ropeTables(F, H, W, A int, fps float64, kf []float32, dev device.Device) error {
	key := fmt.Sprint(F, H, W, A, fps, kf, dev)
	if m.ropeKey == key {
		return nil
	}
	c := m.Cfg
	S := (F + len(kf)) * H * W
	crossMax := max(c.PosEmbedMaxPos, c.AudioPosEmbedMaxPos)
	var err error
	set := func(i int, grid []float32, npd, n, dim, heads int) {
		if err == nil {
			m.rope[i][0], m.rope[i][1], err = LTX2SplitRoPE(grid, npd, n, dim, heads, c.RopeTheta, dev)
		}
	}
	set(0, c.keyframeGrid(c.videoGrid(F, H, W, fps, false, c.PosEmbedMaxPos), kf, H, W, false, c.PosEmbedMaxPos), 3, S, c.inner(), c.NumHeads)
	set(1, c.audioGrid(A, c.AudioPosEmbedMaxPos), 1, A, c.audioInner(), c.AudioNumHeads)
	set(2, c.keyframeGrid(c.videoGrid(F, H, W, fps, true, crossMax), kf, H, W, true, crossMax), 1, S, c.AudioCrossAttentionDim, c.NumHeads)
	set(3, c.audioGrid(A, crossMax), 1, A, c.AudioCrossAttentionDim, c.AudioNumHeads)
	if err != nil {
		return err
	}
	m.ropeKey = key
	return nil
}

// ropeCoords is ropeTables for explicit video token positions
// (LTX2Inputs.Coords): each axis' [start, end) midpoint over its maximum.
func (m *LTX2Transformer) ropeCoords(coords []float32, A int, dev device.Device) error {
	h := fnv.New64a()
	var b [4]byte
	for _, v := range coords {
		binary.LittleEndian.PutUint32(b[:], math.Float32bits(v))
		h.Write(b[:])
	}
	key := fmt.Sprint("coords", len(coords), h.Sum64(), A, dev)
	if m.ropeKey == key {
		return nil
	}
	c := m.Cfg
	S := len(coords) / 6
	crossMax := max(c.PosEmbedMaxPos, c.AudioPosEmbedMaxPos)
	maxes := [3]float32{float32(c.PosEmbedMaxPos), float32(c.BaseHeight), float32(c.BaseWidth)}
	grid, tgrid := make([]float32, 3*S), make([]float32, S)
	for s := range S {
		for a := range 3 {
			mid := float32(coords[6*s+2*a]+coords[6*s+2*a+1]) / 2
			grid[3*s+a] = mid / maxes[a]
			if a == 0 {
				tgrid[s] = mid / float32(crossMax)
			}
		}
	}
	var err error
	set := func(i int, grid []float32, npd, n, dim, heads int) {
		if err == nil {
			m.rope[i][0], m.rope[i][1], err = LTX2SplitRoPE(grid, npd, n, dim, heads, c.RopeTheta, dev)
		}
	}
	set(0, grid, 3, S, c.inner(), c.NumHeads)
	set(1, c.audioGrid(A, c.AudioPosEmbedMaxPos), 1, A, c.audioInner(), c.AudioNumHeads)
	set(2, tgrid, 1, S, c.AudioCrossAttentionDim, c.NumHeads)
	set(3, c.audioGrid(A, crossMax), 1, A, c.AudioCrossAttentionDim, c.AudioNumHeads)
	if err != nil {
		return err
	}
	m.ropeKey = key
	return nil
}

// ltx2ApplyRoPE rotates x (B, S, H·Dh) with split tables (1, S, H, Dh/2):
// per head the halves (a, b) → (a·cos − b·sin, b·cos + a·sin); returns
// (B, S, H, Dh).
func ltx2ApplyRoPE(x, cos, sin *tensor.Tensor, H int) (*tensor.Tensor, error) {
	B, S := x.Dim(0), x.Dim(1)
	Dh := x.Dim(2) / H
	x4, err := x.Reshape(B, S, H, Dh)
	if err != nil {
		return nil, err
	}
	a, err := narrowContig(x4, 3, 0, Dh/2)
	if err != nil {
		return nil, err
	}
	b, err := narrowContig(x4, 3, Dh/2, Dh/2)
	if err != nil {
		return nil, err
	}
	ac, err := ops.Mul(a, cos)
	if err != nil {
		return nil, err
	}
	bs, err := ops.Mul(b, sin)
	if err != nil {
		return nil, err
	}
	first, err := ops.Sub(ac, bs)
	if err != nil {
		return nil, err
	}
	bc, err := ops.Mul(b, cos)
	if err != nil {
		return nil, err
	}
	as, err := ops.Mul(a, sin)
	if err != nil {
		return nil, err
	}
	second, err := ops.Add(bc, as)
	if err != nil {
		return nil, err
	}
	return ops.Concat([]*tensor.Tensor{first, second}, 3)
}

// ---------------------------------------------------------------- attention

// ltx2AttnChunk caps an SDPA's score tensor (B·H·Sq·Sk F32) by splitting
// the queries.
const ltx2AttnChunk = int64(512) << 20

// ltx2SDPA is softmax(q·kᵀ/√Dh)·v for (B, S, H, Dh) q and (B, Sk, H, Dh)
// k, v; (B, S, H·Dh). Self-attention on CUDA with 16-bit linears runs the
// BF16 flash kernel; otherwise SDPA, in query chunks when the scores would
// be large.
func ltx2SDPA(q, k, v *tensor.Tensor, bf16 bool) (*tensor.Tensor, error) {
	B, S, H, Dh := q.Dim(0), q.Dim(1), q.Dim(2), q.Dim(3)
	Sk := k.Dim(1)
	if bf16 && S == Sk {
		if o, ok, err := attendBF16(q, k, v); err != nil || ok {
			return o, err
		}
	}
	perm := func(t *tensor.Tensor) (*tensor.Tensor, error) { return permuteContig(t, 0, 2, 1, 3) }
	kp, err := perm(k)
	if err != nil {
		return nil, err
	}
	vp, err := perm(v)
	if err != nil {
		return nil, err
	}
	chunk := S
	if S != Sk || !device.IsCUDA(q.Device()) {
		per := int64(B) * int64(H) * int64(Sk) * 4
		chunk = int(max(1, min(int64(S), ltx2AttnChunk/max(per, 1))))
	}
	var parts []*tensor.Tensor
	for s0 := 0; s0 < S; s0 += chunk {
		n := min(chunk, S-s0)
		qc := q
		if n != S {
			if qc, err = q.Narrow(1, s0, n); err != nil {
				return nil, err
			}
		}
		qp, err := perm(qc)
		if err != nil {
			return nil, err
		}
		o, err := nn.SDPA(qp, kp, vp, nil)
		if err != nil {
			return nil, err
		}
		if o, err = perm(o); err != nil {
			return nil, err
		}
		parts = append(parts, o)
	}
	o := parts[0]
	if len(parts) > 1 {
		if o, err = ops.Concat(parts, 1); err != nil {
			return nil, err
		}
	}
	return o.Reshape(B, S, H*Dh)
}

// forward is LTX2AudioVideoAttnProcessor: q from x, k / v from ctx (x when
// nil), RMSNorm across heads on q and k, split RoPE (k with kRope, or q's
// tables), attention, per-head gates (gated attention), output projection.
func (a *ltx2Attn) forward(x, ctx *tensor.Tensor, qRope, kRope [2]*tensor.Tensor) (*tensor.Tensor, error) {
	return a.forwardOpt(x, ctx, qRope, kRope, false)
}

// forwardOpt is forward; perturbed is LTX2PerturbedAttnProcessor with every
// batch element perturbed (STG): the value projection replaces the
// attention.
func (a *ltx2Attn) forwardOpt(x, ctx *tensor.Tensor, qRope, kRope [2]*tensor.Tensor, perturbed bool) (*tensor.Tensor, error) {
	if ctx == nil {
		ctx = x
	}
	o, err := a.attend(x, ctx, qRope, kRope, perturbed)
	if err != nil {
		return nil, err
	}
	if a.Gate != nil {
		gl, err := a.Gate.Forward(x) // (B, S, H)
		if err != nil {
			return nil, err
		}
		if gl, err = ops.Sigmoid(gl); err != nil {
			return nil, err
		}
		if gl, err = ops.Affine(gl, 2, 0); err != nil {
			return nil, err
		}
		B, S, H := o.Dim(0), o.Dim(1), a.heads
		if gl, err = gl.Reshape(B, S, H, 1); err != nil {
			return nil, err
		}
		o4, err := o.Reshape(B, S, H, o.Dim(2)/H)
		if err != nil {
			return nil, err
		}
		if o4, err = ops.Mul(o4, gl); err != nil {
			return nil, err
		}
		if o, err = o4.Reshape(B, S, o.Dim(2)); err != nil {
			return nil, err
		}
	}
	return a.Out.Forward(o)
}

// attend is the attention before the gates and output projection: (B, S,
// H·Dh), or the value projection when perturbed.
func (a *ltx2Attn) attend(x, ctx *tensor.Tensor, qRope, kRope [2]*tensor.Tensor, perturbed bool) (*tensor.Tensor, error) {
	if perturbed {
		return a.V.Forward(ctx)
	}
	B := x.Dim(0)
	q, err := a.Q.Forward(x)
	if err != nil {
		return nil, err
	}
	if q, err = a.NormQ.Forward(q); err != nil {
		return nil, err
	}
	k, err := a.K.Forward(ctx)
	if err != nil {
		return nil, err
	}
	if k, err = a.NormK.Forward(k); err != nil {
		return nil, err
	}
	v, err := a.V.Forward(ctx)
	if err != nil {
		return nil, err
	}
	H := a.heads
	Dh := q.Dim(2) / H
	if qRope[0] != nil {
		if kRope[0] == nil {
			kRope = qRope
		}
		if q, err = ltx2ApplyRoPE(q, qRope[0], qRope[1], H); err != nil {
			return nil, err
		}
		if k, err = ltx2ApplyRoPE(k, kRope[0], kRope[1], H); err != nil {
			return nil, err
		}
	} else {
		if q, err = q.Reshape(B, x.Dim(1), H, Dh); err != nil {
			return nil, err
		}
		if k, err = k.Reshape(B, ctx.Dim(1), H, Dh); err != nil {
			return nil, err
		}
	}
	if v, err = v.Reshape(B, ctx.Dim(1), H, Dh); err != nil {
		return nil, err
	}
	return ltx2SDPA(q, k, v, a.Q.Mixed16 && !a.f32)
}

// ---------------------------------------------------------------- blocks

// forward is linear(silu(emb)) with emb = MLP(sinusoid(t)): (n·D, emb).
func (a *ltx2AdaLN) forward(ts []float32, dev device.Device) (*tensor.Tensor, *tensor.Tensor, error) {
	p, err := ltx2Sinusoid(ts, 256, dev)
	if err != nil {
		return nil, nil, err
	}
	emb, err := mlpSiLU(a.L1, a.L2, p)
	if err != nil {
		return nil, nil, err
	}
	s, err := ops.SiLU(emb)
	if err != nil {
		return nil, nil, err
	}
	mod, err := a.Lin.Forward(s)
	return mod, emb, err
}

// ltx2Sinusoid is diffusers' Timesteps(dim, flip_sin_to_cos=True,
// downscale_freq_shift=0) in F32: [cos | sin].
func ltx2Sinusoid(ts []float32, dim int, dev device.Device) (*tensor.Tensor, error) {
	half := dim / 2
	out := make([]float32, len(ts)*dim)
	for b, t := range ts {
		for i := range half {
			e := float32(-math.Log(10000)) * float32(i) / float32(half)
			a := t * float32(math.Exp(float64(e)))
			out[b*dim+i] = float32(math.Cos(float64(a)))
			out[b*dim+half+i] = float32(math.Sin(float64(a)))
		}
	}
	return tensor.New(out, []int{len(ts), dim}, dev)
}

// ltx2Chunks is get_mod_params: table (n, D) + mod (R, n·D) as n (R, 1, D)
// tensors.
func ltx2Chunks(table, mod *tensor.Tensor, n int) ([]*tensor.Tensor, error) {
	R, D := mod.Dim(0), table.Dim(1)
	m3, err := mod.Reshape(R, n, D)
	if err != nil {
		return nil, err
	}
	t3, err := table.Reshape(1, n, D)
	if err != nil {
		return nil, err
	}
	s, err := ops.Add(m3, t3)
	if err != nil {
		return nil, err
	}
	out := make([]*tensor.Tensor, n)
	for i := range n {
		if out[i], err = narrowContig(s, 1, i, 1); err != nil {
			return nil, err
		}
	}
	return out, nil
}

// ltx2Groups applies f to x (B, S, D) viewed as (B·g, S/g, D): g token
// groups (latent frames) with their own modulation rows.
func ltx2Groups(x *tensor.Tensor, g int, f func(*tensor.Tensor) (*tensor.Tensor, error)) (*tensor.Tensor, error) {
	if g == 1 {
		return f(x)
	}
	B, S, D := x.Dim(0), x.Dim(1), x.Dim(2)
	xc, err := x.Contiguous()
	if err != nil {
		return nil, err
	}
	if xc, err = xc.Reshape(B*g, S/g, D); err != nil {
		return nil, err
	}
	y, err := f(xc)
	if err != nil {
		return nil, err
	}
	return y.Reshape(B, S, D)
}

// ltx2Row picks a modulation group's rows from a (B·G, 1, D) table.
type ltx2Row func(*tensor.Tensor) *tensor.Tensor

func ltx2Same(t *tensor.Tensor) *tensor.Tensor { return t }

// ltx2Grouped applies f to x (B, S, D) in its modulation groups: g equal
// groups viewed as (B·g, S/g, D) when runs is nil (f's row the identity),
// else (B = 1) the token runs one at a time, f's row picking each run's
// row.
func ltx2Grouped(x *tensor.Tensor, g int, runs []int, f func(*tensor.Tensor, ltx2Row) (*tensor.Tensor, error)) (*tensor.Tensor, error) {
	if runs == nil {
		return ltx2Groups(x, g, func(x *tensor.Tensor) (*tensor.Tensor, error) { return f(x, ltx2Same) })
	}
	if len(runs) == 1 {
		return f(x, ltx2Same)
	}
	parts := make([]*tensor.Tensor, len(runs))
	off := 0
	for j, n := range runs {
		xs, err := narrowContig(x, 1, off, n)
		if err != nil {
			return nil, err
		}
		var rerr error
		y, err := f(xs, func(t *tensor.Tensor) *tensor.Tensor {
			r, err := narrowContig(t, 0, j, 1)
			if err != nil {
				rerr = err
				return t
			}
			return r
		})
		if err == nil {
			err = rerr
		}
		if err != nil {
			return nil, err
		}
		parts[j] = y
		off += n
	}
	return ops.Concat(parts, 1)
}

// groups is ltx2Grouped with the forward's groups.
func (st *ltx2StepState) groups(x *tensor.Tensor, f func(*tensor.Tensor, ltx2Row) (*tensor.Tensor, error)) (*tensor.Tensor, error) {
	return ltx2Grouped(x, st.G, st.runs, f)
}

// ltx2Runs splits per-token timesteps (one batch element) into runs of
// equal values: the run values and lengths, lengths nil when every run is
// as long (the equal-groups view).
func ltx2Runs(ts []float32) ([]float32, []int) {
	var vals []float32
	var lens []int
	for i, t := range ts {
		if i == 0 || t != ts[i-1] {
			vals, lens = append(vals, t), append(lens, 0)
		}
		lens[len(lens)-1]++
	}
	for _, n := range lens {
		if n != lens[0] {
			return vals, lens
		}
	}
	return vals, nil
}

// rms is the weightless RMSNorm (eps norm_eps) over the last dim.
func (m *LTX2Transformer) rms(x, ones *tensor.Tensor) (*tensor.Tensor, error) {
	return ops.RMSNorm(x, ones, m.Cfg.NormEps)
}

// ltx2Modulate is x · (1 + scale) + shift.
func ltx2Modulate(x, shift, scale, ones *tensor.Tensor) (*tensor.Tensor, error) {
	s1, err := ops.Add(scale, ones)
	if err != nil {
		return nil, err
	}
	y, err := ops.Mul(x, s1)
	if err != nil {
		return nil, err
	}
	return ops.Add(y, shift)
}

// ltx2StepState is one forward's shared inputs.
type ltx2StepState struct {
	vmodRaw, amodRaw *tensor.Tensor // (B·G, 6·D), (B, 6·Da)
	vca, aca         *tensor.Tensor // (B, 4·D), (B, 4·Da)
	vgate, agate     *tensor.Tensor // (B, D), (B, Da)
	text, atext      *tensor.Tensor // projected prompt states
	G                int            // video modulation groups (latent frames) per batch element
	runs             []int          // the groups' token counts when unequal (B = 1); nil: S/G each
	isolate          bool
	vr, ar, vcr, acr [2]*tensor.Tensor
	ones, aones      *tensor.Tensor
	vprompt, aprompt *tensor.Tensor // prompt_adaln's (B, 2·D), (B, 2·Da) (LTX-2.3); nil: the tables alone
	stg              map[int]bool   // blocks whose self-attention is perturbed (STG)
}

// promptKV modulates the prompt states with table (2, D) (+ mod (B, 2·D)):
// ctx · (1 + scale) + shift.
func ltx2PromptKV(ctx, table, mod, ones *tensor.Tensor) (*tensor.Tensor, error) {
	var ss []*tensor.Tensor
	var err error
	if mod != nil {
		if ss, err = ltx2Chunks(table, mod, 2); err != nil {
			return nil, err
		}
	} else {
		D := table.Dim(1)
		ss = make([]*tensor.Tensor, 2)
		for i := range ss {
			if ss[i], err = ltx2Rows(table, i, 1).Reshape(1, 1, D); err != nil {
				return nil, err
			}
		}
	}
	return ltx2Modulate(ctx, ss[0], ss[1], ones)
}

func (m *LTX2Transformer) block(idx int, b *ltx2Block, x, ax *tensor.Tensor, st *ltx2StepState) (*tensor.Tensor, *tensor.Tensor, error) {
	vc, err := ltx2Chunks(b.Table, st.vmodRaw, b.Table.Dim(0))
	if err != nil {
		return nil, nil, err
	}
	ac, err := ltx2Chunks(b.AudioTable, st.amodRaw, b.AudioTable.Dim(0))
	if err != nil {
		return nil, nil, err
	}
	perturb := st.stg[idx] && m.Cfg.PerturbedAttn
	// 1. self-attention
	n, err := st.groups(x, func(x *tensor.Tensor, r ltx2Row) (*tensor.Tensor, error) {
		n, err := m.rms(x, st.ones)
		if err != nil {
			return nil, err
		}
		return ltx2Modulate(n, r(vc[0]), r(vc[1]), st.ones)
	})
	if err != nil {
		return nil, nil, err
	}
	a, err := b.Attn1.forwardOpt(n, nil, st.vr, [2]*tensor.Tensor{}, perturb)
	if err != nil {
		return nil, nil, err
	}
	if a, err = st.groups(a, func(a *tensor.Tensor, r ltx2Row) (*tensor.Tensor, error) { return ops.Mul(a, r(vc[2])) }); err != nil {
		return nil, nil, err
	}
	if x, err = ops.Add(x, a); err != nil {
		return nil, nil, err
	}
	an, err := m.rms(ax, st.aones)
	if err != nil {
		return nil, nil, err
	}
	if an, err = ltx2Modulate(an, ac[0], ac[1], st.aones); err != nil {
		return nil, nil, err
	}
	aa, err := b.AudioAttn1.forwardOpt(an, nil, st.ar, [2]*tensor.Tensor{}, perturb)
	if err != nil {
		return nil, nil, err
	}
	if ax, err = gateAdd(ax, ac[2], aa); err != nil {
		return nil, nil, err
	}
	// 2. prompt cross-attention; with cross_attn_mod (LTX-2.3) the queries
	// get a shift / scale / gate of their own and the prompt states the
	// prompt table's shift / scale.
	text, atext := st.text, st.atext
	if b.PromptTable != nil {
		if text, err = ltx2PromptKV(text, b.PromptTable, st.vprompt, st.ones); err != nil {
			return nil, nil, err
		}
		if atext, err = ltx2PromptKV(atext, b.AudioPromptTable, st.aprompt, st.aones); err != nil {
			return nil, nil, err
		}
	}
	vq := len(vc) == 9
	if n, err = st.groups(x, func(x *tensor.Tensor, r ltx2Row) (*tensor.Tensor, error) {
		n, err := m.rms(x, st.ones)
		if err != nil || !vq {
			return n, err
		}
		return ltx2Modulate(n, r(vc[6]), r(vc[7]), st.ones)
	}); err != nil {
		return nil, nil, err
	}
	if a, err = b.Attn2.forward(n, text, [2]*tensor.Tensor{}, [2]*tensor.Tensor{}); err != nil {
		return nil, nil, err
	}
	if vq {
		if a, err = st.groups(a, func(a *tensor.Tensor, r ltx2Row) (*tensor.Tensor, error) { return ops.Mul(a, r(vc[8])) }); err != nil {
			return nil, nil, err
		}
	}
	if x, err = ops.Add(x, a); err != nil {
		return nil, nil, err
	}
	if an, err = m.rms(ax, st.aones); err != nil {
		return nil, nil, err
	}
	aq := len(ac) == 9
	if aq {
		if an, err = ltx2Modulate(an, ac[6], ac[7], st.aones); err != nil {
			return nil, nil, err
		}
	}
	if aa, err = b.AudioAttn2.forward(an, atext, [2]*tensor.Tensor{}, [2]*tensor.Tensor{}); err != nil {
		return nil, nil, err
	}
	if aq {
		if aa, err = ops.Mul(aa, ac[8]); err != nil {
			return nil, nil, err
		}
	}
	if ax, err = ops.Add(ax, aa); err != nil {
		return nil, nil, err
	}
	// 3. audio-to-video and video-to-audio cross-attention
	if !st.isolate {
		nv, err := m.rms(x, st.ones)
		if err != nil {
			return nil, nil, err
		}
		na, err := m.rms(ax, st.aones)
		if err != nil {
			return nil, nil, err
		}
		vss, err := ltx2Chunks(ltx2Rows(b.VideoCATable, 0, 4), st.vca, 4) // a2v scale, shift, v2a scale, shift
		if err != nil {
			return nil, nil, err
		}
		vg, err := ltx2Chunks(ltx2Rows(b.VideoCATable, 4, 1), st.vgate, 1)
		if err != nil {
			return nil, nil, err
		}
		ass, err := ltx2Chunks(ltx2Rows(b.AudioCATable, 0, 4), st.aca, 4)
		if err != nil {
			return nil, nil, err
		}
		ag, err := ltx2Chunks(ltx2Rows(b.AudioCATable, 4, 1), st.agate, 1)
		if err != nil {
			return nil, nil, err
		}
		qv, err := ltx2Modulate(nv, vss[1], vss[0], st.ones)
		if err != nil {
			return nil, nil, err
		}
		kva, err := ltx2Modulate(na, ass[1], ass[0], st.aones)
		if err != nil {
			return nil, nil, err
		}
		a2v, err := b.A2V.forward(qv, kva, st.vcr, st.acr)
		if err != nil {
			return nil, nil, err
		}
		qa, err := ltx2Modulate(na, ass[3], ass[2], st.aones)
		if err != nil {
			return nil, nil, err
		}
		kvv, err := ltx2Modulate(nv, vss[3], vss[2], st.ones)
		if err != nil {
			return nil, nil, err
		}
		v2a, err := b.V2A.forward(qa, kvv, st.acr, st.vcr)
		if err != nil {
			return nil, nil, err
		}
		if x, err = gateAdd(x, vg[0], a2v); err != nil {
			return nil, nil, err
		}
		if ax, err = gateAdd(ax, ag[0], v2a); err != nil {
			return nil, nil, err
		}
	}
	// 4. feed-forward
	if n, err = st.groups(x, func(x *tensor.Tensor, r ltx2Row) (*tensor.Tensor, error) {
		n, err := m.rms(x, st.ones)
		if err != nil {
			return nil, err
		}
		return ltx2Modulate(n, r(vc[3]), r(vc[4]), st.ones)
	}); err != nil {
		return nil, nil, err
	}
	f, err := mlp(b.FF1, b.FF2, n)
	if err != nil {
		return nil, nil, err
	}
	if f, err = st.groups(f, func(f *tensor.Tensor, r ltx2Row) (*tensor.Tensor, error) { return ops.Mul(f, r(vc[5])) }); err != nil {
		return nil, nil, err
	}
	if x, err = ops.Add(x, f); err != nil {
		return nil, nil, err
	}
	if an, err = m.rms(ax, st.aones); err != nil {
		return nil, nil, err
	}
	if an, err = ltx2Modulate(an, ac[3], ac[4], st.aones); err != nil {
		return nil, nil, err
	}
	af, err := mlp(b.AudioFF1, b.AudioFF2, an)
	if err != nil {
		return nil, nil, err
	}
	if ax, err = gateAdd(ax, ac[5], af); err != nil {
		return nil, nil, err
	}
	return x, ax, nil
}

// ltx2Rows is rows [start, start+n) of a (R, D) table (contiguous).
func ltx2Rows(t *tensor.Tensor, start, n int) *tensor.Tensor {
	r, err := narrowContig(t, 0, start, n)
	if err != nil {
		panic(err) // static shapes checked at load
	}
	return r
}

// LTX2Inputs are one transformer call's inputs.
type LTX2Inputs struct {
	Video *tensor.Tensor // (B, F·H·W, in_channels) packed latents
	Audio *tensor.Tensor // (B, A, audio_in_channels) packed audio latents
	Text  *tensor.Tensor // (B, L, caption_channels): the video connector's states
	AText *tensor.Tensor // (B, L, caption_channels): the audio connector's states
	// Timesteps on the 0..1000 scale: B values (one per batch element), or
	// B·F (one per latent frame: image-to-video's conditioning frame at 0)
	// for the video stream. AudioTimesteps (B) default to Timesteps.
	Timesteps, AudioTimesteps []float32
	// Sigma (B, 0..1000) drives the cross-modal modulation (diffusers'
	// use_cross_timestep: the audio stream's for the video, and back); nil:
	// the streams' own timesteps.
	Sigma   []float32
	F, H, W int     // latent grid
	FPS     float64 // the frame rate the video positions are in
	// KeyframeTimes appends keyframe latent frames after the F·H·W tokens
	// (diffusers' LTX2ConditionPipeline: Video then holds (F + K)·H·W
	// tokens, per-frame Timesteps B·(F + K)): each H·W tokens on the
	// video's spatial grid at this time midpoint in seconds (no causal
	// shift; the pipeline computes it).
	KeyframeTimes []float32
	// TokenTimesteps (one per video token, B = 1) replace Timesteps for the
	// video stream (diffusers' per-token timestep: the DFR pipelines); runs
	// of equal values share modulation rows. They need AudioTimesteps and
	// Sigma.
	TokenTimesteps []float32
	// Coords replace the video tokens' RoPE positions (and F, H, W,
	// KeyframeTimes, FPS): per token the [start, end) of its time in seconds,
	// its rows and its columns in pixels, (S, 3, 2) row-major (diffusers'
	// video_coords).
	Coords []float32
	// KeyframeMarks (one per video token) add keyframes_abs_pos_embedding
	// to the tokens marked > 0 after proj_in (diffusers'
	// video_keyframes_mask; ignored without the embedding).
	KeyframeMarks []float32
	// AudioSigma (B) is the audio stream's sigma for the video stream's
	// cross-modal modulation and the audio prompt modulation (diffusers'
	// audio_sigma); nil: Sigma.
	AudioSigma []float32
	// Isolate turns the audio-to-video and video-to-audio attention off
	// (diffusers' isolate_modalities: modality guidance).
	Isolate bool
	// STGBlocks perturbs these blocks' self-attention for every batch
	// element (diffusers' spatio_temporal_guidance_blocks: the value
	// projection replaces the attention); a no-op without perturbed_attn.
	STGBlocks []int
}

// Forward predicts the velocities (B, F·H·W, out_channels) and (B, A,
// audio_out_channels).
func (m *LTX2Transformer) Forward(in LTX2Inputs) (*tensor.Tensor, *tensor.Tensor, error) {
	c := m.Cfg
	x, ax := in.Video, in.Audio
	B, S, A := x.Dim(0), x.Dim(1), ax.Dim(1)
	K := len(in.KeyframeTimes)
	grid := (in.F + K) * in.H * in.W
	if in.Coords != nil {
		grid = len(in.Coords) / 6
	}
	if (in.TokenTimesteps != nil && (B != 1 || len(in.TokenTimesteps) != S)) || (in.KeyframeMarks != nil && len(in.KeyframeMarks) != S) {
		return nil, nil, fmt.Errorf("ltx2: %d token timesteps / %d keyframe marks for %v", len(in.TokenTimesteps), len(in.KeyframeMarks), x.Shape())
	}
	if S != grid || x.Dim(2) != c.InChannels || ax.Dim(0) != B || ax.Dim(2) != c.AudioInChannels {
		return nil, nil, fmt.Errorf("ltx2: video %v (grid %dx%dx%d), audio %v", x.Shape(), in.F, in.H, in.W, ax.Shape())
	}
	tw, aw := c.CaptionChannels, c.CaptionChannels
	if !c.PromptEmbeddings() {
		tw, aw = c.inner(), c.audioInner()
	}
	if in.Text.Dim(0) != B || in.AText.Dim(0) != B || in.Text.Dim(2) != tw || in.AText.Dim(2) != aw {
		return nil, nil, fmt.Errorf("ltx2: text %v / %v for a batch of %d (widths %d / %d)", in.Text.Shape(),
			in.AText.Shape(), B, tw, aw)
	}
	dev := x.Device()
	bcast := func(ts []float32, n int) []float32 {
		if len(ts) == 1 && n > 1 {
			out := make([]float32, n)
			for i := range out {
				out[i] = ts[0]
			}
			return out
		}
		return ts
	}
	vts := bcast(in.Timesteps, B)
	G := 1
	var runs []int
	if in.TokenTimesteps != nil {
		vts, runs = ltx2Runs(in.TokenTimesteps)
		G = len(vts)
	} else if len(vts) == B*(in.F+K) && in.F+K > 1 && len(vts) != B {
		G = in.F + K
	} else if len(vts) != B {
		return nil, nil, fmt.Errorf("ltx2: %d video timesteps for a batch of %d (%d frames)", len(vts), B, in.F)
	}
	ats := in.AudioTimesteps
	if ats == nil {
		if G != 1 {
			return nil, nil, fmt.Errorf("ltx2: per-frame video timesteps need AudioTimesteps")
		}
		ats = vts
	}
	ats = bcast(ats, B)
	if len(ats) != B {
		return nil, nil, fmt.Errorf("ltx2: %d audio timesteps for a batch of %d", len(ats), B)
	}
	vca, aca := ats, vts    // diffusers' use_cross_timestep: the other stream's sigma
	psig, apsig := vts, ats // prompt_adaln's sigma / audio_sigma
	if in.Sigma != nil {
		sg := bcast(in.Sigma, B)
		vca, aca, psig, apsig = sg, sg, sg, sg
		if in.AudioSigma != nil {
			asg := bcast(in.AudioSigma, B)
			vca, apsig = asg, asg
		}
	} else if G != 1 {
		return nil, nil, fmt.Errorf("ltx2: per-frame video timesteps need Sigma")
	}
	if in.Coords != nil {
		if err := m.ropeCoords(in.Coords, A, dev); err != nil {
			return nil, nil, err
		}
	} else if err := m.ropeTables(in.F, in.H, in.W, A, in.FPS, in.KeyframeTimes, dev); err != nil {
		return nil, nil, err
	}
	st := &ltx2StepState{G: G, runs: runs, isolate: in.Isolate, ones: m.ones, aones: m.aones,
		vr: m.rope[0], ar: m.rope[1], vcr: m.rope[2], acr: m.rope[3]}
	if len(in.STGBlocks) > 0 {
		st.stg = map[int]bool{}
		for _, i := range in.STGBlocks {
			st.stg[i] = true
		}
	}
	var err error
	if x, err = m.ProjIn.Forward(x); err != nil {
		return nil, nil, err
	}
	if m.KeyframesAbsPos != nil && in.KeyframeMarks != nil {
		mk := make([]float32, S)
		for i, v := range in.KeyframeMarks {
			if v > 0 {
				mk[i] = 1
			}
		}
		mt, err := tensor.New(mk, []int{1, S, 1}, dev)
		if err != nil {
			return nil, nil, err
		}
		e, err := m.KeyframesAbsPos.Reshape(1, 1, m.KeyframesAbsPos.Dim(1))
		if err != nil {
			return nil, nil, err
		}
		if mt, err = ops.Mul(mt, e); err != nil {
			return nil, nil, err
		}
		if mt, err = ops.Cast(mt, x.DType()); err != nil {
			return nil, nil, err
		}
		if x, err = ops.Add(x, mt); err != nil {
			return nil, nil, err
		}
	}
	if ax, err = m.AudioProjIn.Forward(ax); err != nil {
		return nil, nil, err
	}
	vmod, vemb, err := m.TimeEmbed.forward(vts, dev)
	if err != nil {
		return nil, nil, err
	}
	amod, aemb, err := m.AudioTimeEmbed.forward(ats, dev)
	if err != nil {
		return nil, nil, err
	}
	st.vmodRaw, st.amodRaw = vmod, amod
	gscale := float32(c.CrossAttnTimestepScale / c.TimestepScale)
	scaled := func(ts []float32) []float32 {
		out := make([]float32, len(ts))
		for i, t := range ts {
			out[i] = t * gscale
		}
		return out
	}
	if st.vca, _, err = m.CAVideo.forward(vca, dev); err != nil {
		return nil, nil, err
	}
	if st.vgate, _, err = m.CAVideoGate.forward(scaled(vca), dev); err != nil {
		return nil, nil, err
	}
	if st.aca, _, err = m.CAAudio.forward(aca, dev); err != nil {
		return nil, nil, err
	}
	if st.agate, _, err = m.CAAudioGate.forward(scaled(aca), dev); err != nil {
		return nil, nil, err
	}
	if m.PromptAdaLN != nil {
		if st.vprompt, _, err = m.PromptAdaLN.forward(psig, dev); err != nil {
			return nil, nil, err
		}
		if st.aprompt, _, err = m.AudioPromptAdaLN.forward(apsig, dev); err != nil {
			return nil, nil, err
		}
	}
	st.text, st.atext = in.Text, in.AText
	if c.PromptEmbeddings() {
		if st.text, err = mlp(m.Caption1, m.Caption2, in.Text); err != nil {
			return nil, nil, err
		}
		if st.atext, err = mlp(m.ACaption1, m.ACaption2, in.AText); err != nil {
			return nil, nil, err
		}
	}
	var fz *ltx2Fused // the fused blocks' tables (ltx2_fused.go), built at the first
	err = m.eachBlock(func(i int, b *ltx2Block) error {
		var err error
		if m.fusedOK(i, b, x, ax, st) {
			if fz == nil {
				if fz, err = newLTX2Fused(B, S, G, A, x.Dim(2), ax.Dim(2), runs, dev); err != nil {
					return fmt.Errorf("ltx2 block %d: %w", i, err)
				}
			}
			x, ax, err = m.blockFused(b, x, ax, st, fz)
		} else {
			x, ax, err = m.block(i, b, x, ax, st)
		}
		if err != nil {
			return fmt.Errorf("ltx2 block %d: %w", i, err)
		}
		if m.OnBlock != nil {
			m.OnBlock(i, x, ax)
		}
		return nil
	})
	if err != nil {
		return nil, nil, err
	}
	// Output layers: LayerNorm (no affine), · (1 + scale) + shift with
	// table + embedded timestep.
	out := func(x, table, emb, ones, zeros *tensor.Tensor, g int, runs []int, proj *nn.Linear) (*tensor.Tensor, error) {
		D := table.Dim(1)
		R := emb.Dim(0)
		e3, err := emb.Reshape(R, 1, D)
		if err != nil {
			return nil, err
		}
		t3, err := table.Reshape(1, 2, D)
		if err != nil {
			return nil, err
		}
		ss, err := ops.Add(e3, t3) // (R, 2, D)
		if err != nil {
			return nil, err
		}
		shift, err := narrowContig(ss, 1, 0, 1)
		if err != nil {
			return nil, err
		}
		scale, err := narrowContig(ss, 1, 1, 1)
		if err != nil {
			return nil, err
		}
		y, err := ltx2Grouped(x, g, runs, func(x *tensor.Tensor, r ltx2Row) (*tensor.Tensor, error) {
			n, err := ops.LayerNorm(x, ones, zeros, 1e-6)
			if err != nil {
				return nil, err
			}
			return ltx2Modulate(n, r(shift), r(scale), ones)
		})
		if err != nil {
			return nil, err
		}
		return proj.Forward(y)
	}
	vo, err := out(x, m.OutTable, vemb, m.ones, m.zeros, G, runs, m.ProjOut)
	if err != nil {
		return nil, nil, err
	}
	ao, err := out(ax, m.AudioOut, aemb, m.aones, m.azeros, 1, nil, m.AudioProj)
	if err != nil {
		return nil, nil, err
	}
	return vo, ao, nil
}
