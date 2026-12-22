package models

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// Qwen-Image (diffusers' QwenImageTransformer2DModel: Qwen-Image,
// Qwen-Image-Edit, -Edit-2509, -Edit-2511) is a FLUX double-stream MMDiT
// without single blocks: per stream AdaLN-Zero modulation (shift, scale,
// gate twice) from SiLU(temb), joint attention over [text, image] with QK
// RMSNorm, GELU-tanh MLPs, the same 3-axis interleaved RoPE (θ 10000). Its
// weights load renamed into FluxTransformer; what differs is around the
// blocks: an RMSNorm on the text states before txt_in, a timestep-only
// temb (no guidance, no pooled text), RoPE positions centred on each
// image (scale_rope) with images numbered on the frame axis and the text
// after the largest half-size, and, with zero_cond_t (2511), the condition
// images' tokens modulated from t = 0.

// QwenImageConfig is the transformer's config.json.
type QwenImageConfig struct {
	PatchSize      int   `json:"patch_size"`
	InChannels     int   `json:"in_channels"`
	OutChannels    int   `json:"out_channels"`
	NumLayers      int   `json:"num_layers"`
	HeadDim        int   `json:"attention_head_dim"`
	NumHeads       int   `json:"num_attention_heads"`
	JointDim       int   `json:"joint_attention_dim"`
	GuidanceEmbeds bool  `json:"guidance_embeds"`
	AxesDims       []int `json:"axes_dims_rope"`
	ZeroCondT      bool  `json:"zero_cond_t"`
	AdditionalT    bool  `json:"use_additional_t_cond"`
	Layer3DRoPE    bool  `json:"use_layer3d_rope"`
}

// QwenImageTransformer is a loaded Qwen-Image transformer.
type QwenImageTransformer struct {
	Cfg     QwenImageConfig
	Flux    *FluxTransformer // the blocks, embedders and output layers
	TxtNorm *tensor.Tensor   // RMSNorm weight on the text states, (joint_attention_dim,)
	// Time2L1, Time2L2 are TwinFlow's second timestep embedder
	// (time_text_embed_2), nil in other checkpoints.
	Time2L1, Time2L2 *nn.Linear
}

// QwenImageInputs are one call's inputs (batch 1).
type QwenImageInputs struct {
	// Image is the packed latents of every image, the one being denoised
	// first: (1, Σ h·w, in_channels), each image row-major in 2x2 patches.
	Image *tensor.Tensor
	// Shapes are each image's (frames, height, width) in patches, in the
	// order of Image.
	Shapes [][3]int
	Text   *tensor.Tensor // (1, L, joint_attention_dim) text encoder states
	// Timestep is t in [0, 1] (the pipeline's timestep / 1000).
	Timestep float32
	// Target, for TwinFlow (a checkpoint with time_text_embed_2), is the
	// target time tt: temb = emb(t) + emb2(tt)·(t − tt).
	Target float32
}

// QwenImageConfigAt reads dir/config.json.
func QwenImageConfigAt(dir string) (QwenImageConfig, error) {
	var c QwenImageConfig
	b, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return c, err
	}
	if err := json.Unmarshal(b, &c); err != nil {
		return c, fmt.Errorf("qwen-image: config: %w", err)
	}
	switch {
	case c.PatchSize == 0:
		c.PatchSize = 2
	case c.AdditionalT:
		return c, fmt.Errorf("qwen-image: use_additional_t_cond (Qwen-Image-Layered) is not supported")
	case c.Layer3DRoPE:
		return c, fmt.Errorf("qwen-image: use_layer3d_rope (Qwen-Image-Layered) is not supported")
	case c.GuidanceEmbeds:
		return c, fmt.Errorf("qwen-image: guidance_embeds is not supported")
	}
	if c.OutChannels == 0 {
		c.OutChannels = c.InChannels
	}
	if len(c.AxesDims) == 0 {
		c.AxesDims = []int{16, 56, 56}
	}
	if len(c.AxesDims) != 3 || c.NumHeads == 0 || c.HeadDim == 0 || c.NumLayers == 0 || c.InChannels == 0 || c.JointDim == 0 {
		return c, fmt.Errorf("qwen-image: incomplete config %+v", c)
	}
	return c, nil
}

var qwenImageBlockNames = strings.NewReplacer(
	".img_mod.1.", ".norm1.linear.", ".txt_mod.1.", ".norm1_context.linear.",
	".img_mlp.", ".ff.", ".txt_mlp.", ".ff_context.")

// QwenImageFluxKey is the FluxTransformer name of Qwen-Image checkpoint key
// k (diffusers' names; a ComfyUI "model.diffusion_model." prefix is
// dropped), "" for a key the loader ignores: ComfyUI's scaled_fp8 marker
// and FP8 input scales (weight-only FP8 does not quantize activations).
// Scaled-FP8 files (lightx2v's per-row <name>.weight_scale, ComfyUI's
// per-tensor <name>.scale_weight) keep their scales beside the renamed
// weights.
func QwenImageFluxKey(k string) string {
	k = strings.TrimPrefix(strings.TrimPrefix(k, "model."), "diffusion_model.")
	switch {
	case k == "scaled_fp8", strings.HasSuffix(k, ".scale_input"), strings.HasSuffix(k, ".input_scale"):
		return ""
	case strings.HasPrefix(k, "img_in."):
		return "x_embedder." + strings.TrimPrefix(k, "img_in.")
	case strings.HasPrefix(k, "txt_in."):
		return "context_embedder." + strings.TrimPrefix(k, "txt_in.")
	case strings.HasPrefix(k, "transformer_blocks."):
		return qwenImageBlockNames.Replace(k)
	}
	return k
}

// qwenImageFluxNames renames a Qwen-Image state dict to FluxTransformer's
// names (QwenImageFluxKey); txt_norm.weight is returned apart.
func qwenImageFluxNames(hf map[string]*tensor.Tensor) (map[string]*tensor.Tensor, map[string]*tensor.Tensor, *tensor.Tensor, error) {
	out := make(map[string]*tensor.Tensor, len(hf))
	var time2 map[string]*tensor.Tensor
	var txtNorm *tensor.Tensor
	for k, t := range hf {
		k = QwenImageFluxKey(k)
		switch {
		case k == "":
			continue
		case k == "txt_norm.weight":
			txtNorm = t
			continue
		case strings.HasPrefix(k, "time_text_embed_2."):
			if time2 == nil {
				time2 = map[string]*tensor.Tensor{}
			}
			time2[k] = t
			continue
		}
		out[k] = t
	}
	if txtNorm == nil {
		return nil, nil, nil, fmt.Errorf("qwen-image: no txt_norm.weight")
	}
	return out, time2, txtNorm, nil
}

// LoadQwenImageTransformer loads a transformer folder (config.json and its
// safetensors); o as for FLUX (KeepFP8, Stream, Slots).
func LoadQwenImageTransformer(dir string, dev device.Device, o FluxTransformerLoadOptions) (*QwenImageTransformer, error) {
	if o.ControlNet {
		return nil, fmt.Errorf("qwen-image: no ControlNet")
	}
	cfg, err := QwenImageConfigAt(dir)
	if err != nil {
		return nil, err
	}
	hf, err := loadCheckpointTensors(dir)
	if err != nil {
		return nil, err
	}
	return qwenImageFromTensors(cfg, hf, dev, o)
}

// LoadQwenImageTransformerFile loads the transformer from one .safetensors
// file (a single-file checkpoint such as lightx2v's
// qwen_image_edit_2511_fp8_e4m3fn_scaled.safetensors, in diffusers' names)
// with the configuration in cfgDir/config.json (the pipeline's transformer
// folder: a file does not tell 2509 from 2511's zero_cond_t). Scaled FP8
// weights stay at 8 bits under o.KeepFP8, dequantized at load otherwise.
func LoadQwenImageTransformerFile(cfgDir, file string, dev device.Device, o FluxTransformerLoadOptions) (*QwenImageTransformer, error) {
	if o.ControlNet {
		return nil, fmt.Errorf("qwen-image: no ControlNet")
	}
	cfg, err := QwenImageConfigAt(cfgDir)
	if err != nil {
		return nil, err
	}
	hf, _, err := safetensors.LoadFiles([]string{file}, device.CPU())
	if err != nil {
		return nil, err
	}
	return qwenImageFromTensors(cfg, hf, dev, o)
}

func qwenImageFromTensors(cfg QwenImageConfig, hf map[string]*tensor.Tensor, dev device.Device, o FluxTransformerLoadOptions) (*QwenImageTransformer, error) {
	hf, time2, txtNorm, err := qwenImageFluxNames(hf)
	if err != nil {
		return nil, err
	}
	p := cfg.PatchSize
	fc := FluxConfig{PatchSize: 1, InChannels: cfg.InChannels, OutChannels: p * p * cfg.OutChannels,
		NumLayers: cfg.NumLayers, HeadDim: cfg.HeadDim, NumHeads: cfg.NumHeads, JointDim: cfg.JointDim,
		AxesDims: append([]int(nil), cfg.AxesDims...)}
	if s := cfg.AxesDims[0] + cfg.AxesDims[1] + cfg.AxesDims[2]; s != cfg.HeadDim {
		return nil, fmt.Errorf("qwen-image: rope axes %v for head size %d", cfg.AxesDims, cfg.HeadDim)
	}
	f, err := fluxFromTensors(fc, hf, dev, o)
	if err != nil {
		return nil, fmt.Errorf("qwen-image: %w", err)
	}
	w, err := txtNorm.To(dev)
	if err != nil {
		return nil, err
	}
	if w.DType() != dtype.F32 {
		if w, err = ops.Cast(w, dtype.F32); err != nil {
			return nil, err
		}
	}
	q := &QwenImageTransformer{Cfg: cfg, Flux: f, TxtNorm: w}
	if time2 != nil {
		D := cfg.NumHeads * cfg.HeadDim
		if q.Time2L1, err = nn.NewLinearEmpty(256, D, true, dtype.F32, dev); err != nil {
			return nil, err
		}
		if q.Time2L2, err = nn.NewLinearEmpty(D, D, true, dtype.F32, dev); err != nil {
			return nil, err
		}
		if err = loadFluxLinear(q.Time2L1, time2, "time_text_embed_2.timestep_embedder.linear_1", dev, false); err != nil {
			return nil, err
		}
		if err = loadFluxLinear(q.Time2L2, time2, "time_text_embed_2.timestep_embedder.linear_2", dev, false); err != nil {
			return nil, err
		}
	}
	return q, nil
}

// QwenImagePositions are the RoPE positions (QwenEmbedRope, scale_rope):
// image i's tokens at (i, row − ⌈h/2⌉, column − ⌈w/2⌉), then the text's L
// tokens at (m + j, m + j, m + j) with m the largest ⌊h/2⌋, ⌊w/2⌋.
// Returns text ids then image ids, 3 per token.
func QwenImagePositions(shapes [][3]int, L int) (txt, img []float32) {
	m := 0
	for idx, s := range shapes {
		f, h, w := s[0], s[1], s[2]
		for fi := range f {
			for y := range h {
				for x := range w {
					img = append(img, float32(idx+fi), float32(y-(h-h/2)), float32(x-(w-w/2)))
				}
			}
		}
		m = max(m, h/2, w/2)
	}
	for j := range L {
		v := float32(m + j)
		txt = append(txt, v, v, v)
	}
	return txt, img
}

// tokenMod is zero_cond_t's image modulation: tokens from First on take
// the modulation of SiLU(temb(0)), Zero.
type tokenMod struct {
	First, rest int
	Zero        *tensor.Tensor // (1, D)
}

// imageModulation is the image stream's six modulation vectors: (1, 1, D)
// each, or with m.tokenMod (1, S, D), the first First tokens from stemb
// and the rest from the zero-timestep embedding.
func (m *FluxTransformer) imageModulation(l *nn.Linear, stemb *tensor.Tensor) ([]*tensor.Tensor, error) {
	mi, err := modulation(l, stemb, 6)
	if err != nil || m.tokenMod == nil {
		return mi, err
	}
	tm := m.tokenMod
	mz, err := modulation(l, tm.Zero, 6)
	if err != nil {
		return nil, err
	}
	out := make([]*tensor.Tensor, 6)
	for i := range 6 {
		D := mi[i].Dim(2)
		a, err := mi[i].Expand(1, tm.First, D)
		if err != nil {
			return nil, err
		}
		b, err := mz[i].Expand(1, tm.rest, D)
		if err != nil {
			return nil, err
		}
		if out[i], err = ops.Concat([]*tensor.Tensor{a, b}, 1); err != nil {
			return nil, err
		}
	}
	return out, nil
}

// Forward is the velocity for every image token, (1, Σ h·w, p²·out_channels)
// (the pipeline keeps the first image's).
func (q *QwenImageTransformer) Forward(in QwenImageInputs) (*tensor.Tensor, error) {
	m := q.Flux
	if in.Image == nil || in.Text == nil || in.Image.Rank() != 3 || in.Image.Dim(0) != 1 || in.Text.Dim(0) != 1 {
		return nil, fmt.Errorf("qwen-image: want (1, S, C) image and (1, L, D) text tokens")
	}
	S, L := in.Image.Dim(1), in.Text.Dim(1)
	n := 0
	for _, s := range in.Shapes {
		n += s[0] * s[1] * s[2]
	}
	if n != S || len(in.Shapes) == 0 {
		return nil, fmt.Errorf("qwen-image: %d image tokens for shapes %v", S, in.Shapes)
	}
	dev := in.Image.Device()
	x, err := m.XEmbed.Forward(in.Image)
	if err != nil {
		return nil, err
	}
	txt := in.Text
	if txt.DType() != dtype.F32 {
		if txt, err = ops.Cast(txt, dtype.F32); err != nil {
			return nil, err
		}
	}
	if txt, err = ops.RMSNorm(txt, q.TxtNorm, 1e-6); err != nil {
		return nil, err
	}
	ctx, err := m.ContextEmbed.Forward(txt)
	if err != nil {
		return nil, err
	}
	stembAt := func(t float32) (*tensor.Tensor, error) {
		p, err := qwenTimestepEmbedding(t, dev)
		if err != nil {
			return nil, err
		}
		e, err := mlpSiLU(m.TimeL1, m.TimeL2, p)
		if err != nil {
			return nil, err
		}
		if q.Time2L1 != nil {
			// TwinFlow: + emb2(tt)·(t − tt)
			p2, err := qwenTimestepEmbedding(in.Target, dev)
			if err != nil {
				return nil, err
			}
			e2, err := mlpSiLU(q.Time2L1, q.Time2L2, p2)
			if err != nil {
				return nil, err
			}
			k, err := tensor.New([]float32{t - in.Target}, []int{1}, dev)
			if err != nil {
				return nil, err
			}
			if e2, err = ops.Mul(e2, k); err != nil {
				return nil, err
			}
			if e, err = ops.Add(e, e2); err != nil {
				return nil, err
			}
		}
		return ops.SiLU(e)
	}
	stemb, err := stembAt(in.Timestep)
	if err != nil {
		return nil, err
	}
	if q.Cfg.ZeroCondT && len(in.Shapes) > 1 {
		z, err := stembAt(0)
		if err != nil {
			return nil, err
		}
		first := in.Shapes[0][0] * in.Shapes[0][1] * in.Shapes[0][2]
		m.tokenMod = &tokenMod{First: first, rest: S - first, Zero: z}
		defer func() { m.tokenMod = nil }()
	}
	tid, iid := QwenImagePositions(in.Shapes, L)
	cos, sin, err := m.fluxRoPE(append(tid, iid...), L+S, dev)
	if err != nil {
		return nil, err
	}
	block := func(i int, b *fluxDoubleBlock) error {
		var err error
		if x, ctx, err = m.doubleBlock(b, i, x, ctx, stemb, cos, sin, nil); err != nil {
			return fmt.Errorf("qwen-image: block %d: %w", i, err)
		}
		return nil
	}
	if m.stream != nil {
		err = m.stream.double.Each(seq(m.Cfg.NumLayers), block)
	} else {
		for i, b := range m.Double {
			if err = block(i, b); err != nil {
				break
			}
		}
	}
	if err != nil {
		return nil, err
	}
	mod, err := modulation(m.NormOut, stemb, 2) // scale, shift
	if err != nil {
		return nil, err
	}
	if x, err = m.modulate(x, mod[1], mod[0]); err != nil {
		return nil, err
	}
	return m.ProjOut.Forward(x)
}

// qwenTimestepEmbedding is Timesteps(256, flip_sin_to_cos, shift 0,
// scale 1000) on t in [0, 1]: cos, sin of (t · f) · 1000 in F32, in that
// order (FLUX's embedding scales t first, which rounds differently).
func qwenTimestepEmbedding(t float32, dev device.Device) (*tensor.Tensor, error) {
	const half = 128
	out := make([]float32, 2*half)
	for i := range half {
		e := float32(-math.Log(10000)) * float32(i) / float32(half)
		a := t * float32(math.Exp(float64(e)))
		a *= 1000
		out[i] = float32(math.Cos(float64(a)))
		out[half+i] = float32(math.Sin(float64(a)))
	}
	return tensor.New(out, []int{1, 2 * half}, dev)
}
