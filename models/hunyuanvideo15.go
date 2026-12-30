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

// HunyuanVideo 1.5's transformer (diffusers' HunyuanVideo15Transformer3DModel,
// Apache-2.0 code; Tencent Hunyuan Community weights, a licence that
// excludes the EU, the UK and South Korea). An 8.3B dual-stream MMDiT: the
// latent tokens (noisy latents, condition latents and a condition mask
// concatenated on channels, patch 1) and the conditioning tokens (an image's
// SigLIP states, glyph text through ByT5, the prompt through Qwen2.5-VL and
// a two-block token refiner) attend jointly in every block, each stream with
// its own AdaLN-zero modulation, q / k RMSNorm and GELU (tanh) MLP; RoPE
// (theta 256, axes 16 / 56 / 56 over frame, row, column, interleaved pairs)
// on the latent tokens only. Padded conditioning tokens are masked out of
// the attention in diffusers; Light simply leaves them out (the same
// result). The step-distilled checkpoints (use_meanflow) add a second time
// embedding of the next step's timestep.

// HunyuanVideo15Config is transformer/config.json.
type HunyuanVideo15Config struct {
	InChannels    int     `json:"in_channels"`
	OutChannels   int     `json:"out_channels"`
	Heads         int     `json:"num_attention_heads"`
	HeadDim       int     `json:"attention_head_dim"`
	Layers        int     `json:"num_layers"`
	RefinerLayers int     `json:"num_refiner_layers"`
	MLPRatio      float64 `json:"mlp_ratio"`
	PatchSize     int     `json:"patch_size"`
	PatchSizeT    int     `json:"patch_size_t"`
	QKNorm        string  `json:"qk_norm"`
	TextDim       int     `json:"text_embed_dim"`
	Text2Dim      int     `json:"text_embed_2_dim"`
	ImageDim      int     `json:"image_embed_dim"`
	RopeTheta     float64 `json:"rope_theta"`
	RopeAxes      []int   `json:"rope_axes_dim"`
	TargetSize    int     `json:"target_size"`
	TaskType      string  `json:"task_type"`
	UseMeanflow   bool    `json:"use_meanflow"`
	// Release marks a checkpoint in the release's own layout
	// (tencent/HunyuanVideo-1.5 transformer/<version>: its
	// HunyuanVideo_1_5_DiffusionTransformer names, as the super-resolution
	// transformers only ship); the loader renames its tensors as diffusers'
	// conversion script does.
	Release bool `json:"-"`
}

// hv15ReleaseConfig is the release's transformer config.json.
type hv15ReleaseConfig struct {
	Class           string  `json:"_class_name"`
	InChannels      int     `json:"in_channels"`
	OutChannels     int     `json:"out_channels"`
	ConcatCondition *bool   `json:"concat_condition"`
	Heads           int     `json:"heads_num"`
	Hidden          int     `json:"hidden_size"`
	Double          int     `json:"mm_double_blocks_depth"`
	Single          int     `json:"mm_single_blocks_depth"`
	MLPRatio        float64 `json:"mlp_width_ratio"`
	MLPAct          string  `json:"mlp_act_type"`
	Patch           []int   `json:"patch_size"`
	QKNorm          bool    `json:"qk_norm"`
	QKNormType      string  `json:"qk_norm_type"`
	RopeAxes        []int   `json:"rope_dim_list"`
	RopeTheta       float64 `json:"rope_theta"`
	TextDim         int     `json:"text_states_dim"`
	ImageDim        int     `json:"vision_states_dim"`
	Resolution      string  `json:"ideal_resolution"`
	Task            *string `json:"ideal_task"`
	UseMeanflow     bool    `json:"use_meanflow"`
	Reshape         bool    `json:"is_reshape_temporal_channels"`
	TextProjection  string  `json:"text_projection"`
	GuidanceEmbed   bool    `json:"guidance_embed"`
	TextPool        *string `json:"text_pool_type"`
}

// hv15TargetSizes is the release's SizeMap: a resolution name's bucket
// base size in pixels.
var hv15TargetSizes = map[string]int{"480p": 640, "720p": 960, "1080p": 1440}

// HunyuanVideo15TargetSize is the bucket base size of a resolution name
// ("480p", "720p", "1080p"), 0 for others.
func HunyuanVideo15TargetSize(res string) int { return hv15TargetSizes[res] }

func (r *hv15ReleaseConfig) config() (HunyuanVideo15Config, error) {
	c := HunyuanVideo15Config{InChannels: r.InChannels, OutChannels: r.OutChannels, Heads: r.Heads, Layers: r.Double,
		RefinerLayers: 2, MLPRatio: r.MLPRatio, PatchSize: 1, PatchSizeT: 1, QKNorm: "rms_norm", TextDim: r.TextDim,
		Text2Dim: 1472, ImageDim: r.ImageDim, RopeTheta: r.RopeTheta, RopeAxes: r.RopeAxes,
		TargetSize: hv15TargetSizes[r.Resolution], TaskType: "t2v", UseMeanflow: r.UseMeanflow, Release: true}
	if r.Task != nil && *r.Task != "" {
		c.TaskType = *r.Task
	}
	if r.Heads > 0 {
		c.HeadDim = r.Hidden / r.Heads
	}
	switch {
	case r.Heads <= 0 || r.Hidden%r.Heads != 0:
		return c, fmt.Errorf("hunyuanvideo15: hidden_size %d with %d heads", r.Hidden, r.Heads)
	case r.Single != 0:
		return c, fmt.Errorf("hunyuanvideo15: %d single-stream blocks not supported", r.Single)
	case len(r.Patch) != 3 || r.Patch[0] != 1 || r.Patch[1] != 1 || r.Patch[2] != 1:
		return c, fmt.Errorf("hunyuanvideo15: patch_size %v not supported (the releases use 1)", r.Patch)
	case !r.QKNorm || r.QKNormType != "rms":
		return c, fmt.Errorf("hunyuanvideo15: qk_norm %v %q not supported", r.QKNorm, r.QKNormType)
	case r.MLPAct != "" && r.MLPAct != "gelu_tanh":
		return c, fmt.Errorf("hunyuanvideo15: mlp_act_type %q not supported", r.MLPAct)
	case r.TextProjection != "single_refiner" || r.GuidanceEmbed || (r.TextPool != nil && *r.TextPool != "") || r.Reshape:
		return c, fmt.Errorf("hunyuanvideo15: a release config this port does not cover (text_projection %q, guidance_embed %v)",
			r.TextProjection, r.GuidanceEmbed)
	case c.TargetSize == 0:
		return c, fmt.Errorf("hunyuanvideo15: ideal_resolution %q", r.Resolution)
	}
	// PatchEmbed concatenates the condition latents and mask itself unless
	// concat_condition is off (the super-resolution transformers take their
	// whole 3C+2 input as in_channels).
	if r.ConcatCondition == nil || *r.ConcatCondition {
		c.InChannels = 2*r.InChannels + 1
	}
	if c.OutChannels == 0 {
		c.OutChannels = r.InChannels
	}
	return c, nil
}

// ReadHunyuanVideo15Config reads <dir>/config.json with diffusers' defaults
// (or a release config, see HunyuanVideo15Config.Release).
func ReadHunyuanVideo15Config(dir string) (HunyuanVideo15Config, error) {
	c := HunyuanVideo15Config{InChannels: 65, OutChannels: 32, Heads: 16, HeadDim: 128, Layers: 54, RefinerLayers: 2,
		MLPRatio: 4, PatchSize: 1, PatchSizeT: 1, QKNorm: "rms_norm", TextDim: 3584, Text2Dim: 1472, ImageDim: 1152,
		RopeTheta: 256, RopeAxes: []int{16, 56, 56}, TargetSize: 640, TaskType: "i2v"}
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return c, err
	}
	var probe struct {
		Class string `json:"_class_name"`
	}
	if err := json.Unmarshal(raw, &probe); err != nil {
		return c, fmt.Errorf("hunyuanvideo15 config: %w", err)
	}
	if probe.Class == "HunyuanVideo_1_5_DiffusionTransformer" {
		var rel hv15ReleaseConfig
		if err := json.Unmarshal(raw, &rel); err != nil {
			return c, fmt.Errorf("hunyuanvideo15 config: %w", err)
		}
		if c, err = rel.config(); err != nil {
			return c, err
		}
	} else if err := json.Unmarshal(raw, &c); err != nil {
		return c, fmt.Errorf("hunyuanvideo15 config: %w", err)
	}
	if len(c.RopeAxes) != 3 || c.RopeAxes[0]+c.RopeAxes[1]+c.RopeAxes[2] != c.HeadDim {
		return c, fmt.Errorf("hunyuanvideo15: rope_axes_dim %v does not add up to the head size %d", c.RopeAxes, c.HeadDim)
	}
	if c.QKNorm != "rms_norm" {
		return c, fmt.Errorf("hunyuanvideo15: qk_norm %q not supported", c.QKNorm)
	}
	if c.PatchSize != 1 || c.PatchSizeT != 1 {
		return c, fmt.Errorf("hunyuanvideo15: patch sizes %d x %d not supported (the releases use 1)", c.PatchSizeT, c.PatchSize)
	}
	if c.OutChannels == 0 {
		c.OutChannels = c.InChannels
	}
	return c, nil
}

type hv15Attn struct {
	Q, K, V, Out *nn.Linear
	NormQ, NormK *nn.RMSNorm // nil in the refiner
}

type hv15FF struct{ Up, Down *nn.Linear }

type hv15RefinerBlock struct {
	Norm1, Norm2 *nn.LayerNorm
	Attn         hv15Attn
	FF           hv15FF // SiLU
	Gates        *nn.Linear
}

type hv15Block struct {
	Mod, CMod *nn.Linear // time → 6D per stream
	X, C      hv15Attn   // C: add_{q,k,v}_proj, norm_added_{q,k}, to_add_out
	FF, CFF   hv15FF     // GELU (tanh)
}

type hv15MLP2 struct{ L1, L2 *nn.Linear } // TimestepEmbedding / PixArt projection: L2(silu(L1(x)))

// HunyuanVideo15Transformer is the loaded model.
type HunyuanVideo15Transformer struct {
	Cfg                HunyuanVideo15Config
	PatchIn            *nn.Linear // x_embedder over (c, pt, ph, pw) patches
	ImgNormIn, ImgNorm *nn.LayerNorm
	ImgL1, ImgL2       *nn.Linear
	// The token refiner (context_embedder).
	RefTime, RefPooled hv15MLP2
	RefIn              *nn.Linear
	Refiner            []*hv15RefinerBlock
	// ByT5 projection (context_embedder_2).
	B5Norm      *nn.LayerNorm
	B5L1, B5L2  *nn.Linear
	B5L3        *nn.Linear
	Time, TimeR hv15MLP2 // TimeR: use_meanflow only
	CondType    *tensor.Tensor
	Blocks      []*hv15Block
	OutMod, Out *nn.Linear
	mixed       bool
	unit        map[int][2]*tensor.Tensor
}

// LoadHunyuanVideo15Transformer reads a transformer folder (diffusers
// names, or the release's: HunyuanVideo15Config.Release). Under nn.WithWeightStorage16Mixed the large linears are BF16
// (BF16 compute on CUDA); the time embeddings and modulations stay F32.
func LoadHunyuanVideo15Transformer(dir string, dev device.Device) (*HunyuanVideo15Transformer, error) {
	cfg, err := ReadHunyuanVideo15Config(dir)
	if err != nil {
		return nil, err
	}
	hf, err := loadCheckpointTensors(dir)
	if err != nil {
		return nil, err
	}
	if cfg.Release {
		if hf, err = hv15FromReleaseNames(hf, cfg); err != nil {
			return nil, err
		}
		if w, ok := hf["context_embedder_2.norm.weight"]; ok { // the ByT5 width is not in the release's config
			cfg.Text2Dim = w.Dim(0)
		}
	}
	return hunyuanVideo15FromTensors(cfg, hf, dev)
}

func hunyuanVideo15FromTensors(cfg HunyuanVideo15Config, hf map[string]*tensor.Tensor, dev device.Device) (*HunyuanVideo15Transformer, error) {
	m := &HunyuanVideo15Transformer{Cfg: cfg}
	if _, mixed := nn.WeightStorage(2); mixed {
		m.mixed = true
	}
	var ferr error
	lin := func(name string, f32 bool) *nn.Linear {
		if ferr != nil {
			return nil
		}
		w, ok := hf[name+".weight"]
		if !ok {
			ferr = fmt.Errorf("hunyuanvideo15: missing %s.weight", name)
			return nil
		}
		in := 1
		for _, d := range w.Shape().Dims()[1:] {
			in *= d
		}
		_, hasB := hf[name+".bias"]
		var l *nn.Linear
		if f32 {
			if l, ferr = nn.NewLinearPlaceholder(in, w.Dim(0), hasB, dev); ferr != nil {
				return nil
			}
			var wt *tensor.Tensor
			if wt, ferr = tensor.Empty(dtype.F32, []int{w.Dim(0), in}, dev); ferr != nil {
				return nil
			}
			if ferr = l.SetWeight(wt); ferr != nil {
				return nil
			}
		} else if l, ferr = nn.NewLinearEmpty(in, w.Dim(0), hasB, dtype.F32, dev); ferr != nil {
			return nil
		}
		if w.Rank() > 2 { // the patch embedding's Conv3d (D, C, pt, ph, pw)
			if hf[name+".weight"], ferr = w.Reshape(w.Dim(0), in); ferr != nil {
				return nil
			}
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
	rms := func(name string) *nn.RMSNorm {
		return &nn.RMSNorm{Weight: vec(name+".weight", cfg.HeadDim), Eps: 1e-6}
	}
	ln := func(name string, n int, eps float64) *nn.LayerNorm {
		return &nn.LayerNorm{Gamma: vec(name+".weight", n), Beta: vec(name+".bias", n), Eps: eps}
	}
	mlp2 := func(p string) hv15MLP2 { return hv15MLP2{L1: lin(p+".linear_1", true), L2: lin(p+".linear_2", true)} }
	D := cfg.Heads * cfg.HeadDim
	m.PatchIn = lin("x_embedder.proj", false)
	m.ImgNormIn, m.ImgNorm = ln("image_embedder.norm_in", cfg.ImageDim, 1e-5), ln("image_embedder.norm_out", D, 1e-5)
	m.ImgL1, m.ImgL2 = lin("image_embedder.linear_1", false), lin("image_embedder.linear_2", false)
	m.RefTime = mlp2("context_embedder.time_text_embed.timestep_embedder")
	m.RefPooled = mlp2("context_embedder.time_text_embed.text_embedder")
	m.RefIn = lin("context_embedder.proj_in", false)
	for i := range cfg.RefinerLayers {
		p := fmt.Sprintf("context_embedder.token_refiner.refiner_blocks.%d.", i)
		m.Refiner = append(m.Refiner, &hv15RefinerBlock{Norm1: ln(p+"norm1", D, 1e-6), Norm2: ln(p+"norm2", D, 1e-6),
			Attn: hv15Attn{Q: lin(p+"attn.to_q", false), K: lin(p+"attn.to_k", false), V: lin(p+"attn.to_v", false),
				Out: lin(p+"attn.to_out.0", false)},
			FF:    hv15FF{Up: lin(p+"ff.net.0.proj", false), Down: lin(p+"ff.net.2", false)},
			Gates: lin(p+"norm_out.linear", true)})
	}
	m.B5Norm = ln("context_embedder_2.norm", cfg.Text2Dim, 1e-5)
	m.B5L1, m.B5L2, m.B5L3 = lin("context_embedder_2.linear_1", false), lin("context_embedder_2.linear_2", false), lin("context_embedder_2.linear_3", false)
	m.Time = mlp2("time_embed.timestep_embedder")
	if cfg.UseMeanflow {
		m.TimeR = mlp2("time_embed.timestep_embedder_r")
	}
	if ferr == nil {
		if m.CondType, ferr = tensor.Empty(dtype.F32, []int{3, D}, dev); ferr == nil {
			ferr = copyExactCast(m.CondType, hf, "cond_type_embed.weight")
		}
	}
	for i := range cfg.Layers {
		p := fmt.Sprintf("transformer_blocks.%d.", i)
		m.Blocks = append(m.Blocks, &hv15Block{Mod: lin(p+"norm1.linear", true), CMod: lin(p+"norm1_context.linear", true),
			X: hv15Attn{Q: lin(p+"attn.to_q", false), K: lin(p+"attn.to_k", false), V: lin(p+"attn.to_v", false),
				Out: lin(p+"attn.to_out.0", false), NormQ: rms(p + "attn.norm_q"), NormK: rms(p + "attn.norm_k")},
			C: hv15Attn{Q: lin(p+"attn.add_q_proj", false), K: lin(p+"attn.add_k_proj", false), V: lin(p+"attn.add_v_proj", false),
				Out: lin(p+"attn.to_add_out", false), NormQ: rms(p + "attn.norm_added_q"), NormK: rms(p + "attn.norm_added_k")},
			FF:  hv15FF{Up: lin(p+"ff.net.0.proj", false), Down: lin(p+"ff.net.2", false)},
			CFF: hv15FF{Up: lin(p+"ff_context.net.0.proj", false), Down: lin(p+"ff_context.net.2", false)}})
	}
	m.OutMod, m.Out = lin("norm_out.linear", true), lin("proj_out", false)
	if ferr != nil {
		return nil, ferr
	}
	for k := range hf {
		return nil, fmt.Errorf("hunyuanvideo15: unused tensor %s", k)
	}
	return m, nil
}

// HunyuanVideo15Inputs is one forward's conditioning. Only valid
// (unpadded) tokens are passed.
type HunyuanVideo15Inputs struct {
	Text  *tensor.Tensor // (1, N, text_embed_dim): Qwen2.5-VL states of the prompt
	Text2 *tensor.Tensor // (1, N2, text_embed_2_dim): ByT5 states of the glyph text; nil: none
	Image *tensor.Tensor // (1, 729, image_embed_dim): SigLIP states of the first frame; nil: text-to-video
	T     float32        // timestep on [0, 1000]
	// R is the meanflow checkpoints' second timestep (the next step's, 0
	// at the last); ignored otherwise.
	R float32
}

// hv15Timesteps is Timesteps(256, flip_sin_to_cos, shift 0) of t: [cos, sin]
// of t·10000^(−i/128), in F32 as torch.
func hv15Timesteps(t float32, dev device.Device) (*tensor.Tensor, error) {
	const half = 128
	e := make([]float32, 2*half)
	for i := range half {
		f := float32(math.Exp(-math.Log(10000) * float64(i) / half))
		a := float64(t * f)
		e[i], e[half+i] = float32(math.Cos(a)), float32(math.Sin(a))
	}
	return tensor.New(e, []int{1, 2 * half}, dev)
}

func (p *hv15MLP2) forward(x *tensor.Tensor) (*tensor.Tensor, error) {
	h, err := p.L1.Forward(x)
	if err != nil {
		return nil, err
	}
	if h, err = ops.SiLU(h); err != nil {
		return nil, err
	}
	return p.L2.Forward(h)
}

// HunyuanVideo15RoPE is the cos / sin tables (1, T·H·W, 1, head) of a
// (T, H, W) token grid (after patching): per axis cos(p·θ^(−2j/d)) twice
// for each pair, the axes one after the other, in F32 as torch.
func HunyuanVideo15RoPE(axes []int, theta float64, T, H, W int, dev device.Device) (*tensor.Tensor, *tensor.Tensor, error) {
	Dh := axes[0] + axes[1] + axes[2]
	S := T * H * W
	freqs := make([][]float32, 3)
	for a, d := range axes {
		freqs[a] = make([]float32, d/2)
		for j := range d / 2 {
			freqs[a][j] = float32(1 / math.Pow(theta, float64(float32(2*j)/float32(d))))
		}
	}
	cs, sn := make([]float32, S*Dh), make([]float32, S*Dh)
	s := 0
	for t := range T {
		for y := range H {
			for x := range W {
				pos := [3]float32{float32(t), float32(y), float32(x)}
				off := s * Dh
				for a, d := range axes {
					for j := range d / 2 {
						ang := float64(pos[a] * freqs[a][j])
						c, si := float32(math.Cos(ang)), float32(math.Sin(ang))
						cs[off+2*j], cs[off+2*j+1] = c, c
						sn[off+2*j], sn[off+2*j+1] = si, si
					}
					off += d
				}
				s++
			}
		}
	}
	c, err := tensor.New(cs, []int{1, S, 1, Dh}, dev)
	if err != nil {
		return nil, nil, err
	}
	si, err := tensor.New(sn, []int{1, S, 1, Dh}, dev)
	return c, si, err
}

// plainLN is LayerNorm without affine parameters (eps 1e-6).
func (m *HunyuanVideo15Transformer) plainLN(x *tensor.Tensor) (*tensor.Tensor, error) {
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
	return ops.LayerNorm(x, u[0], u[1], 1e-6)
}

func (m *HunyuanVideo15Transformer) modulated(x, shift, scale *tensor.Tensor) (*tensor.Tensor, error) {
	n, err := m.plainLN(x)
	if err != nil {
		return nil, err
	}
	return k6ScaleShift(n, scale, shift)
}

// heads projects x (1, S, D) through l to (1, S, H, Dh), normed by n.
func (m *HunyuanVideo15Transformer) heads(l *nn.Linear, n *nn.RMSNorm, x *tensor.Tensor) (*tensor.Tensor, error) {
	y, err := l.Forward(x)
	if err != nil {
		return nil, err
	}
	if y, err = y.Reshape(1, x.Dim(1), m.Cfg.Heads, m.Cfg.HeadDim); err != nil {
		return nil, err
	}
	if n != nil {
		return n.Forward(y)
	}
	return y, nil
}

func (f *hv15FF) forward(x *tensor.Tensor, silu bool) (*tensor.Tensor, error) {
	h, err := f.Up.Forward(x)
	if err != nil {
		return nil, err
	}
	if silu {
		h, err = ops.SiLU(h)
	} else {
		h, err = ops.Gelu(h) // gelu-approximate (tanh)
	}
	if err != nil {
		return nil, err
	}
	return f.Down.Forward(h)
}

// condRow is cond_type_embed's row i as (1, 1, D).
func (m *HunyuanVideo15Transformer) condRow(i int) (*tensor.Tensor, error) {
	r, err := narrowContig(m.CondType, 0, i, 1)
	if err != nil {
		return nil, err
	}
	return r.Reshape(1, 1, r.Dim(1))
}

// refine is the token refiner on the prompt states (1, N, text_dim).
func (m *HunyuanVideo15Transformer) refine(text *tensor.Tensor, t float32) (*tensor.Tensor, error) {
	pooled, err := ops.Mean(text, ops.ReduceOptions{Axes: []int{1}}) // (1, text_dim)
	if err != nil {
		return nil, err
	}
	tp, err := hv15Timesteps(t, text.Device())
	if err != nil {
		return nil, err
	}
	te, err := m.RefTime.forward(tp)
	if err != nil {
		return nil, err
	}
	pe, err := m.RefPooled.forward(pooled)
	if err != nil {
		return nil, err
	}
	temb, err := ops.Add(te, pe)
	if err != nil {
		return nil, err
	}
	h, err := m.RefIn.Forward(text)
	if err != nil {
		return nil, err
	}
	for _, b := range m.Refiner {
		n, err := b.Norm1.Forward(h)
		if err != nil {
			return nil, err
		}
		q, err := m.heads(b.Attn.Q, nil, n)
		if err != nil {
			return nil, err
		}
		k, err := m.heads(b.Attn.K, nil, n)
		if err != nil {
			return nil, err
		}
		v, err := m.heads(b.Attn.V, nil, n)
		if err != nil {
			return nil, err
		}
		a, err := attendRotated(q, k, v, m.mixed)
		if err != nil {
			return nil, err
		}
		if a, err = b.Attn.Out.Forward(a); err != nil {
			return nil, err
		}
		g, err := k6Mod(b.Gates, temb, h.Dim(2), h.Dim(2))
		if err != nil {
			return nil, err
		}
		if h, err = k6Gate(h, a, g[0]); err != nil {
			return nil, err
		}
		if n, err = b.Norm2.Forward(h); err != nil {
			return nil, err
		}
		f, err := b.FF.forward(n, true)
		if err != nil {
			return nil, err
		}
		if h, err = k6Gate(h, f, g[1]); err != nil {
			return nil, err
		}
	}
	return h, nil
}

// Context is the conditioning tokens of one forward, (1, M, D) in
// diffusers' order: image, glyph text, prompt.
func (m *HunyuanVideo15Transformer) Context(in *HunyuanVideo15Inputs) (*tensor.Tensor, error) {
	var parts []*tensor.Tensor
	add := func(x *tensor.Tensor, row int) error {
		r, err := m.condRow(row)
		if err != nil {
			return err
		}
		y, err := ops.Add(x, r)
		if err != nil {
			return err
		}
		parts = append(parts, y)
		return nil
	}
	if in.Image != nil {
		h, err := m.ImgNormIn.Forward(in.Image)
		if err == nil {
			h, err = m.ImgL1.Forward(h)
		}
		if err == nil {
			h, err = ops.GeluErf(h)
		}
		if err == nil {
			h, err = m.ImgL2.Forward(h)
		}
		if err == nil {
			h, err = m.ImgNorm.Forward(h)
		}
		if err == nil {
			err = add(h, 2)
		}
		if err != nil {
			return nil, err
		}
	}
	if in.Text2 != nil && in.Text2.Dim(1) > 0 {
		h, err := m.B5Norm.Forward(in.Text2)
		if err == nil {
			h, err = m.B5L1.Forward(h)
		}
		if err == nil {
			h, err = ops.GeluErf(h)
		}
		if err == nil {
			h, err = m.B5L2.Forward(h)
		}
		if err == nil {
			h, err = ops.GeluErf(h)
		}
		if err == nil {
			h, err = m.B5L3.Forward(h)
		}
		if err == nil {
			err = add(h, 1)
		}
		if err != nil {
			return nil, err
		}
	}
	h, err := m.refine(in.Text, in.T)
	if err != nil {
		return nil, err
	}
	if err := add(h, 0); err != nil {
		return nil, err
	}
	if len(parts) == 1 {
		return parts[0], nil
	}
	return ops.Concat(parts, 1)
}

// Forward predicts the flow (1, out_channels, T, H, W) for the latent input
// x (1, in_channels, T, H, W): noisy latents, condition latents and the
// condition mask, concatenated on channels.
func (m *HunyuanVideo15Transformer) Forward(x *tensor.Tensor, in *HunyuanVideo15Inputs) (*tensor.Tensor, error) {
	cfg := m.Cfg
	dev := x.Device()
	D := cfg.Heads * cfg.HeadDim
	C, T, H, W := x.Dim(1), x.Dim(2), x.Dim(3), x.Dim(4)
	pt, p := cfg.PatchSizeT, cfg.PatchSize
	if C != cfg.InChannels || T%pt != 0 || H%p != 0 || W%p != 0 {
		return nil, fmt.Errorf("hunyuanvideo15: input %v for %d channels, patches %d x %d", x.Shape(), cfg.InChannels, pt, p)
	}
	t, h, w := T/pt, H/p, W/p
	S := t * h * w

	// Time embedding (shared by every block's modulation).
	tp, err := hv15Timesteps(in.T, dev)
	if err != nil {
		return nil, err
	}
	temb, err := m.Time.forward(tp)
	if err != nil {
		return nil, err
	}
	if cfg.UseMeanflow {
		rp, err := hv15Timesteps(in.R, dev)
		if err != nil {
			return nil, err
		}
		re, err := m.TimeR.forward(rp)
		if err != nil {
			return nil, err
		}
		if temb, err = ops.Add(temb, re); err != nil {
			return nil, err
		}
	}

	// Patches: (t, h, w) tokens of (c, pt, p, p).
	xp, err := x.Reshape(C, t, pt, h, p, w, p)
	if err != nil {
		return nil, err
	}
	if xp, err = permuteContig(xp, 1, 3, 5, 0, 2, 4, 6); err != nil {
		return nil, err
	}
	if xp, err = xp.Reshape(1, S, C*pt*p*p); err != nil {
		return nil, err
	}
	hs, err := m.PatchIn.Forward(xp)
	if err != nil {
		return nil, err
	}
	ctx, err := m.Context(in)
	if err != nil {
		return nil, err
	}
	cos, sin, err := HunyuanVideo15RoPE(cfg.RopeAxes, cfg.RopeTheta, t, h, w, dev)
	if err != nil {
		return nil, err
	}
	for i, b := range m.Blocks {
		if hs, ctx, err = m.block(b, hs, ctx, temb, cos, sin, i == len(m.Blocks)-1); err != nil {
			return nil, err
		}
	}
	mo, err := k6Mod(m.OutMod, temb, D, D) // scale, shift
	if err != nil {
		return nil, err
	}
	if hs, err = m.modulated(hs, mo[1], mo[0]); err != nil {
		return nil, err
	}
	if hs, err = m.Out.Forward(hs); err != nil {
		return nil, err
	}
	Co := cfg.OutChannels
	if hs, err = hs.Reshape(t, h, w, Co, pt, p, p); err != nil {
		return nil, err
	}
	if hs, err = permuteContig(hs, 3, 0, 4, 1, 5, 2, 6); err != nil {
		return nil, err
	}
	return hs.Reshape(1, Co, T, H, W)
}

// block is one dual-stream block; last skips the context stream's MLP
// (its output is not used).
func (m *HunyuanVideo15Transformer) block(b *hv15Block, x, c, temb, cos, sin *tensor.Tensor, last bool) (*tensor.Tensor, *tensor.Tensor, error) {
	D := m.Cfg.Heads * m.Cfg.HeadDim
	S := x.Dim(1)
	mx, err := k6Mod(b.Mod, temb, k6Same(6, D)...) // shift, scale, gate (attention); shift, scale, gate (MLP)
	if err != nil {
		return nil, nil, err
	}
	mc, err := k6Mod(b.CMod, temb, k6Same(6, D)...)
	if err != nil {
		return nil, nil, err
	}
	nx, err := m.modulated(x, mx[0], mx[1])
	if err != nil {
		return nil, nil, err
	}
	nc, err := m.modulated(c, mc[0], mc[1])
	if err != nil {
		return nil, nil, err
	}
	var q, k, v [2]*tensor.Tensor
	for i, s := range []struct {
		a  *hv15Attn
		in *tensor.Tensor
	}{{&b.X, nx}, {&b.C, nc}} {
		if q[i], err = m.heads(s.a.Q, s.a.NormQ, s.in); err != nil {
			return nil, nil, err
		}
		if k[i], err = m.heads(s.a.K, s.a.NormK, s.in); err != nil {
			return nil, nil, err
		}
		if v[i], err = m.heads(s.a.V, nil, s.in); err != nil {
			return nil, nil, err
		}
	}
	if q[0], err = applyFluxRoPE(q[0], cos, sin); err != nil {
		return nil, nil, err
	}
	if k[0], err = applyFluxRoPE(k[0], cos, sin); err != nil {
		return nil, nil, err
	}
	cat := func(p [2]*tensor.Tensor) (*tensor.Tensor, error) { return ops.Concat(p[:], 1) }
	qq, err := cat(q)
	if err != nil {
		return nil, nil, err
	}
	kk, err := cat(k)
	if err != nil {
		return nil, nil, err
	}
	vv, err := cat(v)
	if err != nil {
		return nil, nil, err
	}
	o, err := attendRotated(qq, kk, vv, m.mixed)
	if err != nil {
		return nil, nil, err
	}
	ox, err := narrowContig(o, 1, 0, S)
	if err != nil {
		return nil, nil, err
	}
	oc, err := narrowContig(o, 1, S, c.Dim(1))
	if err != nil {
		return nil, nil, err
	}
	if ox, err = b.X.Out.Forward(ox); err != nil {
		return nil, nil, err
	}
	if x, err = k6Gate(x, ox, mx[2]); err != nil {
		return nil, nil, err
	}
	if nx, err = m.modulated(x, mx[3], mx[4]); err != nil {
		return nil, nil, err
	}
	f, err := b.FF.forward(nx, false)
	if err != nil {
		return nil, nil, err
	}
	if x, err = k6Gate(x, f, mx[5]); err != nil {
		return nil, nil, err
	}
	if last {
		return x, c, nil
	}
	if oc, err = b.C.Out.Forward(oc); err != nil {
		return nil, nil, err
	}
	if c, err = k6Gate(c, oc, mc[2]); err != nil {
		return nil, nil, err
	}
	if nc, err = m.modulated(c, mc[3], mc[4]); err != nil {
		return nil, nil, err
	}
	if f, err = b.CFF.forward(nc, false); err != nil {
		return nil, nil, err
	}
	if c, err = k6Gate(c, f, mc[5]); err != nil {
		return nil, nil, err
	}
	return x, c, nil
}
