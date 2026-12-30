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

// Kandinsky ImageSR 2.0's transformer (kandinsky-image-sr's
// KandinskyImageSRBakedTransformer3DModel, MIT): a Kandinsky 5 visual DiT
// with the zero-text conditioning baked into tables for a fixed set of
// timesteps. Per block: AdaLN self-attention (q / k RMSNorm per head,
// interleaved 3-D RoPE, biases on q / k / v / out), then the constant that
// cross-attention to four zero text tokens adds (xattn_bias_table), then an
// AdaLN GELU MLP. The released bundle also bakes the blocks' modulation
// (visual_modulation_table, BF16, shift / scale / gate for attention and
// MLP); unbaked checkpoints keep the time → 9D modulation linear. The output
// layer's modulation runs on the baked time embedding (time_embed_table).

// KandinskyImageSRConfig is transformer/config.json.
type KandinskyImageSRConfig struct {
	InVisualDim     int       `json:"in_visual_dim"`
	OutVisualDim    int       `json:"out_visual_dim"`
	TimeDim         int       `json:"time_dim"`
	PatchSize       []int     `json:"patch_size"`
	ModelDim        int       `json:"model_dim"`
	FFDim           int       `json:"ff_dim"`
	NumBlocks       int       `json:"num_visual_blocks"`
	AxesDims        []int     `json:"axes_dims"`
	VisualCond      bool      `json:"visual_cond"`
	AttentionType   string    `json:"attention_type"`
	BakedTimesteps  []float64 `json:"baked_timesteps"`
	BakedLatentSize int       `json:"baked_latent_size"`
	BakedModulation bool      `json:"baked_visual_modulation"`
	FlashLayout     [][]int   `json:"flash_layout"`
}

// HeadDim is the attention heads' size (sum of the RoPE axes).
func (c KandinskyImageSRConfig) HeadDim() int { return c.AxesDims[0] + c.AxesDims[1] + c.AxesDims[2] }

// ReadKandinskyImageSRConfig reads <dir>/config.json with the release's
// defaults.
func ReadKandinskyImageSRConfig(dir string) (KandinskyImageSRConfig, error) {
	c := KandinskyImageSRConfig{InVisualDim: 16, OutVisualDim: 16, TimeDim: 512, PatchSize: []int{1, 2, 2},
		ModelDim: 2560, FFDim: 10240, NumBlocks: 50, AxesDims: []int{16, 24, 24}, AttentionType: "regular",
		BakedTimesteps: []float64{0.15, 0.244}, BakedLatentSize: 128}
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return c, err
	}
	if err := json.Unmarshal(raw, &c); err != nil {
		return c, fmt.Errorf("kandinsky imagesr config: %w", err)
	}
	switch {
	case len(c.PatchSize) != 3 || len(c.AxesDims) != 3:
		return c, fmt.Errorf("kandinsky imagesr: patch_size %v, axes_dims %v", c.PatchSize, c.AxesDims)
	case len(c.BakedTimesteps) == 0:
		return c, fmt.Errorf("kandinsky imagesr: no baked_timesteps")
	case c.AttentionType != "regular":
		return c, fmt.Errorf("kandinsky imagesr: attention_type %q (only regular)", c.AttentionType)
	case c.FlashLayout != nil:
		return c, fmt.Errorf("kandinsky imagesr: the Flash variant (flash_layout) is not supported")
	case c.VisualCond:
		return c, fmt.Errorf("kandinsky imagesr: visual_cond checkpoints are not supported")
	}
	return c, nil
}

type ksrBlock struct {
	Mod      *nn.Linear     // unbaked: time → 9D
	ModTable *tensor.Tensor // baked: (timesteps, 6D)
	XBias    *tensor.Tensor // (timesteps, D)
	Attn     k6Attn
	FF       k6FF
}

// KandinskyImageSRTransformer is the loaded model.
type KandinskyImageSRTransformer struct {
	Cfg       KandinskyImageSRConfig
	PatchIn   *nn.Linear
	Blocks    []*ksrBlock
	OutMod    *nn.Linear // time → 2D
	Out       *nn.Linear // D → p·out
	TimeTable *tensor.Tensor
	k6Common
}

// LoadKandinskyImageSRTransformer reads a transformer folder. Under
// nn.WithWeightStorage16Mixed the large linears are BF16; the tables and
// modulations stay F32 (_keep_in_fp32_modules).
func LoadKandinskyImageSRTransformer(dir string, dev device.Device) (*KandinskyImageSRTransformer, error) {
	cfg, err := ReadKandinskyImageSRConfig(dir)
	if err != nil {
		return nil, err
	}
	hf, err := loadCheckpointTensors(dir)
	if err != nil {
		return nil, err
	}
	m := &KandinskyImageSRTransformer{Cfg: cfg}
	m.roundQK = true
	qkEps := 1.1920928955078125e-07 // nn.RMSNorm(eps=None) on F32 inputs
	if _, mixed := nn.WeightStorage(2); mixed {
		m.mixed, qkEps = true, 0.0078125
	}
	var ferr error
	lin := func(name string, f32 bool) *nn.Linear {
		if ferr != nil {
			return nil
		}
		w, ok := hf[name+".weight"]
		if !ok {
			ferr = fmt.Errorf("kandinsky imagesr: missing %s.weight", name)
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
	table := func(name string, dims ...int) *tensor.Tensor {
		if ferr != nil {
			return nil
		}
		var t *tensor.Tensor
		if t, ferr = tensor.Empty(dtype.F32, dims, dev); ferr == nil {
			ferr = copyExactCast(t, hf, name)
		}
		return t
	}
	D, dh, nt := cfg.ModelDim, cfg.HeadDim(), len(cfg.BakedTimesteps)
	m.PatchIn = lin("visual_embeddings.in_layer", false)
	for i := range cfg.NumBlocks {
		p := fmt.Sprintf("visual_transformer_blocks.%d.", i)
		a := p + "self_attention"
		b := &ksrBlock{XBias: table(p+"xattn_bias_table", nt, D),
			Attn: k6Attn{Q: lin(a+".to_query", false), K: lin(a+".to_key", false), V: lin(a+".to_value", false),
				Out: lin(a+".out_layer", false), Dh: dh,
				NormQ: &nn.RMSNorm{Weight: table(a+".query_norm.weight", dh), Eps: qkEps},
				NormK: &nn.RMSNorm{Weight: table(a+".key_norm.weight", dh), Eps: qkEps}},
			FF: k6FF{Up: lin(p+"feed_forward.in_layer", false), Down: lin(p+"feed_forward.out_layer", false)}}
		if cfg.BakedModulation {
			b.ModTable = table(p+"visual_modulation_table", nt, 6*D)
		} else {
			b.Mod = lin(p+"visual_modulation.out_layer", true)
		}
		m.Blocks = append(m.Blocks, b)
	}
	m.OutMod, m.Out = lin("out_layer.modulation.out_layer", true), lin("out_layer.out_layer", false)
	m.TimeTable = table("time_embed_table", nt, cfg.TimeDim)
	if ferr != nil {
		return nil, ferr
	}
	for k := range hf {
		return nil, fmt.Errorf("kandinsky imagesr: unused tensor %s", k)
	}
	return m, nil
}

// TimestepIndex is t's (on [0, 1]) row in the baked tables.
func (c KandinskyImageSRConfig) TimestepIndex(t float64) (int, error) {
	for i, v := range c.BakedTimesteps {
		if math.Abs(v-t) <= 1e-6 {
			return i, nil
		}
	}
	return 0, fmt.Errorf("kandinsky imagesr: timestep %g is not baked; available: %v", t, c.BakedTimesteps)
}

// row is table's row i as (1, 1, w).
func ksrRow(table *tensor.Tensor, i int) (*tensor.Tensor, error) {
	r, err := table.Narrow(0, i, 1)
	if err != nil {
		return nil, err
	}
	if r, err = r.Contiguous(); err != nil {
		return nil, err
	}
	return r.Reshape(1, 1, table.Dim(1))
}

// ksrChunks cuts x (1, 1, n·w) into n chunks of (1, 1, w).
func ksrChunks(x *tensor.Tensor, n int) ([]*tensor.Tensor, error) {
	w := x.Dim(2) / n
	out := make([]*tensor.Tensor, n)
	for i := range n {
		c, err := x.Narrow(2, i*w, w)
		if err == nil {
			c, err = c.Contiguous()
		}
		if err != nil {
			return nil, err
		}
		out[i] = c
	}
	return out, nil
}

// Forward predicts the flow velocity (1, 1, H, W, out_visual_dim) for
// latents (1, 1, H, W, in_visual_dim) at baked timestep index ti.
func (m *KandinskyImageSRTransformer) Forward(latent *tensor.Tensor, ti int) (*tensor.Tensor, error) {
	cfg := m.Cfg
	dev := latent.Device()
	D := cfg.ModelDim
	if ti < 0 || ti >= len(cfg.BakedTimesteps) {
		return nil, fmt.Errorf("kandinsky imagesr: timestep index %d of %d", ti, len(cfg.BakedTimesteps))
	}
	temb, err := m.TimeTable.Narrow(0, ti, 1)
	if err == nil {
		temb, err = temb.Contiguous()
	}
	if err != nil {
		return nil, err
	}
	T, H, W, C := latent.Dim(1), latent.Dim(2), latent.Dim(3), latent.Dim(4)
	pt, ph, pw := cfg.PatchSize[0], cfg.PatchSize[1], cfg.PatchSize[2]
	t, h, w := T/pt, H/ph, W/pw
	if t*pt != T || h*ph != H || w*pw != W || C != cfg.InVisualDim {
		return nil, fmt.Errorf("kandinsky imagesr: latent %v for patch %v, %d channels", latent.Shape().Dims(), cfg.PatchSize, cfg.InVisualDim)
	}
	x, err := latent.Reshape(t, pt, h, ph, w, pw, C)
	if err != nil {
		return nil, err
	}
	if x, err = permuteContig(x, 0, 2, 4, 1, 3, 5, 6); err != nil {
		return nil, err
	}
	if x, err = x.Reshape(1, t*h*w, pt*ph*pw*C); err != nil {
		return nil, err
	}
	if x, err = m.PatchIn.Forward(x); err != nil {
		return nil, err
	}
	ids := make([]float32, 0, 3*t*h*w)
	for f := range t {
		for y := range h {
			for xx := range w {
				ids = append(ids, float32(f), float32(y), float32(xx))
			}
		}
	}
	rc, rs, err := k6RoPE(cfg.AxesDims, ids, t*h*w, dev)
	if err != nil {
		return nil, err
	}
	rope := &k6Rope{rc, rs}
	for _, b := range m.Blocks {
		var p []*tensor.Tensor
		if b.ModTable != nil {
			r, err := ksrRow(b.ModTable, ti)
			if err != nil {
				return nil, err
			}
			if p, err = ksrChunks(r, 6); err != nil {
				return nil, err
			}
		} else {
			q, err := k6Mod(b.Mod, temb, k6Same(9, D)...)
			if err != nil {
				return nil, err
			}
			p = append(q[0:3:3], q[6:9]...)
		}
		h, err := m.modulated(x, p[1], p[0])
		if err != nil {
			return nil, err
		}
		if h, err = m.attend(&b.Attn, h, nil, rope, rope); err != nil {
			return nil, err
		}
		if x, err = k6Gate(x, h, p[2]); err != nil {
			return nil, err
		}
		bias, err := ksrRow(b.XBias, ti)
		if err != nil {
			return nil, err
		}
		if x, err = ops.Add(x, bias); err != nil {
			return nil, err
		}
		if h, err = m.modulated(x, p[4], p[3]); err != nil {
			return nil, err
		}
		if h, err = b.FF.forward(h); err != nil {
			return nil, err
		}
		if x, err = k6Gate(x, h, p[5]); err != nil {
			return nil, err
		}
	}
	p, err := k6Mod(m.OutMod, temb, D, D)
	if err != nil {
		return nil, err
	}
	if x, err = m.modulated(x, p[1], p[0]); err != nil {
		return nil, err
	}
	if x, err = m.Out.Forward(x); err != nil {
		return nil, err
	}
	Co := cfg.OutVisualDim
	if x, err = x.Reshape(t, h, w, Co, pt, ph, pw); err != nil {
		return nil, err
	}
	if x, err = permuteContig(x, 0, 4, 1, 5, 2, 6, 3); err != nil {
		return nil, err
	}
	return x.Reshape(1, T, H, W, Co)
}
