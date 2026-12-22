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

// HiddenStates runs tokens (1, T) I64 through the decoder and returns its
// T-token hidden states as transformers' output_hidden_states lists them:
// the scaled embeddings, each layer's output, the last one replaced by the
// final norm's output (NumLayers + 1 tensors (1, T, D), the model's
// activation dtype).
func (m *Gemma3) HiddenStates(tokens *tensor.Tensor) ([]*tensor.Tensor, error) {
	if tokens.Rank() != 2 || tokens.DType() != dtype.I64 {
		return nil, fmt.Errorf("Gemma3.HiddenStates: tokens must be (B, T) I64, got %v %v", tokens.Shape(), tokens.DType())
	}
	B, T := tokens.Dim(0), tokens.Dim(1)
	if T > m.Cfg.MaxPosition {
		return nil, fmt.Errorf("Gemma3.HiddenStates: %d tokens > MaxPosition %d", T, m.Cfg.MaxPosition)
	}
	dev := tokens.Device()
	h, err := m.TokenEmb.Forward(tokens)
	if err != nil {
		return nil, err
	}
	if m.embNorm != nil {
		h, err = m.embNorm.Forward(h)
	} else {
		h, err = ops.Mul(h, m.embScale)
	}
	if err != nil {
		return nil, err
	}
	pd := make([]int64, T)
	for i := range pd {
		pd[i] = int64(i)
	}
	pos, err := tensor.New(pd, []int{T}, dev)
	if err != nil {
		return nil, err
	}
	out := []*tensor.Tensor{h}
	for i, blk := range m.Blocks {
		if h, err = m.runBlock(blk, h, B, T, pos, dev, nil, i); err != nil {
			return nil, fmt.Errorf("layer %d: %w", i, err)
		}
		out = append(out, h)
	}
	if out[len(out)-1], err = m.FinalNorm.Forward(h); err != nil {
		return nil, err
	}
	return out, nil
}

// HiddenStates is Gemma3.HiddenStates for Gemma 4 (LTX-2.5's Gemma 4
// Unified text encoder): the scaled embeddings, each layer's output (after
// its layer scalar), the last replaced by the final norm's output —
// NumLayers + 1 tensors (1, T, D). Text only; checkpoints with per-layer
// embeddings (E2B / E4B) are refused.
func (m *Gemma4) HiddenStates(tokens *tensor.Tensor) ([]*tensor.Tensor, error) {
	if tokens.Rank() != 2 || tokens.DType() != dtype.I64 {
		return nil, fmt.Errorf("Gemma4.HiddenStates: tokens must be (B, T) I64, got %v %v", tokens.Shape(), tokens.DType())
	}
	if m.PLEEmb != nil {
		return nil, fmt.Errorf("Gemma4.HiddenStates: per-layer embeddings are not supported")
	}
	B, T := tokens.Dim(0), tokens.Dim(1)
	if T > m.Cfg.MaxPosition {
		return nil, fmt.Errorf("Gemma4.HiddenStates: %d tokens > MaxPosition %d", T, m.Cfg.MaxPosition)
	}
	dev := tokens.Device()
	h, err := m.TokenEmb.Forward(tokens)
	if err != nil {
		return nil, err
	}
	if h, err = ops.Mul(h, m.embScale); err != nil {
		return nil, err
	}
	pd := make([]int64, T)
	for i := range pd {
		pd[i] = int64(i)
	}
	pos, err := tensor.New(pd, []int{T}, dev)
	if err != nil {
		return nil, err
	}
	out := []*tensor.Tensor{h}
	shared := map[int]*kvState{}
	for i, blk := range m.Blocks {
		if h, err = m.runBlock(blk, h, nil, B, T, pos, dev, nil, i, shared); err != nil {
			return nil, fmt.Errorf("layer %d: %w", i, err)
		}
		out = append(out, h)
	}
	if out[len(out)-1], err = m.FinalNorm.Forward(h); err != nil {
		return nil, err
	}
	return out, nil
}

// LTX2TextStates is LTX-2's text feature: the n prompt tokens' hidden
// states (each (1, n, D), as HiddenStates returns them) stacked along a
// trailing layer axis and normalised per layer as per_layer_masked_mean_norm
// does over the valid tokens — (x − mean) / (max − min + 1e-6) · 8 with the
// mean, minimum and maximum over the tokens and features of that layer —
// then flattened to (1, n, D·K) with feature d of layer k at d·K + k. On the
// host in F32; the result is on dev.
func LTX2TextStates(states []*tensor.Tensor, dev device.Device) (*tensor.Tensor, error) {
	K := len(states)
	if K == 0 {
		return nil, fmt.Errorf("ltx2: no hidden states")
	}
	n, D := states[0].Dim(1), states[0].Dim(2)
	vals := make([][]float32, K)
	for k, s := range states {
		c, err := ops.Cast(s, dtype.F32)
		if err != nil {
			return nil, err
		}
		if c, err = c.To(device.CPU()); err != nil {
			return nil, err
		}
		if c, err = c.Contiguous(); err != nil {
			return nil, err
		}
		vals[k] = tensor.MustSlice[float32](c)
		if len(vals[k]) != n*D {
			return nil, fmt.Errorf("ltx2: hidden state %d has %d values, want %d", k, len(vals[k]), n*D)
		}
	}
	out := make([]float32, n*D*K)
	count := float32(float64(n*D) + 1e-6)
	for k, v := range vals {
		var sum float64
		lo, hi := float32(math.Inf(1)), float32(math.Inf(-1))
		for _, x := range v {
			sum += float64(x)
			lo, hi = min(lo, x), max(hi, x)
		}
		mean := float32(sum) / count
		rng := float32(hi-lo) + 1e-6
		for i, x := range v {
			out[i*K+k] = float32(float32(x-mean)/rng) * 8
		}
	}
	return tensor.New(out, []int{1, n, D * K}, dev)
}

// LTX2TextStatesRMS is LTX-2.3's text feature (per_modality_projections):
// the n prompt tokens' hidden states stacked as LTX2TextStates stacks them,
// each token's features of each layer divided by their RMS (eps 1e-6)
// rather than normalised over the prompt. On the host in F32.
func LTX2TextStatesRMS(states []*tensor.Tensor, dev device.Device) (*tensor.Tensor, error) {
	K := len(states)
	if K == 0 {
		return nil, fmt.Errorf("ltx2: no hidden states")
	}
	n, D := states[0].Dim(1), states[0].Dim(2)
	out := make([]float32, n*D*K)
	for k, s := range states {
		c, err := ops.Cast(s, dtype.F32)
		if err != nil {
			return nil, err
		}
		if c, err = c.To(device.CPU()); err != nil {
			return nil, err
		}
		if c, err = c.Contiguous(); err != nil {
			return nil, err
		}
		v := tensor.MustSlice[float32](c)
		if len(v) != n*D {
			return nil, fmt.Errorf("ltx2: hidden state %d has %d values, want %d", k, len(v), n*D)
		}
		for t := range n {
			row := v[t*D : (t+1)*D]
			var ss float32
			for _, x := range row {
				ss += x * x
			}
			r := float32(1 / math.Sqrt(float64(ss/float32(D)+1e-6)))
			for d, x := range row {
				out[(t*D+d)*K+k] = x * r
			}
		}
	}
	return tensor.New(out, []int{1, n, D * K}, dev)
}

// LTX2ConnectorsConfig is diffusers' LTX2TextConnectors config (LTX-2, and
// LTX-2.3's per-modality projections and gated attention).
type LTX2ConnectorsConfig struct {
	CaptionChannels  int     `json:"caption_channels"`
	TextProjInFactor int     `json:"text_proj_in_factor"`
	VideoHeads       int     `json:"video_connector_num_attention_heads"`
	VideoHeadDim     int     `json:"video_connector_attention_head_dim"`
	VideoLayers      int     `json:"video_connector_num_layers"`
	VideoRegisters   *int    `json:"video_connector_num_learnable_registers"`
	VideoGated       bool    `json:"video_gated_attn"`
	AudioHeads       int     `json:"audio_connector_num_attention_heads"`
	AudioHeadDim     int     `json:"audio_connector_attention_head_dim"`
	AudioLayers      int     `json:"audio_connector_num_layers"`
	AudioRegisters   *int    `json:"audio_connector_num_learnable_registers"`
	AudioGated       bool    `json:"audio_gated_attn"`
	RopeBaseSeqLen   int     `json:"connector_rope_base_seq_len"`
	RopeTheta        float64 `json:"rope_theta"`
	CausalTemporal   bool    `json:"causal_temporal_positioning"`
	RopeType         string  `json:"rope_type"`
	PerModality      bool    `json:"per_modality_projections"`
	VideoHiddenDim   int     `json:"video_hidden_dim"`
	AudioHiddenDim   int     `json:"audio_hidden_dim"`
	ProjBias         bool    `json:"proj_bias"`
}

type ltx2ConnBlock struct {
	Attn     ltx2Attn
	FF1, FF2 *nn.Linear
}

// ltx2Connector is LTX2ConnectorTransformer1d: padding replaced by learned
// registers, pre-norm self-attention (1-D split RoPE) + MLP blocks, an
// output RMSNorm.
type ltx2Connector struct {
	Registers *tensor.Tensor // (R, D)
	Blocks    []*ltx2ConnBlock
	heads     int
	ones      *tensor.Tensor
	rope      [2]*tensor.Tensor
	ropeLen   int
}

// LTX2Connectors is LTX2TextConnectors: the stacked text states projected
// to caption_channels, then a video and an audio connector. With
// per_modality_projections (LTX-2.3) each connector has its own projection
// to its width (video_hidden_dim, audio_hidden_dim).
type LTX2Connectors struct {
	Cfg                    LTX2ConnectorsConfig
	ProjIn                 *nn.Linear
	VideoProjIn, AudioProj *nn.Linear // per-modality projections
	Video, Audio           *ltx2Connector
}

// TextStates is the connectors' input feature for the prompt's hidden
// states: LTX2TextStatesRMS with per-modality projections, else
// LTX2TextStates.
func (c *LTX2Connectors) TextStates(states []*tensor.Tensor, dev device.Device) (*tensor.Tensor, error) {
	if c.Cfg.PerModality {
		return LTX2TextStatesRMS(states, dev)
	}
	return LTX2TextStates(states, dev)
}

// LoadLTX2Connectors loads a connectors folder (config.json + safetensors).
func LoadLTX2Connectors(dir string, dev device.Device) (*LTX2Connectors, error) {
	cfg := LTX2ConnectorsConfig{CaptionChannels: 3840, TextProjInFactor: 49, VideoHeads: 30, VideoHeadDim: 128,
		VideoLayers: 2, AudioHeads: 30, AudioHeadDim: 128, AudioLayers: 2, RopeBaseSeqLen: 4096, RopeTheta: 10000,
		RopeType: "interleaved", VideoHiddenDim: 4096, AudioHiddenDim: 2048}
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, err
	}
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return nil, fmt.Errorf("ltx2 connectors config: %w", err)
	}
	vw, aw := cfg.CaptionChannels, cfg.CaptionChannels
	if cfg.PerModality {
		vw, aw = cfg.VideoHiddenDim, cfg.AudioHiddenDim
	}
	switch {
	case cfg.RopeType != "split" || cfg.CausalTemporal:
		return nil, fmt.Errorf("ltx2 connectors: rope_type %q / causal positions not supported", cfg.RopeType)
	case cfg.VideoRegisters == nil || cfg.AudioRegisters == nil:
		return nil, fmt.Errorf("ltx2 connectors: connectors without learnable registers (a masked text sequence) are not supported")
	case cfg.VideoHeads*cfg.VideoHeadDim != vw || cfg.AudioHeads*cfg.AudioHeadDim != aw:
		return nil, fmt.Errorf("ltx2 connectors: connector widths %d / %d, want %d / %d", cfg.VideoHeads*cfg.VideoHeadDim,
			cfg.AudioHeads*cfg.AudioHeadDim, vw, aw)
	}
	hf, err := loadCheckpointTensors(dir)
	if err != nil {
		return nil, err
	}
	wdt, mixed := nn.WeightStorage(cfg.CaptionChannels)
	ld := &ltx2Loader{hf: hf, dev: dev, wdt: wdt, mixed: mixed}
	b := newLTX2Builder(1e-6, dev)
	Din := cfg.CaptionChannels * cfg.TextProjInFactor
	c := &LTX2Connectors{Cfg: cfg}
	if cfg.PerModality {
		c.VideoProjIn, c.AudioProj = b.lin(Din, vw, cfg.ProjBias), b.lin(Din, aw, cfg.ProjBias)
	} else {
		c.ProjIn = b.lin(Din, cfg.CaptionChannels, cfg.ProjBias)
	}
	conn := func(prefix string, D, heads, headDim, layers, regs int, gated bool) *ltx2Connector {
		k := &ltx2Connector{Registers: b.vec(regs, D), heads: heads}
		for range layers {
			k.Blocks = append(k.Blocks, &ltx2ConnBlock{Attn: b.gatedAttn(gated, D, D, heads, headDim, true, true),
				FF1: b.lin(D, 4*D, true), FF2: b.lin(4*D, D, true)})
		}
		if b.err != nil {
			return nil
		}
		ld.vec(k.Registers, prefix+".learnable_registers")
		for i, blk := range k.Blocks {
			p := fmt.Sprintf("%s.transformer_blocks.%d.", prefix, i)
			ld.linear(blk.Attn.Q, p+"attn1.to_q")
			ld.linear(blk.Attn.K, p+"attn1.to_k")
			ld.linear(blk.Attn.V, p+"attn1.to_v")
			ld.linear(blk.Attn.Out, p+"attn1.to_out.0")
			ld.norm(blk.Attn.NormQ, p+"attn1.norm_q")
			ld.norm(blk.Attn.NormK, p+"attn1.norm_k")
			if blk.Attn.Gate != nil {
				ld.linear(blk.Attn.Gate, p+"attn1.to_gate_logits")
			}
			ld.linear(blk.FF1, p+"ff.net.0.proj")
			ld.linear(blk.FF2, p+"ff.net.2")
		}
		k.ones, ld.err = tensor.Ones(dtype.F32, []int{D}, dev)
		return k
	}
	if cfg.PerModality {
		ld.linear(c.VideoProjIn, "video_text_proj_in")
		ld.linear(c.AudioProj, "audio_text_proj_in")
	} else {
		ld.linear(c.ProjIn, "text_proj_in")
	}
	c.Video = conn("video_connector", vw, cfg.VideoHeads, cfg.VideoHeadDim, cfg.VideoLayers, *cfg.VideoRegisters, cfg.VideoGated)
	c.Audio = conn("audio_connector", aw, cfg.AudioHeads, cfg.AudioHeadDim, cfg.AudioLayers, *cfg.AudioRegisters, cfg.AudioGated)
	if b.err != nil {
		return nil, b.err
	}
	if ld.err != nil {
		return nil, fmt.Errorf("ltx2 connectors: %w", ld.err)
	}
	return c, nil
}

// forward runs the connector on x (1, n, D) front-aligned valid tokens,
// filled to L with the registers (position p takes register p mod R).
func (k *ltx2Connector) forward(x *tensor.Tensor, L int, theta float64, baseLen int) (*tensor.Tensor, error) {
	n, D := x.Dim(1), x.Dim(2)
	R := k.Registers.Dim(0)
	if L%R != 0 {
		return nil, fmt.Errorf("ltx2 connector: sequence length %d is not a multiple of the %d registers", L, R)
	}
	if n > L {
		return nil, fmt.Errorf("ltx2 connector: %d tokens > %d", n, L)
	}
	dev := x.Device()
	h := x
	if n < L {
		parts := []*tensor.Tensor{x}
		for p := n; p < L; {
			r := p % R
			cnt := min(R-r, L-p)
			reg, err := narrowContig(k.Registers, 0, r, cnt)
			if err != nil {
				return nil, err
			}
			if reg, err = reg.Reshape(1, cnt, D); err != nil {
				return nil, err
			}
			parts = append(parts, reg)
			p += cnt
		}
		var err error
		if h, err = ops.Concat(parts, 1); err != nil {
			return nil, err
		}
	}
	if k.rope[0] == nil || k.ropeLen != L || !k.rope[0].Device().SameAs(dev) {
		grid := make([]float32, L)
		for i := range grid {
			grid[i] = float32(i) / float32(baseLen)
		}
		c, s, err := LTX2SplitRoPE(grid, 1, L, D, k.heads, theta, dev)
		if err != nil {
			return nil, err
		}
		k.rope, k.ropeLen = [2]*tensor.Tensor{c, s}, L
	}
	for _, b := range k.Blocks {
		nh, err := ops.RMSNorm(h, k.ones, 1e-6)
		if err != nil {
			return nil, err
		}
		a, err := b.Attn.forward(nh, nil, k.rope, [2]*tensor.Tensor{})
		if err != nil {
			return nil, err
		}
		if h, err = ops.Add(h, a); err != nil {
			return nil, err
		}
		if nh, err = ops.RMSNorm(h, k.ones, 1e-6); err != nil {
			return nil, err
		}
		f, err := mlp(b.FF1, b.FF2, nh)
		if err != nil {
			return nil, err
		}
		if h, err = ops.Add(h, f); err != nil {
			return nil, err
		}
	}
	return ops.RMSNorm(h, k.ones, 1e-6)
}

// Forward maps one prompt's text states (1, n, D·K) (TextStates) to the
// video and audio connectors' states (1, L, Dv), (1, L, Da) for a text
// sequence of L (the pipeline's max_sequence_length): every position
// attends (the registers replace the padding), so the transformer needs no
// mask.
func (c *LTX2Connectors) Forward(states *tensor.Tensor, L int) (*tensor.Tensor, *tensor.Tensor, error) {
	if states.Rank() != 3 || states.Dim(0) != 1 || states.Dim(2) != c.Cfg.CaptionChannels*c.Cfg.TextProjInFactor {
		return nil, nil, fmt.Errorf("ltx2 connectors: states %v, want (1, n, %d)", states.Shape(), c.Cfg.CaptionChannels*c.Cfg.TextProjInFactor)
	}
	var xv, xa *tensor.Tensor
	var err error
	if c.Cfg.PerModality { // scaled by sqrt(width / caption_channels), then projected
		proj := func(l *nn.Linear, w int) (*tensor.Tensor, error) {
			s, err := ops.Affine(states, math.Sqrt(float64(w)/float64(c.Cfg.CaptionChannels)), 0)
			if err != nil {
				return nil, err
			}
			return l.Forward(s)
		}
		if xv, err = proj(c.VideoProjIn, c.Cfg.VideoHiddenDim); err != nil {
			return nil, nil, err
		}
		if xa, err = proj(c.AudioProj, c.Cfg.AudioHiddenDim); err != nil {
			return nil, nil, err
		}
	} else {
		if xv, err = c.ProjIn.Forward(states); err != nil {
			return nil, nil, err
		}
		xa = xv
	}
	v, err := c.Video.forward(xv, L, c.Cfg.RopeTheta, c.Cfg.RopeBaseSeqLen)
	if err != nil {
		return nil, nil, fmt.Errorf("video connector: %w", err)
	}
	a, err := c.Audio.forward(xa, L, c.Cfg.RopeTheta, c.Cfg.RopeBaseSeqLen)
	if err != nil {
		return nil, nil, fmt.Errorf("audio connector: %w", err)
	}
	return v, a, nil
}
