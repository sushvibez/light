package models

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// Inkling2Config is Inkling-2-Mini's text_config, with transformers'
// defaults (Inkling2LoopTextConfig) and the release's key names
// (intermediate_size, sconv_kernel_size, model_max_length, loop_config).
type Inkling2Config struct {
	VocabSize, Unpadded, HiddenSize, NumLayers int
	Heads, KVHeads, HeadDim                    int
	SWAHeads, SWAKVHeads, SWAHeadDim           int
	DRel, RelExtent, Window, ConvK, BlockSize  int
	LogFloor                                   int
	LogAlpha, RMSNormEps, QKClip, RelClip      float64
	LayerTypes                                 []string // "hybrid" (global) or "hybrid_sliding"
	Experts, TopK, Inter                       int
	GateSoftcap, UpSoftcap, RouteScale         float64
	LogitSoftcap                               float64
	LoopStart, LoopEnd, LoopPasses, LoopRank   int
	MaxPos, EOS                                int
}

func parseInkling2Config(raw []byte) (Inkling2Config, error) {
	var top struct {
		Text json.RawMessage `json:"text_config"`
		EOS  *int            `json:"eos_token_id"`
	}
	if err := json.Unmarshal(raw, &top); err != nil {
		return Inkling2Config{}, err
	}
	src := raw
	if len(top.Text) > 0 {
		src = top.Text
	}
	c := struct {
		Vocab      *int     `json:"vocab_size"`
		Unpadded   *int     `json:"unpadded_vocab_size"`
		Hidden     *int     `json:"hidden_size"`
		Layers     *int     `json:"num_hidden_layers"`
		Heads      *int     `json:"num_attention_heads"`
		KV         *int     `json:"num_key_value_heads"`
		HD         *int     `json:"head_dim"`
		SWAHeads   *int     `json:"swa_num_attention_heads"`
		SWAKV      *int     `json:"swa_num_key_value_heads"`
		SWAHD      *int     `json:"swa_head_dim"`
		DRel       *int     `json:"d_rel"`
		RelExtent  *int     `json:"rel_extent"`
		Window     *int     `json:"sliding_window_size"`
		Window2    *int     `json:"sliding_window"`
		ConvK      *int     `json:"sconv_kernel_size"`
		ConvK2     *int     `json:"conv_kernel_size"`
		Block      *int     `json:"n_layers_per_attn_res_block"`
		LogFloor   *int     `json:"log_scaling_n_floor"`
		LogAlpha   *float64 `json:"log_scaling_alpha"`
		Eps        *float64 `json:"rms_norm_eps"`
		QKClip     *float64 `json:"qk_l2_clip_threshold"`
		RelClip    *float64 `json:"rel_l2_clip_threshold"`
		Types      []string `json:"layer_types"`
		Local      []int    `json:"local_layer_ids"`
		Experts    *int     `json:"n_routed_experts"`
		Experts2   *int     `json:"num_local_experts"`
		TopK       *int     `json:"num_experts_per_tok"`
		Inter      *int     `json:"intermediate_size"`
		Inter2     *int     `json:"moe_intermediate_size"`
		GateCap    *float64 `json:"mlp_gate_softcap"`
		UpCap      *float64 `json:"mlp_up_softcap"`
		Route      *float64 `json:"route_scale"`
		Route2     *float64 `json:"routed_scaling_factor"`
		LogitCap   *float64 `json:"final_logit_softcapping"`
		MaxLen     *int     `json:"model_max_length"`
		MaxPos     *int     `json:"max_position_embeddings"`
		Scoring    *string  `json:"scoring_func"`
		Shared     *int     `json:"n_shared_experts"`
		GateBias   *bool    `json:"use_gate_bias"`
		NoGamma    *bool    `json:"use_value_norm_no_gamma"`
		NormValues *bool    `json:"attn_res_normalize_values"`
		QBias      *bool    `json:"q_bias"`
		OBias      *bool    `json:"o_bias"`
		EOS        *int     `json:"eos_token_id"`
		LoopStart  *int     `json:"loop_layer_index_start"`
		LoopEnd    *int     `json:"loop_layer_index_end"`
		Passes     *int     `json:"loop_num_passes"`
		Rank       *int     `json:"loop_gate_rank"`
		Loop       *struct {
			Start   *int  `json:"core_start"`
			End     *int  `json:"core_end"`
			Passes  *int  `json:"num_passes"`
			Rank    *int  `json:"gate_rank"`
			VarLoop *bool `json:"is_varloop"`
		} `json:"loop_config"`
	}{}
	if err := json.Unmarshal(src, &c); err != nil {
		return Inkling2Config{}, fmt.Errorf("inkling2 config: %w", err)
	}
	i := func(ps ...*int) func(int) int {
		return func(d int) int {
			for _, p := range ps {
				if p != nil {
					return *p
				}
			}
			return d
		}
	}
	f := func(ps ...*float64) func(float64) float64 {
		return func(d float64) float64 {
			for _, p := range ps {
				if p != nil {
					return *p
				}
			}
			return d
		}
	}
	cfg := Inkling2Config{
		VocabSize: i(c.Vocab)(201024), Unpadded: i(c.Unpadded)(200058), HiddenSize: i(c.Hidden)(2304),
		NumLayers: i(c.Layers)(24), Heads: i(c.Heads)(24), KVHeads: i(c.KV)(8), HeadDim: i(c.HD)(128),
		SWAHeads: i(c.SWAHeads)(24), SWAKVHeads: i(c.SWAKV)(8), SWAHeadDim: i(c.SWAHD)(128),
		DRel: i(c.DRel)(16), RelExtent: i(c.RelExtent)(1024), Window: i(c.Window, c.Window2)(1024),
		ConvK: i(c.ConvK, c.ConvK2)(4), BlockSize: i(c.Block)(6), LogFloor: i(c.LogFloor)(8192),
		LogAlpha: f(c.LogAlpha)(0.1), RMSNormEps: f(c.Eps)(1e-6), QKClip: f(c.QKClip)(22.627416997969522),
		RelClip: f(c.RelClip)(8), Experts: i(c.Experts, c.Experts2)(128), TopK: i(c.TopK)(8),
		Inter: i(c.Inter, c.Inter2)(1152), GateSoftcap: f(c.GateCap)(4), UpSoftcap: f(c.UpCap)(25),
		RouteScale: f(c.Route, c.Route2)(8), LogitSoftcap: f(c.LogitCap)(30),
		LoopStart: i(c.LoopStart)(6), LoopEnd: i(c.LoopEnd)(18), LoopPasses: i(c.Passes)(3), LoopRank: i(c.Rank)(64),
		MaxPos: i(c.MaxLen, c.MaxPos)(1048576), EOS: i(c.EOS, top.EOS)(200006),
	}
	if l := c.Loop; l != nil {
		cfg.LoopStart, cfg.LoopEnd = i(l.Start)(cfg.LoopStart), i(l.End)(cfg.LoopEnd)
		cfg.LoopPasses, cfg.LoopRank = i(l.Passes)(cfg.LoopPasses), i(l.Rank)(cfg.LoopRank)
		if l.VarLoop != nil && *l.VarLoop {
			return cfg, fmt.Errorf("inkling2: loop_config.is_varloop is not supported")
		}
	}
	cfg.LayerTypes = c.Types
	if cfg.LayerTypes == nil { // transformers' rule: every sixth layer is global
		for l := range cfg.NumLayers {
			t := "hybrid_sliding"
			if (l+1)%6 == 0 {
				t = "hybrid"
			}
			cfg.LayerTypes = append(cfg.LayerTypes, t)
		}
	}
	if len(cfg.LayerTypes) != cfg.NumLayers {
		return cfg, fmt.Errorf("inkling2: %d layer_types for %d layers", len(cfg.LayerTypes), cfg.NumLayers)
	}
	for l, t := range cfg.LayerTypes {
		if t != "hybrid" && t != "hybrid_sliding" {
			return cfg, fmt.Errorf("inkling2: layer %d type %q", l, t)
		}
		if c.Local != nil && slices.Contains(c.Local, l) != (t == "hybrid_sliding") {
			return cfg, fmt.Errorf("inkling2: local_layer_ids %v disagree with the layer types %v", c.Local, cfg.LayerTypes)
		}
	}
	switch {
	case c.Scoring != nil && *c.Scoring != "sigmoid":
		return cfg, fmt.Errorf("inkling2: scoring_func %q (sigmoid is supported)", *c.Scoring)
	case c.Shared != nil && *c.Shared != 0:
		return cfg, fmt.Errorf("inkling2: %d shared experts are not supported", *c.Shared)
	case c.GateBias != nil && !*c.GateBias, c.NoGamma != nil && !*c.NoGamma, c.NormValues != nil && !*c.NormValues:
		return cfg, fmt.Errorf("inkling2: use_gate_bias, use_value_norm_no_gamma and attn_res_normalize_values must be true")
	case c.QBias != nil && *c.QBias, c.OBias != nil && *c.OBias:
		return cfg, fmt.Errorf("inkling2: q_bias / o_bias are not supported")
	case cfg.LoopPasses < 1 || cfg.LoopStart <= 0 || cfg.LoopStart%cfg.BlockSize != 0 || cfg.LoopEnd%cfg.BlockSize != 0 ||
		cfg.LoopEnd <= cfg.LoopStart || cfg.LoopEnd > cfg.NumLayers:
		return cfg, fmt.Errorf("inkling2: loop layers %d..%d (%d passes) with attention-residual blocks of %d", cfg.LoopStart, cfg.LoopEnd, cfg.LoopPasses, cfg.BlockSize)
	case cfg.Heads%cfg.KVHeads != 0 || cfg.SWAHeads%cfg.SWAKVHeads != 0 || cfg.Unpadded > cfg.VocabSize || cfg.TopK > cfg.Experts:
		return cfg, fmt.Errorf("inkling2: heads %d / %d, sliding %d / %d, vocab %d of %d, top-%d of %d experts",
			cfg.Heads, cfg.KVHeads, cfg.SWAHeads, cfg.SWAKVHeads, cfg.Unpadded, cfg.VocabSize, cfg.TopK, cfg.Experts)
	}
	return cfg, nil
}

// LoadInkling2 loads Inkling-2-Mini's language model from a folder with
// config.json and the release's safetensors (model.llm.*; mtp.safetensors
// and the vision tower are not read) onto dev at F32. Routed experts stay
// as stored: NVFP4 (U8 codes, F8E4M3 scales per 16, a per-expert amax over
// outer_scale_denominator) as ops.NVFP4Weight stacks, MXFP8 (F8E4M3, one
// E8M0 scale per 32 values) as block-scaled FP8 matrices, BF16 / F32 as a
// dense stack; their interleaved gate / up rows are split.
func LoadInkling2(dir string, dev device.Device) (*Inkling2, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, err
	}
	cfg, err := parseInkling2Config(raw)
	if err != nil {
		return nil, err
	}
	all, _ := filepath.Glob(filepath.Join(dir, "*.safetensors"))
	var paths []string
	for _, p := range all {
		if !strings.HasPrefix(filepath.Base(p), "mtp") {
			paths = append(paths, p)
		}
	}
	hf, _, err := safetensors.LoadFiles(paths, device.CPU())
	if err != nil {
		return nil, err
	}
	const pre = "model.llm."
	if _, ok := hf[pre+"embed.weight"]; !ok {
		return nil, fmt.Errorf("inkling2: %s has no %sembed.weight", dir, pre)
	}
	l := &idolLoader{hf: hf, dev: dev}
	m := &Inkling2{Cfg: cfg, ones: map[int]*tensor.Tensor{}, dev: dev}
	D := cfg.HiddenSize
	m.Embed = l.param(pre + "embed.weight")
	m.EmbedNorm = l.param(pre + "embed_norm.weight")
	m.NormW = l.param(pre + "norm.weight")
	query := func(name string, rows int) *tensor.Tensor {
		t := l.param(name)
		if l.err == nil && t.NumElements() != rows*D {
			l.err = fmt.Errorf("%s: shape %v, want %d x %d", name, t.Shape(), rows, D)
		}
		if l.err != nil {
			return nil
		}
		var r *tensor.Tensor
		r, l.err = t.Reshape(rows, D)
		return r
	}
	m.FinalQ = query(pre+"attn_res.output_query", 1)
	if u := hf[pre+"unembed.weight"]; u != nil && u.Rank() == 2 && u.Dim(0) >= cfg.Unpadded {
		if hf["lm_head.weight"], err = u.Narrow(0, 0, cfg.Unpadded); err != nil {
			return nil, err
		}
		if hf["lm_head.weight"], err = hf["lm_head.weight"].Contiguous(); err != nil {
			return nil, err
		}
	}
	m.LMHead = l.linear("lm_head")
	nLoop := cfg.LoopEnd - cfg.LoopStart
	if q, kv := l.host(pre+"middle_cycle_cross_pass_queries"), l.host(pre+"middle_cycle_cross_pass_kv_queries"); l.err == nil {
		if len(q) != 2*nLoop*D || len(kv) != 2*nLoop*D {
			return nil, fmt.Errorf("inkling2: message queries hold %d / %d values, want %d", len(q), len(kv), 2*nLoop*D)
		}
		// Per loop layer: [query, mlp] rows and [key, value] rows, merged
		// into query, key, value, mlp (transformers' MergeMessageQueries).
		mq := make([]float32, 0, 4*nLoop*D)
		for j := range nLoop {
			mq = append(mq, q[(2*j)*D:(2*j+1)*D]...)
			mq = append(mq, kv[(2*j)*D:(2*j+2)*D]...)
			mq = append(mq, q[(2*j+1)*D:(2*j+2)*D]...)
		}
		if m.MsgQ, err = tensor.New(mq, []int{nLoop, 4, D}, dev); err != nil {
			return nil, err
		}
	}
	alias := func(from, to string) {
		if t, ok := hf[from]; ok {
			hf[to] = t
		}
	}
	for li := range cfg.NumLayers {
		p := fmt.Sprintf("%slayers.%d.", pre, li)
		a := p + "attn."
		ly := &ink2Layer{ID: li, Sliding: cfg.LayerTypes[li] == "hybrid_sliding",
			Loop: li >= cfg.LoopStart && li < cfg.LoopEnd, Boundary: li%cfg.BlockSize == 0}
		if ly.Sliding {
			ly.H, ly.KV, ly.HD, ly.Extent = cfg.SWAHeads, cfg.SWAKVHeads, cfg.SWAHeadDim, cfg.Window
			ly.InNorm = l.param(p + "attn_norm.weight")
		} else {
			ly.H, ly.KV, ly.HD, ly.Extent = cfg.Heads, cfg.KVHeads, cfg.HeadDim, cfg.RelExtent
			ly.QNorm, ly.KNorm, ly.VNorm = l.param(p+"q_input_norm.weight"), l.param(p+"k_input_norm.weight"), l.param(p+"v_input_norm.weight")
		}
		if li > 0 {
			nq := 1
			if !ly.Sliding {
				nq = 3
			}
			ly.AttnQ = query(fmt.Sprintf("%sattn_res.attn_queries.%d", pre, li-1), nq)
		}
		ly.MLPQ = query(fmt.Sprintf("%sattn_res.mlp_queries.%d", pre, li), 1)
		ly.PostNorm = l.param(p + "mlp_norm.weight")
		ly.Q, ly.K, ly.V, ly.O = l.linear(a+"wq_du"), l.linear(a+"wk_dv"), l.linear(a+"wv_dv"), l.linear(a+"wo_ud")
		ly.Gate, ly.Rel, ly.Sk = l.linear(a+"gate_attn"), l.linear(a+"wr_du"), l.linear(a+"attn_sink_proj")
		ly.QScale, ly.RelScale = l.param(a+"q_l2_clip.scale"), l.param(a+"rel_l2_clip.scale")
		ly.RelProj = l.param(a + "rel_logits_proj.proj")
		if l.err == nil && (ly.RelProj.Dim(0) != cfg.DRel || ly.RelProj.Dim(1) != ly.Extent) {
			return nil, fmt.Errorf("inkling2 layer %d: rel_logits_proj %v, want (%d, %d)", li, ly.RelProj.Shape(), cfg.DRel, ly.Extent)
		}
		if ly.Sliding {
			ly.KTaps, ly.VTaps = ink2Taps(l, a+"k_sconv.weight", cfg.ConvK), ink2Taps(l, a+"v_sconv.weight", cfg.ConvK)
		} else {
			ly.KTaps, ly.VTaps = ink2Static(l, a+"k_sconv.static_w", cfg.ConvK), ink2Static(l, a+"v_sconv.static_w", cfg.ConvK)
			alias(a+"k_sconv.weight_proj", a+"k_dyn.weight")
			alias(a+"v_sconv.weight_proj", a+"v_dyn.weight")
			ly.KDyn, ly.VDyn = l.linear(a+"k_dyn"), l.linear(a+"v_dyn")
		}
		ly.AttnTaps, ly.MLPTaps = ink2Taps(l, p+"attn_sconv.weight", cfg.ConvK), ink2Taps(l, p+"mlp_sconv.weight", cfg.ConvK)
		ly.RouterW, ly.RouterBias = l.param(p+"mlp.gate.weight"), l.host(p+"mlp.gate.bias")
		if ly.Loop {
			for k, n := range []string{"attn", "k", "v", "mlp"} {
				c := p + "controllers." + n + "."
				for _, w := range []string{"down", "forget", "gain"} {
					alias(c+w+"_weight", c+w+".weight")
				}
				ly.Msg[k] = &ink2MsgGate{Down: l.linear(c + "down"), Forget: l.linear(c + "forget"), Gain: l.linear(c + "gain")}
			}
		}
		if l.err != nil {
			return nil, fmt.Errorf("inkling2 layer %d: %w", li, l.err)
		}
		if ly.Experts, err = loadInk2Experts(hf, p+"mlp.experts.", cfg, dev); err != nil {
			return nil, fmt.Errorf("inkling2 layer %d: %w", li, err)
		}
		m.Layers = append(m.Layers, ly)
	}
	if l.err != nil {
		return nil, fmt.Errorf("inkling2: %w", l.err)
	}
	return m, nil
}

// ink2Taps reads a depthwise conv1d weight (C, 1, K) as its K tap vectors
// (C,): tap j weighs the input K−1−j steps back.
func ink2Taps(l *idolLoader, name string, K int) []*tensor.Tensor {
	w := l.host(name)
	if l.err != nil {
		return nil
	}
	if len(w)%K != 0 {
		l.err = fmt.Errorf("%s: %d values for kernel %d", name, len(w), K)
		return nil
	}
	C := len(w) / K
	taps := make([]*tensor.Tensor, K)
	for j := range K {
		v := make([]float32, C)
		for c := range C {
			v[c] = w[c*K+j]
		}
		if taps[j], l.err = tensor.New(v, []int{C}, l.dev); l.err != nil {
			return nil
		}
	}
	return taps
}

// ink2Static reads a dynamic convolution's static_w (K, C): row lag weighs
// the input lag steps back.
func ink2Static(l *idolLoader, name string, K int) []*tensor.Tensor {
	w := l.host(name)
	if l.err != nil {
		return nil
	}
	if len(w)%K != 0 {
		l.err = fmt.Errorf("%s: %d values for kernel %d", name, len(w), K)
		return nil
	}
	C := len(w) / K
	taps := make([]*tensor.Tensor, K)
	for lag := range K {
		if taps[lag], l.err = tensor.New(append([]float32(nil), w[lag*C:(lag+1)*C]...), []int{C}, l.dev); l.err != nil {
			return nil
		}
	}
	return taps
}

// ink2Deinterleave reorders rows (E, R, rowBytes) from gate/up pairs (row
// 2i gate i, row 2i+1 up i) to the gate rows over the up rows.
func ink2Deinterleave(b []byte, E, R, rowBytes int) []byte {
	out := make([]byte, len(b))
	I := R / 2
	for e := range E {
		for r := range R {
			src := 2*(r%I) + r/I
			copy(out[(e*R+r)*rowBytes:(e*R+r+1)*rowBytes], b[(e*R+src)*rowBytes:(e*R+src+1)*rowBytes])
		}
	}
	return out
}

// loadInk2Experts reads a layer's w13_weight (gate / up, interleaved rows)
// and w2_weight in whichever storage the checkpoint has.
func loadInk2Experts(hf map[string]*tensor.Tensor, p string, cfg Inkling2Config, dev device.Device) (ink2Experts, error) {
	var ex ink2Experts
	gu, dn := hf[p+"w13_weight"], hf[p+"w2_weight"]
	E, I, D := cfg.Experts, cfg.Inter, cfg.HiddenSize
	if gu == nil || dn == nil || gu.Rank() != 3 || dn.Rank() != 3 || gu.Dim(0) != E || dn.Dim(0) != E || gu.Dim(1) != 2*I || dn.Dim(1) != D {
		return ex, fmt.Errorf("%sw13_weight %v / w2_weight %v, want (%d, %d, ·) / (%d, %d, ·)", p, shapeOrNil(gu), shapeOrNil(dn), E, 2*I, E, D)
	}
	switch gu.DType() {
	case dtype.U8: // NVFP4
		w13, err := ink2NVFP4(hf, p+"w13_weight", true)
		if err != nil {
			return ex, err
		}
		w2, err := ink2NVFP4(hf, p+"w2_weight", false)
		if err != nil {
			return ex, err
		}
		if _, _, k := w13.Dims(); k != D {
			return ex, fmt.Errorf("%sw13_weight: %d columns, want %d", p, k, D)
		}
		if _, _, k := w2.Dims(); k != I {
			return ex, fmt.Errorf("%sw2_weight: %d columns, want %d", p, k, I)
		}
		if w13, err = placeNVFP4(w13, dev); err != nil {
			return ex, err
		}
		if w2, err = placeNVFP4(w2, dev); err != nil {
			return ex, err
		}
		ex.FP4GU, ex.FP4D = &w13, &w2
	case dtype.F8E4M3: // MXFP8
		var err error
		if ex.F8GU, err = ink2MXFP8(hf, p+"w13_weight", true, dev); err != nil {
			return ex, err
		}
		if ex.F8D, err = ink2MXFP8(hf, p+"w2_weight", false, dev); err != nil {
			return ex, err
		}
		if ex.F8GU[0].W.Dim(1) != D || ex.F8D[0].W.Dim(1) != I {
			return ex, fmt.Errorf("%s: MXFP8 experts %v / %v for hidden %d, intermediate %d", p, ex.F8GU[0].W.Shape(), ex.F8D[0].W.Shape(), D, I)
		}
	default: // unquantized
		g, err := ops.Cast(gu, dtype.F32)
		if err != nil {
			return ex, err
		}
		if g, err = g.Contiguous(); err != nil {
			return ex, err
		}
		gb := ink2Deinterleave(hostBytes(g), E, 2*I, 4*g.Dim(2))
		if g, err = tensor.FromBytes(gb, dtype.F32, g.Shape().Dims(), device.CPU()); err != nil {
			return ex, err
		}
		d, err := ops.Cast(dn, dtype.F32)
		if err != nil {
			return ex, err
		}
		if g.Dim(2) != D || d.Dim(2) != I {
			return ex, fmt.Errorf("%s: experts %v / %v for hidden %d, intermediate %d", p, g.Shape(), d.Shape(), D, I)
		}
		if ex.GU, err = g.To(dev); err != nil {
			return ex, err
		}
		if ex.D, err = d.To(dev); err != nil {
			return ex, err
		}
	}
	for _, s := range []string{"w13_weight", "w2_weight"} {
		for _, x := range []string{"", "_scale", "_amax", "_outer_scale_denominator"} {
			delete(hf, p+s+x)
		}
	}
	return ex, nil
}

// ink2NVFP4 is name's NVFP4 stack (U8 codes (E, R, C/2), F8E4M3 scales
// (E, R, C/16), F32 amax (E,), F32 outer_scale_denominator): each row's
// global scale is amax[e] / denominator, as transformers' dequantization
// forms it.
func ink2NVFP4(hf map[string]*tensor.Tensor, name string, interleaved bool) (ops.NVFP4Weight, error) {
	var w ops.NVFP4Weight
	c, s, am, den := hf[name], hf[name+"_scale"], hf[name+"_amax"], hf[name+"_outer_scale_denominator"]
	if c == nil || s == nil || am == nil || den == nil || s.DType() != dtype.F8E4M3 || s.Rank() != 3 ||
		s.Dim(0) != c.Dim(0) || s.Dim(1) != c.Dim(1) || s.Dim(2)*16 != 2*c.Dim(2) || am.NumElements() != c.Dim(0) {
		return w, fmt.Errorf("%s: want NVFP4 codes U8 (E, R, C/2), scales F8E4M3 (E, R, C/16), amax (E,) and a denominator; got %v %v, scale %v %v, amax %v",
			name, dtypeOf(c), shapeOrNil(c), dtypeOf(s), shapeOrNil(s), shapeOrNil(am))
	}
	E, R, C := c.Dim(0), c.Dim(1), 2*c.Dim(2)
	dv, err := scalarF32(den)
	if err != nil {
		return w, fmt.Errorf("%s_outer_scale_denominator: %w", name, err)
	}
	amf, err := ops.Cast(am, dtype.F32)
	if err == nil {
		amf, err = amf.Contiguous()
	}
	if err != nil {
		return w, err
	}
	av := tensor.MustSlice[float32](amf)
	cb, sb := hostBytes(c), hostBytes(s)
	if interleaved {
		cb, sb = ink2Deinterleave(cb, E, R, C/2), ink2Deinterleave(sb, E, R, C/16)
	} else {
		cb, sb = append([]byte(nil), cb...), append([]byte(nil), sb...)
	}
	// The copies above read c's and s's bytes, which may be a file mapping.
	runtime.KeepAlive(c)
	runtime.KeepAlive(s)
	g := make([]float32, E*R)
	for e := range E {
		for r := range R {
			g[e*R+r] = av[e] / dv
		}
	}
	if w.Codes, err = tensor.FromBytes(cb, dtype.U8, []int{E, R, C / 2}, device.CPU()); err != nil {
		return w, err
	}
	if w.Scales, err = tensor.FromBytes(sb, dtype.F8E4M3, []int{E, R, C / 16}, device.CPU()); err != nil {
		return w, err
	}
	if w.Global, err = tensor.New(g, []int{E, R}, device.CPU()); err != nil {
		return w, err
	}
	return w, w.Validate()
}

// ink2MXFP8 is name's MXFP8 experts (F8E4M3 (E, R, C), E8M0 scales U8
// (E, R, C/32)) as one block-scaled FP8 matrix per expert, blocks 1 x 32.
func ink2MXFP8(hf map[string]*tensor.Tensor, name string, interleaved bool, dev device.Device) ([]ops.F8Weight, error) {
	v, s := hf[name], hf[name+"_scale"]
	if s == nil || s.DType() != dtype.U8 || s.Rank() != 3 || s.Dim(0) != v.Dim(0) || s.Dim(1) != v.Dim(1) || s.Dim(2)*32 != v.Dim(2) {
		return nil, fmt.Errorf("%s: want MXFP8 values F8E4M3 (E, R, C) and E8M0 scales U8 (E, R, C/32), got scale %v %v", name, dtypeOf(s), shapeOrNil(s))
	}
	E, R, C := v.Dim(0), v.Dim(1), v.Dim(2)
	vb, sb := hostBytes(v), hostBytes(s)
	if interleaved {
		vb, sb = ink2Deinterleave(vb, E, R, C), ink2Deinterleave(sb, E, R, C/32)
	}
	out := make([]ops.F8Weight, E)
	for e := range E {
		wt, err := tensor.FromBytes(append([]byte(nil), vb[e*R*C:(e+1)*R*C]...), dtype.F8E4M3, []int{R, C}, device.CPU())
		if err != nil {
			return nil, err
		}
		sc := make([]float32, R*C/32)
		for i := range sc {
			sc[i] = e8m0ToF32(sb[e*R*C/32+i])
			if math.IsNaN(float64(sc[i])) {
				return nil, fmt.Errorf("%s: expert %d has a NaN scale", name, e)
			}
		}
		st, err := tensor.New(sc, []int{R, C / 32}, dev)
		if err != nil {
			return nil, err
		}
		if wt, err = wt.To(dev); err != nil {
			return nil, err
		}
		out[e] = ops.F8Weight{W: wt, Scale: st, BlockR: 1, BlockC: 32}
	}
	// vb / sb may be v's and s's mapped bytes, read through the loop.
	runtime.KeepAlive(v)
	runtime.KeepAlive(s)
	return out, nil
}

// LoadInkling2ChatFromHF loads Inkling-2-Mini (inkling2_loop) as a CausalLM
// for the engine; the decode state is Inkling2Cache.
func LoadInkling2ChatFromHF(repo string, dev device.Device) (CausalLM, error) {
	dir, err := snapshotDir(repo)
	if err != nil {
		return nil, err
	}
	m, err := LoadInkling2(dir, dev)
	if err != nil {
		return nil, err
	}
	_, params, err := statefulMeta(dir)
	if err != nil {
		return nil, err
	}
	return &Inkling2LM{statefulLM: &statefulLM[*Inkling2Cache]{fwd: m.ForwardWithCache, newCache: m.NewCache,
		layers: len(m.Layers), vocab: m.Cfg.Unpadded, maxCtx: m.Cfg.MaxPos, params: params}, Model: m, Dir: dir}, nil
}

// Inkling2LM is the engine's Inkling-2 language model: a CausalLM over a
// KVCache, plus the image path and the snapshot folder the vision tower
// loads from.
type Inkling2LM struct {
	*statefulLM[*Inkling2Cache]
	Model *Inkling2
	Dir   string
}

// ForwardWithImages is ForwardWithCache with image features in place of
// the imageToken embeddings (Inkling2.ForwardWithImages).
func (l *Inkling2LM) ForwardWithImages(tokens *tensor.Tensor, kv *KVCache, feats *tensor.Tensor, imageToken int) (*tensor.Tensor, error) {
	s := *l.statefulLM
	s.fwd = func(t *tensor.Tensor, c *Inkling2Cache) (*tensor.Tensor, error) {
		return l.Model.ForwardWithImages(t, c, feats, imageToken)
	}
	return s.ForwardWithCache(tokens, kv)
}
