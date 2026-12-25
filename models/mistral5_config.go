package models

import (
	"encoding/json"
	"fmt"
	"os"
	"strings"
)

// Mistral5Config is a Mistral 5 (NemoChonk; vLLM's "Mistral Large 5")
// params.json: a hybrid of Gated DeltaProduct linear-attention blocks and
// NoPE multi-query attention blocks (sparse, DSA-style top-k selection by an
// indexer), latent shortcut MoE with packed MXFP4 routed experts, three
// residual streams ("wide residual"), a Pixtral vision tower and a
// sequential MTP head. Only the config and the checkpoint layout are ported:
// the forward pass waits for a runnable reference (the release's own code
// is CUDA-only).
type Mistral5Config struct {
	Hidden     int     `json:"dim"`
	Sublayers  int     `json:"n_layers"` // characters of HybridPattern
	HeadDim    int     `json:"head_dim"`
	DenseFFN   int     `json:"hidden_dim"`
	Heads      int     `json:"n_heads"`
	KVHeads    int     `json:"n_kv_heads"`
	RopeTheta  float64 `json:"rope_theta"`
	NormEps    float64 `json:"norm_eps"`
	Vocab      int     `json:"vocab_size"`
	Tied       bool    `json:"tied_embeddings"`
	MaxPos     int     `json:"max_position_embeddings"`
	Nope       string  `json:"nope"`
	FFNType    string  `json:"ffn_type"`
	ClampScale float64 `json:"squared_relu_tanh_clamp_scale"`
	LogitsF32  bool    `json:"unemb_logits_in_fp32"`
	// HybridPattern has one character per sublayer: M (GDP) or * (attention)
	// opens a block, - (dense FFN) or E (MoE) adds its feed-forward.
	HybridPattern string `json:"hybrid_layer_pattern"`
	Naming        string `json:"layer_naming_convention"`

	DSA *Mistral5DSA `json:"dsa"`
	MoE struct {
		Experts          int     `json:"num_experts"`
		TopK             int     `json:"num_experts_per_tok"`
		Groups           int     `json:"num_expert_groups"`
		GroupsPerTok     int     `json:"num_expert_groups_per_tok"`
		RoutedScale      float64 `json:"routed_scale"`
		ExpertHidden     int     `json:"expert_hidden_dim"`
		Shared           int     `json:"num_shared_experts"`
		Latent           int     `json:"expert_latent_dim"`
		LatentNorm       bool    `json:"expert_latent_rms_norm"`
		ShortcutPos1     bool    `json:"shortcut_moe_pos1"`
		Renorm           string  `json:"renorm_strategy"`
		LoadBalanceBias  bool    `json:"use_load_balancing_bias"`
		RouterBiasSpace  string  `json:"router_bias_space"`
		ExpertsFakeQuant string  `json:"experts_fake_quant"`
		FirstKDense      int     `json:"first_k_dense_replace"`
		RouteEveryN      int     `json:"route_every_n"`
	} `json:"moe"`
	GDP struct {
		QKHeads     int    `json:"n_qk_heads"`
		VHeads      int    `json:"n_v_heads"`
		QKHeadDim   int    `json:"qk_head_dim"`
		VHeadDim    int    `json:"v_head_dim"`
		ConvKernel  int    `json:"conv_kernel_size"`
		OutputGate  string `json:"output_gate"`
		Householder int    `json:"num_householder"`
		Decay       struct {
			Activation string   `json:"activation"`
			LowerBound *float64 `json:"lower_bound"`
		} `json:"decay"`
	} `json:"gdp"`
	Residual struct {
		Wide struct {
			Streams   int `json:"num_residuals"`
			Retention struct {
				MaxForget float64 `json:"max_forget"`
			} `json:"retention"`
		} `json:"wide_residual"`
	} `json:"residual"`
	Vision *struct {
		ImageTokenID      int32   `json:"image_token_id"`
		ImageBreakTokenID int32   `json:"image_break_token_id"`
		ImageEndTokenID   int32   `json:"image_end_token_id"`
		Intermediate      int     `json:"intermediate_size"`
		Layers            int     `json:"num_hidden_layers"`
		Heads             int     `json:"num_attention_heads"`
		Projector         string  `json:"mm_projector_id"`
		SpatialMerge      int     `json:"spatial_merge_size"`
		Hidden            int     `json:"hidden_size"`
		Channels          int     `json:"num_channels"`
		ImageSize         int     `json:"image_size"`
		MaxImageSize      int     `json:"max_image_size"`
		PatchSize         int     `json:"patch_size"`
		RopeTheta         float64 `json:"rope_theta"`
		PreProjectorNorm  bool    `json:"add_pre_mm_projector_layer_norm"`
		AdapterBias       bool    `json:"adapter_bias"`
		GeluTanh          bool    `json:"projector_gelu_tanh_approximate"`
	} `json:"vision_encoder"`
	MTP *struct {
		Layers       int          `json:"n_layers"`
		Depth        int          `json:"depth"`
		NormStrategy string       `json:"norm_strategy"`
		IsMoE        bool         `json:"is_moe"`
		ShortcutMoE  bool         `json:"shortcut_moe"`
		DSA          *Mistral5DSA `json:"dsa"`
	} `json:"mtp"`
	Quantization *struct {
		WeightFormat string `json:"qformat_weight"`
		WeightScheme string `json:"qscheme_weight"`
		BlockOut     int    `json:"block_size_out"`
		BlockIn      int    `json:"block_size_in"`
		UE8M0        bool   `json:"use_ue8m0_for_qscales"`
	} `json:"quantization"`
	Converted struct {
		PackMXFP4RoutedExperts bool `json:"PackMxfp4RoutedExperts"`
	} `json:"converted"`

	// Blocks is the decoder as vLLM builds it, one entry per mixer.
	Blocks []Mistral5Block `json:"-"`
}

// Mistral5DSA is the sparse-attention indexer config.
type Mistral5DSA struct {
	TopK       int     `json:"topk"`
	Heads      int     `json:"n_heads"`
	HeadDim    int     `json:"head_dim"`
	RopeDim    int     `json:"rope_head_dim"`
	NormEps    float64 `json:"norm_eps"`
	FP8Indexer bool    `json:"fp8_indexer"`
	FP8KV      bool    `json:"fp8_kv_cache"`
	Sharing    *string `json:"sharing"` // per sublayer: off, full or shared
}

// Mistral5Block is one decoder block: a mixer and at most one feed-forward.
type Mistral5Block struct {
	Sublayer int    // checkpoint index (layers.<Sublayer>.*) of the mixer; a shortcut MoE's weights sit there too
	FFNSub   int    // checkpoint index of a dense FFN's weights, -1 if none
	Linear   bool   // GDP mixer; else attention
	FFN      string // "none", "dense" or "moe"
	Sparse   bool   // top-k sparse attention
	Indexer  bool   // the block has its own indexer
}

// ReadMistral5Config parses a Mistral 5 params.json.
func ReadMistral5Config(path string) (*Mistral5Config, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	return ParseMistral5Config(raw)
}

// ParseMistral5Config parses params.json and resolves the blocks, refusing
// the variants vLLM's adapter refuses.
func ParseMistral5Config(raw []byte) (*Mistral5Config, error) {
	c := &Mistral5Config{}
	if err := json.Unmarshal(raw, c); err != nil {
		return nil, fmt.Errorf("mistral5: params.json: %w", err)
	}
	if c.HybridPattern == "" {
		return nil, fmt.Errorf("mistral5: no hybrid_layer_pattern")
	}
	for _, chk := range []struct {
		name string
		ok   bool
	}{
		{"layer_naming_convention megatron", c.Naming == "megatron"},
		{"ffn_type squared_relu", c.FFNType == "squared_relu"},
		{"nope nope", c.Nope == "nope"},
		{"moe.shortcut_moe_pos1", c.MoE.ShortcutPos1},
		{"moe.expert_latent_rms_norm", c.MoE.LatentNorm},
		{"gdp n_qk_heads == n_v_heads", c.GDP.QKHeads == c.GDP.VHeads},
		{"gdp output_gate mamba2", c.GDP.OutputGate == "mamba2"},
		{"gdp softplus decay", c.GDP.Decay.Activation == "softplus"},
		{"n_layers == len(hybrid_layer_pattern)", c.Sublayers == len(c.HybridPattern)},
	} {
		if !chk.ok {
			return nil, fmt.Errorf("mistral5: params.json needs %s", chk.name)
		}
	}
	var sharing []string
	if c.DSA != nil && c.DSA.Sharing != nil {
		sharing = strings.Split(*c.DSA.Sharing, ",")
		switch {
		case len(sharing) == len(c.HybridPattern):
		case len(sharing) == 1 || len(c.HybridPattern)%len(sharing) == 0:
			base := sharing
			sharing = nil
			for len(sharing) < len(c.HybridPattern) {
				sharing = append(sharing, base...)
			}
		default:
			return nil, fmt.Errorf("mistral5: dsa.sharing has %d entries for %d sublayers", len(sharing), len(c.HybridPattern))
		}
	}
	for i, ch := range c.HybridPattern {
		switch ch {
		case 'M', '*':
			b := Mistral5Block{Sublayer: i, FFNSub: -1, Linear: ch == 'M', FFN: "none"}
			if !b.Linear && c.DSA != nil && c.DSA.TopK > 0 {
				mode := "full"
				if sharing != nil {
					mode = sharing[i]
				}
				b.Sparse = mode == "full" || mode == "shared"
				b.Indexer = mode == "full"
			}
			c.Blocks = append(c.Blocks, b)
		case '-', 'E':
			n := len(c.Blocks)
			if n == 0 || c.Blocks[n-1].FFN != "none" {
				return nil, fmt.Errorf("mistral5: %q at %d of hybrid_layer_pattern has no mixer before it", ch, i)
			}
			if ch == 'E' {
				c.Blocks[n-1].FFN = "moe"
			} else {
				c.Blocks[n-1].FFN = "dense"
				c.Blocks[n-1].FFNSub = i
			}
		default:
			return nil, fmt.Errorf("mistral5: unexpected %q at %d of hybrid_layer_pattern", ch, i)
		}
	}
	return c, nil
}

// MaxContext is the context length vLLM serves: max_position_embeddings
// (1,048,576 for Nano; the attention is NoPE, so no RoPE scaling applies).
func (c *Mistral5Config) MaxContext() int { return max(c.MaxPos, 128000) }

// TensorNames lists the consolidated checkpoint's tensor names the config
// implies, routed experts folded to "experts.N." (each MoE block has
// MoE.Experts of them).
func (c *Mistral5Config) TensorNames() []string {
	var out []string
	add := func(prefix string, names ...string) {
		for _, n := range names {
			out = append(out, prefix+n)
		}
	}
	fp8 := c.Quantization != nil
	proj := func(prefix string, names ...string) {
		for _, n := range names {
			add(prefix, n+".weight")
			if fp8 {
				add(prefix, n+".qscale_weight")
			}
		}
	}
	conn := func(prefix string) {
		add(prefix, "reader.read_logit", "writer.discount.retention_logit", "writer.write_logit")
	}
	indexer := func(p string) {
		add(p+"attention.indexer.", "k_norm.bias", "k_norm.weight", "q_input_norm.bias", "q_input_norm.weight",
			"weights_proj.weight", "wk.weight")
		proj(p+"attention.indexer.", "wq_b")
	}
	moe := func(p string) {
		add(p, "experts.N.w1.weight", "experts.N.w1.weight_scale", "experts.N.w2.weight", "experts.N.w2.weight_scale",
			"gate.weight", "routed_expert_down_proj.weight", "routed_expert_norm.weight", "routed_expert_up_proj.weight",
			"router_biases", "shortcut_moe_pre_norm.weight")
		proj(p+"shared_experts.", "w1", "w2")
	}
	for _, b := range c.Blocks {
		p := fmt.Sprintf("layers.%d.", b.Sublayer)
		add(p, "attention_norm.weight")
		conn(p + "attention_connection.")
		if b.Linear {
			add(p+"attention.", "decay.A_log", "decay.dt_bias", "k_conv1d.weight", "o_norm.weight", "q_conv1d.weight",
				"v_conv1d.weight", "w_beta.weight", "w_decay.weight", "wk.weight", "wo.weight", "wo_gate.weight",
				"wq.weight", "wv.weight")
		} else {
			proj(p+"attention.", "wq", "wk", "wv", "wo")
			if b.Indexer {
				indexer(p)
			}
		}
		switch b.FFN {
		case "moe":
			add(p, "ffn_norm.weight", "shortcut_moe_reader.read_logit")
			conn(p + "ffn_connection.")
			moe(p)
		case "dense":
			q := fmt.Sprintf("layers.%d.", b.FFNSub)
			add(q, "ffn_norm.weight")
			conn(q + "ffn_connection.")
			proj(q+"ffn.ffn.", "w1", "w2")
		}
	}
	if c.MTP != nil {
		for i := range c.MTP.Layers {
			p := fmt.Sprintf("mtp_layers.%d.", i)
			add(p, "attention_norm.weight", "ffn_norm.weight")
			proj(p+"attention.", "wq", "wk", "wv", "wo")
			if c.MTP.DSA != nil && c.MTP.DSA.TopK > 0 {
				indexer(p)
			}
			if c.MTP.IsMoE {
				moe(p)
			}
		}
		proj("", "mtp_linear")
		add("", "mtp_norm.weight", "mtp_norm_e.weight", "mtp_norm_h.weight")
	}
	add("", "norm.weight", "output.weight", "tok_embeddings.weight", "wide_residual_readout.read_logit")
	if v := c.Vision; v != nil {
		add("", "vision_encoder.ln_pre.weight", "vision_encoder.patch_conv.weight", "vision_language_adapter.w_in.weight",
			"vision_language_adapter.w_out.weight")
		if v.PreProjectorNorm {
			add("", "pre_mm_projector_norm.weight")
		}
		if v.Projector == "patch_merge" {
			add("", "patch_merger.merging_layer.weight")
		}
		for i := range v.Layers {
			add(fmt.Sprintf("vision_encoder.transformer.layers.%d.", i), "attention.wk.weight", "attention.wo.weight",
				"attention.wq.weight", "attention.wv.weight", "attention_norm.weight", "feed_forward.w1.weight",
				"feed_forward.w2.weight", "feed_forward.w3.weight", "ffn_norm.weight")
		}
	}
	return out
}
