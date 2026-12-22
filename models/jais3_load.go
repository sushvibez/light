package models

import (
	"encoding/json"
	"fmt"
	"os"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/hub"
)

// k2HorizonHFConfig holds the config.json fields of a K2-Horizon checkpoint
// (model_type "k2_horizon": Jais 3 from Inception / MBZUAI and IFM's
// K2-Horizon) beyond the Llama ones fetchLlamaConfig reads.
type k2HorizonHFConfig struct {
	HiddenAct          string  `json:"hidden_act"`
	HeadDim            int     `json:"head_dim"`
	HiddenSize         int     `json:"hidden_size"`
	NumHiddenLayers    int     `json:"num_hidden_layers"`
	LayernormNumGroups int     `json:"layernorm_num_groups"`
	QueryKeyNorm       *bool   `json:"query_key_norm"`
	RopeHeadDim        *int    `json:"rope_head_dim"`
	AttentionGateFunc  *string `json:"attention_gate_func"`
	NumExperts         int     `json:"num_experts"`
	MoVANumExperts     int     `json:"mova_num_experts"`
	MLPOnlyLayers      []int   `json:"mlp_only_layers"`
	UseSlidingWindow   bool    `json:"use_sliding_window"`
}

// fetchK2HorizonConfig maps a dense K2-Horizon config onto LlamaConfig.
// The dense models (Jais-3-0.9B / 3.7B / 7B / 32B) are a Llama decoder
// (GQA, SwiGLU, untied head) whose three RMSNorms per layer and final norm
// normalise layernorm_num_groups equal slices of the hidden state on their
// own (1 for 0.9B, 2 for 3.7B, 4 for 7B and 32B). The 0.9B rotates with
// YaRN (factor 16 over 8192 positions), the rest with plain RoPE θ 1e7.
//
// Not supported yet, and refused here: the MoE models (Jais-3-MoVA-36B-A4B
// with mixture-of-value-attention and a softplus attention gate,
// Jais-3-375B-A23B with partial RoPE over 64 of 128 dims), and the
// grouped Q/K norm (query_key_norm) no released Jais 3 uses.
func fetchK2HorizonConfig(repo string) (LlamaConfig, error) {
	path, err := hub.Download(repo, "main", "config.json")
	if err != nil {
		return LlamaConfig{}, err
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return LlamaConfig{}, err
	}
	var hf k2HorizonHFConfig
	if err := json.Unmarshal(raw, &hf); err != nil {
		return LlamaConfig{}, fmt.Errorf("k2_horizon config: %w", err)
	}
	if a := hf.HiddenAct; a != "" && a != "silu" {
		return LlamaConfig{}, fmt.Errorf("k2_horizon: hidden_act %q not supported (silu)", a)
	}
	if hf.QueryKeyNorm == nil || *hf.QueryKeyNorm { // the config class defaults it to true
		return LlamaConfig{}, fmt.Errorf("k2_horizon: query_key_norm (per-head Q/K norm over the whole projection) not supported yet")
	}
	if hf.AttentionGateFunc != nil && *hf.AttentionGateFunc != "" {
		return LlamaConfig{}, fmt.Errorf("k2_horizon: attention_gate_func %q (the MoVA models) not supported yet", *hf.AttentionGateFunc)
	}
	headDim := hf.HeadDim
	if headDim == 0 {
		headDim = 128 // K2HorizonConfig's default
	}
	if hf.RopeHeadDim != nil && *hf.RopeHeadDim != headDim {
		return LlamaConfig{}, fmt.Errorf("k2_horizon: rope_head_dim %d of head_dim %d (partial RoPE, Jais-3-375B) not supported yet", *hf.RopeHeadDim, headDim)
	}
	if hf.UseSlidingWindow {
		return LlamaConfig{}, fmt.Errorf("k2_horizon: sliding-window attention not supported")
	}
	if hf.NumExperts > 0 || hf.MoVANumExperts > 0 {
		dense := map[int]bool{}
		for _, l := range hf.MLPOnlyLayers {
			dense[l] = true
		}
		for i := range hf.NumHiddenLayers {
			if !dense[i] {
				return LlamaConfig{}, fmt.Errorf("k2_horizon: %d routed experts (Jais-3-MoVA-36B-A4B, Jais-3-375B-A23B) not supported yet; dense checkpoints only", hf.NumExperts)
			}
		}
	}
	cfg, err := fetchLlamaConfig(repo)
	if err != nil {
		return LlamaConfig{}, err
	}
	cfg.HeadDim = headDim
	cfg.NumExperts, cfg.NumExpertsPerTok, cfg.MoEIntermediateSize, cfg.MLPOnlyLayers = 0, 0, 0, nil
	cfg.QKNorm = false
	g := hf.LayernormNumGroups
	if g == 0 {
		g = 1
	}
	if hf.HiddenSize%g != 0 {
		return LlamaConfig{}, fmt.Errorf("k2_horizon: layernorm_num_groups %d does not divide hidden_size %d", g, hf.HiddenSize)
	}
	cfg.NormGroups = g
	return cfg, nil
}

// LoadJais3FromHF loads a dense K2-Horizon checkpoint (model_type
// "k2_horizon": inception42/Jais-3-0.9B, -3.7B, -7B, -32B and their -Uno
// variants, or IFM's K2-Horizon) as a *Llama with grouped RMSNorms. The
// tensor names are the Llama ones (model.layers.N.input_layernorm,
// self_attn.{q,k,v,o}_proj, post_attention_layernorm, mlp.{gate,up,down}_proj).
func LoadJais3FromHF(repo string, dev device.Device, weightDT dtype.DType) (*Llama, error) {
	cfg, err := fetchK2HorizonConfig(repo)
	if err != nil {
		return nil, err
	}
	cfg.WeightDType = weightDT
	cfg.SkipInit = true
	hf, err := loadSafetensorsAuto(repo)
	if err != nil {
		return nil, fmt.Errorf("LoadJais3FromHF: %w", err)
	}
	m, err := NewLlama(cfg, dev)
	if err != nil {
		return nil, err
	}
	if err := mapHFToLlama(m, hf); err != nil {
		return nil, fmt.Errorf("LoadJais3FromHF: %w", err)
	}
	return m, nil
}
