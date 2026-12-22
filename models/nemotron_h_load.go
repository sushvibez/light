package models

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"strconv"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// nemotronHHFConfig is a nemotron_h config.json: the Hub's own layout
// (hybrid_override_pattern) or transformers 5's (layer_types).
type nemotronHHFConfig struct {
	VocabSize        int             `json:"vocab_size"`
	HiddenSize       int             `json:"hidden_size"`
	IntermediateSize json.RawMessage `json:"intermediate_size"` // a number, or a list with one
	Pattern          string          `json:"hybrid_override_pattern"`
	LayerTypes       []string        `json:"layer_types"`
	BlockTypes       []string        `json:"layers_block_type"`
	NumHiddenLayers  int             `json:"num_hidden_layers"`

	NumHeads      int  `json:"num_attention_heads"`
	NumKVHeads    int  `json:"num_key_value_heads"`
	HeadDim       int  `json:"head_dim"`
	AttnHeadDim   int  `json:"attention_head_dim"`
	AttentionBias bool `json:"attention_bias"`

	MambaHeads    int    `json:"mamba_num_heads"`
	MambaHeadDim  int    `json:"mamba_head_dim"`
	Groups        int    `json:"n_groups"`
	State         int    `json:"ssm_state_size"`
	ConvKernel    int    `json:"conv_kernel"`
	UseConvBias   *bool  `json:"use_conv_bias"`
	UseBias       bool   `json:"use_bias"`
	MambaProjBias bool   `json:"mamba_proj_bias"`
	MambaAct      string `json:"mamba_hidden_act"`

	MLPBias     bool    `json:"mlp_bias"`
	MLPAct      string  `json:"mlp_hidden_act"`
	Eps         float64 `json:"layer_norm_epsilon"`
	MaxPosition int     `json:"max_position_embeddings"`
	TieEmbed    bool    `json:"tie_word_embeddings"`
}

// parseNemotronHConfig maps a config.json, and says what is not supported.
func parseNemotronHConfig(raw []byte) (NemotronHConfig, error) {
	var none NemotronHConfig
	hf := nemotronHHFConfig{HeadDim: 128, MambaHeadDim: 64, Groups: 8, State: 128, ConvKernel: 4, Eps: 1e-5, MaxPosition: 4096, MLPAct: "relu2", MambaAct: "silu"}
	if err := json.Unmarshal(raw, &hf); err != nil {
		return none, fmt.Errorf("nemotron_h config: %w", err)
	}
	types := hf.LayerTypes
	if len(types) == 0 {
		types = hf.BlockTypes
	}
	if len(types) == 0 {
		for _, c := range hf.Pattern {
			types = append(types, string(c))
		}
	}
	layers := make([]NemotronHLayer, len(types))
	moe := 0
	for i, t := range types {
		switch t {
		case "M", "mamba", "linear_attention":
			layers[i] = NemotronHMamba
		case "-", "mlp":
			layers[i] = NemotronHMLP
		case "*", "attention", "full_attention":
			layers[i] = NemotronHAttention
		case "E", "moe":
			moe++
		default:
			return none, fmt.Errorf("nemotron_h: layer %d is of unknown type %q", i, t)
		}
	}
	if moe > 0 {
		return none, fmt.Errorf("nemotron_h: %d of %d layers are mixture-of-experts layers, which Light does not run yet; the dense models (Nemotron 3 Nano 4B, Nemotron Nano 9B v2) work", moe, len(layers))
	}
	if len(layers) == 0 || (hf.NumHiddenLayers > 0 && hf.NumHiddenLayers != len(layers)) {
		return none, fmt.Errorf("nemotron_h: %d layer types for %d layers", len(layers), hf.NumHiddenLayers)
	}
	var inter int
	if err := json.Unmarshal(hf.IntermediateSize, &inter); err != nil {
		var list []int
		if json.Unmarshal(hf.IntermediateSize, &list) != nil || len(list) != 1 {
			return none, fmt.Errorf("nemotron_h: intermediate_size %s not supported", hf.IntermediateSize)
		}
		inter = list[0]
	}
	switch {
	case hf.AttentionBias || hf.UseBias || hf.MambaProjBias || hf.MLPBias:
		return none, fmt.Errorf("nemotron_h: projections with biases are not supported")
	case hf.UseConvBias != nil && !*hf.UseConvBias:
		return none, fmt.Errorf("nemotron_h: a convolution without bias is not supported")
	case hf.MLPAct != "relu2" || hf.MambaAct != "silu":
		return none, fmt.Errorf("nemotron_h: activations %q / %q not supported (relu2 / silu are)", hf.MLPAct, hf.MambaAct)
	case hf.TieEmbed:
		return none, fmt.Errorf("nemotron_h: a tied LM head is not supported")
	}
	if hf.AttnHeadDim > 0 {
		hf.HeadDim = hf.AttnHeadDim
	}
	if hf.NumKVHeads == 0 {
		hf.NumKVHeads = hf.NumHeads
	}
	return NemotronHConfig{
		VocabSize: hf.VocabSize, HiddenSize: hf.HiddenSize, IntermediateSize: inter, Layers: layers,
		NumHeads: hf.NumHeads, NumKVHeads: hf.NumKVHeads, HeadDim: hf.HeadDim,
		Mamba:      ops.Mamba2{Heads: hf.MambaHeads, HeadDim: hf.MambaHeadDim, Groups: hf.Groups, State: hf.State},
		ConvKernel: hf.ConvKernel, NormEps: hf.Eps, MaxPosition: hf.MaxPosition,
	}, nil
}

func fetchNemotronHConfig(repo string) (NemotronHConfig, error) {
	path, err := hub.Download(repo, "main", "config.json")
	if err != nil {
		return NemotronHConfig{}, err
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return NemotronHConfig{}, err
	}
	return parseNemotronHConfig(raw)
}

// CheckHFConfig reports a checkpoint that its config.json already rules out,
// so that a load need not fetch tens of gigabytes to find out. A repo whose
// config.json cannot be read is left to the loader.
func CheckHFConfig(repo string) error {
	if mt, err := HFModelType(repo); err != nil || mt != "nemotron_h" {
		return nil
	}
	_, err := fetchNemotronHConfig(repo)
	return err
}

// LoadNemotronHFromHF loads a dense NemotronHForCausalLM checkpoint (Hub repo
// or local directory), e.g. nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16. weightDT is
// dtype.F32 or dtype.BF16, for the activations and the matmul weights; the
// Mamba-2 parameters between the projections are F32.
func LoadNemotronHFromHF(repo string, dev device.Device, weightDT dtype.DType) (*NemotronH, error) {
	cfg, err := fetchNemotronHConfig(repo)
	if err != nil {
		return nil, err
	}
	cfg.WeightDType, cfg.lazyWeights = weightDT, true
	hf, err := loadSafetensorsAuto(repo)
	if err != nil {
		return nil, fmt.Errorf("LoadNemotronHFromHF: %w", err)
	}
	m, err := NewNemotronH(cfg, dev)
	if err != nil {
		return nil, err
	}
	prefix := "backbone."
	if _, ok := hf[prefix+"embeddings.weight"]; !ok {
		prefix = "model." // as transformers 5 names the modules
	}
	act := m.Cfg.activationDType()
	// take casts a tensor to dt on the host and moves it to dev.
	take := func(name string, dt dtype.DType, dims ...int) (*tensor.Tensor, error) {
		src, ok := hf[name]
		if !ok {
			return nil, fmt.Errorf("LoadNemotronHFromHF: missing tensor %q", name)
		}
		delete(hf, name)
		if src.DType() != dt {
			if src, err = ops.Cast(src, dt); err != nil {
				return nil, fmt.Errorf("%s: %w", name, err)
			}
		}
		if src.NumElements() != tensorSize(dims) || src.Dim(0) != dims[0] {
			return nil, fmt.Errorf("%s: shape %v, want %v", name, src.Shape(), dims)
		}
		if src.Rank() != len(dims) { // conv1d.weight (C, 1, K)
			if src, err = src.Reshape(dims...); err != nil {
				return nil, fmt.Errorf("%s: %w", name, err)
			}
		}
		return src.To(dev)
	}
	emb, err := take(prefix+"embeddings.weight", nn.WeightStorageDType(act, cfg.HiddenSize), cfg.VocabSize, cfg.HiddenSize)
	if err != nil {
		return nil, err
	}
	if m.TokenEmb, err = nn.NewEmbeddingFromWeight(emb); err != nil {
		return nil, err
	}
	m.TokenEmb.WidenF32 = emb.DType() != act
	linear := func(l *nn.Linear, name string) error {
		w, err := take(name, nn.WeightStorageDType(act, l.InFeatures()), l.OutFeatures(), l.InFeatures())
		if err != nil {
			return err
		}
		return l.SetWeight(w)
	}
	if m.FinalNorm.Weight, err = take(prefix+"norm_f.weight", act, cfg.HiddenSize); err != nil {
		return nil, err
	}
	if err := linear(m.LMHead, "lm_head.weight"); err != nil {
		return nil, err
	}
	for i, b := range m.Blocks {
		p := prefix + "layers." + strconv.Itoa(i) + "."
		if b.Norm.Weight, err = take(p+"norm.weight", act, cfg.HiddenSize); err != nil {
			return nil, err
		}
		p += "mixer."
		for _, l := range []struct {
			l    *nn.Linear
			name string
		}{{b.InProj, "in_proj"}, {b.OutProj, "out_proj"}, {b.QProj, "q_proj"}, {b.KProj, "k_proj"}, {b.VProj, "v_proj"},
			{b.OProj, "o_proj"}, {b.Up, "up_proj"}, {b.Down, "down_proj"}} {
			if l.l != nil {
				if err := linear(l.l, p+l.name+".weight"); err != nil {
					return nil, err
				}
			}
		}
		if b.kind != NemotronHMamba {
			continue
		}
		M := cfg.Mamba
		for _, x := range []struct {
			t    **tensor.Tensor
			name string
			dims []int
		}{{&b.ConvW, "conv1d.weight", []int{M.ConvDim(), cfg.ConvKernel}}, {&b.ConvB, "conv1d.bias", []int{M.ConvDim()}},
			{&b.DtBias, "dt_bias", []int{M.Heads}}, {&b.D, "D", []int{M.Heads}}, {&b.NormW, "norm.weight", []int{M.Inner()}}} {
			if *x.t, err = take(p+x.name, dtype.F32, x.dims...); err != nil {
				return nil, err
			}
		}
		aLog, ok := hf[p+"A_log"]
		if !ok || aLog.NumElements() != M.Heads {
			return nil, fmt.Errorf("LoadNemotronHFromHF: no %sA_log of %d values", p, M.Heads)
		}
		if aLog, err = ops.Cast(aLog, dtype.F32); err != nil {
			return nil, err
		}
		neg := make([]float32, M.Heads)
		for j, a := range tensor.MustSlice[float32](aLog) {
			neg[j] = float32(-math.Exp(float64(a)))
		}
		if b.NegA, err = tensor.New(neg, []int{M.Heads}, dev); err != nil {
			return nil, err
		}
	}
	return m, nil
}

func tensorSize(dims []int) int {
	n := 1
	for _, d := range dims {
		n *= d
	}
	return n
}
