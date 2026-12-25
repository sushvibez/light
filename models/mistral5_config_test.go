package models

import (
	"encoding/json"
	"os"
	"slices"
	"strings"
	"testing"
)

// Mistral 5 Nano's params.json parsed by Light against the release's own
// vLLM config code run on it (scripts/verify/ref_mistral5_config.py:
// adapt_config_dict, get_ml5_layer_specs, get_mistral_large_5_mtp_config),
// and the tensor names Light derives against the checkpoint's index.
func TestMistral5ConfigMatchesRelease(t *testing.T) {
	c, err := ReadMistral5Config("testdata/mistral5/params.json")
	if err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile("testdata/mistral5/config_ref.json")
	if err != nil {
		t.Fatal(err)
	}
	var ref struct {
		Text struct {
			Layers        int      `json:"num_hidden_layers"`
			LayerTypes    []string `json:"layer_types"`
			FFNTypes      []string `json:"ffn_layer_types"`
			FirstKDense   int      `json:"first_k_dense_replace"`
			TopKPattern   []string `json:"index_topk_pattern"`
			MaxPos        int      `json:"max_position_embeddings"`
			Streams       int      `json:"num_residual_streams"`
			MaxForget     float64  `json:"wide_residual_max_forget"`
			Latent        int      `json:"moe_latent_size"`
			Scale         float64  `json:"routed_scaling_factor"`
			Scoring       string   `json:"scoring_func"`
			NormTopK      bool     `json:"norm_topk_prob"`
			Householder   int      `json:"linear_num_householder"`
			ClampScale    float64  `json:"activation_tanh_clamp_scale"`
			IndexTopK     int      `json:"index_topk"`
			LinearKeyDim  int      `json:"linear_key_head_dim"`
			LinearValDim  int      `json:"linear_value_head_dim"`
			LinearHeads   int      `json:"linear_num_key_heads"`
			HeadDim       int      `json:"head_dim"`
			KVHeads       int      `json:"num_key_value_heads"`
			Intermediate  int      `json:"intermediate_size"`
			MoEHidden     int      `json:"moe_intermediate_size"`
			RoutedExperts int      `json:"n_routed_experts"`
		} `json:"text"`
		Vision struct {
			Layers int `json:"num_hidden_layers"`
			Hidden int `json:"hidden_size"`
		} `json:"vision"`
		HeadDtype string `json:"head_dtype"`
		MTP       struct {
			Layers   int    `json:"num_hidden_layers"`
			Depth    int    `json:"mtp_depth"`
			Norm     string `json:"mtp_norm_strategy"`
			Shortcut bool   `json:"latent_moe_shortcut"`
		} `json:"mtp"`
		Blocks []struct {
			Mixer   string `json:"mixer"`
			FFN     string `json:"ffn"`
			Sparse  bool   `json:"sparse"`
			Indexer bool   `json:"indexer"`
		} `json:"blocks"`
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	r := ref.Text
	if len(c.Blocks) != r.Layers || len(ref.Blocks) != r.Layers {
		t.Fatalf("%d blocks, release %d (%d specs)", len(c.Blocks), r.Layers, len(ref.Blocks))
	}
	firstMoE := len(c.Blocks)
	for i, b := range c.Blocks {
		mixer := "full_attention"
		if b.Linear {
			mixer = "linear_attention"
		}
		pat := "D"
		if b.Sparse {
			pat = "S"
			if b.Indexer {
				pat = "F"
			}
		}
		s := ref.Blocks[i]
		if mixer != r.LayerTypes[i] || mixer != s.Mixer || b.FFN != r.FFNTypes[i] || b.FFN != s.FFN ||
			b.Sparse != s.Sparse || b.Indexer != s.Indexer || pat != r.TopKPattern[i] {
			t.Errorf("block %d: %+v, release %s %s %+v %s", i, b, r.LayerTypes[i], r.FFNTypes[i], s, r.TopKPattern[i])
		}
		if b.FFN == "moe" && firstMoE == len(c.Blocks) {
			firstMoE = i
		}
	}
	if firstMoE != r.FirstKDense {
		t.Errorf("first MoE block %d, release %d", firstMoE, r.FirstKDense)
	}
	scoring := "softmax"
	if c.MoE.Renorm == "NORMALIZED_SIGMOID" {
		scoring = "sigmoid"
	}
	logits := ""
	if c.LogitsF32 {
		logits = "float32"
	}
	for _, chk := range []struct {
		name      string
		got, want any
	}{
		{"max context", c.MaxContext(), r.MaxPos},
		{"streams", c.Residual.Wide.Streams, r.Streams},
		{"max forget", c.Residual.Wide.Retention.MaxForget, r.MaxForget},
		{"latent", c.MoE.Latent, r.Latent},
		{"routed scale", c.MoE.RoutedScale, r.Scale},
		{"scoring", scoring, r.Scoring},
		{"norm top-k", c.MoE.Renorm == "NORMALIZED_SIGMOID" || c.MoE.Renorm == "WEIGHTS", r.NormTopK},
		{"householder", c.GDP.Householder, r.Householder},
		{"clamp", c.ClampScale, r.ClampScale},
		{"index top-k", c.DSA.TopK, r.IndexTopK},
		{"gdp key dim", c.GDP.QKHeadDim, r.LinearKeyDim},
		{"gdp value dim", c.GDP.VHeadDim, r.LinearValDim},
		{"gdp heads", c.GDP.QKHeads, r.LinearHeads},
		{"head dim", c.HeadDim, r.HeadDim},
		{"kv heads", c.KVHeads, r.KVHeads},
		{"dense ffn", c.DenseFFN, r.Intermediate},
		{"expert hidden", c.MoE.ExpertHidden, r.MoEHidden},
		{"experts", c.MoE.Experts, r.RoutedExperts},
		{"vision layers", c.Vision.Layers, ref.Vision.Layers},
		{"vision hidden", c.Vision.Hidden, ref.Vision.Hidden},
		{"logits dtype", logits, ref.HeadDtype},
		{"mtp layers", c.MTP.Layers, ref.MTP.Layers},
		{"mtp depth", c.MTP.Depth, ref.MTP.Depth},
		{"mtp norm", c.MTP.NormStrategy, ref.MTP.Norm},
		{"mtp shortcut", c.MTP.ShortcutMoE, ref.MTP.Shortcut},
	} {
		if chk.got != chk.want {
			t.Errorf("%s: %v, release %v", chk.name, chk.got, chk.want)
		}
	}

	raw, err = os.ReadFile("testdata/mistral5/names.json")
	if err != nil {
		t.Fatal(err)
	}
	var names struct {
		Count   int            `json:"count"`
		Names   []string       `json:"names"`
		Experts map[string]int `json:"experts"`
	}
	if err := json.Unmarshal(raw, &names); err != nil {
		t.Fatal(err)
	}
	got := c.TensorNames()
	slices.Sort(got)
	if !slices.Equal(got, names.Names) {
		for _, n := range got {
			if _, ok := slices.BinarySearch(names.Names, n); !ok {
				t.Errorf("Light expects %s, not in the checkpoint", n)
			}
		}
		for _, n := range names.Names {
			if _, ok := slices.BinarySearch(got, n); !ok {
				t.Errorf("checkpoint has %s, Light does not expect it", n)
			}
		}
	}
	total := 0
	for _, n := range got {
		if strings.Contains(n, ".experts.N.") {
			total += c.MoE.Experts
		} else {
			total++
		}
	}
	if total != names.Count {
		t.Errorf("%d tensors, checkpoint %d", total, names.Count)
	}
	for p, n := range names.Experts {
		if n != c.MoE.Experts {
			t.Errorf("%s: %d experts", p, n)
		}
	}
}
