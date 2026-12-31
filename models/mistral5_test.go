package models

import (
	"encoding/json"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/testtmp"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// mistral5TinyParams is a Nano-shaped params.json at toy sizes: GDP and
// sparse MQA blocks, dense and latent shortcut MoE feed-forwards, an MXFP8
// trunk, packed MXFP4 experts, and a "shared" sparse block reusing the
// previous indexer's picks (top-4, so short prompts already go sparse).
func mistral5TinyParams() map[string]any {
	return map[string]any{
		"dim": 64, "n_layers": 8, "head_dim": 16, "hidden_dim": 96, "n_heads": 4, "n_kv_heads": 1,
		"rope_theta": 10000.0, "norm_eps": 1e-5, "vocab_size": 300, "tied_embeddings": false,
		"max_position_embeddings": 4096, "nope": "nope", "ffn_type": "squared_relu",
		"squared_relu_tanh_clamp_scale": 2.0, "unemb_logits_in_fp32": true,
		"hybrid_layer_pattern": "M-*EME*E", "layer_naming_convention": "megatron",
		"dsa": map[string]any{"topk": 4, "n_heads": 2, "head_dim": 16, "rope_head_dim": 0, "norm_eps": 1e-6,
			"fp8_indexer": true, "fp8_kv_cache": true, "sharing": "off,off,full,off,off,off,shared,off"},
		"moe": map[string]any{"num_experts": 8, "num_experts_per_tok": 2, "num_expert_groups": 1, "num_expert_groups_per_tok": 1,
			"routed_scale": 2.5, "expert_hidden_dim": 64, "num_shared_experts": 1, "expert_latent_dim": 32,
			"expert_latent_rms_norm": true, "shortcut_moe_pos1": true, "renorm_strategy": "NORMALIZED_SIGMOID",
			"use_load_balancing_bias": true, "router_bias_space": "score", "experts_fake_quant": "mxfp4",
			"first_k_dense_replace": 0, "route_every_n": 1},
		"gdp": map[string]any{"n_qk_heads": 2, "n_v_heads": 2, "qk_head_dim": 16, "v_head_dim": 8, "conv_kernel_size": 4,
			"output_gate": "mamba2", "decay": map[string]any{"activation": "softplus", "lower_bound": nil}, "num_householder": 3},
		"residual": map[string]any{"wide_residual": map[string]any{"num_residuals": 3, "retention": map[string]any{"max_forget": 0.1}}},
		"quantization": map[string]any{"qformat_weight": "fp8_e4m3", "qscheme_weight": "BLOCK", "block_size_out": 1,
			"block_size_in": 32, "use_ue8m0_for_qscales": true},
		"converted": map[string]any{"PackMxfp4RoutedExperts": true},
	}
}

// mistral5TinyCheckpoint writes random weights for every tensor name the
// config implies (TensorNames), shaped as the release's checkpoint.
func mistral5TinyCheckpoint(t *testing.T, dir string) *Mistral5Config {
	t.Helper()
	raw, _ := json.Marshal(mistral5TinyParams())
	cfg, err := ParseMistral5Config(raw)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "params.json"), raw, 0o644); err != nil {
		t.Fatal(err)
	}
	r := rand.New(rand.NewSource(5))
	D, g, mo, ds := cfg.Hidden, cfg.GDP, cfg.MoE, cfg.DSA
	H, M, dk, dv := g.QKHeads, g.Householder, g.QKHeadDim, g.VHeadDim
	shapes := map[string][]int{
		"attention.decay.A_log": {H}, "attention.decay.dt_bias": {H}, "attention.k_conv1d.weight": {H * M * dk, 4},
		"attention.q_conv1d.weight": {H * dk, 4}, "attention.v_conv1d.weight": {H * M * dv, 4}, "attention.o_norm.weight": {H * dv},
		"attention.w_beta.weight": {H * M, D}, "attention.w_decay.weight": {H, D}, "attention.wo_gate.weight": {H * dv, D},
		"attention.indexer.k_norm.bias": {ds.HeadDim}, "attention.indexer.k_norm.weight": {ds.HeadDim},
		"attention.indexer.q_input_norm.bias": {D}, "attention.indexer.q_input_norm.weight": {D},
		"attention.indexer.weights_proj.weight": {ds.Heads, D}, "attention.indexer.wk.weight": {ds.HeadDim, D},
		"attention.indexer.wq_b.weight": {ds.Heads * ds.HeadDim, D},
		"experts.N.w1.weight":           {mo.ExpertHidden, mo.Latent / 2}, "experts.N.w1.weight_scale": {mo.ExpertHidden, mo.Latent / 32},
		"experts.N.w2.weight": {mo.Latent, mo.ExpertHidden / 2}, "experts.N.w2.weight_scale": {mo.Latent, mo.ExpertHidden / 32},
		"gate.weight": {mo.Experts, D}, "routed_expert_down_proj.weight": {mo.Latent, D}, "routed_expert_norm.weight": {mo.Latent},
		"routed_expert_up_proj.weight": {D, mo.Latent}, "router_biases": {mo.Experts},
		"shared_experts.w1.weight": {mo.ExpertHidden, D}, "shared_experts.w2.weight": {D, mo.ExpertHidden},
		"ffn.ffn.w1.weight": {cfg.DenseFFN, D}, "ffn.ffn.w2.weight": {D, cfg.DenseFFN},
		"norm.weight": {D}, "output.weight": {cfg.Vocab, D}, "tok_embeddings.weight": {cfg.Vocab, D},
	}
	tensors := map[string]*tensor.Tensor{}
	layer := regexp.MustCompile(`^layers\.\d+\.`)
	put := func(name string, dt dtype.DType, dims []int, f func() float32) {
		n := 1
		for _, d := range dims {
			n *= d
		}
		v := make([]float32, n)
		for i := range v {
			v[i] = f()
		}
		x, err := tensor.New(v, dims, device.CPU())
		if err == nil && dt != dtype.F32 {
			x, err = ops.Cast(x, dt)
		}
		if err != nil {
			t.Fatal(err)
		}
		tensors[name] = x
	}
	for _, full := range cfg.TensorNames() {
		key := layer.ReplaceAllString(full, "")
		isAttn := !strings.Contains(full, "attention.decay") && regexp.MustCompile(`attention\.w[qkvo]\.weight$`).MatchString(key)
		var dims []int
		switch {
		case strings.HasSuffix(key, "_logit"):
			dims = []int{3}
		case strings.HasSuffix(key, "norm.weight") && dims == nil && shapes[key] == nil:
			dims = []int{D}
		case isAttn:
			// GDP or MQA projections, by the block the sublayer opens.
			sub := full[:len(full)-len(key)]
			linear := false
			for _, b := range cfg.Blocks {
				if "layers."+itoa(b.Sublayer)+"." == sub {
					linear = b.Linear
				}
			}
			proj := key[len("attention.") : len("attention.")+2]
			switch {
			case linear && proj == "wq":
				dims = []int{H * dk, D}
			case linear && proj == "wk":
				dims = []int{H * M * dk, D}
			case linear && proj == "wv":
				dims = []int{H * M * dv, D}
			case linear:
				dims = []int{D, H * dv}
			case proj == "wq":
				dims = []int{cfg.Heads * cfg.HeadDim, D}
			case proj == "wo":
				dims = []int{D, cfg.Heads * cfg.HeadDim}
			default:
				dims = []int{cfg.HeadDim, D}
			}
		case strings.HasSuffix(key, ".qscale_weight"):
			continue // with its weight below
		default:
			dims = shapes[key]
		}
		if dims == nil {
			t.Fatalf("no tiny shape for %s", full)
		}
		switch {
		case strings.Contains(key, "experts.N."):
			for e := range mo.Experts {
				name := strings.Replace(full, "experts.N.", "experts."+itoa(e)+".", 1)
				b := make([]byte, dims[0]*dims[1])
				for i := range b {
					if strings.HasSuffix(key, "_scale") {
						b[i] = byte(127 - 3 + r.Intn(4))
					} else {
						b[i] = byte(r.Intn(256))
					}
				}
				x, err := tensor.FromBytes(b, dtype.U8, dims, device.CPU())
				if err != nil {
					t.Fatal(err)
				}
				tensors[name] = x
			}
		case key == "router_biases":
			put(full, dtype.F32, dims, func() float32 { return float32(r.NormFloat64() * 0.05) })
		case strings.HasSuffix(key, "_logit"):
			put(full, dtype.BF16, dims, func() float32 { return float32(r.NormFloat64()) })
		case strings.Contains(key, "norm") || key == "attention.decay.dt_bias":
			put(full, dtype.BF16, dims, func() float32 { return float32(1 + 0.1*r.NormFloat64()) })
		default:
			put(full, dtype.BF16, dims, func() float32 { return float32(r.NormFloat64() / math.Sqrt(float64(dims[len(dims)-1]))) })
		}
		if _, ok := tensors[strings.TrimSuffix(full, ".weight")+".qscale_weight"]; !ok && strings.HasSuffix(full, ".weight") {
			for _, n := range cfg.TensorNames() {
				if n == strings.TrimSuffix(full, ".weight")+".qscale_weight" {
					put(n, dtype.F32, []int{dims[0], dims[1] / 32}, func() float32 { return float32(math.Ldexp(1, -9+r.Intn(3))) })
				}
			}
		}
	}
	f, err := os.Create(filepath.Join(dir, "consolidated.safetensors"))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if err := safetensors.Write(f, tensors, nil); err != nil {
		t.Fatal(err)
	}
	return cfg
}

func itoa(i int) string {
	b, _ := json.Marshal(i)
	return string(b)
}

func m5Logits(t *testing.T, m *Mistral5, ids []int64, c *Mistral5Cache) []float32 {
	t.Helper()
	tok, err := tensor.New(ids, []int{1, len(ids)}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	y, err := m.ForwardWithCache(tok, c)
	if err != nil {
		t.Fatal(err)
	}
	return tensor.MustSlice[float32](y)
}

// A random-weight checkpoint in the release's layout loads, and decoding
// token by token through Mistral5Cache (GDP conv / recurrent states, MQA
// keys, indexer keys; sparse selection past top-4, a shared sparse block)
// gives the logits of the whole-prompt forward.
func TestMistral5TinyCacheMatchesFull(t *testing.T) {
	dir := testtmp.Dir(t) // the model's weights map the checkpoint
	cfg := mistral5TinyCheckpoint(t, dir)
	m, err := LoadMistral5(dir, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	if len(m.Blocks) != 4 || !m.Blocks[1].Spec.Indexer || !m.Blocks[3].Spec.Sparse || m.Blocks[3].Spec.Indexer {
		t.Fatalf("blocks %+v", cfg.Blocks)
	}
	ids := []int64{1, 36, 120, 7, 299, 45, 45, 3, 200, 17, 4}
	full := m5Logits(t, m, ids, nil)
	V := cfg.Vocab
	c := m.NewCache()
	m5Logits(t, m, ids[:3], c) // a prefill below top-k, then single steps past it
	for i := 3; i < len(ids); i++ {
		step := m5Logits(t, m, ids[i:i+1], c)
		want := full[i*V : (i+1)*V]
		var d, n float64
		for j := range step {
			d = max(d, math.Abs(float64(step[j]-want[j])))
			n = max(n, math.Abs(float64(want[j])))
		}
		if d > 1e-4*max(n, 1) || math.IsNaN(d) {
			t.Fatalf("token %d: cached logits differ by %g (max %g)", i, d, n)
		}
	}
	if c.Pos() != len(ids) {
		t.Fatalf("cache at %d", c.Pos())
	}
}

// The MXFP8 trunk rounding and MXFP4 expert widening against values worked
// by hand.
func TestMistral5Quant(t *testing.T) {
	for _, c := range []struct {
		v    float32
		want byte
	}{{0, 0}, {1, 0x38}, {-1.0625, 0xB8}, {1.1875, 0x3A}, {448, 0x7E}, {1000, 0x7E}, {1.0 / 512, 1}, {0.0146, 0x07}, {0.01560, 0x08}, {240, 0x77}, {232, 0x76}} {
		if got := e4m3RNE(c.v); got != c.want || dtype.Float8(got) != dtype.F8FromF32(min(c.v, 448)) {
			t.Errorf("e4m3(%g) = %#x, want %#x (dtype %#x)", c.v, got, c.want, dtype.F8FromF32(c.v))
		}
	}
	w, _ := tensor.FromBytes([]byte{0x21, 0xF7}, dtype.U8, []int{1, 2}, device.CPU())
	s, _ := tensor.FromBytes([]byte{128}, dtype.U8, []int{1, 1}, device.CPU())
	d, err := mxfp4ToBF16(w, s)
	if err != nil {
		t.Fatal(err)
	}
	f, _ := ops.Cast(d, dtype.F32)
	if got := tensor.MustSlice[float32](f); got[0] != 1 || got[1] != 2 || got[2] != 12 || got[3] != -12 {
		t.Fatalf("mxfp4 %v, want [1 2 12 -12]", got)
	}
}
