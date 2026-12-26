package models

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"strconv"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

func parseDory2Config(raw []byte) (Dory2Config, error) {
	var c struct {
		Vocab        int             `json:"vocab_size"`
		Hidden       int             `json:"hidden_size"`
		Layers       int             `json:"num_hidden_layers"`
		Types        []string        `json:"layer_types"`
		NIn          int             `json:"n_input_layers"`
		NRec         int             `json:"n_recurrent_layers"`
		NOut         int             `json:"n_output_layers"`
		Loops        int             `json:"n_recurrent_loops"`
		KVMode       string          `json:"recurrent_kv_cache_mode"`
		Heads        int             `json:"num_attention_heads"`
		KV           int             `json:"num_key_value_heads"`
		HD           int             `json:"head_dim"`
		Inter        int             `json:"intermediate_size"`
		Act          string          `json:"hidden_act"`
		LVH          int             `json:"linear_num_value_heads"`
		LVD          int             `json:"linear_value_head_dim"`
		LKH          int             `json:"linear_num_key_heads"`
		LKD          int             `json:"linear_key_head_dim"`
		Conv         int             `json:"linear_conv_kernel_dim"`
		M            int             `json:"linear_num_householder"`
		CondHidden   int             `json:"loop_conditioning_hidden_size"`
		CondMax      int             `json:"loop_conditioning_max_loops"`
		Rank         *int            `json:"loop_adapter_rank"`
		Mix          *bool           `json:"loop_input_mixing"`
		Eps          float64         `json:"rms_norm_eps"`
		MaxPos       int             `json:"max_position_embeddings"`
		Tie          bool            `json:"tie_word_embeddings"`
		EOS          json.RawMessage `json:"eos_token_id"`
		PerTensorQnt json.RawMessage `json:"per_tensor_quantization"`
	}
	if err := json.Unmarshal(raw, &c); err != nil {
		return Dory2Config{}, err
	}
	cfg := Dory2Config{VocabSize: c.Vocab, Hidden: c.Hidden, NumLayers: c.Layers, LayerTypes: c.Types,
		NIn: c.NIn, NRec: c.NRec, NOut: c.NOut, NLoops: c.Loops, KVMode: c.KVMode,
		Heads: c.Heads, KVHeads: c.KV, HeadDim: c.HD, Intermediate: c.Inter,
		LinVHeads: c.LVH, LinVDim: c.LVD, LinKHeads: c.LKH, LinKDim: c.LKD, ConvK: c.Conv, Householder: c.M,
		CondHidden: c.CondHidden, CondMaxLoops: c.CondMax, AdapterRank: 256, InputMixing: true,
		Eps: c.Eps, MaxPos: c.MaxPos}
	if c.Rank != nil {
		cfg.AdapterRank = *c.Rank
	}
	if c.Mix != nil {
		cfg.InputMixing = *c.Mix
	}
	if cfg.KVMode == "" {
		cfg.KVMode = "per_loop"
	}
	if cfg.Eps == 0 {
		cfg.Eps = 1e-5
	}
	if cfg.MaxPos == 0 {
		cfg.MaxPos = 262144
	}
	var one int
	if json.Unmarshal(c.EOS, &one) == nil {
		cfg.EOS = []int{one}
	} else {
		_ = json.Unmarshal(c.EOS, &cfg.EOS)
	}
	switch {
	case len(c.PerTensorQnt) > 0 && string(c.PerTensorQnt) != "null":
		return cfg, fmt.Errorf("dory2: per-matrix quantized checkpoints (per_tensor_quantization) are not supported; use the BF16 release")
	case c.Tie:
		return cfg, fmt.Errorf("dory2: tied embeddings are not supported")
	case c.Act != "" && c.Act != "relu2":
		return cfg, fmt.Errorf("dory2: hidden_act %q, want relu2", c.Act)
	case len(cfg.LayerTypes) != cfg.NumLayers || cfg.NIn+cfg.NRec+cfg.NOut != cfg.NumLayers || cfg.NRec < 1:
		return cfg, fmt.Errorf("dory2: %d layer types for %d layers split %d + %d + %d", len(cfg.LayerTypes), cfg.NumLayers, cfg.NIn, cfg.NRec, cfg.NOut)
	case cfg.KVMode != "per_loop" && cfg.KVMode != "last_loop":
		return cfg, fmt.Errorf("dory2: recurrent_kv_cache_mode %q", cfg.KVMode)
	case cfg.Heads%cfg.KVHeads != 0 || cfg.LinVHeads%cfg.LinKHeads != 0 || cfg.Householder < 1 || cfg.CondHidden%2 != 0:
		return cfg, fmt.Errorf("dory2: inconsistent head counts or conditioning size")
	}
	for _, t := range cfg.LayerTypes {
		if t != "linear_attention" && t != "full_attention" && t != "mlp" {
			return cfg, fmt.Errorf("dory2: layer type %q", t)
		}
	}
	return cfg, nil
}

// Dory2LoopsEnv overrides the loop count of a Dory2 loaded for the engine
// (light run); LIGHT_DORY_KV=last_loop / per_loop overrides the KV mode.
const Dory2LoopsEnv = "LIGHT_DORY_LOOPS"

// LoadDory2 reads a Dory2.0 checkpoint folder (config.json, *.safetensors
// in the release's naming). Matmul weights load at F32 (16-bit storage
// when the caller's nn storage scope asks for it).
func LoadDory2(dir string, dev device.Device) (*Dory2, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, err
	}
	cfg, err := parseDory2Config(raw)
	if err != nil {
		return nil, err
	}
	paths, _ := filepath.Glob(filepath.Join(dir, "*.safetensors"))
	if len(paths) == 0 {
		return nil, fmt.Errorf("dory2: no safetensors in %s", dir)
	}
	hf, _, err := safetensors.LoadFiles(paths, device.CPU())
	if err != nil {
		return nil, err
	}
	l := &idolLoader{hf: hf, dev: dev}
	m := &Dory2{Cfg: cfg, Loops: cfg.NLoops, LastLoopKV: cfg.KVMode == "last_loop", dev: dev,
		tables: map[int][]*dory2Cond{}, ones: map[int]*tensor.Tensor{}}
	if m.Loops < 1 {
		m.Loops = 1
	}
	if w := hf["model.embed_tokens.weight"]; w != nil && dory2InPlace(w, dev) {
		if m.Embed, err = nn.NewEmbeddingFromWeight(w); err != nil {
			return nil, err
		}
		m.Embed.WidenF32 = true
		delete(hf, "model.embed_tokens.weight")
	} else {
		if m.Embed, err = nn.NewEmbeddingUninit(cfg.VocabSize, cfg.Hidden, dtype.F32, dev); err != nil {
			return nil, err
		}
		if err := copyExactCast(m.Embed.Weight, hf, "model.embed_tokens.weight"); err != nil {
			return nil, err
		}
	}
	m.LMHead = dory2Linear(l, "lm_head")
	m.NormF = l.param("model.norm_f.weight")
	m.CondIn, m.CondOut = dory2Linear(l, "model.loop_conditioner.mlp.0"), dory2Linear(l, "model.loop_conditioner.mlp.2")
	m.EntryNorm = l.param("model.loop_seam.entry_norm.weight")
	m.EntryGamma, m.EntryBeta = dory2Linear(l, "model.loop_seam.entry_gamma"), dory2Linear(l, "model.loop_seam.entry_beta")
	m.Exit = dory2Linear(l, "model.loop_seam.exit_gate")
	if cfg.InputMixing {
		m.InputMix = dory2Linear(l, "model.loop_seam.input_mix")
	}
	m.StateProj = dory2Linear(l, "model.state_update.proj")
	if a := l.host("model.state_update.base_alpha_raw"); l.err == nil {
		sp := make([]float32, len(a))
		for i, x := range a {
			sp[i] = softplus32(x)
		}
		if m.StateAlpha, err = tensor.New(sp, []int{len(sp)}, dev); err != nil {
			return nil, err
		}
	}
	M, HV, H := cfg.Householder, cfg.LinVHeads, cfg.LinKHeads
	for i, kind := range cfg.LayerTypes {
		p := fmt.Sprintf("model.layers.%d.", i)
		ly := &dory2Layer{Kind: kind, Norm: l.param(p + "norm.weight"), conditioned: i >= cfg.NIn}
		mx := p + "mixer."
		switch kind {
		case "mlp":
			ly.Up, ly.Down = dory2Linear(l, mx+"up_proj"), dory2Linear(l, mx+"down_proj")
		case "full_attention":
			if err := dory2Stack(hf, mx+"qkv_proj.weight", mx+"q_proj.weight", mx+"k_proj.weight", mx+"v_proj.weight"); err != nil {
				return nil, err
			}
			ly.QKV, ly.O = dory2Linear(l, mx+"qkv_proj"), dory2Linear(l, mx+"o_proj")
		default:
			if err := dory2Stack(hf, mx+"in_proj.weight", mx+"z_proj.weight", mx+"v_proj.weight", mx+"k_proj.weight",
				mx+"q_proj.weight", mx+"b_proj.weight", mx+"a_proj.weight"); err != nil {
				return nil, err
			}
			ly.InProj, ly.OutProj = dory2Linear(l, mx+"in_proj"), dory2Linear(l, mx+"out_proj")
			want := (M+1)*HV*cfg.LinVDim + (M+1)*H*cfg.LinKDim + (M+1)*HV
			if l.err == nil && ly.InProj.OutFeatures() != want {
				return nil, fmt.Errorf("dory2 layer %d: GDP projections give %d rows, want %d", i, ly.InProj.OutFeatures(), want)
			}
			cw := l.host(mx + "conv1d.weight")
			C := M*HV*cfg.LinVDim + (M+1)*H*cfg.LinKDim
			if l.err == nil && len(cw) != C*cfg.ConvK {
				return nil, fmt.Errorf("dory2 layer %d: conv1d has %d values, want %d x %d", i, len(cw), C, cfg.ConvK)
			}
			if l.err == nil {
				if ly.ConvW, err = tensor.New(cw, []int{C, cfg.ConvK}, dev); err != nil {
					return nil, err
				}
			}
			ly.DtBias = l.param(mx + "dt_bias")
			if a := l.host(mx + "A_log"); l.err == nil {
				na := make([]float32, len(a))
				for j, x := range a {
					na[j] = -float32(math.Exp(float64(x)))
				}
				if ly.NegA, err = tensor.New(na, []int{len(na)}, dev); err != nil {
					return nil, err
				}
			}
			ly.GNorm = l.param(mx + "norm.weight")
		}
		if ly.conditioned {
			c := p + "loop_conditioning."
			ly.Gamma, ly.Beta, ly.Gate = dory2Linear(l, c+"gamma_head"), dory2Linear(l, c+"beta_head"), dory2Linear(l, c+"gate_head")
			if cfg.AdapterRank > 0 {
				ly.AUp, ly.ADown, ly.AGate = dory2Linear(l, c+"up_proj"), dory2Linear(l, c+"down_proj"), dory2Linear(l, c+"adapter_gate")
			}
		}
		if l.err != nil {
			return nil, fmt.Errorf("dory2 layer %d: %w", i, l.err)
		}
		m.Layers = append(m.Layers, ly)
	}
	if l.err != nil {
		return nil, fmt.Errorf("dory2: %w", l.err)
	}
	// Whatever was copied is dropped now, so the collector's cleanups can
	// unmap a shard none of the model's weights lies in (all of them on
	// CUDA, where the mapping only stages the upload).
	clear(hf)
	runtime.GC()
	return m, nil
}

// dory2InPlace reports whether checkpoint weight w can serve as the model's
// weight where it lies (in the mapped file) instead of being copied: on the
// CPU, already at the 16-bit dtype the weight is stored at (a BF16
// checkpoint under 16-bit storage, light run's CPU default), and readable
// in place. The process then holds the weights once, not the mapping's
// pages beside a heap copy.
func dory2InPlace(w *tensor.Tensor, dev device.Device) bool {
	return device.IsCPU(dev) && w.Rank() == 2 && w.IsContiguous() && !w.Storage().Unaligned() &&
		w.DType() != dtype.F32 && w.DType() == nn.WeightStorageDType(dtype.F32, w.Dim(1))
}

// dory2Linear is l.linear, using the checkpoint's weight in place when
// dory2InPlace allows it.
func dory2Linear(l *idolLoader, name string) *nn.Linear {
	if l.err != nil {
		return nil
	}
	w, ok := l.hf[name+".weight"]
	if _, hasB := l.hf[name+".bias"]; !ok || hasB || !dory2InPlace(w, l.dev) {
		return l.linear(name)
	}
	lin, err := nn.NewLinearPlaceholder(w.Dim(1), w.Dim(0), false, l.dev)
	if err == nil {
		err = lin.SetWeight(w)
	}
	if err != nil {
		l.err = fmt.Errorf("%s: %w", name, err)
		return nil
	}
	delete(l.hf, name+".weight")
	return lin
}

// softplus32 is torch's F.softplus in float32 (threshold 20).
func softplus32(x float32) float32 {
	if x > 20 {
		return x
	}
	return float32(math.Log1p(math.Exp(float64(x))))
}

// dory2Stack concatenates the row blocks of parts into hf[name] on the host
// (at the parts' dtype when they share one, else F32) and drops the parts.
func dory2Stack(hf map[string]*tensor.Tensor, name string, parts ...string) error {
	ts := make([]*tensor.Tensor, len(parts))
	same := true
	for _, p := range parts {
		t, ok := hf[p]
		if !ok {
			return fmt.Errorf("dory2: missing %s", p)
		}
		same = same && t.DType() == hf[parts[0]].DType()
	}
	for i, p := range parts {
		t := hf[p]
		if !same && t.DType() != dtype.F32 {
			var err error
			if t, err = ops.Cast(t, dtype.F32); err != nil {
				return err
			}
		}
		ts[i] = t
	}
	cat, err := ops.Concat(ts, 0)
	if err != nil {
		return fmt.Errorf("dory2: %s: %w", name, err)
	}
	for _, p := range parts {
		delete(hf, p)
	}
	hf[name] = cat
	return nil
}

// LoadDory2ChatFromHF loads Dory2.0 (dory2) as a CausalLM for the engine;
// the decode state is Dory2Cache. LIGHT_DORY_LOOPS sets the loop count
// (default n_recurrent_loops) and LIGHT_DORY_KV the recurrent KV mode.
func LoadDory2ChatFromHF(repo string, dev device.Device) (CausalLM, error) {
	dir, err := snapshotDir(repo)
	if err != nil {
		return nil, err
	}
	m, err := LoadDory2(dir, dev)
	if err != nil {
		return nil, err
	}
	if v := os.Getenv(Dory2LoopsEnv); v != "" {
		n, err := strconv.Atoi(v)
		if err != nil || n < 1 {
			return nil, fmt.Errorf("dory2: %s=%q, want a loop count of at least 1", Dory2LoopsEnv, v)
		}
		m.Loops = n
	}
	switch v := os.Getenv("LIGHT_DORY_KV"); v {
	case "":
	case "per_loop", "last_loop":
		m.LastLoopKV = v == "last_loop"
	default:
		return nil, fmt.Errorf("dory2: LIGHT_DORY_KV=%q, want per_loop or last_loop", v)
	}
	_, params, err := statefulMeta(dir)
	if err != nil {
		return nil, err
	}
	return &statefulLM[*Dory2Cache]{fwd: m.ForwardWithCache, newCache: m.NewCache,
		layers: len(m.Layers), vocab: m.Cfg.VocabSize, maxCtx: m.Cfg.MaxPos, params: params}, nil
}
