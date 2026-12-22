package models

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/pth"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

type falconHFConfig struct {
	ModelType         string  `json:"model_type"`
	VocabSize         int     `json:"vocab_size"`
	HiddenSize        int     `json:"hidden_size"`
	FFNHiddenSize     int     `json:"ffn_hidden_size"`
	NumHiddenLayers   int     `json:"num_hidden_layers"`
	NumAttentionHeads int     `json:"num_attention_heads"`
	NumKVHeads        int     `json:"num_kv_heads"`
	MaxPosition       int     `json:"max_position_embeddings"`
	LayerNormEps      float64 `json:"layer_norm_epsilon"`
	RopeTheta         float64 `json:"rope_theta"`
	Alibi             bool    `json:"alibi"`
	MultiQuery        bool    `json:"multi_query"`
	NewDecoderArch    bool    `json:"new_decoder_architecture"`
	ParallelAttn      bool    `json:"parallel_attn"`
	Bias              bool    `json:"bias"`
	NumLNParallel     int     `json:"num_ln_in_parallel_attn"`
	TieWordEmbed      *bool   `json:"tie_word_embeddings"`
	RopeScaling       any     `json:"rope_scaling"`
}

// falconFile resolves a repo file: a local checkpoint directory (tiny
// random models written by scripts/verify/ref_falcon.py) or the HF hub.
func falconFile(repo, name string) (string, error) {
	if st, err := os.Stat(repo); err == nil && st.IsDir() {
		p := filepath.Join(repo, name)
		if _, err := os.Stat(p); err != nil {
			return "", err
		}
		return p, nil
	}
	return hub.Download(repo, "main", name)
}

func fetchFalconConfig(repo string) (FalconConfig, error) {
	path, err := falconFile(repo, "config.json")
	if err != nil {
		return FalconConfig{}, err
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return FalconConfig{}, err
	}
	var hf falconHFConfig
	if err := json.Unmarshal(raw, &hf); err != nil {
		return FalconConfig{}, fmt.Errorf("fetchFalconConfig: %w", err)
	}
	if hf.ModelType != "falcon" && hf.ModelType != "RefinedWebModel" && hf.ModelType != "RefinedWeb" {
		return FalconConfig{}, fmt.Errorf("fetchFalconConfig: model_type %q not supported (falcon)", hf.ModelType)
	}
	if hf.RopeScaling != nil {
		return FalconConfig{}, fmt.Errorf("fetchFalconConfig: rope_scaling not supported")
	}
	cfg := FalconConfig{
		VocabSize: hf.VocabSize, HiddenSize: hf.HiddenSize, FFNHiddenSize: hf.FFNHiddenSize,
		NumLayers: hf.NumHiddenLayers, NumHeads: hf.NumAttentionHeads, NumKVHeads: hf.NumKVHeads,
		MaxPosition: hf.MaxPosition, LayerNormEps: hf.LayerNormEps, RopeBase: hf.RopeTheta,
		Alibi: hf.Alibi, MultiQuery: hf.MultiQuery, NewDecoderArch: hf.NewDecoderArch,
		ParallelAttn: hf.ParallelAttn, Bias: hf.Bias, NumLNParallel: hf.NumLNParallel, TieEmbed: true,
	}
	if cfg.LayerNormEps == 0 {
		cfg.LayerNormEps = 1e-5
	}
	if cfg.MaxPosition == 0 {
		cfg.MaxPosition = 2048
	}
	if hf.TieWordEmbed != nil {
		cfg.TieEmbed = *hf.TieWordEmbed
	}
	return cfg, nil
}

// loadCheckpointTensors reads a checkpoint (an HF repo or a local directory):
// sharded or single safetensors, else pytorch_model.bin (falcon-rw-1b ships
// only the torch zip), else the torch shards pytorch_model.bin.index.json
// names (MPT-7B).
func loadCheckpointTensors(repo string) (map[string]*tensor.Tensor, error) {
	if st, err := os.Stat(repo); err == nil && st.IsDir() {
		if sts, _ := filepath.Glob(filepath.Join(repo, "*.safetensors")); len(sts) > 0 {
			t, _, err := safetensors.LoadFiles(IndexedFiles(repo, dropVariantFiles(sts)), device.CPU())
			return t, err
		}
		single := filepath.Join(repo, "pytorch_model.bin")
		if _, err := os.Stat(single); err != nil {
			if _, ierr := os.Stat(filepath.Join(repo, torchShardIndex)); ierr == nil {
				return loadTorchShards(func(name string) (string, error) { return filepath.Join(repo, name), nil })
			}
		}
		return pth.Load(single, "", device.CPU())
	}
	if paths, err := hub.DownloadModelSafetensors(repo, "main"); err == nil {
		t, _, err := safetensors.LoadFiles(paths, device.CPU())
		return t, err
	}
	p, err := hub.Download(repo, "main", "pytorch_model.bin")
	if err != nil {
		if _, ierr := hub.Download(repo, "main", torchShardIndex); ierr == nil {
			return loadTorchShards(func(name string) (string, error) { return hub.Download(repo, "main", name) })
		}
		return nil, fmt.Errorf("falcon: no safetensors and no pytorch_model.bin: %w", err)
	}
	return pth.Load(p, "", device.CPU())
}

const torchShardIndex = "pytorch_model.bin.index.json"

// loadTorchShards reads the torch zip shards the index names, each once, in
// name order; fetch maps a file name to a local path.
func loadTorchShards(fetch func(string) (string, error)) (map[string]*tensor.Tensor, error) {
	ip, err := fetch(torchShardIndex)
	if err != nil {
		return nil, err
	}
	raw, err := os.ReadFile(ip)
	if err != nil {
		return nil, err
	}
	var ix struct {
		WeightMap map[string]string `json:"weight_map"`
	}
	if err := json.Unmarshal(raw, &ix); err != nil {
		return nil, fmt.Errorf("%s: %w", torchShardIndex, err)
	}
	var files []string
	seen := map[string]bool{}
	for _, f := range ix.WeightMap {
		if !seen[f] {
			seen[f] = true
			files = append(files, f)
		}
	}
	if len(files) == 0 {
		return nil, fmt.Errorf("%s names no shards", torchShardIndex)
	}
	sort.Strings(files)
	all := map[string]*tensor.Tensor{}
	for _, f := range files {
		p, err := fetch(f)
		if err != nil {
			return nil, err
		}
		ts, err := pth.Load(p, "", device.CPU())
		if err != nil {
			return nil, fmt.Errorf("%s: %w", f, err)
		}
		for k, v := range ts {
			all[k] = v
		}
	}
	return all, nil
}

// IndexedFiles keeps, of a folder's safetensors files, those its shard
// indexes (*.safetensors.index.json) name, when it has any: a repo may keep
// a single-file copy or a second shard layout beside the indexed shards
// (Lightricks/LTX-2.5-Diffusers' transformer/ and connectors/), and loading
// all of them duplicates every tensor. Without an index, or when the index
// names none of them, paths as given.
func IndexedFiles(dir string, paths []string) []string {
	idx, _ := filepath.Glob(filepath.Join(dir, "*.safetensors.index.json"))
	named := map[string]bool{}
	for _, f := range idx {
		raw, err := os.ReadFile(f)
		if err != nil {
			continue
		}
		var ix struct {
			WeightMap map[string]string `json:"weight_map"`
		}
		if json.Unmarshal(raw, &ix) != nil {
			continue
		}
		for _, s := range ix.WeightMap {
			named[s] = true
		}
	}
	var keep []string
	for _, p := range paths {
		if named[filepath.Base(p)] {
			keep = append(keep, p)
		}
	}
	if len(keep) == 0 {
		return paths
	}
	return keep
}

// variantFile matches diffusers' variant checkpoints beside the plain ones
// (model.fp16.safetensors, diffusion_pytorch_model.fp16-00001-of-00002.safetensors).
var variantFile = regexp.MustCompile(`\.(fp16|bf16|fp32|ema|non_ema)(-\d+-of-\d+)?\.safetensors$`)

// dropVariantFiles keeps a folder's plain checkpoint files when it also
// holds variants of them (a full diffusers snapshot of
// stabilityai/stable-diffusion-3.5-medium has text_encoder/model.safetensors
// and model.fp16.safetensors: loading both duplicates every tensor). A
// folder with only variant files keeps them.
func dropVariantFiles(paths []string) []string {
	var plain []string
	for _, p := range paths {
		if !variantFile.MatchString(filepath.Base(p)) {
			plain = append(plain, p)
		}
	}
	if len(plain) == 0 {
		return paths
	}
	return plain
}

// LoadFalconFromHF loads a FalconForCausalLM checkpoint (falcon-rw-1b,
// falcon-7b/40b/180b layouts). weightDT is dtype.F32 or dtype.BF16.
func LoadFalconFromHF(repo string, dev device.Device, weightDT dtype.DType) (*Falcon, error) {
	cfg, err := fetchFalconConfig(repo)
	if err != nil {
		return nil, err
	}
	cfg.WeightDType = weightDT
	hf, err := loadCheckpointTensors(repo)
	if err != nil {
		return nil, err
	}
	if _, ok := hf["lm_head.weight"]; ok {
		cfg.TieEmbed = false
	}
	m, err := NewFalcon(cfg, dev)
	if err != nil {
		return nil, err
	}
	prefix := "transformer."
	if _, ok := hf[prefix+"word_embeddings.weight"]; !ok {
		prefix = ""
	}
	cp := func(dst *tensor.Tensor, name string) error { return copyExactCast(dst, hf, name) }
	lin := func(l *nn.Linear, name string) error {
		if err := cp(l.W, name+".weight"); err != nil {
			return err
		}
		if l.B != nil {
			return cp(l.B, name+".bias")
		}
		return nil
	}
	ln := func(l *nn.LayerNorm, name string) error {
		if err := cp(l.Gamma, name+".weight"); err != nil {
			return err
		}
		return cp(l.Beta, name+".bias")
	}
	if err := cp(m.TokenEmb.Weight, prefix+"word_embeddings.weight"); err != nil {
		return nil, err
	}
	for i, b := range m.Blocks {
		p := prefix + "h." + strconv.Itoa(i) + "."
		attnLN, mlpLN := "input_layernorm", "post_attention_layernorm"
		if m.Cfg.twoLN() { // m.Cfg carries the defaulted NumLNParallel
			attnLN, mlpLN = "ln_attn", "ln_mlp"
		}
		if err := ln(b.LNAttn, p+attnLN); err != nil {
			return nil, err
		}
		if b.LNMLP != nil {
			if err := ln(b.LNMLP, p+mlpLN); err != nil {
				return nil, err
			}
		}
		for _, pr := range []struct {
			l    *nn.Linear
			name string
		}{{b.QKV, "self_attention.query_key_value"}, {b.Dense, "self_attention.dense"}, {b.Up, "mlp.dense_h_to_4h"}, {b.Down, "mlp.dense_4h_to_h"}} {
			if err := lin(pr.l, p+pr.name); err != nil {
				return nil, err
			}
		}
	}
	if err := ln(m.LNF, prefix+"ln_f"); err != nil {
		return nil, err
	}
	if !cfg.TieEmbed {
		if err := cp(m.LMHead.W, "lm_head.weight"); err != nil {
			return nil, err
		}
	}
	return m, nil
}
