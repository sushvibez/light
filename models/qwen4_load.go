package models

import (
	"encoding/json"
	"fmt"
	"slices"
	"strings"

	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// qwen4HFConfig is the part of a text_config that only qwen4_moe and
// qwen4_exp have.
type qwen4HFConfig struct {
	HCCount       int             `json:"hc_count"`
	HCLowRank     int             `json:"hc_lowrank"`
	PLELayerIDs   []int           `json:"ple_layer_ids"` // from 1
	PLEEmbedDim   int             `json:"ple_embed_dim"`
	PLEConvKernel int             `json:"ple_conv_kernel_size"`
	NgramSize     int             `json:"ngram_size"`
	NgramHeads    int             `json:"heads_per_ngram"`
	NgramBase     int64           `json:"ngram_vocab_size_base"`
	NgramParts    int             `json:"split_ngram_parts"`
	Seed          *int64          `json:"seed"`
	EOSTokenID    json.RawMessage `json:"eos_token_id"`
	IndexHeads    int             `json:"indexer_n_heads"`
	IndexKVHeads  int             `json:"indexer_kv_heads"`
	IndexDim      int             `json:"indexer_head_dim"`
	IndexBudget   int             `json:"indexer_budget"`
	IndexRatio    int             `json:"indexer_compress_ratio"`
	OutputGate    string          `json:"output_gate_type"`
	HiddenAct     string          `json:"hidden_act"`
}

// qwen4 is the Qwen4Config of a text model with the given layers (linear: per
// layer), nil for other model types. Absent fields have transformers' defaults.
func (h qwen4HFConfig) qwen4(modelType string, layers int, linear []bool, hidden int) (*Qwen4Config, error) {
	if !strings.HasPrefix(modelType, "qwen4_") {
		return nil, nil
	}
	or := func(v, def int) int {
		if v == 0 {
			return def
		}
		return v
	}
	c := &Qwen4Config{Streams: or(h.HCCount, 4), Rank: or(h.HCLowRank, 320),
		IndexHeads: h.IndexHeads, IndexDim: h.IndexDim, IndexBudget: h.IndexBudget, IndexRatio: h.IndexRatio,
		PLEDim: or(h.PLEEmbedDim, hidden), PLEConv: or(h.PLEConvKernel, 4), NgramSize: or(h.NgramSize, 3), NgramHeads: or(h.NgramHeads, 8),
		NgramBase: h.NgramBase, NgramParts: or(h.NgramParts, 512), Seed: 1234}
	if h.Seed != nil {
		c.Seed = *h.Seed
	}
	if c.NgramBase == 0 {
		c.NgramBase = 20_000_000
	}
	switch gate := h.OutputGate; {
	case gate == "sigmoid":
		c.SigmoidGate = true
	case gate != "" && gate != "silu", gate == "" && h.HiddenAct != "" && h.HiddenAct != "silu":
		return nil, fmt.Errorf("qwen4: output gate %q (hidden_act %q) not supported", gate, h.HiddenAct)
	}
	if h.IndexKVHeads != 1 || c.IndexHeads <= 0 || c.IndexDim <= 0 || c.IndexRatio <= 0 || c.IndexBudget <= 0 || c.IndexBudget%c.IndexRatio != 0 || kvCapacityStep%c.IndexRatio != 0 {
		return nil, fmt.Errorf("qwen4: an indexer of %d query and %d key heads of %d, %d tokens in blocks of %d, is not supported", c.IndexHeads, h.IndexKVHeads, c.IndexDim, c.IndexBudget, c.IndexRatio)
	}
	ids := slices.Clone(h.PLELayerIDs)
	slices.Sort(ids)
	for _, id := range slices.Compact(ids) {
		if id < 1 || id > layers || !linear[id-1] {
			return nil, fmt.Errorf("qwen4: a per-layer embedding on layer %d, which is not a linear-attention layer", id)
		}
		c.PLELayers = append(c.PLELayers, id-1)
	}
	if len(c.PLELayers) == 0 {
		return c, nil
	}
	if heads := (c.NgramSize - 1) * c.NgramHeads; heads <= 0 || c.PLEDim%heads != 0 {
		return nil, fmt.Errorf("qwen4: per-layer embeddings of %d from %d heads", c.PLEDim, heads)
	}
	if len(h.EOSTokenID) == 0 || json.Unmarshal(h.EOSTokenID, &c.EOS) != nil {
		var list []int64
		if json.Unmarshal(h.EOSTokenID, &list) != nil || len(list) == 0 {
			return nil, fmt.Errorf("qwen4: no eos_token_id in the text_config, which the n-grams need")
		}
		c.EOS = list[0]
	}
	return c, nil
}

// streamNorm is a norm over streams of D: 1 + w as (streams, D), F32.
func (r *qwen35Reader) streamNorm(name string) (*tensor.Tensor, error) {
	dst, err := tensor.Zeros(dtype.F32, []int{r.cfg.Qwen4.Streams, r.cfg.HiddenSize}, r.dev)
	if err != nil {
		return nil, err
	}
	err = r.f32(&dst, name, func(w *tensor.Tensor) (*tensor.Tensor, error) { return ops.Affine(w, 1, 1) })
	return dst, err
}

func (r *qwen35Reader) gatedResidual(g *gatedResidual, p string) error {
	var err error
	if g.Norm, err = r.streamNorm(p + "hc_norm.weight"); err != nil {
		return err
	}
	if err := r.setLinear(g.Down, p+"input_mix_weight_down"); err != nil {
		return err
	}
	if err := r.setLinear(g.Up, p+"input_mix_weight_up"); err != nil {
		return err
	}
	if g.Inject == nil {
		return nil
	}
	return r.setLinear(g.Inject, p+"block_inject_weight")
}

func (r *qwen35Reader) qwen4Block(b *qwen4Block, p string) error {
	if err := r.gatedResidual(b.attnHC, p+"attn_hyper_connection."); err != nil {
		return err
	}
	if err := r.gatedResidual(b.mlpHC, p+"mlp_hyper_connection."); err != nil {
		return err
	}
	if b.IndexQK != nil {
		ix := p + "self_attn.indexer."
		if err := r.setLinear(b.IndexQK, ix+"index_qk_proj"); err != nil {
			return err
		}
		if err := r.normPlusOne(&b.IndexQ.Weight, ix+"q_layernorm.weight"); err != nil {
			return err
		}
		if err := r.normPlusOne(&b.IndK.Weight, ix+"k_layernorm.weight"); err != nil {
			return err
		}
	}
	if b.ple == nil {
		return nil
	}
	p += "ple."
	if err := r.setLinear(b.ple.Key, p+"key_proj"); err != nil {
		return err
	}
	if err := r.setLinear(b.ple.Value, p+"value_proj"); err != nil {
		return err
	}
	var err error
	if b.ple.NormKey, err = r.streamNorm(p + "norm_key.weight"); err != nil {
		return err
	}
	if b.ple.NormQuery, err = r.streamNorm(p + "norm_query.weight"); err != nil {
		return err
	}
	if b.ple.NormConv, err = r.streamNorm(p + "norm_conv.weight"); err != nil {
		return err
	}
	W, K := r.cfg.Qwen4.Streams*r.cfg.HiddenSize, len(b.ple.Conv)
	w, err := tensor.Zeros(dtype.F32, []int{W, K}, r.dev)
	if err != nil {
		return err
	}
	if err := r.f32(&w, p+"conv1d.weight", nil); err != nil {
		return err
	}
	if w, err = transposeContig(w, 0, 1); err != nil {
		return err
	}
	for j := range b.ple.Conv {
		tap, err := narrowContig(w, 0, j, 1)
		if err != nil {
			return err
		}
		if b.ple.Conv[j], err = tap.Reshape(W); err != nil {
			return err
		}
	}
	return b.ple.table.load(r.hf, p+"ple_embedding.", r.cfg.Qwen4.NgramParts)
}

// qwen4MTP reads what the draft head has beside its embedding projection and
// its layer.
func (r *qwen35Reader) qwen4MTP() (*qwen4MTP, error) {
	D, h := r.cfg.HiddenSize, &qwen4MTP{}
	var err error
	if h.Norm, err = r.streamNorm("mtp.pre_fc_norm_hidden.weight"); err != nil {
		return nil, err
	}
	if h.FCHidden, err = r.cfg.newLinear(D, D, r.dev); err != nil {
		return nil, err
	}
	if err := r.setLinear(h.FCHidden, "mtp.fc_hidden"); err != nil {
		return nil, err
	}
	if h.Mixer, err = r.cfg.newGatedResidual(false, r.dev); err != nil {
		return nil, err
	}
	return h, r.gatedResidual(h.Mixer, "mtp.hyper_connection_mixer.")
}

// qwen4AllRead reports tensors that no part of the model took. The vision
// tower and the MTP head are loaded on their own.
func qwen4AllRead(hf map[string]*tensor.Tensor) error {
	var left []string
	for name := range hf {
		if !strings.HasPrefix(name, "model.visual.") && !strings.HasPrefix(name, "mtp.") {
			left = append(left, name)
		}
	}
	if len(left) == 0 {
		return nil
	}
	slices.Sort(left)
	return fmt.Errorf("qwen4: %d tensors of the checkpoint are not part of the model, %s first", len(left), left[0])
}
