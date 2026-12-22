package models

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// TextEmbedder is a sentence-embedding checkpoint run as
// sentence-transformers does: encode, pool the last hidden state, then
// L2-normalise. It covers
//
//   - BERT and RoBERTa encoders (BertModel; RoBERTa positions from
//     pad_token_id+1), e.g. BAAI/bge-small-en-v1.5,
//     sentence-transformers/all-distilroberta-v1, FacebookAI/roberta-base
//   - ModernBERT (answerdotai/ModernBERT-base / -large,
//     nomic-ai/modernbert-embed-base)
//   - Qwen3-Embedding: the Qwen3 decoder (causal), last-token pooling
//   - Nemotron 3.5 Embed: Mistral3Model whose Ministral 3 text model runs
//     bidirectionally (text_config.is_causal false), mean pooling; the
//     Pixtral tower is not loaded (text only)
//
// Pooling and normalisation come from the repo's modules.json and
// 1_Pooling/config.json when present; without them encoders mean-pool,
// qwen3 takes the last token, and the result is normalised.
type TextEmbedder struct {
	Arch      string // "bert", "roberta", "modernbert", "qwen3", "nemotron"
	Pooling   string // "mean", "cls", "lasttoken" or "max"
	Normalize bool
	Dim       int
	MaxTokens int // longest token row the model takes
	PadID     int64

	Bert       *BertModel
	ModernBert *ModernBertModel
	Decoder    *Llama
	dev        device.Device
}

// EmbedOutput is one Run: per row its last hidden state (T_i x Dim, F32,
// row-major) and the pooled embedding.
type EmbedOutput struct {
	Hidden  [][]float32
	Vectors [][]float32
}

// Device returns the device the model runs on.
func (e *TextEmbedder) Device() device.Device { return e.dev }

// textEmbedArch maps a config.json model_type (and, for decoders, the
// presence of a sentence-transformers Pooling module) to the TextEmbedder
// family, or "".
func textEmbedArch(modelType string, sentenceTransformers bool) string {
	switch modelType {
	case "bert":
		return "bert"
	case "roberta", "xlm-roberta", "camembert":
		return "roberta"
	case "modernbert":
		return "modernbert"
	case "qwen3":
		if sentenceTransformers {
			return "qwen3"
		}
	case "mistral3", "ministral3":
		if sentenceTransformers {
			return "nemotron"
		}
	}
	return ""
}

// TextEmbedArch reports the TextEmbedder family of a repo or folder (from
// config.json and modules.json), or "" when it is not a text embedder
// LoadTextEmbedder runs.
func TextEmbedArch(repo string) string {
	mt, err := configModelType(repo)
	if err != nil {
		return ""
	}
	pool, _ := readPooling(repo)
	return textEmbedArch(mt, pool != "")
}

func configModelType(repo string) (string, error) {
	path, err := hub.Download(repo, "main", "config.json")
	if err != nil {
		return "", err
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return "", err
	}
	var c struct {
		ModelType string `json:"model_type"`
	}
	if err := json.Unmarshal(raw, &c); err != nil {
		return "", err
	}
	return c.ModelType, nil
}

// readPooling reads the sentence-transformers pipeline: the Pooling
// module's mode ("" without modules.json or a Pooling module) and whether a
// Normalize module follows.
func readPooling(repo string) (mode string, normalize bool) {
	path, err := hub.Download(repo, "main", "modules.json")
	if err != nil {
		return "", false
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return "", false
	}
	var mods []struct {
		Path string `json:"path"`
		Type string `json:"type"`
	}
	if json.Unmarshal(raw, &mods) != nil {
		return "", false
	}
	poolDir := ""
	for _, m := range mods {
		switch {
		case strings.HasSuffix(m.Type, ".Pooling"):
			poolDir = m.Path
			mode = "mean"
		case strings.HasSuffix(m.Type, ".Normalize"):
			normalize = true
		}
	}
	if mode == "" {
		return "", normalize
	}
	if p, err := hub.Download(repo, "main", strings.TrimSuffix(poolDir, "/")+"/config.json"); err == nil {
		if raw, err := os.ReadFile(p); err == nil {
			var c struct {
				Mode   string `json:"pooling_mode"`
				CLS    bool   `json:"pooling_mode_cls_token"`
				Mean   bool   `json:"pooling_mode_mean_tokens"`
				Max    bool   `json:"pooling_mode_max_tokens"`
				Last   bool   `json:"pooling_mode_lasttoken"`
				SqrtLn bool   `json:"pooling_mode_mean_sqrt_len_tokens"`
			}
			if json.Unmarshal(raw, &c) == nil {
				switch {
				case c.Mode != "":
					mode = c.Mode
				case c.CLS:
					mode = "cls"
				case c.Last:
					mode = "lasttoken"
				case c.Max:
					mode = "max"
				case c.Mean:
					mode = "mean"
				case c.SqrtLn:
					mode = "mean_sqrt_len_tokens"
				}
			}
		}
	}
	return mode, normalize
}

// sentenceMaxLen reads sentence_bert_config.json's max_seq_length (0 when
// absent).
func sentenceMaxLen(repo string) int {
	p, err := hub.Download(repo, "main", "sentence_bert_config.json")
	if err != nil {
		return 0
	}
	raw, err := os.ReadFile(p)
	if err != nil {
		return 0
	}
	var c struct {
		MaxSeqLength int `json:"max_seq_length"`
	}
	if json.Unmarshal(raw, &c) != nil {
		return 0
	}
	return c.MaxSeqLength
}

// LoadTextEmbedder loads a text-embedding repo or folder on dev. weightDT
// (F32 or BF16) applies to the decoder families; BERT, RoBERTa and
// ModernBERT load at F32.
func LoadTextEmbedder(repo string, dev device.Device, weightDT dtype.DType) (*TextEmbedder, error) {
	mt, err := configModelType(repo)
	if err != nil {
		return nil, err
	}
	pool, norm := readPooling(repo)
	arch := textEmbedArch(mt, pool != "")
	if arch == "" {
		return nil, fmt.Errorf("LoadTextEmbedder: model_type %q is not a supported text embedder (bert, roberta, modernbert; qwen3 or mistral3 with a sentence-transformers Pooling module)", mt)
	}
	if pool == "" { // a bare encoder (answerdotai/ModernBERT-base, FacebookAI/roberta-base)
		pool, norm = "mean", true
		if arch == "qwen3" {
			pool = "lasttoken"
		}
	}
	switch pool {
	case "mean", "cls", "lasttoken", "max":
	default:
		return nil, fmt.Errorf("LoadTextEmbedder: pooling %q not supported (mean, cls, lasttoken, max)", pool)
	}
	e := &TextEmbedder{Arch: arch, Pooling: pool, Normalize: norm, dev: dev}
	switch arch {
	case "bert", "roberta":
		if e.Bert, err = LoadBertFromHF(repo, dev); err != nil {
			return nil, err
		}
		e.Dim, e.MaxTokens, e.PadID = e.Bert.Cfg.HiddenSize, e.Bert.MaxTokens(), int64(e.Bert.Cfg.PadTokenID)
	case "modernbert":
		if e.ModernBert, err = LoadModernBertFromHF(repo, dev); err != nil {
			return nil, err
		}
		e.Dim, e.MaxTokens, e.PadID = e.ModernBert.Cfg.HiddenSize, e.ModernBert.MaxTokens(), int64(e.ModernBert.Cfg.PadTokenID)
	case "qwen3", "nemotron":
		if e.Decoder, err = LoadCausalLMFromHF(repo, dev, weightDT); err != nil {
			return nil, err
		}
		if arch == "nemotron" && !e.Decoder.Cfg.Bidirectional {
			return nil, fmt.Errorf("LoadTextEmbedder: %s: the mistral3 text model is causal (text_config.is_causal is not false); not a Nemotron Embed checkpoint", repo)
		}
		e.Dim, e.MaxTokens = e.Decoder.Cfg.HiddenSize, e.Decoder.Cfg.MaxPosition
	}
	if n := sentenceMaxLen(repo); n > 0 && n < e.MaxTokens {
		e.MaxTokens = n
	}
	return e, nil
}

// Run embeds token rows (each with its specials already added, at most
// MaxTokens long). Encoders run the rows as one right-padded batch with an
// attention mask; decoders run each row alone (no padding, so last-token
// pooling is the row's last token).
func (e *TextEmbedder) Run(rows [][]int64) (*EmbedOutput, error) {
	if len(rows) == 0 {
		return nil, fmt.Errorf("TextEmbedder: no rows")
	}
	for i, r := range rows {
		if len(r) == 0 {
			return nil, fmt.Errorf("TextEmbedder: row %d is empty", i)
		}
		if len(r) > e.MaxTokens {
			return nil, fmt.Errorf("TextEmbedder: row %d has %d tokens, over the %d the model takes", i, len(r), e.MaxTokens)
		}
	}
	out := &EmbedOutput{Hidden: make([][]float32, len(rows)), Vectors: make([][]float32, len(rows))}
	if e.Decoder != nil {
		L := e.Decoder.Cfg.NumLayers
		for i, r := range rows {
			ids, err := tensor.New(r, []int{1, len(r)}, e.dev)
			if err != nil {
				return nil, err
			}
			hs, err := e.Decoder.HiddenStates(ids, []int{L}, 0)
			if err != nil {
				return nil, err
			}
			h, err := embedHostF32(hs[0])
			if err != nil {
				return nil, err
			}
			out.Hidden[i] = h
		}
	} else {
		B, T := len(rows), 0
		for _, r := range rows {
			T = max(T, len(r))
		}
		flat, keep := make([]int64, B*T), make([]int64, B*T)
		for b, r := range rows {
			for t := range T {
				flat[b*T+t] = e.PadID
			}
			copy(flat[b*T:], r)
			for t := range r {
				keep[b*T+t] = 1
			}
		}
		ids, err := tensor.New(flat, []int{B, T}, e.dev)
		if err != nil {
			return nil, err
		}
		var mask *tensor.Tensor
		if B > 1 {
			if mask, err = tensor.New(keep, []int{B, T}, e.dev); err != nil {
				return nil, err
			}
		}
		var h *tensor.Tensor
		if e.Bert != nil {
			h, err = e.Bert.Forward(ids, mask)
		} else {
			h, err = e.ModernBert.Forward(ids, mask)
		}
		if err != nil {
			return nil, err
		}
		all, err := embedHostF32(h)
		if err != nil {
			return nil, err
		}
		D := e.Dim
		for b, r := range rows {
			out.Hidden[b] = append([]float32(nil), all[b*T*D:(b*T+len(r))*D]...)
		}
	}
	for i, h := range out.Hidden {
		out.Vectors[i] = poolRow(h, e.Dim, e.Pooling, e.Normalize)
	}
	return out, nil
}

// Embed is Run returning the vectors only.
func (e *TextEmbedder) Embed(rows [][]int64) ([][]float32, error) {
	o, err := e.Run(rows)
	if err != nil {
		return nil, err
	}
	return o.Vectors, nil
}

// embedHostF32 copies a tensor to the host as F32 values.
func embedHostF32(t *tensor.Tensor) ([]float32, error) {
	var err error
	if t.DType() != dtype.F32 {
		if t, err = ops.Cast(t, dtype.F32); err != nil {
			return nil, err
		}
	}
	if t, err = t.To(device.CPU()); err != nil {
		return nil, err
	}
	if t, err = t.Contiguous(); err != nil {
		return nil, err
	}
	return append([]float32(nil), tensor.MustSlice[float32](t)...), nil
}

// poolRow pools one row's hidden states h (T x D) and optionally
// L2-normalises the result (F.normalize: x / max(|x|, 1e-12)).
func poolRow(h []float32, D int, mode string, normalize bool) []float32 {
	T := len(h) / D
	v := make([]float32, D)
	switch mode {
	case "cls":
		copy(v, h[:D])
	case "lasttoken":
		copy(v, h[(T-1)*D:])
	case "max":
		copy(v, h[:D])
		for t := 1; t < T; t++ {
			for j := range D {
				v[j] = max(v[j], h[t*D+j])
			}
		}
	default: // mean; mean_sqrt_len_tokens divides the sum by sqrt(T)
		acc := make([]float64, D)
		for t := range T {
			for j := range D {
				acc[j] += float64(h[t*D+j])
			}
		}
		n := float64(T)
		if mode == "mean_sqrt_len_tokens" {
			n = math.Sqrt(n)
		}
		for j := range D {
			v[j] = float32(acc[j] / n)
		}
	}
	if normalize {
		NormalizeVector(v)
	}
	return v
}

// NormalizeVector L2-normalises v in place (a zero vector stays zero).
func NormalizeVector(v []float32) {
	var s float64
	for _, x := range v {
		s += float64(x) * float64(x)
	}
	n := max(math.Sqrt(s), 1e-12)
	for j := range v {
		v[j] = float32(float64(v[j]) / n)
	}
}
