package models

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"regexp"
	"sort"
	"strconv"
	"strings"

	"github.com/sushvibez/light/audio"
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/tokenizer"
)

type whisperHFConfig struct {
	VocabSize           int    `json:"vocab_size"`
	NumMelBins          int    `json:"num_mel_bins"`
	DModel              int    `json:"d_model"`
	EncoderLayers       int    `json:"encoder_layers"`
	EncoderHeads        int    `json:"encoder_attention_heads"`
	EncoderFFN          int    `json:"encoder_ffn_dim"`
	DecoderLayers       int    `json:"decoder_layers"`
	DecoderHeads        int    `json:"decoder_attention_heads"`
	DecoderFFN          int    `json:"decoder_ffn_dim"`
	MaxSourcePositions  int    `json:"max_source_positions"`
	MaxTargetPositions  int    `json:"max_target_positions"`
	EOSTokenID          int    `json:"eos_token_id"`
	DecoderStartTokenID int    `json:"decoder_start_token_id"`
	ActivationFunction  string `json:"activation_function"`
	SuppressTokens      []int  `json:"suppress_tokens"`
	BeginSuppressTokens []int  `json:"begin_suppress_tokens"`
}

type whisperGenConfig struct {
	LangToID            map[string]int `json:"lang_to_id"`
	TaskToID            map[string]int `json:"task_to_id"`
	NoTimestampsTokenID int            `json:"no_timestamps_token_id"`
	IsMultilingual      bool           `json:"is_multilingual"`
	SuppressTokens      []int          `json:"suppress_tokens"`
	BeginSuppressTokens []int          `json:"begin_suppress_tokens"`
}

func fetchWhisperConfig(repo string) (WhisperConfig, error) {
	var cfg WhisperConfig
	path, err := hub.Download(repo, "main", "config.json")
	if err != nil {
		return cfg, err
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return cfg, err
	}
	var hf whisperHFConfig
	if err := json.Unmarshal(raw, &hf); err != nil {
		return cfg, fmt.Errorf("fetchWhisperConfig: %w", err)
	}
	cfg = WhisperConfig{
		VocabSize: hf.VocabSize, NumMelBins: hf.NumMelBins, DModel: hf.DModel,
		EncoderLayers: hf.EncoderLayers, EncoderHeads: hf.EncoderHeads, EncoderFFN: hf.EncoderFFN,
		DecoderLayers: hf.DecoderLayers, DecoderHeads: hf.DecoderHeads, DecoderFFN: hf.DecoderFFN,
		MaxSourcePos: hf.MaxSourcePositions, MaxTargetPos: hf.MaxTargetPositions,
		EOSToken: hf.EOSTokenID, SOTToken: hf.DecoderStartTokenID,
		SuppressTokens: hf.SuppressTokens, BeginSuppress: hf.BeginSuppressTokens,
		ActivationIsErf: hf.ActivationFunction == "" || hf.ActivationFunction == "gelu",
		LangToID:        map[string]int{}, TaskToID: map[string]int{},
	}
	if gp, err := hub.Download(repo, "main", "generation_config.json"); err == nil {
		if raw, err := os.ReadFile(gp); err == nil {
			var g whisperGenConfig
			if json.Unmarshal(raw, &g) == nil {
				for k, v := range g.LangToID {
					cfg.LangToID[strings.Trim(k, "<|>")] = v
				}
				cfg.TaskToID = g.TaskToID
				cfg.NoTimestamps = g.NoTimestampsTokenID
				cfg.IsMultilingual = g.IsMultilingual || len(g.LangToID) > 0
				if len(g.SuppressTokens) > 0 {
					cfg.SuppressTokens = g.SuppressTokens
				}
				if len(g.BeginSuppressTokens) > 0 {
					cfg.BeginSuppress = g.BeginSuppressTokens
				}
			}
		}
	}
	if len(cfg.LangToID) == 0 {
		// Older fine-tunes (IndicWhisper's whisper-large checkpoints) ship a
		// generation_config.json without lang_to_id: read the language, task
		// and no-timestamps ids from the tokenizer's added tokens.
		if added, err := whisperAddedTokens(repo); err == nil {
			if cfg.LangToID == nil {
				cfg.LangToID = map[string]int{}
			}
			if cfg.TaskToID == nil {
				cfg.TaskToID = map[string]int{}
			}
			for tok, id := range added {
				switch {
				case whisperLangToken.MatchString(tok):
					cfg.LangToID[strings.Trim(tok, "<|>")] = id
				case tok == "<|transcribe|>" || tok == "<|translate|>":
					cfg.TaskToID[strings.Trim(tok, "<|>")] = id
				case tok == "<|notimestamps|>" && cfg.NoTimestamps == 0:
					cfg.NoTimestamps = id
				}
			}
			cfg.IsMultilingual = len(cfg.LangToID) > 0
		}
	}
	if cfg.NoTimestamps == 0 {
		cfg.NoTimestamps = cfg.SOTToken + 105 // multilingual layout; english-only: sot+3
		if !cfg.IsMultilingual {
			cfg.NoTimestamps = cfg.SOTToken + 3
		}
	}
	return cfg, nil
}

// whisperLangToken matches a language token ("<|hi|>", "<|haw|>").
var whisperLangToken = regexp.MustCompile(`^<\|[a-z]{2,3}\|>$`)

// whisperAddedTokens returns a Whisper repo's added tokens by content:
// tokenizer.json's added_tokens, else added_tokens.json (checkpoints that
// ship vocab.json + merges.txt only).
func whisperAddedTokens(repo string) (map[string]int, error) {
	out := map[string]int{}
	if p, err := hub.Download(repo, "main", "tokenizer.json"); err == nil {
		raw, err := os.ReadFile(p)
		if err != nil {
			return nil, err
		}
		var tj struct {
			Added []struct {
				ID      int    `json:"id"`
				Content string `json:"content"`
			} `json:"added_tokens"`
		}
		if err := json.Unmarshal(raw, &tj); err != nil {
			return nil, fmt.Errorf("tokenizer.json: %w", err)
		}
		for _, a := range tj.Added {
			out[a.Content] = a.ID
		}
		return out, nil
	}
	p, err := hub.Download(repo, "main", "added_tokens.json")
	if err != nil {
		return nil, err
	}
	raw, err := os.ReadFile(p)
	if err != nil {
		return nil, err
	}
	if err := json.Unmarshal(raw, &out); err != nil {
		return nil, fmt.Errorf("added_tokens.json: %w", err)
	}
	return out, nil
}

// LoadWhisperTokenizer loads a Whisper repo's tokenizer.json, or builds
// the same byte-level BPE from vocab.json, merges.txt and
// added_tokens.json (the AI4Bharat IndicWhisper releases ship no
// tokenizer.json).
func LoadWhisperTokenizer(repo string) (*tokenizer.BPE, error) {
	if p, err := hub.Download(repo, "main", "tokenizer.json"); err == nil {
		f, err := os.Open(p)
		if err != nil {
			return nil, err
		}
		defer f.Close()
		return tokenizer.LoadBPE(f)
	}
	read := func(name string) ([]byte, error) {
		p, err := hub.Download(repo, "main", name)
		if err != nil {
			return nil, err
		}
		return os.ReadFile(p)
	}
	vocab, err := read("vocab.json")
	if err != nil {
		return nil, fmt.Errorf("whisper tokenizer: no tokenizer.json and no vocab.json: %w", err)
	}
	mraw, err := read("merges.txt")
	if err != nil {
		return nil, err
	}
	var merges []string
	for _, l := range strings.Split(strings.ReplaceAll(string(mraw), "\r\n", "\n"), "\n") {
		if l != "" && !strings.HasPrefix(l, "#version") {
			merges = append(merges, l)
		}
	}
	addedMap, err := whisperAddedTokens(repo)
	if err != nil {
		addedMap = map[string]int{} // a vocabulary without added tokens
	}
	var base map[string]int
	if err := json.Unmarshal(vocab, &base); err != nil {
		return nil, fmt.Errorf("vocab.json: %w", err)
	}
	type addedTok struct {
		ID         int    `json:"id"`
		Content    string `json:"content"`
		SingleWord bool   `json:"single_word"`
		LStrip     bool   `json:"lstrip"`
		RStrip     bool   `json:"rstrip"`
		Normalized bool   `json:"normalized"`
		Special    bool   `json:"special"`
	}
	added := []addedTok{}
	for c, id := range addedMap {
		added = append(added, addedTok{ID: id, Content: c, Special: true})
	}
	sort.Slice(added, func(i, j int) bool { return added[i].ID < added[j].ID })
	doc := map[string]any{
		"added_tokens":  added,
		"pre_tokenizer": map[string]any{"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
		"decoder":       map[string]any{"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
		"model": map[string]any{"type": "BPE", "vocab": json.RawMessage(vocab), "merges": merges,
			"byte_fallback": false, "ignore_merges": false},
	}
	data, err := json.Marshal(doc)
	if err != nil {
		return nil, err
	}
	return tokenizer.LoadBPE(bytes.NewReader(data))
}

// LoadWhisperMelFilters reads the slaney mel filterbank (nMels × 201) from
// the repo's preprocessor_config.json; configs without one (large-v3, its
// turbo) get transformers' mel_filter_bank of their feature_size.
func LoadWhisperMelFilters(repo string) ([][]float32, error) {
	path, err := hub.Download(repo, "main", "preprocessor_config.json")
	if err != nil {
		return nil, err
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	return whisperMelFilters(raw)
}

// whisperMelFilters is WhisperFeatureExtractor's filterbank: the shipped
// mel_filters, else mel_filter_bank(feature_size, n_fft, sampling_rate,
// 0-8000 Hz, slaney) as transformers computes it at load.
func whisperMelFilters(raw []byte) ([][]float32, error) {
	pc := struct {
		MelFilters   [][]float32 `json:"mel_filters"`
		FeatureSize  int         `json:"feature_size"`
		NFFT         int         `json:"n_fft"`
		SamplingRate int         `json:"sampling_rate"`
	}{FeatureSize: 80, NFFT: audio.WhisperNFFT, SamplingRate: audio.WhisperSampleRate}
	if err := json.Unmarshal(raw, &pc); err != nil {
		return nil, fmt.Errorf("preprocessor_config.json: %w", err)
	}
	if len(pc.MelFilters) > 0 {
		return pc.MelFilters, nil
	}
	return audio.MelFilterBank(pc.FeatureSize, pc.NFFT, pc.SamplingRate, 0, 8000), nil
}

// LoadWhisperFromHF loads any openai/whisper-* checkpoint (or a fine-tune
// with the same layout) at F32.
func LoadWhisperFromHF(repo string, dev device.Device) (*Whisper, error) {
	cfg, err := fetchWhisperConfig(repo)
	if err != nil {
		return nil, err
	}
	hf, err := loadCheckpointTensors(repo) // safetensors, else pytorch_model.bin (IndicWhisper)
	if err != nil {
		return nil, fmt.Errorf("LoadWhisperFromHF: %w", err)
	}
	// A checkpoint saved from the bare WhisperModel (the IndicWhisper Hindi
	// models) has no "model." prefix; transformers adds it on load.
	if _, ok := hf["model.encoder.conv1.weight"]; !ok {
		if _, ok := hf["encoder.conv1.weight"]; ok {
			pre := make(map[string]*tensor.Tensor, len(hf))
			for k, v := range hf {
				pre["model."+k] = v
			}
			hf = pre
		}
	}
	m, err := NewWhisper(cfg, dev)
	if err != nil {
		return nil, err
	}
	cp := func(dst *tensor.Tensor, name string) error { return copyExactCast(dst, hf, name) }
	for _, p := range []struct {
		t    *tensor.Tensor
		name string
	}{
		{m.Conv1W, "model.encoder.conv1.weight"}, {m.Conv1B, "model.encoder.conv1.bias"},
		{m.Conv2W, "model.encoder.conv2.weight"}, {m.Conv2B, "model.encoder.conv2.bias"},
		{m.EncPos, "model.encoder.embed_positions.weight"},
		{m.EncNorm.Gamma, "model.encoder.layer_norm.weight"}, {m.EncNorm.Beta, "model.encoder.layer_norm.bias"},
		{m.TokEmb.Weight, "model.decoder.embed_tokens.weight"},
		{m.DecPos.Weight, "model.decoder.embed_positions.weight"},
		{m.DecNorm.Gamma, "model.decoder.layer_norm.weight"}, {m.DecNorm.Beta, "model.decoder.layer_norm.bias"},
	} {
		if err := cp(p.t, p.name); err != nil {
			return nil, err
		}
	}
	attn := func(a *whisperAttn, p string) error {
		for _, x := range []struct {
			t    *tensor.Tensor
			name string
		}{
			{a.Q.W, p + "q_proj.weight"}, {a.Q.B, p + "q_proj.bias"},
			{a.K.W, p + "k_proj.weight"},
			{a.V.W, p + "v_proj.weight"}, {a.V.B, p + "v_proj.bias"},
			{a.O.W, p + "out_proj.weight"}, {a.O.B, p + "out_proj.bias"},
		} {
			if err := cp(x.t, x.name); err != nil {
				return err
			}
		}
		return nil
	}
	ln := func(l interface{ Parameters() []*tensor.Tensor }, p string) error {
		ps := l.Parameters()
		if err := cp(ps[0], p+".weight"); err != nil {
			return err
		}
		return cp(ps[1], p+".bias")
	}
	for i, l := range m.EncLayers {
		p := "model.encoder.layers." + strconv.Itoa(i) + "."
		if err := ln(l.LN1, p+"self_attn_layer_norm"); err != nil {
			return nil, err
		}
		if err := attn(l.Attn, p+"self_attn."); err != nil {
			return nil, err
		}
		if err := ln(l.LN2, p+"final_layer_norm"); err != nil {
			return nil, err
		}
		if err := ln(l.FC1, p+"fc1"); err != nil {
			return nil, err
		}
		if err := ln(l.FC2, p+"fc2"); err != nil {
			return nil, err
		}
	}
	for i, l := range m.DecLayers {
		p := "model.decoder.layers." + strconv.Itoa(i) + "."
		if err := ln(l.LN1, p+"self_attn_layer_norm"); err != nil {
			return nil, err
		}
		if err := attn(l.Self, p+"self_attn."); err != nil {
			return nil, err
		}
		if err := ln(l.LN2, p+"encoder_attn_layer_norm"); err != nil {
			return nil, err
		}
		if err := attn(l.Cross, p+"encoder_attn."); err != nil {
			return nil, err
		}
		if err := ln(l.LN3, p+"final_layer_norm"); err != nil {
			return nil, err
		}
		if err := ln(l.FC1, p+"fc1"); err != nil {
			return nil, err
		}
		if err := ln(l.FC2, p+"fc2"); err != nil {
			return nil, err
		}
	}
	return m, nil
}
