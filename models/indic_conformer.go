package models

import (
	"fmt"
	"slices"
	"strings"

	"github.com/sushvibez/light/audio"
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/tensor"
)

// IndicConformer is AI4Bharat's multilingual hybrid CTC + RNN-T Conformer
// (ai4bharat/indic-conformer-600m-multilingual, 22 Indian languages): a
// FastConformer encoder shared by a CTC head over every language's tokens
// plus one shared blank, and an RNN-T whose prediction network is shared
// and whose joint has one output layer per language. Each language has
// LangVocab tokens; the blank is local index LangVocab.
//
// The checkpoint is the safetensors layout scripts/verify/
// convert_indicconformer.py writes from the official ONNX export:
// config.json (model_type "indicconformer"), model.safetensors
// (transformers' Parakeet names for the encoder and transducer, ctc_head,
// joint.heads.<lang>) and vocab.json (per-language token pieces).
type IndicConformer struct {
	Enc        *Conformer
	CTC        *nn.Linear // (CTCVocab, D)
	Trans      *Transducer
	Languages  []string
	Offsets    map[string]int // first CTC column of each language's tokens
	LangVocab  int            // tokens per language (256)
	CTCVocab   int            // all languages + blank (5633)
	CTCBlank   int            // global CTC blank column (5632)
	SOS        int            // the prediction network's first input
	MaxSymbols int
	Vocab      map[string][]string // per language: LangVocab+1 pieces
}

type indicHFConfig struct {
	parakeetHFConfig
	Languages     []string       `json:"languages"`
	Offsets       map[string]int `json:"language_offsets"`
	LangVocab     int            `json:"lang_vocab_size"`
	CTCVocab      int            `json:"ctc_vocab_size"`
	SOS           *int           `json:"sos_token_id"`
	PredVocabRows int            `json:"pred_vocab_size"`
}

// LoadIndicConformer loads the converted checkpoint from a folder or repo
// with the encoder on dev.
func LoadIndicConformer(repo string, dev device.Device) (*IndicConformer, error) {
	var hc indicHFConfig
	if err := readRepoOrDirJSON(repo, "config.json", &hc); err != nil {
		return nil, err
	}
	if hc.ModelType != "indicconformer" {
		return nil, fmt.Errorf("LoadIndicConformer: model_type %q", hc.ModelType)
	}
	if len(hc.Languages) == 0 || hc.LangVocab == 0 || hc.CTCVocab == 0 {
		return nil, fmt.Errorf("LoadIndicConformer: config.json lacks languages / lang_vocab_size / ctc_vocab_size")
	}
	ec, err := hc.conformer()
	if err != nil {
		return nil, err
	}
	m := &IndicConformer{Languages: hc.Languages, Offsets: hc.Offsets, LangVocab: hc.LangVocab,
		CTCVocab: hc.CTCVocab, CTCBlank: hc.CTCVocab - 1, MaxSymbols: hc.MaxSymbols, SOS: hc.LangVocab}
	if hc.BlankTokenID != nil {
		m.CTCBlank = *hc.BlankTokenID
	}
	if hc.SOS != nil {
		m.SOS = *hc.SOS
	}
	if m.MaxSymbols <= 0 {
		m.MaxSymbols = 10
	}
	for _, l := range m.Languages {
		off, ok := m.Offsets[l]
		if !ok || off < 0 || off+m.LangVocab > m.CTCVocab {
			return nil, fmt.Errorf("LoadIndicConformer: language %q has no valid offset", l)
		}
	}
	if err := readRepoOrDirJSON(repo, "vocab.json", &m.Vocab); err != nil {
		return nil, err
	}
	for _, l := range m.Languages {
		if len(m.Vocab[l]) < m.LangVocab {
			return nil, fmt.Errorf("LoadIndicConformer: vocab.json has %d pieces for %q, want %d", len(m.Vocab[l]), l, m.LangVocab)
		}
	}
	hf, err := loadRepoSafetensors(repo)
	if err != nil {
		return nil, fmt.Errorf("LoadIndicConformer: %w", err)
	}
	if m.Enc, err = loadConformer(ec, hf, "encoder.", dev); err != nil {
		return nil, err
	}
	w := &conformerWeights{hf: hf, dev: dev}
	if m.CTC, err = w.linear("ctc_head", ec.Hidden, m.CTCVocab, true); err != nil {
		return nil, err
	}
	rows := hc.PredVocabRows
	if rows == 0 {
		rows = m.CTCVocab
	}
	if m.Trans, err = loadTransducer(w, ec.Hidden, hc.DecoderHidden, hc.DecoderLayers, rows); err != nil {
		return nil, err
	}
	m.Trans.Heads = map[string]*JointHead{}
	for _, l := range m.Languages {
		if m.Trans.Heads[l], err = loadJointHead(w, "joint.heads."+l, m.Trans.Joint, m.LangVocab+1); err != nil {
			return nil, err
		}
	}
	m.Enc.nParams += w.n
	return m, nil
}

// ParamCount counts every weight.
func (m *IndicConformer) ParamCount() int { return m.Enc.ParamCount() }

// MelConfig is the matching front end (the official preprocessor.ts).
func (m *IndicConformer) MelConfig() audio.NeMoMelConfig {
	c := audio.IndicConformerMelConfig()
	c.NMels = m.Enc.Cfg.NumMelBins
	return c
}

// Language normalises a language code; an error lists the supported ones.
func (m *IndicConformer) Language(code string) (string, error) {
	c := strings.ToLower(strings.TrimSpace(code))
	if slices.Contains(m.Languages, c) {
		return c, nil
	}
	if c == "" {
		return "", fmt.Errorf("IndicConformer needs a language (-language): one of %s", strings.Join(m.Languages, ", "))
	}
	return "", fmt.Errorf("IndicConformer: language %q not supported (one of %s)", code, strings.Join(m.Languages, ", "))
}

// DecodeCTC is the official greedy CTC: the language's columns plus the
// shared blank, argmax, collapse repeats, drop blank. Ids are local
// (0 … LangVocab-1).
func (m *IndicConformer) DecodeCTC(enc *tensor.Tensor, lang string) ([]int64, error) {
	off, ok := m.Offsets[lang]
	if !ok {
		return nil, fmt.Errorf("IndicConformer: unknown language %q", lang)
	}
	logits, err := m.CTC.Forward(enc)
	if err != nil {
		return nil, err
	}
	host, err := kHost(logits)
	if err != nil {
		return nil, err
	}
	cols := make([]int, 0, m.LangVocab+1)
	for i := range m.LangVocab {
		cols = append(cols, off+i)
	}
	cols = append(cols, m.CTCBlank)
	return ctcGreedy(host, m.CTCVocab, cols, m.LangVocab), nil
}

// DecodeRNNT is the official greedy RNN-T: the prediction network starts
// from SOS and is fed the language-local ids it emits; the language's
// joint head scores LangVocab tokens + blank.
func (m *IndicConformer) DecodeRNNT(enc *tensor.Tensor, lang string) ([]int64, error) {
	head, ok := m.Trans.Heads[lang]
	if !ok {
		return nil, fmt.Errorf("IndicConformer: unknown language %q", lang)
	}
	proj, err := m.Trans.ProjectEncoder(enc)
	if err != nil {
		return nil, err
	}
	ids, _ := m.Trans.GreedyRNNT(proj, head, m.LangVocab, m.MaxSymbols, m.SOS, nil)
	return ids, nil
}

// Transcribe encodes (NumMelBins × frames) features and decodes with
// "ctc" (default) or "rnnt".
func (m *IndicConformer) Transcribe(mel []float32, frames int, lang, decoder string) ([]int64, error) {
	enc, err := m.Enc.Encode(mel, frames)
	if err != nil {
		return nil, err
	}
	switch strings.ToLower(decoder) {
	case "", "ctc":
		return m.DecodeCTC(enc, lang)
	case "rnnt":
		return m.DecodeRNNT(enc, lang)
	}
	return nil, fmt.Errorf("IndicConformer: decoder %q (ctc or rnnt)", decoder)
}

// Text joins the language's pieces for local ids, ▁ as a space.
func (m *IndicConformer) Text(ids []int64, lang string) string {
	v := m.Vocab[lang]
	var b strings.Builder
	for _, id := range ids {
		if int(id) < len(v) {
			b.WriteString(v[id])
		}
	}
	return strings.TrimSpace(strings.ReplaceAll(b.String(), "▁", " "))
}
