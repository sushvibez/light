package models

import (
	"github.com/sushvibez/light/internal/testfix"
	"path/filepath"
	"slices"
	"testing"

	"github.com/sushvibez/light/audio"
	"github.com/sushvibez/light/internal/devtest"
	"github.com/sushvibez/light/tensor"
)

type indicWhisperRef struct {
	IDsHi       []int          `json:"ids_hi"`
	IDsOr       []int          `json:"ids_or"`
	IDsAuto     []int          `json:"ids_auto"`
	Detected    string         `json:"detected"`
	MaxNew      int            `json:"max_new_tokens"`
	Sentence    string         `json:"sentence"`
	SentenceIDs []int32        `json:"sentence_ids"`
	Langs       map[string]int `json:"langs"`
	NoTS        int            `json:"notimestamps"`
	Transcribe  int            `json:"transcribe"`
}

// A tiny checkpoint laid out as AI4Bharat's IndicWhisper releases
// (scripts/verify/ref_indicwhisper.py: FP16 pytorch_model.bin, vocab.json
// + merges.txt + added_tokens.json and no tokenizer.json, a
// generation_config.json without lang_to_id) against transformers'
// WhisperForConditionalGeneration on CPU, WebGPU and Metal: the language and task
// ids read from the added tokens, features, encoder output, first-step
// logits, greedy ids for Hindi, Odia (no language token) and language
// detection, and the tokenizer on a sentence.
func TestIndicWhisperLayoutMatchesReference(t *testing.T) {
	dir := testfix.Path(filepath.Join("testdata", "indicwhisper-tiny"))
	var meta indicWhisperRef
	ref := loadASRRef(t, filepath.Join(dir, "ref"), &meta)
	samples := refF32(t, ref, "audio")
	head := refF32(t, ref, "mel_head")
	padV := refF32(t, ref, "mel_pad")[0]
	H := len(head) / 80
	F := audio.WhisperFrames
	mel := make([]float32, 80*F)
	for b := range 80 {
		copy(mel[b*F:], head[b*H:(b+1)*H])
		for f := H; f < F; f++ {
			mel[b*F+f] = padV
		}
	}

	filters, err := LoadWhisperMelFilters(dir)
	if err != nil {
		t.Fatal(err)
	}
	own, err := audio.LogMel(samples, filters)
	if err != nil {
		t.Fatal(err)
	}
	// WhisperFeatureExtractor's numpy STFT is not Light's FFT: a looser bar
	// than asrRelTol (the encoder below runs on the reference features).
	if rel, mx := relErr(own, mel); !(rel <= 1e-3) {
		t.Errorf("features: relative error %.3g (max %.3g) > 1e-3", rel, mx)
	} else {
		t.Logf("features: rel %.3g, max abs %.3g", rel, mx)
	}

	tok, err := LoadWhisperTokenizer(dir)
	if err != nil {
		t.Fatal(err)
	}
	if ids := tok.Encode(meta.Sentence); !slices.Equal(ids, meta.SentenceIDs) {
		t.Errorf("encode %q: %v, want %v", meta.Sentence, ids, meta.SentenceIDs)
	}
	if text := tok.Decode(meta.SentenceIDs); text != meta.Sentence {
		t.Errorf("decode: %q, want %q", text, meta.Sentence)
	}

	for _, dev := range devtest.AddMetal(codecDevices()) {
		t.Run(dev.Kind().String(), func(t *testing.T) {
			devtest.TraceFallbacks(t, dev)
			m, err := LoadWhisperFromHF(dir, dev)
			if err != nil {
				t.Fatal(err)
			}
			c := m.Cfg
			if !c.IsMultilingual || c.NoTimestamps != meta.NoTS || c.TaskToID["transcribe"] != meta.Transcribe || len(c.LangToID) != len(meta.Langs) {
				t.Fatalf("config from added tokens: multilingual %v, notimestamps %d, tasks %v, %d languages; want %d, %d, %d",
					c.IsMultilingual, c.NoTimestamps, c.TaskToID, len(c.LangToID), meta.NoTS, meta.Transcribe, len(meta.Langs))
			}
			for l, id := range meta.Langs {
				if c.LangToID[l] != id {
					t.Errorf("language %s: id %d, want %d", l, c.LangToID[l], id)
				}
			}
			melT, err := tensor.New(mel, []int{1, 80, F}, dev)
			if err != nil {
				t.Fatal(err)
			}
			enc, err := m.Encode(melT)
			if err != nil {
				t.Fatal(err)
			}
			got, err := kHost(enc)
			if err != nil {
				t.Fatal(err)
			}
			want := refF32(t, ref, "enc_head")
			asrCmp(t, "encoder", got[:len(want)], want)

			prompt, err := m.Prompt(TranscribeOpts{Language: "hi"})
			if err != nil {
				t.Fatal(err)
			}
			cache, err := m.NewDecoderCache(enc)
			if err != nil {
				t.Fatal(err)
			}
			row, err := m.decodeRow(prompt, enc, cache)
			if err != nil {
				t.Fatal(err)
			}
			asrCmp(t, "first logits", row, refF32(t, ref, "logits_hi"))

			for _, r := range []struct {
				lang string
				ids  []int
			}{{"hi", meta.IDsHi}, {"or", meta.IDsOr}, {"none", meta.IDsOr}, {"", meta.IDsAuto}} {
				ids, err := m.TranscribeEncoded(enc, TranscribeOpts{Language: r.lang, MaxTokens: meta.MaxNew})
				if err != nil {
					t.Fatal(err)
				}
				asrIDs(t, "language "+r.lang, ids, r.ids)
			}
			if _, err := m.Prompt(TranscribeOpts{Language: "xx"}); err == nil {
				t.Error("unknown language accepted")
			}
		})
	}
}
