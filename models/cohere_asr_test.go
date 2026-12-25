package models

import (
	"encoding/json"
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/tensor"
)

type cohereASRRef struct {
	Frames      int                             `json:"frames"`
	PromptEn    []int64                         `json:"prompt_en_verbatim"`
	PromptAuto  []int64                         `json:"prompt_auto_clean"`
	Sequence    []int64                         `json:"sequence"`
	Text        string                          `json:"text"`
	CTCCols     []int                           `json:"ctc_cols"`
	StepCols    []int                           `json:"step_cols"`
	ChunkIndex  [][2]int                        `json:"chunk_index"`
	ChunkFrames []int                           `json:"chunk_frames"`
	Texts       map[string]string               `json:"texts"`
	Words       map[string][][2]json.RawMessage `json:"words"`
	Aligned     map[string]struct {
		Text   string `json:"text"`
		Chunks []struct {
			Text      string     `json:"text"`
			Timestamp [2]float64 `json:"timestamp"`
		} `json:"chunks"`
		Unaligned []struct {
			Text string `json:"text"`
		} `json:"unaligned_words"`
		Error *string `json:"alignment_error"`
	} `json:"aligned"`
	NormCases []struct {
		Text, Main, Align, Casefold string
	} `json:"norm_cases"`
}

const cohereASRDir = "testdata/cohere-asr-tiny"

// cols picks columns of a (rows × V) row-major matrix.
func cols(x []float32, V int, c []int) []float32 {
	rows := len(x) / V
	out := make([]float32, 0, rows*len(c))
	for r := range rows {
		for _, j := range c {
			out = append(out, x[r*V+j])
		}
	}
	return out
}

// firstCols keeps the first n columns of a (rows × W) row-major matrix.
func firstCols(x []float32, W, n int) []float32 {
	rows := len(x) / W
	out := make([]float32, 0, rows*n)
	for r := range rows {
		out = append(out, x[r*W:r*W+n]...)
	}
	return out
}

// Features of transformers' CohereAsrFeatureExtractor (scripts/verify/
// ref_cohere_asr_tiny.py): dither seeded by the length, NeMo log-mel, on the
// whole clip and on the energy-split chunks of a 0.6 s clip limit.
func TestCohereASRFeatures(t *testing.T) {
	var meta cohereASRRef
	ref := loadASRRef(t, cohereASRDir, &meta)
	tk, err := LoadCohereASRTokens(cohereASRDir)
	if err != nil {
		t.Fatal(err)
	}
	samples := refF32(t, ref, "audio")
	filters := tk.Features.MelConfig().NeMoFilterBank()
	mel, frames, err := CohereASRFeatures(samples, filters, tk.Features)
	if err != nil {
		t.Fatal(err)
	}
	if frames != meta.Frames {
		t.Fatalf("%d frames, want %d", frames, meta.Frames)
	}
	want := refF32(t, ref, "features") // (128, frames+1): the padded frame is masked
	asrCmp(t, "features", mel, firstCols(want, frames+1, frames))
	// without dither the features move by more than the tolerance
	noDither := tk.Features
	noDither.Dither = 0
	plain, _, err := CohereASRFeatures(samples, filters, noDither)
	if err != nil {
		t.Fatal(err)
	}
	if rel, _ := relErr(plain, firstCols(want, frames+1, frames)); rel < 1e-5 {
		t.Errorf("dither has no effect (rel %.3g)", rel)
	}

	small := tk.Features
	small.MaxClipSec, small.OverlapSec = 0.6, 0.2
	chunks, chunked := CohereASRSplit(len(samples), samples, small)
	if !chunked || len(chunks) != len(meta.ChunkIndex) {
		t.Fatalf("%d chunks (split %v), want %d", len(chunks), chunked, len(meta.ChunkIndex))
	}
	for i, c := range chunks {
		got, n, err := CohereASRFeatures(samples[c.Start:c.End], filters, small)
		if err != nil {
			t.Fatal(err)
		}
		if n != meta.ChunkFrames[i] {
			t.Fatalf("chunk %d: %d frames, want %d", i, n, meta.ChunkFrames[i])
		}
		w := refF32(t, ref, "chunk"+string(rune('0'+i)))
		asrCmp(t, "chunk "+string(rune('0'+i)), got, firstCols(w, len(w)/128, n))
	}
}

// The tiny CohereAsrV2ForConditionalGeneration under the release's names:
// encoder output and the two blocks the alignment heads read, the heads'
// logits, every greedy step's logits and the ids.
func TestCohereASRMatchesReference(t *testing.T) {
	var meta cohereASRRef
	ref := loadASRRef(t, cohereASRDir, &meta)
	feats := refF32(t, ref, "features")
	T := meta.Frames
	mel := firstCols(feats, T+1, T)
	m, err := LoadCohereASR(cohereASRDir, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	enc, err := m.Encode(mel, T)
	if err != nil {
		t.Fatal(err)
	}
	Te := enc.Out.Dim(0)
	if Te != m.SubsampledLen(T) || Te != (T+7)/8 {
		t.Fatalf("%d encoder frames for %d features", Te, T)
	}
	D := m.Cfg.Encoder.Hidden
	for name, x := range map[string]*tensor.Tensor{"enc": enc.Out, "hidden_ts": enc.Timestamp, "hidden_wb": enc.Boundary} {
		got, err := kHost(x)
		if err != nil {
			t.Fatal(err)
		}
		want := refF32(t, ref, name)
		asrCmp(t, name, got, want[:Te*D])
	}
	ctc, err := m.WordTimestampLogits(enc)
	if err != nil {
		t.Fatal(err)
	}
	asrCmp(t, "ctc logits", cols(ctc, m.Cfg.Align.Vocab, meta.CTCCols), refF32(t, ref, "ctc_logits")[:Te*len(meta.CTCCols)])
	wb, err := m.WordBoundaryLogits(enc, mel, T)
	if err != nil {
		t.Fatal(err)
	}
	asrCmp(t, "boundary logits", wb, refF32(t, ref, "boundary_logits")[:2*T])

	np := len(meta.PromptEn)
	var steps []float32
	ids, err := m.Generate(enc.Out, meta.PromptEn, len(meta.Sequence)-np, func(l []float32) {
		steps = append(steps, cols(l, m.Cfg.Decoder.Vocab, meta.StepCols)...)
	})
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(ids, meta.Sequence[np:]) {
		t.Errorf("ids %v, want %v", ids, meta.Sequence[np:])
	}
	asrCmp(t, "step logits", steps, refF32(t, ref, "step_logits"))
}

// Prompts, decoding, the words' CTC labels and align_word_timestamps (with
// and without the word boundary logits) on the reference's own logits.
func TestCohereASRTokensAndAlignment(t *testing.T) {
	var meta cohereASRRef
	ref := loadASRRef(t, cohereASRDir, &meta)
	tk, err := LoadCohereASRTokens(cohereASRDir)
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range []struct {
		lang, mode string
		want       []int64
	}{{"en", "verbatim", meta.PromptEn}, {"", "clean", meta.PromptAuto}} {
		got, err := tk.Prompt(c.lang, c.mode)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(got, c.want) {
			t.Errorf("prompt %s/%s: %v, want %v", c.lang, c.mode, got, c.want)
		}
	}
	if _, err := tk.Prompt("xx", ""); err == nil {
		t.Error("unsupported language accepted")
	}
	if got := tk.Decode(meta.Sequence); got != meta.Text {
		t.Errorf("decode %q, want %q", got, meta.Text)
	}
	for lang, text := range meta.Texts {
		got := tk.WordLabels(text, cohereNoSpace(lang, text))
		want := meta.Words[lang]
		if len(got) != len(want) {
			t.Fatalf("%s: %d words, want %d", lang, len(got), len(want))
		}
		for i, w := range want {
			var word string
			var labels []int32
			_ = json.Unmarshal(w[0], &word)
			_ = json.Unmarshal(w[1], &labels)
			if got[i].Word != word || !slices.Equal(got[i].Labels, labels) {
				t.Errorf("%s word %d: %q %v, want %q %v", lang, i, got[i].Word, got[i].Labels, word, labels)
			}
		}
	}

	// The reference's alignment ran on its full logits; recompute them here
	// (the model test checks them against the reference).
	m, err := LoadCohereASR(cohereASRDir, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	T := meta.Frames
	mel := firstCols(refF32(t, ref, "features"), T+1, T)
	enc, err := m.Encode(mel, T)
	if err != nil {
		t.Fatal(err)
	}
	ctc, err := m.WordTimestampLogits(enc)
	if err != nil {
		t.Fatal(err)
	}
	wb, err := m.WordBoundaryLogits(enc, mel, T)
	if err != nil {
		t.Fatal(err)
	}
	for key, want := range meta.Aligned {
		lang, boundary := key, wb
		if l, ok := strings.CutSuffix(key, "_ctc"); ok {
			lang, boundary = l, nil
		}
		text := meta.Texts[lang]
		switch key {
		case "auto":
			lang, text = "", meta.Texts["zh"]
		case "generated": // too many labels for the frames: all unaligned
			lang, text = "en", meta.Text
		}
		words, unaligned, msg := tk.AlignRow(text, lang, ctc, m.Cfg.Align.Vocab, boundary, T)
		if len(words) != len(want.Chunks) || len(unaligned) != len(want.Unaligned) || (msg != "") != (want.Error != nil) {
			t.Errorf("%s: %d words, %d unaligned, error %q; want %d, %d, %v", key, len(words), len(unaligned), msg, len(want.Chunks), len(want.Unaligned), want.Error)
			continue
		}
		for i, w := range want.Chunks {
			g := words[i]
			if g.Text != w.Text || math.Abs(g.Start-w.Timestamp[0]) > 1e-9 || math.Abs(g.End-w.Timestamp[1]) > 1e-9 {
				t.Errorf("%s word %d: %q [%v %v], want %q %v", key, i, g.Text, g.Start, g.End, w.Text, w.Timestamp)
			}
		}
		t.Logf("%s: %v", key, words)
	}
}

// Both tokenizers' normalizers (Precompiled charsmap, Prepend, Replace; the
// alignment one's regexes) and casefold against HF on harder strings.
func TestCohereASRNormalizers(t *testing.T) {
	var meta cohereASRRef
	loadASRRef(t, cohereASRDir, &meta)
	tk, err := LoadCohereASRTokens(cohereASRDir)
	if err != nil {
		t.Fatal(err)
	}
	if len(meta.NormCases) == 0 {
		t.Fatal("no normalizer cases")
	}
	for _, c := range meta.NormCases {
		if got := tk.normalize(c.Text); got != c.Main {
			t.Errorf("normalize(%q) = %q, want %q", c.Text, got, c.Main)
		}
		if got := tk.alignNormalize(c.Text); got != c.Align {
			t.Errorf("alignNormalize(%q) = %q, want %q", c.Text, got, c.Align)
		}
		if got := casefold(c.Text); got != c.Casefold {
			t.Errorf("casefold(%q) = %q, want %q", c.Text, got, c.Casefold)
		}
	}
}
