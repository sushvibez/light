package models

import (
	"cmp"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
)

// TestCohereASRRealMatchesReference checks a released Cohere Transcribe 2
// checkpoint (2B or nano) against scripts/verify/ref_cohere_asr_real.py:
// LIGHT_COHERE_ASR_DIR is the snapshot, LIGHT_COHERE_ASR_REF the script's
// output. Per clip: Light's features, its encoder on them, the word timestamp
// and word boundary heads; per request: the prompt, Light's own greedy run
// (ids, text, every step's logits) and the word times of the transcript.
func TestCohereASRRealMatchesReference(t *testing.T) {
	dir, refDir := os.Getenv("LIGHT_COHERE_ASR_DIR"), os.Getenv("LIGHT_COHERE_ASR_REF")
	if dir == "" || refDir == "" {
		t.Skip("LIGHT_COHERE_ASR_DIR and LIGHT_COHERE_ASR_REF not set")
	}
	type aligned struct {
		Chunks []struct {
			Text      string     `json:"text"`
			Timestamp [2]float64 `json:"timestamp"`
		} `json:"chunks"`
		Unaligned []json.RawMessage `json:"unaligned_words"`
	}
	var meta struct {
		Clips map[string]struct {
			Seconds   float64 `json:"seconds"`
			Frames    int     `json:"frames"`
			EncFrames int     `json:"enc_frames"`
			EncodeSec float64 `json:"encode_seconds"`
		} `json:"clips"`
		Requests []struct {
			Clip       string  `json:"clip"`
			Language   string  `json:"language"`
			Mode       string  `json:"mode"`
			Prompt     []int64 `json:"prompt"`
			Sequence   []int64 `json:"sequence"`
			Text       string  `json:"text"`
			StepCols   []int   `json:"step_cols"`
			GenSec     float64 `json:"generate_seconds"`
			Aligned    aligned `json:"aligned"`
			AlignedCTC aligned `json:"aligned_ctc"`
		} `json:"requests"`
		CTCCols map[string][]int `json:"ctc_cols"`
		BF16    *struct {
			Clips map[string]struct {
				EncRel float64 `json:"enc_rel"`
			} `json:"clips"`
			Requests []struct {
				StepsRel float64 `json:"steps_rel"`
				SameIDs  bool    `json:"same_ids"`
				Text     string  `json:"text"`
			} `json:"requests"`
		} `json:"bf16"`
	}
	ref := loadASRRef(t, refDir, &meta)
	if b := meta.BF16; b != nil {
		// the yardstick for 16-bit weights: the release in BF16 against its F32
		for name, c := range b.Clips {
			t.Logf("release BF16 %s encoder: rel %.3g", name, c.EncRel)
		}
		for i, r := range b.Requests {
			t.Logf("release BF16 request %d step logits: rel %.3g, same ids as F32 %v: %q", i, r.StepsRel, r.SameIDs, r.Text)
		}
	}
	tk, err := LoadCohereASRTokens(dir)
	if err != nil {
		t.Fatal(err)
	}
	m := loadCohereASRReal(t, dir)
	filters := tk.Features.MelConfig().NeMoFilterBank()

	type clipOut struct {
		enc   *CohereEncoding
		ctc   []float32
		wb    []float32
		mel   []float32
		nMel  int
		total float64
	}
	clips := map[string]*clipOut{}
	for name, c := range meta.Clips {
		samples := refF32(t, ref, name+".audio")
		mel, frames, err := CohereASRFeatures(samples, filters, tk.Features)
		if err != nil {
			t.Fatal(err)
		}
		if frames != c.Frames {
			t.Fatalf("%s: %d frames, want %d", name, frames, c.Frames)
		}
		asrCmp(t, name+" features", mel, refF32(t, ref, name+".features"))
		te := time.Now()
		enc, err := m.Encode(mel, frames)
		if err != nil {
			t.Fatal(err)
		}
		encSec := time.Since(te).Seconds()
		Te := enc.Out.Dim(0)
		if Te != c.EncFrames {
			t.Fatalf("%s: %d encoder frames, want %d", name, Te, c.EncFrames)
		}
		got, err := kHost(enc.Out)
		if err != nil {
			t.Fatal(err)
		}
		asrCmp(t, name+" encoder", got, refF32(t, ref, name+".enc"))
		ctc, err := m.WordTimestampLogits(enc)
		if err != nil {
			t.Fatal(err)
		}
		asrCmp(t, name+" ctc logits", cols(ctc, m.Cfg.Align.Vocab, meta.CTCCols[name]), refF32(t, ref, name+".ctc"))
		wb, err := m.WordBoundaryLogits(enc, mel, frames)
		if err != nil {
			t.Fatal(err)
		}
		asrCmp(t, name+" boundary logits", wb, refF32(t, ref, name+".boundary"))
		t.Logf("%s: %.2f s of audio, encoder %.2f s (transformers %.2f s)", name, c.Seconds, encSec, c.EncodeSec)
		clips[name] = &clipOut{enc: enc, ctc: ctc, wb: wb, mel: mel, nMel: frames, total: c.Seconds}
	}

	var words, exact, worst = 0, 0, 0.0
	for i, r := range meta.Requests {
		c := clips[r.Clip]
		prompt, err := tk.Prompt(r.Language, r.Mode)
		if err != nil {
			t.Fatal(err)
		}
		if !equalI64(prompt, r.Prompt) {
			t.Errorf("request %d prompt %v, want %v", i, prompt, r.Prompt)
		}
		want := r.Sequence[len(r.Prompt):]
		var steps []float32
		tg := time.Now()
		ids, err := m.Generate(c.enc.Out, prompt, len(want), func(l []float32) {
			steps = append(steps, cols(l, m.Cfg.Decoder.Vocab, r.StepCols)...)
		})
		if err != nil {
			t.Fatal(err)
		}
		genSec := time.Since(tg).Seconds()
		if !equalI64(ids, want) {
			t.Errorf("request %d (%s %s %s): ids\n %v\nwant\n %v", i, r.Clip, r.Language, r.Mode, ids, want)
			continue
		}
		asrCmp(t, "request "+string(rune('0'+i))+" step logits", steps, refF32(t, ref, "req"+string(rune('0'+i))+".steps"))
		text := tk.Decode(ids)
		if text != r.Text {
			t.Errorf("request %d text %q, want %q", i, text, r.Text)
		}
		t.Logf("request %d (%s, %q, %s): %d tokens in %.2f s (transformers %.2f s): %q", i, r.Clip, r.Language, r.Mode,
			len(ids), genSec, r.GenSec, text)
		for _, a := range []struct {
			name string
			wb   []float32
			want aligned
		}{{"words", c.wb, r.Aligned}, {"words (ctc only)", nil, r.AlignedCTC}} {
			got, unaligned, msg := tk.AlignRow(text, r.Language, c.ctc, m.Cfg.Align.Vocab, a.wb, c.nMel)
			if len(got) != len(a.want.Chunks) || len(unaligned) != len(a.want.Unaligned) {
				t.Errorf("request %d %s: %d timed, %d unaligned (%s); want %d, %d", i, a.name, len(got), len(unaligned), msg,
					len(a.want.Chunks), len(a.want.Unaligned))
				continue
			}
			for j, w := range a.want.Chunks {
				g := got[j]
				d := max(math.Abs(g.Start-w.Timestamp[0]), math.Abs(g.End-w.Timestamp[1]))
				words++
				if d < 1e-6 {
					exact++
				}
				worst = max(worst, d)
				if g.Text != w.Text || d > 0.08 {
					t.Errorf("request %d %s %d: %q [%.2f %.2f], want %q %v", i, a.name, j, g.Text, g.Start, g.End, w.Text, w.Timestamp)
				}
			}
			if len(got) > 0 {
				t.Logf("  %s: %v ... %v", a.name, got[0], got[len(got)-1])
			}
		}
	}
	t.Logf("word times: %d of %d equal, largest difference %.3f s", exact, words, worst)
}

// loadCohereASRReal loads the checkpoint at F32, or with
// LIGHT_COHERE_ASR_W16=1 with its matmul weights kept at BF16 (as light
// transcribe does by default).
func loadCohereASRReal(t *testing.T, dir string) *CohereASR {
	t.Helper()
	t0 := time.Now()
	var m *CohereASR
	load := func() (err error) { m, err = LoadCohereASR(dir, device.CPU()); return }
	var err error
	if os.Getenv("LIGHT_COHERE_ASR_W16") == "1" {
		err = nn.WithWeightStorage16(dtype.BF16, load)
	} else {
		err = load()
	}
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("loaded %d parameters in %v (w16 %v)", m.ParamCount(), time.Since(t0).Round(time.Millisecond),
		os.Getenv("LIGHT_COHERE_ASR_W16") == "1")
	return m
}

type cohereAligned struct {
	Chunks []struct {
		Text      string     `json:"text"`
		Timestamp [2]float64 `json:"timestamp"`
	} `json:"chunks"`
	Unaligned []struct {
		Text  string `json:"text"`
		Index int    `json:"index"`
	} `json:"unaligned_words"`
	Error *string `json:"alignment_error"`
}

// cmpCohereWords compares timed words with the processor's; returns words
// compared, equal and the largest difference in seconds.
func cmpCohereWords(t *testing.T, name string, got []CohereASRWord, unaligned []string, want cohereAligned) (n, exact int, worst float64) {
	t.Helper()
	if len(got) != len(want.Chunks) || len(unaligned) != len(want.Unaligned) {
		t.Errorf("%s: %d timed, %d unaligned; want %d, %d", name, len(got), len(unaligned), len(want.Chunks), len(want.Unaligned))
		return
	}
	for j, u := range want.Unaligned {
		if unaligned[j] != u.Text {
			t.Errorf("%s unaligned %d: %q, want %q", name, j, unaligned[j], u.Text)
		}
	}
	for j, w := range want.Chunks {
		g := got[j]
		d := max(math.Abs(g.Start-w.Timestamp[0]), math.Abs(g.End-w.Timestamp[1]))
		n++
		if d < 1e-6 {
			exact++
		}
		worst = max(worst, d)
		if g.Text != w.Text || d > 0.08 {
			t.Errorf("%s %d: %q [%.2f %.2f], want %q %v", name, j, g.Text, g.Start, g.End, w.Text, w.Timestamp)
		}
	}
	return
}

// TestCohereASRLongRealMatchesReference checks long audio (split into
// chunks) against scripts/verify/ref_cohere_asr_long_real.py:
// LIGHT_COHERE_ASR_DIR is the snapshot, LIGHT_COHERE_ASR_LONG_REF the
// script's output. The split, per chunk the features, encoder, both heads
// and Light's own greedy run (ids, text), the joined text, the word times of
// the chunk transcripts (shifted by each chunk's start) and given texts
// aligned across the chunks (AlignAcross), with and without the boundary
// head.
func TestCohereASRLongRealMatchesReference(t *testing.T) {
	dir, refDir := os.Getenv("LIGHT_COHERE_ASR_DIR"), os.Getenv("LIGHT_COHERE_ASR_LONG_REF")
	if dir == "" || refDir == "" {
		t.Skip("LIGHT_COHERE_ASR_DIR and LIGHT_COHERE_ASR_LONG_REF not set")
	}
	var meta struct {
		Seconds float64 `json:"seconds"`
		Chunks  []int   `json:"chunk_samples"`
		Prompt  []int64 `json:"prompt"`
		GenSec  float64 `json:"generate_seconds"`
		Text    string  `json:"text"`
		Rows    []struct {
			Frames      int     `json:"frames"`
			EncFrames   int     `json:"enc_frames"`
			EncF32VsF64 float64 `json:"enc_f32_vs_f64"`
			Sequence    []int64 `json:"sequence"`
			Text        string  `json:"text"`
		} `json:"rows"`
		Aligns []struct {
			Name       string        `json:"name"`
			Text       *string       `json:"text"`
			Aligned    cohereAligned `json:"aligned"`
			AlignedCTC cohereAligned `json:"aligned_ctc"`
		} `json:"aligns"`
		CTCCols []int `json:"ctc_cols"`
	}
	ref := loadASRRef(t, refDir, &meta)
	tk, err := LoadCohereASRTokens(dir)
	if err != nil {
		t.Fatal(err)
	}
	m := loadCohereASRReal(t, dir)
	filters := tk.Features.MelConfig().NeMoFilterBank()
	samples := refF32(t, ref, "audio")
	chunks, chunked := CohereASRSplit(len(samples), samples, tk.Features)
	if !chunked || len(chunks) != len(meta.Chunks) {
		t.Fatalf("%d chunks (chunked %v), want %d", len(chunks), chunked, len(meta.Chunks))
	}
	for i, c := range chunks {
		if c.End-c.Start != meta.Chunks[i] {
			t.Fatalf("chunk %d: %d samples, want %d", i, c.End-c.Start, meta.Chunks[i])
		}
	}
	prompt, err := tk.Prompt("en", "verbatim")
	if err != nil {
		t.Fatal(err)
	}
	if !equalI64(prompt, meta.Prompt) {
		t.Errorf("prompt %v, want %v", prompt, meta.Prompt)
	}
	var across []CohereASRChunkLogits
	var acrossCTC []CohereASRChunkLogits
	var texts []string
	var words, wordsCTC []CohereASRWord
	offset := 0.0
	hop := float64(tk.Features.Hop) / float64(tk.Features.SamplingRate)
	var encSec, genSec float64
	for i, c := range chunks {
		row := meta.Rows[i]
		mel, frames, err := CohereASRFeatures(samples[c.Start:c.End], filters, tk.Features)
		if err != nil {
			t.Fatal(err)
		}
		if frames != row.Frames {
			t.Fatalf("chunk %d: %d frames, want %d", i, frames, row.Frames)
		}
		p := fmt.Sprintf("c%d.", i)
		asrCmp(t, p+"features", mel, refF32(t, ref, p+"features"))
		te := time.Now()
		enc, err := m.Encode(mel, frames)
		if err != nil {
			t.Fatal(err)
		}
		encSec += time.Since(te).Seconds()
		got, err := kHost(enc.Out)
		if err != nil {
			t.Fatal(err)
		}
		// against the F64 encoder, within 3x the release's own F32 distance from
		// it (1e-4 at least): a few ill-conditioned frames (the residual stream
		// nearly cancelling before the final norm) put any F32 run 1e-4 off
		want64 := refF32(t, ref, p+"enc64")
		rel64, _ := relErr(got, want64)
		tol := max(asrRelTol, 3*row.EncF32VsF64)
		t.Logf("%sencoder: rel %.3g to F64 (the release's F32: %.3g)", p, rel64, row.EncF32VsF64)
		if !(rel64 <= tol) {
			t.Errorf("%sencoder: rel %.3g to F64 > %.3g", p, rel64, tol)
			logWorstFrames(t, p+"encoder", got, want64, m.Cfg.Encoder.Hidden)
		}
		name := "enc"
		if _, padded := ref[p+"enc_alone"]; padded {
			// padded in the release's batch, which moves its last layers: its
			// encoder run alone
			rel, _ := relErr(got, refF32(t, ref, p+"enc"))
			t.Logf("%sencoder: rel %.3g to the release's padded batch row", p, rel)
			name = "enc_alone"
		}
		rel, _ := relErr(got, refF32(t, ref, p+name))
		t.Logf("%sencoder: rel %.3g to the release's F32", p, rel)
		ctc, err := m.WordTimestampLogits(enc)
		if err != nil {
			t.Fatal(err)
		}
		asrCmp(t, p+"ctc logits", cols(ctc, m.Cfg.Align.Vocab, meta.CTCCols), refF32(t, ref, p+"ctc"))
		wb, err := m.WordBoundaryLogits(enc, mel, frames)
		if err != nil {
			t.Fatal(err)
		}
		asrCmp(t, p+"boundary logits", wb, refF32(t, ref, p+"boundary"))
		tg := time.Now()
		ids, err := m.Generate(enc.Out, prompt, 0, nil)
		if err != nil {
			t.Fatal(err)
		}
		genSec += time.Since(tg).Seconds()
		if !equalI64(ids, row.Sequence) {
			t.Errorf("chunk %d ids\n %v\nwant\n %v", i, ids, row.Sequence)
		}
		text := tk.Decode(ids)
		if text != row.Text {
			t.Errorf("chunk %d text %q, want %q", i, text, row.Text)
		}
		t.Logf("chunk %d: %.2f s, %d tokens: %q", i, float64(c.End-c.Start)/16000, len(ids), text)
		if s := strings.TrimSpace(text); s != "" {
			texts = append(texts, s)
		}
		for _, a := range []struct {
			wb  []float32
			dst *[]CohereASRWord
		}{{wb, &words}, {nil, &wordsCTC}} {
			ws, _, msg := tk.AlignRow(text, "en", ctc, m.Cfg.Align.Vocab, a.wb, frames)
			if msg != "" {
				t.Logf("chunk %d: %s", i, msg)
			}
			for _, w := range ws {
				w.Start = math.Round((offset+w.Start)*100) / 100
				w.End = math.Round((offset+w.End)*100) / 100
				*a.dst = append(*a.dst, w)
			}
		}
		offset += float64(frames) * hop
		across = append(across, CohereASRChunkLogits{CTC: ctc, Boundary: wb, SpecFrames: frames})
		acrossCTC = append(acrossCTC, CohereASRChunkLogits{CTC: ctc, SpecFrames: frames})
	}
	if joined := strings.Join(texts, " "); joined != meta.Text {
		t.Errorf("joined text %q, want %q", joined, meta.Text)
	}
	t.Logf("%.1f s in %d chunks: encoder %.1f s, decoding %.1f s (transformers generate %.1f s, batched)",
		meta.Seconds, len(chunks), encSec, genSec, meta.GenSec)
	var n, exact int
	var worst float64
	for _, a := range meta.Aligns {
		for _, v := range []struct {
			name  string
			ch    []CohereASRChunkLogits
			rowWs []CohereASRWord
			want  cohereAligned
		}{{a.Name, across, words, a.Aligned}, {a.Name + " (ctc only)", acrossCTC, wordsCTC, a.AlignedCTC}} {
			var got []CohereASRWord
			var unaligned []string
			msg := ""
			if a.Text == nil {
				got = v.rowWs // the chunk transcripts, one per row
			} else {
				got, unaligned, msg = tk.AlignAcross(*a.Text, "en", v.ch, m.Cfg.Align.Vocab)
				want := ""
				if v.want.Error != nil {
					want = *v.want.Error
				}
				if msg != want {
					t.Errorf("%s: error %q, want %q", v.name, msg, want)
				}
			}
			cn, ce, cw := cmpCohereWords(t, v.name, got, unaligned, v.want)
			n, exact, worst = n+cn, exact+ce, max(worst, cw)
			if len(got) > 0 {
				t.Logf("%s: %d words, %v ... %v; %d unaligned", v.name, len(got), got[0], got[len(got)-1], len(unaligned))
			}
		}
	}
	t.Logf("word times: %d of %d equal, largest difference %.3f s", exact, n, worst)
}

// logWorstFrames logs the rows (frames) of a (frames × D) output furthest
// from the reference, relative to the reference's norm per row.
func logWorstFrames(t *testing.T, name string, got, want []float32, D int) {
	t.Helper()
	type fr struct {
		i   int
		rel float64
	}
	var all []fr
	for i := 0; i*D < len(want); i++ {
		r, _ := relErr(got[i*D:(i+1)*D], want[i*D:(i+1)*D])
		all = append(all, fr{i, r})
	}
	slices.SortFunc(all, func(a, b fr) int { return cmp.Compare(b.rel, a.rel) })
	t.Logf("%s: %d frames, worst %v", name, len(all), all[:min(6, len(all))])
}

func equalI64(a, b []int64) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}
