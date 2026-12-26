package models

import (
	"encoding/json"
	"math"
	"os"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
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
	}
	ref := loadASRRef(t, refDir, &meta)
	tk, err := LoadCohereASRTokens(dir)
	if err != nil {
		t.Fatal(err)
	}
	t0 := time.Now()
	m, err := LoadCohereASR(dir, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("loaded %d parameters in %v", m.ParamCount(), time.Since(t0).Round(time.Millisecond))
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
