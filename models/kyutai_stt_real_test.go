package models

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/sushvibez/light/audio"
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

type kyutaiSTTRealRun struct {
	Tokens []int64         `json:"tokens"`
	Text   string          `json:"text"`
	Words  []KyutaiSTTWord `json:"words"`
	Steps  float64         `json:"steps_per_second"`
}

type kyutaiSTTRealRef struct {
	InputRate int              `json:"input_sample_rate"`
	Offset    float64          `json:"offset_seconds"`
	Prefix    int              `json:"n_prefix_chunks"`
	Suffix    int              `json:"n_suffix_chunks"`
	BF16      kyutaiSTTRealRun `json:"bf16"`
	F32       kyutaiSTTRealRun `json:"f32"`
}

// TestKyutaiSTTRealMatchesReference compares Light with the release's own
// code (scripts/verify/ref_kyutai_stt_real.py) on a real clip:
//
//   - Mimi: Light's streaming codes for the reference's 24 kHz audio, chunk
//     by chunk as the script feeds them, against moshi's;
//   - the LM teacher-forced on moshi's codes and the F32 run's tokens:
//     every step's text logits against the F32 reference's;
//   - Light's own free run (its Mimi codes, its LM, greedy, pushed 80 ms
//     at a time): tokens, text and word times equal to the script as
//     released (BF16 LM) or to its F32 run;
//   - with LIGHT_KYUTAI_STT_CLIP, audio.ResampleFrac of the clip against
//     the script's julius output.
//
// LIGHT_KYUTAI_STT_DIR is the release folder, LIGHT_KYUTAI_STT_REF the
// script's output folder, LIGHT_KYUTAI_STT_W the LM weights (bf16, f32,
// q8; default bf16).
func TestKyutaiSTTRealMatchesReference(t *testing.T) {
	dir, refDir := os.Getenv("LIGHT_KYUTAI_STT_DIR"), os.Getenv("LIGHT_KYUTAI_STT_REF")
	if dir == "" || refDir == "" {
		t.Skip("set LIGHT_KYUTAI_STT_DIR and LIGHT_KYUTAI_STT_REF")
	}
	raw, err := os.ReadFile(filepath.Join(refDir, "ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	var ref kyutaiSTTRealRef
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	f, err := os.Open(filepath.Join(refDir, "ref.safetensors"))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	rt, _, err := safetensors.Load(f, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	audio24 := tensor.MustSlice[float32](rt["audio24"])
	refCodes := tensor.MustSlice[int64](rt["codes"])
	logits := tensor.MustSlice[float32](rt["logits_f32"])

	wdt := dtype.BF16
	switch strings.ToLower(os.Getenv("LIGHT_KYUTAI_STT_W")) {
	case "f32":
		wdt = dtype.F32
	case "q8":
		wdt = dtype.Q8_0
	}
	t0 := time.Now()
	m, err := LoadKyutaiSTT(dir, device.CPU(), KyutaiSTTOptions{WeightDType: wdt})
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("loaded (%v LM weights) in %.1fs; prefix %d, suffix %d frames, offset %.2fs", wdt, time.Since(t0).Seconds(),
		m.Cfg.PrefixFrames(), m.Cfg.SuffixFrames(), m.Cfg.OffsetSeconds())
	if m.Cfg.PrefixFrames() != ref.Prefix || m.Cfg.SuffixFrames() != ref.Suffix || m.Cfg.OffsetSeconds() != ref.Offset {
		t.Fatalf("prefix/suffix/offset %d/%d/%.2f, reference %d/%d/%.2f", m.Cfg.PrefixFrames(), m.Cfg.SuffixFrames(),
			m.Cfg.OffsetSeconds(), ref.Prefix, ref.Suffix, ref.Offset)
	}
	nq, steps := m.Cfg.NQ, len(ref.BF16.Tokens)
	if len(refCodes) != steps*nq {
		t.Fatalf("%d reference codes for %d steps", len(refCodes), steps)
	}

	if clip := os.Getenv("LIGHT_KYUTAI_STT_CLIP"); clip != "" {
		x, rate, err := audio.ReadWAV(clip)
		if err != nil {
			t.Fatal(err)
		}
		y, err := audio.ResampleFrac(x, rate, m.SampleRate())
		if err != nil {
			t.Fatal(err)
		}
		if len(y) != len(audio24) {
			t.Fatalf("resampled %d samples, julius %d", len(y), len(audio24))
		}
		worst := 0.0
		for i := range y {
			worst = max(worst, math.Abs(float64(y[i]-audio24[i])))
		}
		t.Logf("ResampleFrac %d→%d Hz: max |diff| vs julius %.2e over %d samples", rate, m.SampleRate(), worst, len(y))
		if worst > 1e-4 {
			t.Errorf("resampling differs by %.2e", worst)
		}
	}

	// Mimi codes, chunk by chunk.
	fs := m.FrameSamples()
	padded := append(slices.Clone(audio24), make([]float32, (fs-len(audio24)%fs)%fs)...)
	chunks := append(make([]float32, m.Cfg.PrefixFrames()*fs), padded...)
	chunks = append(chunks, make([]float32, m.Cfg.SuffixFrames()*fs)...)
	if len(chunks)/fs != steps {
		t.Fatalf("%d chunks, the reference ran %d steps", len(chunks)/fs, steps)
	}
	cs := m.Mimi.NewMoshiStream()
	perCB := make([]int, nq)
	firstBad := -1
	tm := time.Now()
	for i := range steps {
		x, _ := tensor.New(slices.Clone(chunks[i*fs:(i+1)*fs]), []int{1, 1, fs}, device.CPU())
		c, err := cs.EncodeStep(x, nq)
		if err != nil {
			t.Fatal(err)
		}
		got := tensor.MustSlice[int64](c)
		for k := range nq {
			if got[k] != refCodes[i*nq+k] {
				perCB[k]++
				if firstBad < 0 {
					firstBad = i
				}
			}
		}
	}
	mimiSec := time.Since(tm).Seconds()
	bad := 0
	for _, n := range perCB {
		bad += n
	}
	t.Logf("Mimi: %d/%d codes equal moshi's (%d frames x %d codebooks; first difference at frame %d; per codebook %v); %.1f ms/frame",
		steps*nq-bad, steps*nq, steps, nq, firstBad, perCB, 1000*mimiSec/float64(steps))
	if perCB[0] > 0 {
		t.Errorf("semantic codebook differs at %d frames", perCB[0])
	}

	// LM teacher-forced on moshi's codes and the F32 run's tokens.
	s := m.NewStream()
	V := m.Cfg.TextCard
	worst, argmaxSame := 0.0, 0
	tl := time.Now()
	for i := range steps {
		prev := int64(-1)
		if i > 0 {
			prev = ref.F32.Tokens[i-1]
		}
		_, row, err := s.StepCodes(refCodes[i*nq:(i+1)*nq], prev)
		if err != nil {
			t.Fatal(err)
		}
		want := logits[i*V : (i+1)*V]
		scale := 0.0
		for _, v := range want {
			scale = max(scale, math.Abs(float64(v)))
		}
		for j := range row {
			worst = max(worst, math.Abs(float64(row[j]-want[j]))/scale)
		}
		if Argmax(row) == Argmax(want) {
			argmaxSame++
		}
	}
	lmSec := time.Since(tl).Seconds()
	t.Logf("LM teacher-forced: text logits worst |diff|/max|ref| %.2e, argmax equal at %d/%d steps; %.1f ms/step",
		worst, argmaxSame, steps, 1000*lmSec/float64(steps))
	tol := 1e-3
	if wdt == dtype.Q8_0 {
		tol = 0.1
	}
	if worst > tol {
		t.Errorf("text logits differ by %.2e (tolerance %.0e)", worst, tol)
	}

	// Light's own free run, streamed in 80 ms pushes as a live source would.
	tf := time.Now()
	st := m.NewStream()
	var toks []int64
	var words []KyutaiSTTWord
	var text strings.Builder
	for off := 0; off < len(audio24); off += fs {
		u, err := st.Push(audio24[off:min(off+fs, len(audio24))])
		if err != nil {
			t.Fatal(err)
		}
		toks, words = append(toks, u.Tokens...), append(words, u.Words...)
		text.WriteString(u.Text)
	}
	u, err := st.Flush()
	if err != nil {
		t.Fatal(err)
	}
	toks, words = append(toks, u.Tokens...), append(words, u.Words...)
	text.WriteString(u.Text)
	wall := time.Since(tf).Seconds()
	audioSec := float64(len(audio24)) / float64(m.SampleRate())
	t.Logf("free run: %d steps in %.1fs: %.2f steps/s, %.2fx real time (%.1fs of audio); the release's script on this machine: %.2f steps/s (BF16), %.2f (F32)",
		len(toks), wall, float64(len(toks))/wall, audioSec/wall, audioSec, ref.BF16.Steps, ref.F32.Steps)
	if !slices.Equal(words, m.Words(toks)) {
		t.Errorf("streamed words differ from the whole-sequence words")
	}
	// Against the script as released (BF16 LM) and its F32 run: on long
	// audio the two differ at a few near-tied steps, and Light (F32
	// activations) may side with either; it must equal one of them.
	match := ""
	for _, r := range []struct {
		name string
		run  kyutaiSTTRealRun
	}{{"BF16", ref.BF16}, {"F32", ref.F32}} {
		same := 0
		for i := range min(len(toks), len(r.run.Tokens)) {
			if toks[i] == r.run.Tokens[i] {
				same++
			}
		}
		wsame := 0
		for i := range min(len(words), len(r.run.Words)) {
			w, x := words[i], r.run.Words[i]
			if w.Text == x.Text && math.Abs(w.Start-x.Start) < 1e-5 && math.Abs(w.End-x.End) < 1e-5 {
				wsame++
			}
		}
		t.Logf("vs the release's %s run: tokens %d/%d equal, text equal %v, words %d/%d equal (Light %d)",
			r.name, same, len(r.run.Tokens), text.String() == r.run.Text, wsame, len(r.run.Words), len(words))
		if match == "" && slices.Equal(toks, r.run.Tokens) && text.String() == r.run.Text && wsame == len(r.run.Words) && len(words) == wsame {
			match = r.name
		}
	}
	if match == "" {
		t.Errorf("tokens, text or words differ from both of the release's runs; text %q", text.String())
		for i := range min(len(words), len(ref.BF16.Words)) {
			w, r := words[i], ref.BF16.Words[i]
			if w.Text != r.Text || math.Abs(w.Start-r.Start) > 1e-5 || math.Abs(w.End-r.End) > 1e-5 {
				t.Logf("word %d: %q %.2f-%.2f, release (BF16) %q %.2f-%.2f", i, w.Text, w.Start, w.End, r.Text, r.Start, r.End)
			}
		}
	} else {
		t.Logf("tokens, text and all %d word times equal the release's %s run", len(words), match)
	}
	if len(words) > 0 {
		t.Logf("words: %d, last %+v", len(words), words[len(words)-1])
	}
}
