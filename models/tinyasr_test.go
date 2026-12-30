package models

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"testing"
)

// The tiny random-weight TinyASR checkpoints of
// scripts/verify/make_tinyasr_fixture.py, checked against the release's
// Rust library (scripts/verify/ref_tinyasr_real.py fixture): its
// features, front end, encoder output, greedy and beam-4 tokens and the
// streaming pass, on the float32 folder, the f32 .tzf and the int4/int8
// .tzf (dequantized; the reference with TINYASR_INT8=0, its f32 path).
const tinyASRDir = "testdata/tinyasr-tiny"

func taReadF32(t *testing.T, path string) []float32 {
	t.Helper()
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	v := make([]float32, len(raw)/4)
	for i := range v {
		v[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[4*i:]))
	}
	return v
}

func taMaxDiff(a, b []float32) float64 {
	if len(a) != len(b) {
		return math.Inf(1)
	}
	var d float64
	for i := range a {
		d = max(d, math.Abs(float64(a[i]-b[i])))
	}
	return d
}

func taMaxAbs(a []float32) float64 {
	var d float64
	for _, v := range a {
		d = max(d, math.Abs(float64(v)))
	}
	return d
}

func TestTinyASRLoadForms(t *testing.T) {
	for _, kind := range []string{"tdt", "rnnt"} {
		dir := filepath.Join(tinyASRDir, kind)
		folder, err := LoadTinyASR(dir)
		if err != nil {
			t.Fatal(err)
		}
		tzf, err := LoadTinyASR(filepath.Join(dir, "model.tzf"))
		if err != nil {
			t.Fatal(err)
		}
		q, err := LoadTinyASR(filepath.Join(dir, "model-q.tzf"))
		if err != nil {
			t.Fatal(err)
		}
		if q.Quantized == 0 || tzf.Quantized != 0 {
			t.Fatalf("%s: quantized tensors %d (q) %d (f32)", kind, q.Quantized, tzf.Quantized)
		}
		if folder.IsTDT() != (kind == "tdt") || folder.HasLSTM() != (kind == "tdt") {
			t.Fatalf("%s: TDT %v LSTM %v", kind, folder.IsTDT(), folder.HasLSTM())
		}
		audio := taReadF32(t, filepath.Join(tinyASRDir, "audio.f32"))
		for lang := range folder.Langs {
			e1, n1, _ := folder.EncodeAudio(audio, lang)
			e2, n2, _ := tzf.EncodeAudio(audio, lang)
			e3, _, _ := q.EncodeAudio(audio, lang)
			if n1 != n2 || taMaxDiff(e1, e2) != 0 {
				t.Fatalf("%s lang %d: folder and .tzf encoders differ (%d vs %d frames, %g)", kind, lang, n1, n2, taMaxDiff(e1, e2))
			}
			if d := taMaxDiff(e1, e3); math.IsNaN(d) || d > taMaxAbs(e1) {
				t.Fatalf("%s lang %d: quantized encoder off by %g (scale %g)", kind, lang, d, taMaxAbs(e1))
			}
			g := folder.Search(e1, n1, lang, 1)
			b := folder.Search(e1, n1, lang, 4)
			t.Logf("%s lang %d (%s): %d frames, greedy %d tokens, beam %d tokens: %q", kind, lang, folder.Langs[lang].Code, n1, len(g), len(b), TinyASRText(folder.Words(b, lang, 0, 0, true)))
		}
	}
}

// tinyASRRefToken is a token as the reference dump writes it.
type tinyASRRefToken struct {
	ID    int32   `json:"id"`
	Frame int     `json:"frame"`
	LogP  float32 `json:"logp"`
}

func tokensEqual(a []TinyASRToken, b []tinyASRRefToken) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i].ID != b[i].ID || a[i].Frame != b[i].Frame {
			return false
		}
	}
	return true
}

// firstTokenDiff names the first token (id@frame) that differs.
func firstTokenDiff(a []TinyASRToken, b []tinyASRRefToken) string {
	for i := range min(len(a), len(b)) {
		if a[i].ID != b[i].ID || a[i].Frame != b[i].Frame {
			return fmt.Sprintf("token %d: light %d@%d (logp %.4f), ref %d@%d (logp %.4f)", i, a[i].ID, a[i].Frame, a[i].LogP, b[i].ID, b[i].Frame, b[i].LogP)
		}
	}
	return fmt.Sprintf("lengths %d vs %d", len(a), len(b))
}

func tokIDs(a []TinyASRToken) []int32 {
	out := make([]int32, len(a))
	for i, x := range a {
		out[i] = x.ID
	}
	return out
}

func refIDs(a []tinyASRRefToken) []int32 {
	out := make([]int32, len(a))
	for i, x := range a {
		out[i] = x.ID
	}
	return out
}

// tinyASRRef is one reference dump (ref_tinyasr_real.py's dump binary).
type tinyASRRef struct {
	Lang       int               `json:"lang"`
	Frames     int               `json:"frames"`
	EncFrames  int               `json:"enc_frames"`
	Greedy     []tinyASRRefToken `json:"greedy"`
	Beam       []tinyASRRefToken `json:"beam"`
	Stream     []tinyASRRefToken `json:"stream"`
	StreamEncN int               `json:"stream_enc_frames"`
	Text       string            `json:"text"`
	Words      []struct {
		Text  string  `json:"text"`
		Start float32 `json:"start"`
		End   float32 `json:"end"`
	} `json:"words"`
}

func loadTinyASRRef(t *testing.T, dir string) tinyASRRef {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join(dir, "ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	var r tinyASRRef
	if err := json.Unmarshal(raw, &r); err != nil {
		t.Fatal(err)
	}
	return r
}

// checkTinyASRRef compares every stage with one reference dump directory
// (feats.f32, embed.f32, enc.f32, stream_enc.f32, ref.json).
func checkTinyASRRef(t *testing.T, m *TinyASR, audio []float32, dir string, tol float64) {
	t.Helper()
	r := loadTinyASRRef(t, dir)
	feats, nf := TinyASRFbank(audio)
	if nf != r.Frames {
		t.Fatalf("%s: %d feature frames, reference %d", dir, nf, r.Frames)
	}
	rf := taReadF32(t, filepath.Join(dir, "feats.f32"))
	t.Logf("%s: features max diff %.3g (scale %.3g)", dir, taMaxDiff(feats, rf), taMaxAbs(rf))
	if d := taMaxDiff(feats, rf); d > 1e-3 {
		t.Errorf("features differ by %g", d)
	}
	// teacher-forced: the encoder on the reference's features
	emb, _ := m.EmbedFeatures(rf, nf, r.Lang)
	re := taReadF32(t, filepath.Join(dir, "embed.f32"))
	t.Logf("%s: front end max diff %.3g (scale %.3g)", dir, taMaxDiff(emb, re), taMaxAbs(re))
	if d := taMaxDiff(emb, re); d > tol*max(1, taMaxAbs(re)) {
		t.Errorf("front end differs by %g", d)
	}
	enc, te := m.EncodeFeatures(rf, nf, r.Lang)
	renc := taReadF32(t, filepath.Join(dir, "enc.f32"))
	if te != r.EncFrames {
		t.Fatalf("%d encoder frames, reference %d", te, r.EncFrames)
	}
	t.Logf("%s: encoder max diff %.3g (scale %.3g)", dir, taMaxDiff(enc, renc), taMaxAbs(renc))
	if d := taMaxDiff(enc, renc); d > tol*max(1, taMaxAbs(renc)) {
		t.Errorf("encoder differs by %g", d)
	}
	// decoding on the reference's encoder output
	g := m.Search(renc, te, r.Lang, 1)
	if !tokensEqual(g, r.Greedy) {
		t.Errorf("greedy tokens differ (%s):\n light %v\n ref   %v", firstTokenDiff(g, r.Greedy), tokIDs(g), refIDs(r.Greedy))
	}
	b := m.Search(renc, te, r.Lang, 4)
	if !tokensEqual(b, r.Beam) {
		t.Errorf("beam-4 tokens differ (%s):\n light %v\n ref   %v", firstTokenDiff(b, r.Beam), tokIDs(b), refIDs(r.Beam))
	}
	for i := range b {
		if i < len(r.Beam) && math.Abs(float64(b[i].LogP-r.Beam[i].LogP)) > 1e-3 {
			t.Errorf("beam token %d log-prob %g, reference %g", i, b[i].LogP, r.Beam[i].LogP)
			break
		}
	}
	// free run: audio to text
	free := m.Full(audio, r.Lang, 4)
	if !tokensEqual(free, r.Beam) {
		t.Errorf("free-run beam tokens differ (%s):\n light %v\n ref   %v", firstTokenDiff(free, r.Beam), tokIDs(free), refIDs(r.Beam))
	}
	ws := m.Words(free, r.Lang, 0, 0, false)
	if txt := TinyASRText(ws); txt != r.Text {
		t.Errorf("text %q, reference %q", txt, r.Text)
	}
	if len(ws) != len(r.Words) {
		t.Errorf("%d words, reference %d", len(ws), len(r.Words))
	} else {
		for i, w := range ws {
			rw := r.Words[i]
			if w.Text != rw.Text || math.Abs(float64(w.Start-rw.Start)) > 1e-4 || math.Abs(float64(w.End-rw.End)) > 1e-4 {
				t.Errorf("word %d %q %.2f-%.2f, reference %q %.2f-%.2f", i, w.Text, w.Start, w.End, rw.Text, rw.Start, rw.End)
				break
			}
		}
	}
	t.Logf("%s: %d words: %s", dir, len(ws), TinyASRText(ws))
	// streaming
	s := m.NewStream(r.Lang)
	s.KeepEnc = true
	var st []TinyASRToken
	for off := 0; off < len(audio); off += 2560 {
		st = append(st, s.Accept(audio[off:min(off+2560, len(audio))])...)
	}
	st = append(st, s.Finish()...)
	rse := taReadF32(t, filepath.Join(dir, "stream_enc.f32"))
	t.Logf("%s: streaming encoder max diff %.3g (scale %.3g), %d tokens", dir, taMaxDiff(s.Enc, rse), taMaxAbs(rse), len(st))
	if d := taMaxDiff(s.Enc, rse); d > tol*max(1, taMaxAbs(rse)) {
		t.Errorf("streaming encoder differs by %g (%d vs %d values)", d, len(s.Enc), len(rse))
	}
	// teacher-forced: the streaming decode (chunk by chunk, state and TDT
	// skips carried) on the reference's streaming encoder output
	ts := m.streamDecodeEnc(rse, r.Lang)
	if !tokensEqual(ts, r.Stream) {
		t.Errorf("streaming tokens on the reference's encoder output differ (%s):\n light %v\n ref   %v", firstTokenDiff(ts, r.Stream), tokIDs(ts), refIDs(r.Stream))
	}
	if !tokensEqual(st, r.Stream) {
		t.Errorf("streaming tokens differ (%s):\n light %v\n ref   %v", firstTokenDiff(st, r.Stream), tokIDs(st), refIDs(r.Stream))
	}
}

func TestTinyASRReference(t *testing.T) {
	refRoot := filepath.Join(tinyASRDir, "ref")
	if _, err := os.Stat(refRoot); err != nil {
		t.Skip("no reference outputs (scripts/verify/ref_tinyasr_real.py fixture)")
	}
	audio := taReadF32(t, filepath.Join(tinyASRDir, "audio.f32"))
	for _, c := range []struct{ kind, file, ref string }{
		{"tdt", "model.tzf", "tdt-f32-l0"}, {"tdt", "model.tzf", "tdt-f32-l1"}, {"tdt", "model-q.tzf", "tdt-q-l0"}, {"tdt", "model-q.tzf", "tdt-q-l1"},
		{"rnnt", "model.tzf", "rnnt-f32-l0"}, {"rnnt", "model.tzf", "rnnt-f32-l1"}, {"rnnt", "model-q.tzf", "rnnt-q-l0"}, {"rnnt", "model-q.tzf", "rnnt-q-l1"},
	} {
		t.Run(c.ref, func(t *testing.T) {
			m, err := LoadTinyASR(filepath.Join(tinyASRDir, c.kind, c.file))
			if err != nil {
				t.Fatal(err)
			}
			checkTinyASRRef(t, m, audio, filepath.Join(refRoot, c.ref), 1e-4)
		})
	}
}

// streamDecodeEnc decodes a streaming encoder output (whole chunks of
// Chunk/2 frames) as TinyASRStream does: greedy chunk by chunk, the
// decoder state and TDT skips carried.
func (m *TinyASR) streamDecodeEnc(enc []float32, lang int) []TinyASRToken {
	te := m.Chunk / 2
	n := len(enc) / m.EncDim
	d := m.newDecoding(lang)
	var out []TinyASRToken
	for c := 0; c*te < n; c++ {
		k := min(te, n-c*te)
		toks, nd := m.greedy(enc[c*te*m.EncDim:(c*te+k)*m.EncDim], k, lang, d, c*te)
		out, d = append(out, toks...), nd
	}
	return out
}
