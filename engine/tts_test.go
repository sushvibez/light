package engine

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/sushvibez/light/audio"
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/models"
)

func TestSentenceSplitter(t *testing.T) {
	for _, c := range []struct {
		in   string
		want []string
	}{
		{"Hello there. How are you? Fine!", []string{"Hello there.", "How are you?", "Fine!"}},
		{"नमस्ते। आप कैसे हैं? मैं ठीक हूँ॥ धन्यवाद", []string{"नमस्ते।", "आप कैसे हैं?", "मैं ठीक हूँ॥", "धन्यवाद"}},
		{"Pi is 3.14 roughly. \"Quoted.\" Next", []string{"Pi is 3.14 roughly.", "\"Quoted.\"", "Next"}},
		{"Wait... what?! Ok", []string{"Wait...", "what?!", "Ok"}},
		{"line one\nline two", []string{"line one", "line two"}},
		{"کیا حال ہے؟ ٹھیک ہے۔", []string{"کیا حال ہے؟", "ٹھیک ہے۔"}},
	} {
		if got := SplitSentences(c.in, 0); fmt.Sprintf("%q", got) != fmt.Sprintf("%q", c.want) {
			t.Errorf("%q: %q, want %q", c.in, got, c.want)
		}
	}
	// Streaming: a sentence is released once the text after its stop
	// arrives; "3." could still become "3.5".
	var s SentenceSplitter
	var got []string
	for _, d := range []string{"It costs 3", ".", "5 rupees", ". Then", " we go", "।", " Bye"} {
		got = append(got, s.Push(d)...)
	}
	got = append(got, s.Flush()...)
	if want := []string{"It costs 3.5 rupees.", "Then we go।", "Bye"}; fmt.Sprintf("%q", got) != fmt.Sprintf("%q", want) {
		t.Errorf("streamed %q, want %q", got, want)
	}
	long := strings.Repeat("word ", 30) + "end, " + strings.Repeat("more ", 30)
	for _, p := range SplitSentences(long, 60) {
		if n := len([]rune(p)); n > 60 || n == 0 {
			t.Errorf("piece of %d runes: %q", n, p)
		}
	}
}

func TestParlerDescription(t *testing.T) {
	if d := ParlerDescription(TTSRequest{}); d != DefaultParlerDescription {
		t.Errorf("default %q", d)
	}
	if d := ParlerDescription(TTSRequest{Voice: "onyx"}); !strings.Contains(d, "male speaker") || strings.Contains(d, "female") {
		t.Errorf("onyx %q", d)
	}
	if d := ParlerDescription(TTSRequest{Voice: "Divya"}); !strings.HasPrefix(d, "Divya's voice") {
		t.Errorf("Divya %q", d)
	}
	if d := ParlerDescription(TTSRequest{Voice: "Divya", Description: "A deep voice."}); d != "A deep voice." {
		t.Errorf("description wins: %q", d)
	}
	if v := KokoroVoice("nova"); v != "af_nova" {
		t.Errorf("nova → %s", v)
	}
	if v := KokoroVoice("am_adam"); v != "am_adam" {
		t.Errorf("am_adam → %s", v)
	}
}

// runeTok stands in for the tiny model's tokenizers: one id per rune.
type runeTok struct{ n int32 }

func (r runeTok) Encode(text string) []int32 {
	var out []int32
	for _, c := range text {
		out = append(out, 3+int32(c)%(r.n-3))
	}
	return out
}
func (runeTok) Decode([]int32) string     { return "" }
func (r runeTok) VocabSize() int          { return int(r.n) }
func (runeTok) TokenToID(string) int32    { return -1 }
func (runeTok) IDToToken(id int32) string { return "" }

func tinyParlerTTS(t *testing.T) *TTS {
	t.Helper()
	m, err := models.LoadParlerFromHF("../models/testdata/parler-tiny", device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	m.MaxLength = 24
	return &TTS{Spec: Spec{ID: "parler-tiny", Repo: "parler-tiny"}, Kind: "parler", Rate: m.SampleRate(), Dev: device.CPU(),
		Parler: m, ParlerTok: &models.ParlerTokenizers{Prompt: runeTok{50}, Desc: runeTok{64}}}
}

// /v1/audio/speech on the tiny Parler-TTS: WAV and PCM bodies, one chunk
// per sentence, seeded sampling reproducible, and the request errors.
func TestOpenAISpeech(t *testing.T) {
	rt := NewRuntime()
	srv := httptest.NewServer(OpenAIHandler(rt))
	defer srv.Close()
	post := func(body string) (*http.Response, []byte) {
		resp, err := http.Post(srv.URL+"/v1/audio/speech", "application/json", strings.NewReader(body))
		if err != nil {
			t.Fatal(err)
		}
		defer resp.Body.Close()
		b, _ := io.ReadAll(resp.Body)
		return resp, b
	}
	if resp, b := post(`{"input":"hi"}`); resp.StatusCode != 503 {
		t.Fatalf("no TTS loaded: %d %s", resp.StatusCode, b)
	}
	rt.tts = tinyParlerTTS(t)
	var chunks []int
	req := `{"model":"tts-1","input":"नमस्ते। Hello there.","voice":"nova","seed":7}`
	resp, wav := post(req)
	if resp.StatusCode != 200 || resp.Header.Get("Content-Type") != "audio/wav" {
		t.Fatalf("%d %s: %s", resp.StatusCode, resp.Header.Get("Content-Type"), wav)
	}
	samples, rate, err := audio.DecodeWAV(wav)
	if err != nil {
		t.Fatal(err)
	}
	tts := rt.TTS()
	one, err := tts.Speak(TTSRequest{Text: "नमस्ते। Hello there.", Voice: "nova", Seed: 7, Chunk: func(i int, s string, a []float32) { chunks = append(chunks, len(a)) }})
	if err != nil {
		t.Fatal(err)
	}
	if rate != tts.Rate || len(samples) != len(one) || len(chunks) != 2 || chunks[0]+chunks[1] != len(one) {
		t.Fatalf("%d samples at %d Hz; direct %d in chunks %v", len(samples), rate, len(one), chunks)
	}
	if _, wav2 := post(req); !bytes.Equal(wav, wav2) {
		t.Error("same seed, different audio")
	}
	resp, pcm := post(`{"input":"नमस्ते।","response_format":"pcm","instructions":"A deep male voice."}`)
	if resp.StatusCode != 200 || len(pcm) == 0 || len(pcm)%2 != 0 || resp.Header.Get("X-Light-Sample-Rate") != fmt.Sprint(tts.Rate) {
		t.Fatalf("pcm: %d, %d bytes, rate %s", resp.StatusCode, len(pcm), resp.Header.Get("X-Light-Sample-Rate"))
	}
	for _, c := range []struct {
		body string
		code int
	}{
		{`{"input":""}`, 400},
		{`{"input":"hi","response_format":"mp3"}`, 400},
		{`{"input":"hi","speed":1.5}`, 400},
		{`{"input":"hi","speed":1}`, 200},
		{`{"input":"hi","model":"not-a-repo"}`, 503},
		{`{"input":"` + strings.Repeat("a", 5000) + `"}`, 413},
	} {
		resp, b := post(c.body)
		if resp.StatusCode != c.code {
			var e any
			_ = json.Unmarshal(b, &e)
			t.Errorf("%.40s: %d, want %d (%v)", c.body, resp.StatusCode, c.code, e)
		}
	}
	if rt.Status().TTS == nil {
		t.Error("status does not report the TTS model")
	}
}

func TestVeenaSpeaker(t *testing.T) {
	for in, want := range map[string]string{"": "kavya", "nova": "kavya", "onyx": "agastya", "maitri": "maitri", "<spk_vinaya>": "vinaya"} {
		if got := VeenaSpeaker(in); got != want {
			t.Errorf("VeenaSpeaker(%q) = %q, want %q", in, got, want)
		}
	}
}
