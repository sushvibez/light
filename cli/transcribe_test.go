package cli

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/internal/testtmp"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// writeMonoFloatWAVT writes mono IEEE-float samples (format 3), so the test audio
// reaches the model bit for bit.
func writeMonoFloatWAVT(t *testing.T, path string, samples []float32, rate int) {
	t.Helper()
	var b bytes.Buffer
	n := uint32(4 * len(samples))
	b.WriteString("RIFF")
	binary.Write(&b, binary.LittleEndian, 36+n)
	b.WriteString("WAVEfmt ")
	for _, v := range []any{uint32(16), uint16(3), uint16(1), uint32(rate), uint32(4 * rate), uint16(4), uint16(32)} {
		binary.Write(&b, binary.LittleEndian, v)
	}
	b.WriteString("data")
	binary.Write(&b, binary.LittleEndian, n)
	for _, s := range samples {
		binary.Write(&b, binary.LittleEndian, math.Float32bits(s))
	}
	if err := os.WriteFile(path, b.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}
}

// light transcribe on the tiny Cohere Transcribe 2 (models/testdata/
// cohere-asr-tiny, scripts/verify/ref_cohere_asr_tiny.py): the greedy text
// transformers decodes from the same audio, and word timestamps requested
// (this transcript has more CTC labels than the clip has frames, so it
// gets none).
func TestTranscribeCommandCohereTiny(t *testing.T) {
	dir := filepath.Join("..", "models", "testdata", "cohere-asr-tiny")
	ref, _, err := safetensors.LoadFiles([]string{filepath.Join(dir, "ref.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	var meta struct {
		Text string `json:"text"`
	}
	raw, err := os.ReadFile(filepath.Join(dir, "ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &meta); err != nil {
		t.Fatal(err)
	}
	audio, err := ref["audio"].Contiguous()
	if err != nil {
		t.Fatal(err)
	}
	wav := filepath.Join(testtmp.Dir(t), "clip.wav")
	writeMonoFloatWAVT(t, wav, tensor.MustSlice[float32](audio), 16000)
	out := runLight(t, cmdTranscribe, "-model", dir, "-device", "cpu", "-language", "en", "-max-tokens", "10", "-json", "-timestamps", wav)
	t.Log(out)
	var res struct {
		Text     string `json:"text"`
		Language string `json:"language"`
		Tokens   int    `json:"tokens"`
	}
	if err := json.Unmarshal([]byte(strings.TrimSpace(out)), &res); err != nil {
		t.Fatal(err)
	}
	if res.Text != meta.Text || res.Language != "en" || res.Tokens != 10 {
		t.Errorf("got %+v, want text %q", res, meta.Text)
	}
	out = runLight(t, cmdTranscribe, "-model", dir, "-device", "cpu", "-mode", "clean", "-max-tokens", "4", wav)
	if strings.TrimSpace(out) == "" {
		t.Error("no text in clean mode")
	}
	// forced alignment of a given text: the processor's times for it
	var words []struct {
		Text  string  `json:"text"`
		Start float64 `json:"start"`
		End   float64 `json:"end"`
	}
	out = runLight(t, cmdTranscribe, "-model", dir, "-device", "cpu", "-language", "de", "-json", "-align", "Die Straße ist schön", wav)
	var al struct {
		Words *[]struct {
			Text  string  `json:"text"`
			Start float64 `json:"start"`
			End   float64 `json:"end"`
		} `json:"words"`
	}
	al.Words = &words
	if err := json.Unmarshal([]byte(strings.TrimSpace(out)), &al); err != nil {
		t.Fatal(err)
	}
	want := []struct {
		text       string
		start, end float64
	}{{"Die", 0, 0.17}, {"Straße", 0.19, 0.31}, {"ist", 0.46, 0.54}, {"schön", 0.67, 0.93}}
	if len(words) != len(want) {
		t.Fatalf("words %+v, want %v", words, want)
	}
	for i, w := range want {
		if words[i].Text != w.text || math.Abs(words[i].Start-w.start) > 1e-9 || math.Abs(words[i].End-w.end) > 1e-9 {
			t.Errorf("word %d: %+v, want %v", i, words[i], w)
		}
	}
}
