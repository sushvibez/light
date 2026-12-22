package cli

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/sushvibez/light/audio"
	"github.com/sushvibez/light/internal/testtmp"
)

// The interactive mode speaks each line into numbered WAV files and applies
// /voice, /speed, /phonemes and /o to the following lines.
func TestTTSSession(t *testing.T) {
	dir := testtmp.Dir(t)
	var got []ttsReq
	speak := func(r ttsReq) ([]float32, error) {
		got = append(got, r)
		return make([]float32, 2400), nil
	}
	var msg bytes.Buffer
	s := &ttsSession{speak: speak, req: ttsReq{voice: "af_heart", speed: 1}, base: filepath.Join(dir, "speech.wav"), msg: &msg}
	in := "Hello there.\n/voice am_adam\n/speed 1.25\nSecond line.\n/phonemes\nhəlˈO\n/o " + filepath.Join(dir, "x.wav") +
		"\n//slash first\n/speed 0\n/q\nnot spoken\n"
	if err := s.run(strings.NewReader(in), false); err != nil {
		t.Fatal(err)
	}
	want := []ttsReq{
		{text: "Hello there.", voice: "af_heart", speed: 1},
		{text: "Second line.", voice: "am_adam", speed: 1.25},
		{text: "həlˈO", phonemes: true, voice: "am_adam", speed: 1.25},
		{text: "/slash first", phonemes: true, voice: "am_adam", speed: 1.25},
	}
	if len(got) != len(want) {
		t.Fatalf("spoke %+v\n%s", got, msg.String())
	}
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("line %d: %+v, want %+v", i, got[i], want[i])
		}
	}
	for _, name := range []string{"speech_001.wav", "speech_002.wav", "speech_003.wav", "x.wav"} {
		samples, rate, err := audio.ReadWAV(filepath.Join(dir, name))
		if err != nil || rate != 24000 || len(samples) != 2400 {
			t.Errorf("%s: %d samples at %d Hz, %v", name, len(samples), rate, err)
		}
	}
	if !strings.Contains(msg.String(), "usage: /speed") {
		t.Errorf("no usage for /speed 0:\n%s", msg.String())
	}
	if _, err := os.Stat(filepath.Join(dir, "speech_004.wav")); err == nil {
		t.Error("spoke after /q")
	}
}

func TestPhonemeChunks(t *testing.T) {
	long := strings.Repeat("həlˈO wˈɜɹld ", 60)
	cs := phonemeChunks(long)
	if len(cs) < 2 {
		t.Fatalf("%d chunks", len(cs))
	}
	total := 0
	for _, c := range cs {
		n := len([]rune(c.Phonemes))
		if n > 510 || strings.HasPrefix(c.Phonemes, " ") || strings.HasSuffix(c.Phonemes, " ") {
			t.Errorf("chunk of %d: %q", n, c.Phonemes)
		}
		total += len(strings.Fields(c.Phonemes))
	}
	if total != 120 {
		t.Errorf("%d words, want 120", total)
	}
}
