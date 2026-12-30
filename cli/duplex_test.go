package cli

import (
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/sushvibez/light/audio"
)

// light duplex on the tiny random checkpoints: a two-channel 24 kHz WAV
// (caller, agent) resampled to 16 kHz; the offline run and the
// frame-by-frame session give the same label runs, and -probs writes one
// row per 80 ms frame.
func TestDuplexCommandTiny(t *testing.T) {
	dir := t.TempDir()
	n := 24000 * 2
	ch := [][]float32{make([]float32, n), make([]float32, n)}
	for i := range n {
		s := float64(i) / 24000
		if s < 0.8 {
			ch[0][i] = float32(0.3 * math.Sin(2*math.Pi*220*s))
		}
		if s > 1.0 {
			ch[1][i] = float32(0.2 * math.Sin(2*math.Pi*330*s))
		}
	}
	in := filepath.Join(dir, "dialogue.wav")
	f, err := os.Create(in)
	if err != nil {
		t.Fatal(err)
	}
	if err := audio.WriteWAV16Channels(f, ch, 24000); err != nil {
		t.Fatal(err)
	}
	f.Close()
	model := filepath.Join("..", "models", "testdata", "duplex-tiny")
	csv := filepath.Join(dir, "p.csv")
	off := runLight(t, cmdDuplex, "-model", model, "-probs", csv, in)
	st := runLight(t, cmdDuplex, "-model", model, "-stream", in)
	t.Log("\n" + off)
	if !strings.HasSuffix(st, off) || strings.TrimSpace(off) == "" {
		t.Fatalf("offline and session runs differ:\n%s\n---\n%s", off, st)
	}
	raw, err := os.ReadFile(csv)
	if err != nil {
		t.Fatal(err)
	}
	if rows := strings.Count(string(raw), "\n"); rows != 1+25 {
		t.Fatalf("%d CSV lines, want 26 (a header and 25 frames)", rows)
	}
}
