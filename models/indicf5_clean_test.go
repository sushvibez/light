package models

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/sushvibez/light/audio"
)

// f5CleanFixture is the part of audio/testdata/indicf5-clean.json
// (scripts/verify/ref_indicf5_clean.py) about IndicF5's own steps.
type f5CleanFixture struct {
	Cases []struct {
		Name       string   `json:"name"`
		Rate       int      `json:"rate"`
		Channels   int      `json:"channels"`
		Seed       uint64   `json:"seed"`
		Pieces     [][2]int `json:"pieces"`
		Edges      [4]any   `json:"edges"`
		Preprocess [4]any   `json:"preprocess"`
		RefText    string   `json:"ref_text"`
	} `json:"cases"`
	Post []struct {
		Gain   float64 `json:"gain"`
		Double bool    `json:"double"`
		Frames int     `json:"frames"`
		SHA    string  `json:"sha"`
	} `json:"post"`
	Crossfade []struct {
		Lens   []int  `json:"lens"`
		Double bool   `json:"double"`
		Frames int    `json:"frames"`
		SHA    string `json:"sha"`
	} `json:"crossfade"`
}

// f5CleanSignal is the fixture's generator (a 64-bit LCG; see the script).
func f5CleanSignal(seed uint64, pieces [][2]int, channels int) []int32 {
	state := seed
	var out []int32
	for _, p := range pieces {
		for range p[0] * channels {
			state = state*6364136223846793005 + 1442695040888963407
			out = append(out, int32((state>>33)%uint64(2*p[1]+1))-int32(p[1]))
		}
	}
	return out
}

func sha16(v []int32) string {
	b := make([]byte, 2*len(v))
	for i, x := range v {
		binary.LittleEndian.PutUint16(b[2*i:], uint16(int16(x)))
	}
	h := sha256.Sum256(b)
	return hex.EncodeToString(h[:])
}

func segDigest(s audio.Segment) string {
	return fmt.Sprintf("[%d %d %d %s]", s.Frames(), s.Rate, s.Channels, sha16(s.Samples))
}

// TestF5CleanUpMatchesReference checks IndicF5's clean-up around the
// model sample for sample against its own code run with pydub:
// remove_silence_edges and preprocess_ref_audio_text on six clips (each of
// its three clipping rules, 8 to 48 kHz, stereo), the reference
// transcript rule, INF5Model.forward's silence removal and −20 dBFS gain
// (soundfile's float32 and float64 writes, a clipping gain), and
// infer_batch_process's cross-fade.
func TestF5CleanUpMatchesReference(t *testing.T) {
	raw, err := os.ReadFile(filepath.Join("..", "audio", "testdata", "indicf5-clean.json"))
	if err != nil {
		t.Fatal(err)
	}
	var f f5CleanFixture
	if err := json.Unmarshal(raw, &f); err != nil {
		t.Fatal(err)
	}
	cut := func(c [4]any) string { return fmt.Sprintf("[%v %v %v %v]", c[0], c[1], c[2], c[3]) }
	for _, c := range f.Cases {
		seg := audio.Segment{Samples: f5CleanSignal(c.Seed, c.Pieces, c.Channels), Channels: c.Channels, Rate: c.Rate, Width: 2}
		if got := segDigest(F5RemoveSilenceEdges(seg)); got != cut(c.Edges) {
			t.Errorf("%s: remove_silence_edges %s, want %s", c.Name, got, cut(c.Edges))
		}
		p, err := F5PreprocessRef(seg)
		if err != nil {
			t.Fatal(err)
		}
		if got := segDigest(p); got != cut(c.Preprocess) {
			t.Errorf("%s: preprocess_ref_audio_text %s, want %s", c.Name, got, cut(c.Preprocess))
		}
		if got := F5RefText("ref text"); got != c.RefText {
			t.Errorf("ref text %q, want %q", got, c.RefText)
		}
	}
	base := f5CleanSignal(f.Cases[0].Seed, f.Cases[0].Pieces, 1)
	for _, p := range f.Post {
		w := make([]float64, len(base))
		for i, v := range base {
			w[i] = float64(v) / 32768 * p.Gain
			if !p.Double {
				w[i] = float64(float32(w[i]))
			}
		}
		out, err := F5CleanOutput(w, p.Double, 24000)
		if err != nil {
			t.Fatal(err)
		}
		q := make([]int32, len(out))
		for i, v := range out {
			q[i] = int32(v * 32768)
		}
		if len(q) != p.Frames || sha16(q) != p.SHA {
			t.Errorf("INF5 output clean-up (gain %v, double %v): %d samples, digest differs (want %d)", p.Gain, p.Double, len(q), p.Frames)
		}
	}
	for _, c := range f.Crossfade {
		waves := make([][]float32, len(c.Lens))
		for i, n := range c.Lens {
			for _, v := range f5CleanSignal(uint64(10+i), [][2]int{{n, 20000}}, 1) {
				waves[i] = append(waves[i], float32(v)/32768)
			}
		}
		out, double := F5CrossFade(waves, 24000)
		var b []byte
		for _, v := range out {
			if double {
				b = binary.LittleEndian.AppendUint64(b, math.Float64bits(v))
			} else {
				b = binary.LittleEndian.AppendUint32(b, math.Float32bits(float32(v)))
			}
		}
		h := sha256.Sum256(b)
		if double != c.Double || len(out) != c.Frames || hex.EncodeToString(h[:]) != c.SHA {
			t.Errorf("cross-fade %v: %d samples double %v, want %d %v (or the samples differ)", c.Lens, len(out), double, c.Frames, c.Double)
		}
	}
}
