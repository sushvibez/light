package models

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/testfix"
	"github.com/sushvibez/light/npy"
	"github.com/sushvibez/light/tensor"
)

// The seeded noise equals the release's seeded_noise
// (scripts/verify/ref_ace_music_noise.py), seeds above 32 bits included.
func TestAceMusicSeededNoiseMatchesRelease(t *testing.T) {
	for _, c := range []struct {
		rows int
		seed uint64
	}{{37, 42}, {21, 1<<40 + 12345}, {16, math.MaxUint64}} {
		x, err := npy.ReadFile(fmt.Sprintf("testdata/ace-music-noise/noise_%d_%d.npy", c.rows, c.seed), device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		want := tensor.MustSlice[float32](x)
		got := AceMusicSeededNoise(c.rows, c.seed)
		if len(got) != len(want) {
			t.Fatalf("seed %d: %d values, want %d", c.seed, len(got), len(want))
		}
		worst := 0.0
		for i := range got {
			worst = max(worst, math.Abs(float64(got[i]-want[i]))/max(1, math.Abs(float64(want[i]))))
		}
		if worst > 2e-6 {
			t.Errorf("seed %d: worst relative difference %.3g", c.seed, worst)
		}
		t.Logf("rows %d seed %d: worst relative difference %.3g", c.rows, c.seed, worst)
	}
}

// TestAceMusicGenerateFullSongMatchesReference runs Generate in full-song
// mode on the tiny DiT: 31 frames (odd, so one silence row is added and the
// last token repeats), the release's seeded noise, 2 midpoint steps, against
// the same recipe with the release's classes (ref_ace_music_dit.py).
func TestAceMusicGenerateFullSongMatchesReference(t *testing.T) {
	testfix.Need(t)
	d, err := LoadAceMusicDiT(testfix.Path("testdata/ace-music-tiny/dit"), device.CPU(), dtype.F32)
	if err != nil {
		t.Fatal(err)
	}
	var c struct {
		Frames, Steps int
		Seed          uint64
		Sampler       string
	}
	raw, err := os.ReadFile("testdata/ace-music-full/case.json")
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &c); err != nil {
		t.Fatal(err)
	}
	prompt, err := d.EncodePrompt(aceInts(t, "prompt_ids"))
	if err != nil {
		t.Fatal(err)
	}
	lyric, err := d.EncodeLyrics(aceInts(t, "lyric_ids"))
	if err != nil {
		t.Fatal(err)
	}
	m, err := npy.ReadFile("testdata/ace-music-full/music.npy", device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	var music []int64
	for _, v := range tensor.MustSlice[int32](m) {
		music = append(music, int64(v))
	}
	if len(music) != c.Frames {
		t.Fatalf("%d music tokens, case says %d", len(music), c.Frames)
	}
	got, err := d.Generate(music, prompt, lyric, AceMusicGenerateOptions{
		Steps: c.Steps, Sampler: c.Sampler, Seed: &c.Seed, FullContext: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	w, err := npy.ReadFile("testdata/ace-music-full/result.npy", device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	r := aceRelMax(t, got, tensor.MustSlice[float32](w))
	if r > 1e-4 {
		t.Errorf("full song: max error %.3g of the largest value (limit 1e-4)", r)
	}
	t.Logf("full song: max error %.3g of the largest value", r)
}
