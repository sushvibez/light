package models

import (
	"encoding/json"
	"os"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/testfix"
	"github.com/sushvibez/light/npy"
	"github.com/sushvibez/light/tensor"
)

// The release's window geometry (timeline.next_window) for a song whose
// music tokens are all written: a 256-frame first window, then windows that
// continue 256 frames and add 512; fixed windows are 768 frames each.
func TestAceMusicTimelineWindows(t *testing.T) {
	type span = AceMusicSpan
	for _, c := range []struct {
		frames int
		fixed  bool
		want   []span
	}{
		{100, false, []span{{0, 100, 0, 0, true}}},
		{256, false, []span{{0, 256, 0, 0, true}}},
		{800, false, []span{{0, 256, 0, 0, false}, {0, 768, 256, 16, false}, {512, 800, 256, 16, true}}},
		{1280, false, []span{{0, 256, 0, 0, false}, {0, 768, 256, 16, false}, {512, 1280, 256, 16, true}}},
		{1281, false, []span{{0, 256, 0, 0, false}, {0, 768, 256, 16, false}, {512, 1280, 256, 16, false}, {1024, 1281, 256, 16, true}}},
		{1000, true, []span{{0, 768, 0, 0, false}, {512, 1000, 256, 16, true}}},
	} {
		tl, err := NewAceMusicTimeline(16, c.fixed)
		if err != nil {
			t.Fatal(err)
		}
		var got []span
		for {
			s, ok := tl.Next(c.frames, true)
			if !ok {
				break
			}
			got = append(got, s)
			if err := tl.AcceptLatent(s, make([]float32, (s.End-s.Start)*128)); err != nil {
				t.Fatal(err)
			}
		}
		if len(got) != len(c.want) {
			t.Errorf("%d frames (fixed %v): windows %v, want %v", c.frames, c.fixed, got, c.want)
			continue
		}
		for i := range got {
			if got[i] != c.want[i] {
				t.Errorf("%d frames (fixed %v): windows %v, want %v", c.frames, c.fixed, got, c.want)
				break
			}
		}
	}
	// A window waits for its music tokens unless the song is closed.
	tl, _ := NewAceMusicTimeline(16, false)
	if _, ok := tl.Next(255, false); ok {
		t.Error("a first window of 255 open frames should wait")
	}
	if s, ok := tl.Next(255, true); !ok || s != (AceMusicSpan{0, 255, 0, 0, true}) {
		t.Errorf("closed at 255 frames: %v %v", s, ok)
	}
}

// TestAceMusicStreamMatchesRelease renders an 800-frame song window by
// window on the tiny DiT and decoder and compares the song's latents and
// audio with the release's own generate, Timeline and decoder in the
// order of its streaming renderer (scripts/verify/ref_ace_music_stream.py).
func TestAceMusicStreamMatchesRelease(t *testing.T) {
	testfix.Need(t)
	dir := "testdata/ace-music-stream"
	var c struct {
		Frames, Steps, Redo, Samples, Stride int
		Seed                                 uint64
		Sampler                              string
		Windows                              []struct {
			Start, End, Overlap, Redo int
			Final                     bool
		}
	}
	raw, err := os.ReadFile(dir + "/case.json")
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &c); err != nil {
		t.Fatal(err)
	}
	read := func(name string) *tensor.Tensor {
		x, err := npy.ReadFile(dir+"/"+name, device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		return x
	}
	var music []int64
	for _, v := range tensor.MustSlice[int32](read("music.npy")) {
		music = append(music, int64(v))
	}
	d, err := LoadAceMusicDiT(testfix.Path("testdata/ace-music-tiny/dit"), device.CPU(), dtype.F32)
	if err != nil {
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
	o := AceMusicStreamOptions{Steps: c.Steps, Sampler: c.Sampler, Seed: c.Seed, Redo: c.Redo}
	windows, tl, err := d.GenerateStream(music, prompt, lyric, o, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(windows) != len(c.Windows) {
		t.Fatalf("%d windows, the release %d", len(windows), len(c.Windows))
	}
	for i, w := range c.Windows {
		if got := windows[i].Span; got != (AceMusicSpan{w.Start, w.End, w.Overlap, w.Redo, w.Final}) {
			t.Errorf("window %d: %+v, the release %+v", i, got, w)
		}
	}
	r := aceRelMax(t, tl.Latent(), tensor.MustSlice[float32](read("latent.npy")))
	t.Logf("latents: max error %.3g of the largest value", r)
	if r > 1e-4 {
		t.Errorf("latents: max error %.3g of the largest value (limit 1e-4)", r)
	}

	dec, err := LoadAceMusicDecoder(testfix.Path("testdata/ace-music-tiny/decoder"), device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	pcm, err := dec.DecodeStream(windows, c.Redo, false)
	if err != nil {
		t.Fatal(err)
	}
	if len(pcm) != 2*c.Samples {
		t.Fatalf("%d samples, the release %d", len(pcm)/2, c.Samples)
	}
	var every []float32
	for i := 0; i < c.Samples; i += c.Stride {
		every = append(every, pcm[2*i], pcm[2*i+1])
	}
	r = aceRelMax(t, every, tensor.MustSlice[float32](read("pcm_every97.npy")))
	t.Logf("audio (every %dth sample): max error %.3g of the largest value", c.Stride, r)
	if r > 1e-4 {
		t.Errorf("audio: max error %.3g of the largest value (limit 1e-4)", r)
	}
}
