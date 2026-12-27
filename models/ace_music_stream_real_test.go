package models

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/tokenizer"
)

// aceRealRef is the release folder (LIGHT_ACE_MUSIC) and a reference
// output folder named by env, or a skip.
func aceRealRef(t *testing.T, env string) (release, ref string, dev device.Device) {
	release, ref = os.Getenv("LIGHT_ACE_MUSIC"), os.Getenv(env)
	if release == "" || ref == "" {
		t.Skip("set LIGHT_ACE_MUSIC and " + env)
	}
	dev = device.CPU()
	if device.CUDAAvailable() && os.Getenv("LIGHT_ACE_MUSIC_CPU") != "1" {
		var err error
		if dev, err = device.CUDA(0); err != nil {
			t.Fatal(err)
		}
	}
	return release, ref, dev
}

// TestAceMusicRealStream checks the streaming windows on the real weights
// against the release's own renderer (scripts/verify/ref_ace_music_stream_real.py,
// LIGHT_ACE_MUSIC_STREAM_REF): each window's latents given the release's
// reference (teacher forced), Light's own windows one after another, and
// the song's audio from the release's latents and from Light's.
func TestAceMusicRealStream(t *testing.T) {
	release, ref, dev := aceRealRef(t, "LIGHT_ACE_MUSIC_STREAM_REF")
	var c struct {
		Condition struct {
			Caption         string  `json:"caption"`
			Lyrics          string  `json:"lyrics"`
			DurationSeconds float64 `json:"duration_seconds"`
			BPM             int     `json:"bpm"`
			TimeSignature   string  `json:"timesignature"`
			KeyScale        string  `json:"keyscale"`
			VocalLanguage   string  `json:"vocal_language"`
		}
		Seed        uint64
		Steps, Redo int
		Sampler     string
		Windows     []struct {
			Start, End, Overlap, Redo int
			Final                     bool
		}
	}
	raw, err := os.ReadFile(filepath.Join(ref, "case.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &c); err != nil {
		t.Fatal(err)
	}
	music := aceReadI64(t, filepath.Join(ref, "music.npy"))
	act := dtype.BF16
	if os.Getenv("LIGHT_ACE_MUSIC_F32") == "1" {
		act = dtype.F32
	}
	dit, err := LoadAceMusicDiT(filepath.Join(release, "dit"), dev, act)
	if err != nil {
		t.Fatal(err)
	}
	tok, err := tokenizer.Load(filepath.Join(release, "dit", "tokenizer", "tokenizer.json"))
	if err != nil {
		t.Fatal(err)
	}
	cond := AceMusicCondition{
		Caption: c.Condition.Caption, Lyrics: c.Condition.Lyrics, DurationSeconds: c.Condition.DurationSeconds,
		BPM: itoaACE(c.Condition.BPM), TimeSignature: c.Condition.TimeSignature, KeyScale: c.Condition.KeyScale,
		VocalLanguage: c.Condition.VocalLanguage,
	}
	prompt, lyric, err := dit.EncodeCondition(tok, cond)
	if err != nil {
		t.Fatal(err)
	}

	// Teacher forced: every window from the release's reference.
	var forced []AceMusicStreamWindow
	for k, w := range c.Windows {
		span := AceMusicSpan{w.Start, w.End, w.Overlap, w.Redo, w.Final}
		reference, _ := aceReadF32(t, filepath.Join(ref, fmt.Sprintf("window%d_reference.npy", k)))
		want, _ := aceReadF32(t, filepath.Join(ref, fmt.Sprintf("window%d_latent.npy", k)))
		seed := c.Seed
		t0 := time.Now()
		got, err := dit.Generate(music[w.Start:w.End], prompt, lyric, AceMusicGenerateOptions{
			Steps: c.Steps, Sampler: c.Sampler, Seed: &seed, Reference: reference, Redo: w.Redo,
		})
		if err != nil {
			t.Fatal(err)
		}
		rel, worst := aceRel(got, want)
		t.Logf("window %d (%d-%d), teacher forced: rel %.2e, max |diff| %.3g (%s)", k, w.Start, w.End, rel, worst, time.Since(t0).Round(time.Millisecond))
		if rel > 0.05 {
			t.Errorf("window %d: rel %.2e (limit 5e-2)", k, rel)
		}
		forced = append(forced, AceMusicStreamWindow{Span: span, Latent: want})
	}

	// Light's own windows, one after another.
	t0 := time.Now()
	windows, tl, err := dit.GenerateStream(music, prompt, lyric, AceMusicStreamOptions{
		Steps: c.Steps, Sampler: c.Sampler, Seed: c.Seed, Redo: c.Redo,
	}, nil)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("free run: %d windows in %s", len(windows), time.Since(t0).Round(time.Millisecond))
	if len(windows) != len(c.Windows) {
		t.Fatalf("%d windows, the release %d", len(windows), len(c.Windows))
	}
	wantLatent, _ := aceReadF32(t, filepath.Join(ref, "latent.npy"))
	rel, worst := aceRel(tl.Latent(), wantLatent)
	t.Logf("free run, the song's latents: rel %.2e, max |diff| %.3g", rel, worst)
	if rel > 0.05 {
		t.Errorf("free run latents: rel %.2e (limit 5e-2)", rel)
	}
	dit = nil

	dec, err := LoadAceMusicDecoder(filepath.Join(release, "decoder"), dev)
	if err != nil {
		t.Fatal(err)
	}
	wantPCM, _ := aceReadF32(t, filepath.Join(ref, "pcm.npy"))
	for _, run := range []struct {
		name  string
		w     []AceMusicStreamWindow
		limit float64
	}{{"the release's latents", forced, 1e-2}, {"Light's latents", windows, 0.05}} {
		pcm, err := dec.DecodeStream(run.w, c.Redo, false)
		if err != nil {
			t.Fatal(err)
		}
		if len(pcm) != len(wantPCM) {
			t.Fatalf("%s: %d samples, the release %d", run.name, len(pcm)/2, len(wantPCM)/2)
		}
		rel, worst := aceRel(pcm, wantPCM)
		t.Logf("audio from %s: rel %.2e, max |diff| %.3g", run.name, rel, worst)
		if rel > run.limit {
			t.Errorf("audio from %s: rel %.2e (limit %g)", run.name, rel, run.limit)
		}
	}
}
