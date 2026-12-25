package models

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"
)

// NeuTTS Mini 1 on tiny random weights against the release's runtime
// (scripts/verify/ref_neutts_mini.py drives the neutts wheel's library).

const ntTinyDir = "testdata/neutts-mini-tiny"

type ntCaseFile struct {
	VoiceText, VoiceNorm, CloneText, CloneNorm string
	CloneSR                                    int `json:"clone_sr"`
	CloneWarnings                              int `json:"clone_warnings"`
	Cases                                      []struct {
		Voice, Text, Norm, Lang string
		Seed                    uint64
		Samples                 int
		Words                   [][]any
		CutShort                int `json:"cut_short"`
	}
}

func ntReadCases(t *testing.T) *ntCaseFile {
	t.Helper()
	b, err := os.ReadFile(filepath.Join(ntTinyDir, "case.json"))
	if err != nil {
		t.Fatal(err)
	}
	var c ntCaseFile
	// the file's keys are snake case
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(b, &raw); err != nil {
		t.Fatal(err)
	}
	for k, dst := range map[string]*string{"voice_text": &c.VoiceText, "voice_norm": &c.VoiceNorm, "clone_text": &c.CloneText, "clone_norm": &c.CloneNorm} {
		if err := json.Unmarshal(raw[k], dst); err != nil {
			t.Fatal(err)
		}
	}
	if err := json.Unmarshal(b, &c); err != nil {
		t.Fatal(err)
	}
	return &c
}

func ntOpenTiny(t *testing.T) *NeuTTSMiniTTS {
	t.Helper()
	e, err := LoadNeuTTSMiniTTS(filepath.Join(ntTinyDir, "neutts-backbone.gguf"), filepath.Join(ntTinyDir, "neutts-decoder.gguf"))
	if err != nil {
		t.Fatal(err)
	}
	return e
}

func TestNeuTTSMiniTinySynthesize(t *testing.T) {
	e := ntOpenTiny(t)
	cf := ntReadCases(t)
	voices := map[string]*NeuTTSMiniOpenVoice{}
	for name, tr := range map[string]string{"voice": cf.VoiceNorm, "clone": cf.CloneNorm} {
		v, err := ReadNeuTTSMiniVoice(filepath.Join(ntTinyDir, name+".mtv"))
		if err != nil {
			t.Fatal(err)
		}
		if voices[name], err = e.OpenVoice(v, tr); err != nil {
			t.Fatal(err)
		}
	}
	for k, c := range cf.Cases {
		got, err := e.Synthesize(voices[c.Voice], c.Norm, c.Lang, c.Seed)
		if err != nil {
			t.Fatal(err)
		}
		want, _ := aceReadF32(t, filepath.Join(ntTinyDir, "say_"+string(rune('0'+k))+".npy"))
		if len(got.Samples) != len(want) {
			t.Errorf("case %d: %d samples, want %d (stream %v)", k, len(got.Samples), len(want), got.Stream)
			continue
		}
		rel, worst := aceRel(got.Samples, want)
		t.Logf("case %d %q: %d samples, rel %.2e, max %.2e, words %v", k, c.Norm, len(want), rel, worst, got.Words)
		if rel > 1e-5 || worst > 1e-5 {
			t.Errorf("case %d: audio differs (rel %.2e, max %.2e)", k, rel, worst)
		}
		if got.CutShort != (c.CutShort != 0) {
			t.Errorf("case %d: cut short %v, want %d", k, got.CutShort, c.CutShort)
		}
		if len(got.Words) != len(c.Words) {
			t.Errorf("case %d: %d words, want %d", k, len(got.Words), len(c.Words))
			continue
		}
		for i, w := range c.Words {
			g := got.Words[i]
			if g.Text != w[0].(string) || math.Abs(g.Start-w[1].(float64)) > 1e-9 || math.Abs(g.End-w[2].(float64)) > 1e-9 {
				t.Errorf("case %d word %d: %v, want %v", k, i, g, w)
			}
		}
	}
}

// The normaliser's table-free part, on what the release's normaliser gives.
func TestNeuTTSMiniNormalise(t *testing.T) {
	for in, want := range map[string]string{
		"Hello World":               "Hello World.",
		"It's 42 degrees!":          "It's forty two degrees!",
		"  two   spaces  here ":     "two spaces here.",
		"Wait... really?":           "Wait, really?",
		"Hello, world. How are you": "Hello, world. How are you.",
	} {
		if got := NeuTTSMiniNormalise(in, "en"); got != want {
			t.Errorf("%q: %q, want %q", in, got, want)
		}
	}
}

func TestNeuTTSMiniTinyMakeVoice(t *testing.T) {
	e := ntOpenTiny(t)
	cf := ntReadCases(t)
	enc, err := LoadNeuTTSMiniEncoder(filepath.Join(ntTinyDir, "neutts-voice-encoder.gguf"))
	if err != nil {
		t.Fatal(err)
	}
	rec, _ := aceReadF32(t, filepath.Join(ntTinyDir, "clone.wav.npy"))
	got, warn, err := e.MakeVoice(enc, rec, cf.CloneSR, cf.CloneNorm, "en")
	if err != nil {
		t.Fatal(err)
	}
	want, err := ReadNeuTTSMiniVoice(filepath.Join(ntTinyDir, "clone.mtv"))
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("frames %d (want %d), warnings %d (want %d), stream %v", got.Frames, want.Frames, warn, cf.CloneWarnings, got.Stream)
	if got.Frames != want.Frames || int(warn) != cf.CloneWarnings {
		t.Fatalf("stream %v, want %v", got.Stream, want.Stream)
	}
	for i := range want.Stream {
		if got.Stream[i] != want.Stream[i] {
			t.Fatalf("stream %v, want %v", got.Stream, want.Stream)
		}
	}
	rel, worst := aceRel(got.Y, want.Y)
	t.Logf("latents rel %.2e, max %.2e", rel, worst)
	if rel > 1e-5 {
		t.Errorf("latents differ (rel %.2e)", rel)
	}
}
