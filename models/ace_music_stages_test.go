package models

import (
	"encoding/json"
	"math"
	"os"
	"testing"
)

type aceStageCases struct {
	Prompts []struct {
		Caption, Lyrics, Chat string
		ABC                   bool `json:"abc"`
	}
	Probs []struct {
		Stage   string
		Logits  []float32
		Allowed []bool
		History []int32
		Recipe  struct {
			Temperature, Penalty float64
			TopP                 float64 `json:"top_p"`
			TopK                 int     `json:"top_k"`
			Window               int
		}
		Probs []float32
	}
	Plans []struct {
		Text string
		Meta map[string]string
	}
	Given []struct {
		Text  string
		Given map[string]string
		Want  string
	}
	Scores []struct {
		Text   string
		Metas  map[string]string
		Prefix string
	}
}

// The stage helpers match the release's own functions
// (scripts/verify/ref_ace_music_stages.py).
func TestAceMusicStagesMatchRelease(t *testing.T) {
	raw, err := os.ReadFile("testdata/ace-music-stages/cases.json")
	if err != nil {
		t.Fatal(err)
	}
	var c aceStageCases
	if err := json.Unmarshal(raw, &c); err != nil {
		t.Fatal(err)
	}
	for i, p := range c.Prompts {
		got, err := AceMusicChatPrompt(p.Caption, p.Lyrics, p.ABC)
		if err != nil {
			t.Fatal(err)
		}
		if got != p.Chat {
			t.Errorf("prompt %d:\n got %q\nwant %q", i, got, p.Chat)
		}
	}
	for i, p := range c.Probs {
		r := p.Recipe
		s := AceMusicSampling{Temperature: r.Temperature, TopK: r.TopK, TopP: r.TopP, Penalty: r.Penalty, Window: r.Window}
		got := aceStageProbs(p.Logits, func(j int) bool { return p.Allowed[j] }, s, p.History)
		worst, support := 0.0, 0
		for j := range got {
			worst = max(worst, math.Abs(float64(got[j]-p.Probs[j])))
			if (got[j] > 0) != (p.Probs[j] > 0) {
				support++
			}
		}
		if worst > 1e-6 || support > 0 {
			t.Errorf("probs %d (%s): worst %.3g, %d tokens kept on one side only", i, p.Stage, worst, support)
		}
	}
	for i, p := range c.Plans {
		got, err := ParseAceMusicPlan(p.Text)
		if err != nil {
			t.Fatal(err)
		}
		m := map[string]string{"caption": got.Caption, "bpm": got.BPM, "keyscale": got.KeyScale,
			"timesignature": got.TimeSignature, "duration": got.Duration, "language": got.Language}
		for k, v := range m {
			if v != p.Meta[k] {
				t.Errorf("plan %d %s: got %q, want %q", i, k, v, p.Meta[k])
			}
		}
	}
	for i, g := range c.Given {
		if got := aceGivenPlanPrefix(g.Text, g.Given); got != g.Want {
			t.Errorf("given %d:\n got %q\nwant %q", i, got, g.Want)
		}
	}
	for i, s := range c.Scores {
		got := aceScoreMetas(s.Text)
		if len(got) != len(s.Metas) {
			t.Errorf("score %d metas: got %v, want %v", i, got, s.Metas)
		}
		for k, v := range s.Metas {
			if got[k] != v {
				t.Errorf("score %d %s: got %q, want %q", i, k, got[k], v)
			}
		}
		if p := aceCompletedScorePrefix(s.Text); p != s.Prefix {
			t.Errorf("score %d prefix:\n got %q\nwant %q", i, p, s.Prefix)
		}
	}
}
