package models

import (
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"github.com/sushvibez/light/dtype"
)

// TestAceMusicRealDSpark checks the DSpark drafter on the real weights
// (float32) against the release's DSparkDrafter in greedy rounds
// (scripts/verify/ref_ace_music_dspark_real.py, LIGHT_ACE_MUSIC_DSPARK_REF):
// the first round's slot scores, the rounds, and the tokens, which must
// equal plain greedy decoding.
func TestAceMusicRealDSpark(t *testing.T) {
	release, ref, dev := aceRealRef(t, "LIGHT_ACE_MUSIC_DSPARK_REF")
	var c struct {
		aceDSparkCase
		Speculative []int64
	}
	raw, err := os.ReadFile(filepath.Join(ref, "case.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &c); err != nil {
		t.Fatal(err)
	}
	lm, err := LoadAceMusicLM(filepath.Join(release, "lm"), dev, dtype.F32, 0)
	if err != nil {
		t.Fatal(err)
	}
	d, err := LoadAceMusicDrafter(filepath.Join(release, "drafter"), lm)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("drafter taps %v, %d layers, mask %d", d.Taps, len(d.layers), d.Mask)

	st := &aceSpecTarget{lm: lm, d: d, cache: NewKVCache(lm.NumLayers())}
	logits, err := st.prefill(c.Prompt)
	if err != nil {
		t.Fatal(err)
	}
	var scores []float32
	if _, err := d.Draft(int64(aceArgmax(logits)), c.Count, func(_ int, s []float32) int64 {
		scores = append(scores, s...)
		return int64(aceArgmax(s))
	}); err != nil {
		t.Fatal(err)
	}
	want, _ := aceReadF32(t, filepath.Join(ref, "first_scores.npy"))
	rel, worst := aceRel(scores, want)
	t.Logf("first round's slot scores: rel %.2e, max |diff| %.3g", rel, worst)
	if rel > 1e-3 {
		t.Errorf("slot scores: rel %.2e (limit 1e-3)", rel)
	}

	// Plain greedy decoding on the cache, then the rounds.
	t0 := time.Now()
	cache := NewKVCache(lm.NumLayers())
	if logits, err = lm.lastLogits(c.Prompt, cache); err != nil {
		t.Fatal(err)
	}
	var plain []int64
	for len(plain) < c.N {
		plain = append(plain, int64(aceArgmax(logits)))
		if logits, err = lm.lastLogits(plain[len(plain)-1:], cache); err != nil {
			t.Fatal(err)
		}
	}
	plainTime := time.Since(t0)
	t0 = time.Now()
	tokens, rounds, err := lm.AceMusicGreedyDraft(d, c.Prompt, c.N, c.Count)
	if err != nil {
		t.Fatal(err)
	}
	draftTime := time.Since(t0)
	same := 0
	for i := range min(len(rounds), len(c.Rounds)) {
		g, w := rounds[i], c.Rounds[i]
		if g.Anchor == w.Anchor && slices.Equal(g.Drafts, w.Drafts) && g.Accepted == w.Accepted {
			same++
		} else if i-same < 3 {
			t.Logf("round %d: %+v, the release %+v", i, g, w)
		}
	}
	accepted, refAccepted := 0, 0
	for _, r := range rounds {
		accepted += r.Accepted
	}
	for _, r := range c.Rounds {
		refAccepted += r.Accepted
	}
	t.Logf("Light: %d rounds, %d of %d drafts accepted (%.2f tokens a round); the release: %d rounds, %d accepted; rounds equal: %d",
		len(rounds), accepted, c.Count*len(rounds), float64(c.N-1)/float64(len(rounds)), len(c.Rounds), refAccepted, same)
	t.Logf("%d tokens: plain %s, with the drafter %s", c.N, plainTime.Round(time.Millisecond), draftTime.Round(time.Millisecond))
	if !slices.Equal(plain, c.Plain) {
		t.Errorf("Light's plain greedy %v,\nthe release's %v", plain, c.Plain)
	}
	if !slices.Equal(tokens, c.Plain) {
		t.Errorf("Light's speculative tokens %v,\nthe release's plain greedy %v", tokens, c.Plain)
	}
	if same*10 < 9*len(c.Rounds) {
		t.Errorf("only %d of %d rounds equal the release's", same, len(c.Rounds))
	}
}
