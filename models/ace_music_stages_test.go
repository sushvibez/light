package models

import (
	"encoding/json"
	"math"
	"math/rand/v2"
	"os"
	"slices"
	"sort"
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

// aceTruncate's top-k selection gives exactly what a stable sort of the
// whole vocabulary gives, ties at the cut included.
func TestAceTruncateSelectionEqualsSort(t *testing.T) {
	sorted := func(probs []float32, topP float64, topK int) []float32 {
		n := len(probs)
		limit := min(topK, n)
		order := make([]int, n)
		for i := range order {
			order[i] = i
		}
		sort.SliceStable(order, func(a, b int) bool { return probs[order[a]] > probs[order[b]] })
		var total, before, kept float32
		for _, i := range order {
			total += probs[i]
		}
		keep := make([]bool, n)
		for r, i := range order {
			keep[r] = r < limit && (topP >= 1 || before < float32(topP)*total || r == 0)
			before += probs[i]
		}
		for r, i := range order {
			if keep[r] {
				kept += probs[i]
			}
		}
		out := make([]float32, n)
		for r, i := range order {
			if keep[r] {
				out[i] = probs[i] / kept
			}
		}
		return out
	}
	rng := rand.New(rand.NewPCG(3, 4))
	for trial := range 200 {
		n := 1 + rng.IntN(3000)
		p := make([]float32, n)
		levels := 1 + rng.IntN(40) // few levels: many ties
		var sum float32
		for i := range p {
			if rng.IntN(4) > 0 {
				p[i] = float32(1 + rng.IntN(levels))
			}
			sum += p[i]
		}
		for i := range p {
			p[i] /= max(sum, 1)
		}
		topK := 1 + rng.IntN(120)
		topP := []float64{0.5, 0.9, 0.95, 1}[rng.IntN(4)]
		want := sorted(p, topP, topK)
		got := slices.Clone(p)
		aceTruncate(got, topP, topK)
		if !slices.Equal(got, want) {
			t.Fatalf("trial %d (n %d, top-k %d, top-p %g): selection differs from the sort", trial, n, topK, topP)
		}
	}
}

// aceStageProbsOneByOne is aceStageProbs as it was before the mask, the
// parallel exponentials and the radix sort: the reference the fast path
// must equal bit for bit.
func aceStageProbsOneByOne(logits []float32, allowed func(int) bool, s AceMusicSampling, history []int32) []float32 {
	l := slices.Clone(logits)
	for i := range l {
		if !allowed(i) {
			l[i] = float32(math.Inf(-1))
		}
	}
	acePenalize(l, history, s.Penalty, s.Window)
	t := float32(max(s.Temperature, 1e-5))
	peak := float32(math.Inf(-1))
	for i := range l {
		l[i] /= t
		peak = max(peak, l[i])
	}
	var sum float64
	p := make([]float32, len(l))
	for i, v := range l {
		e := math.Exp(float64(v - peak))
		p[i] = float32(e)
		sum += e
	}
	for i := range p {
		p[i] = float32(float64(p[i]) / sum)
	}
	// aceTruncate with the whole vocabulary sorted.
	n, limit := len(p), len(p)
	if s.TopK > 0 {
		limit = min(s.TopK, n)
	}
	order := make([]int, n)
	for i := range order {
		order[i] = i
	}
	sort.SliceStable(order, func(a, b int) bool { return p[order[a]] > p[order[b]] })
	vals := slices.Clone(p)
	slices.Sort(vals)
	var total, before, kept float32
	for i := n - 1; i >= 0; i-- {
		total += vals[i]
	}
	keep := make([]bool, n)
	for r, i := range order {
		keep[r] = r < limit && (s.TopP >= 1 || before < float32(s.TopP)*total || r == 0)
		before += p[i]
	}
	for r, i := range order {
		if keep[r] {
			kept += p[i]
		}
	}
	out := make([]float32, n)
	for r, i := range order {
		if keep[r] {
			out[i] = p[i] / kept
		}
	}
	return out
}

// The stage distribution over a vocabulary the size of the release's, with
// the music stage's mask, the text stages' and the release's recipes, is
// the same bit for bit as computed one token at a time with a full sort.
func TestAceStageProbsFastEqualsOneByOne(t *testing.T) {
	old := aceWorkers
	aceWorkers = func() int { return 4 } // the chunks run as goroutines even at GOMAXPROCS=1
	defer func() { aceWorkers = old }()
	const vocab = 100000
	rng := rand.New(rand.NewPCG(7, 8))
	masks := map[string]func(int) bool{
		"plan":  func(i int) bool { return i < 60000 || i > 92000 },
		"abc":   func(i int) bool { return i < 50000 },
		"music": func(i int) bool { return (i >= 60000 && i <= 92000) || i == 93000 },
	}
	for trial := range 6 {
		for stage, allowed := range masks {
			logits := make([]float32, vocab)
			for i := range logits {
				logits[i] = float32(rng.NormFloat64() * (2 + float64(trial)*4)) // wide spreads underflow to zero
			}
			history := make([]int32, 80)
			for i := range history {
				history[i] = int32(60000 + rng.IntN(64))
			}
			s := AceMusicSamplingDefaults[stage]
			want := aceStageProbsOneByOne(logits, allowed, s, history)
			got := aceStageProbs(logits, allowed, s, history)
			if !slices.Equal(got, want) {
				t.Fatalf("trial %d, %s: the fast distribution differs", trial, stage)
			}
		}
	}
}

// The radix sort orders positive values, subnormals and infinity as
// slices.Sort does, leaves out zeros, and declines negatives and NaN.
func TestAceSortedPositive(t *testing.T) {
	rng := rand.New(rand.NewPCG(9, 10))
	for trial := range 50 {
		n := rng.IntN(5000)
		p := make([]float32, n)
		for i := range p {
			switch rng.IntN(6) {
			case 0:
				p[i] = 0
			case 1:
				p[i] = math.Float32frombits(uint32(1 + rng.IntN(1<<23))) // subnormal
			case 2:
				p[i] = float32(1 + rng.IntN(5)) // ties
			default:
				p[i] = float32(math.Exp(rng.NormFloat64() * 20))
			}
		}
		if trial == 0 && n > 0 {
			p[0] = float32(math.Inf(1))
		}
		var want []float32
		for _, v := range p {
			if v > 0 {
				want = append(want, v)
			}
		}
		slices.Sort(want)
		got, ok := aceSortedPositive(p)
		if !ok || !slices.Equal(got, want) {
			t.Fatalf("trial %d: radix order differs", trial)
		}
	}
	for _, bad := range []float32{-1, float32(math.NaN())} {
		if _, ok := aceSortedPositive([]float32{1, bad, 2}); ok {
			t.Fatalf("%v accepted", bad)
		}
	}
}

// BenchmarkAceStageProbs times one plan-stage distribution over the
// release's 280,845-token vocabulary (fast path, and one by one).
func BenchmarkAceStageProbs(b *testing.B) {
	rng := rand.New(rand.NewPCG(1, 2))
	logits := make([]float32, 280845)
	for i := range logits {
		logits[i] = float32(rng.NormFloat64() * 4)
	}
	allowed := func(i int) bool { return i < 248000 }
	s := AceMusicSamplingDefaults["plan"]
	b.Run("fast", func(b *testing.B) {
		mask := aceAllowedMask(allowed, len(logits))
		for range b.N {
			aceStageProbsMask(logits, mask, s, nil)
		}
	})
	b.Run("one-by-one", func(b *testing.B) {
		for range b.N {
			aceStageProbsOneByOne(logits, allowed, s, nil)
		}
	})
}
