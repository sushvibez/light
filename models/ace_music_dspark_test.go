package models

import (
	"encoding/json"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/npy"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

type aceDSparkCase struct {
	Prompt   []int64
	Count, N int
	Plain    []int64
	Rounds   []struct {
		Anchor    int64
		Drafts    []int64
		Accepted  int
		Committed []int64
	}
}

func aceDSparkSetup(t *testing.T) (*AceMusicLM, *AceMusicDrafter, aceDSparkCase) {
	t.Helper()
	lm, err := LoadAceMusicLM("testdata/ace-music-lm/lm", device.CPU(), dtype.F32, 0)
	if err != nil {
		t.Fatal(err)
	}
	dir := "testdata/ace-music-dspark"
	d, err := LoadAceMusicDrafter(filepath.Join(dir, "drafter"), lm)
	if err != nil {
		t.Fatal(err)
	}
	var c aceDSparkCase
	raw, err := os.ReadFile(filepath.Join(dir, "case.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &c); err != nil {
		t.Fatal(err)
	}
	return lm, d, c
}

// TestAceMusicDSparkMatchesRelease runs greedy speculative rounds with a
// tiny random drafter on the tiny looped LM against the release's
// DSparkDrafter in speculative.greedy_round's rounds
// (scripts/verify/ref_ace_music_dspark.py): the first round's slot scores,
// every round's drafts and accepted count, and the tokens, which equal
// plain greedy decoding.
func TestAceMusicDSparkMatchesRelease(t *testing.T) {
	lm, d, c := aceDSparkSetup(t)

	// The first round's slot scores.
	st := &aceSpecTarget{lm: lm, d: d, cache: NewKVCache(lm.NumLayers())}
	logits, err := st.prefill(c.Prompt)
	if err != nil {
		t.Fatal(err)
	}
	anchor := int64(aceArgmax(logits))
	var scores []float32
	if _, err := d.Draft(anchor, c.Count, func(_ int, s []float32) int64 {
		scores = append(scores, s...)
		return int64(aceArgmax(s))
	}); err != nil {
		t.Fatal(err)
	}
	x, err := npy.ReadFile("testdata/ace-music-dspark/first_scores.npy", device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	r := aceRelMax(t, scores, tensor.MustSlice[float32](x))
	t.Logf("first round's slot scores: max error %.3g of the largest value", r)
	if r > 1e-4 {
		t.Errorf("slot scores: max error %.3g of the largest (limit 1e-4)", r)
	}

	tokens, rounds, err := lm.AceMusicGreedyDraft(d, c.Prompt, c.N, c.Count)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(tokens, c.Plain) {
		t.Errorf("tokens %v,\nplain greedy %v", tokens, c.Plain)
	}
	if len(rounds) != len(c.Rounds) {
		t.Errorf("%d rounds, the release %d", len(rounds), len(c.Rounds))
	}
	accepted, drafted := 0, 0
	for i := range min(len(rounds), len(c.Rounds)) {
		g, w := rounds[i], c.Rounds[i]
		if g.Anchor != w.Anchor || !slices.Equal(g.Drafts, w.Drafts) || g.Accepted != w.Accepted || !slices.Equal(g.Committed, w.Committed) {
			t.Errorf("round %d: %+v, the release %+v", i, g, w)
		}
		accepted += g.Accepted
		drafted += len(g.Drafts)
	}
	t.Logf("%d rounds, %d of %d drafts accepted", len(rounds), accepted, drafted)
	if accepted == 0 || accepted == drafted {
		t.Errorf("the case should accept some drafts and reject others (%d of %d)", accepted, drafted)
	}
}

// TestAceMusicDSparkStageMatchesPlain runs a stage with and without the
// drafter under sampling that leaves one token (top-k 1), with the window
// repetition penalty: speculative rounds must write the same tokens, the
// penalty counting the drafts before each slot.
func TestAceMusicDSparkStageMatchesPlain(t *testing.T) {
	lm, d, c := aceDSparkSetup(t)
	v := &aceVocab{stops: map[int32]bool{}, think: -1}
	all := func(int) bool { return true }
	for _, s := range []AceMusicSampling{
		{Temperature: 1, TopK: 1, TopP: 1, Penalty: 1},
		{Temperature: 1, TopK: 1, TopP: 1, Penalty: 1.3, Window: 6},
	} {
		var plain []int32
		if _, err := lm.sampleStage(v, "plan", c.Prompt, &plain, s, 1, 60, all, &AceMusicRequest{}); err != nil {
			t.Fatal(err)
		}
		var drafted []int32
		rounds, accepted := 0, 0
		r := &AceMusicRequest{Drafter: d, Draft: map[string]int{"plan": 7}, Rounds: func(_ string, x AceMusicRound) {
			rounds++
			accepted += x.Accepted
		}}
		if _, err := lm.sampleStage(v, "plan", c.Prompt, &drafted, s, 1, 60, all, r); err != nil {
			t.Fatal(err)
		}
		t.Logf("penalty %g: %d tokens in %d rounds, %d drafts accepted", s.Penalty, len(drafted), rounds, accepted)
		if !slices.Equal(plain, drafted) {
			t.Errorf("penalty %g: with the drafter %v,\nplain %v", s.Penalty, drafted, plain)
		}
		if rounds == 0 || (s.Penalty == 1 && accepted == 0) {
			t.Errorf("penalty %g: %d rounds, %d drafts accepted", s.Penalty, rounds, accepted)
		}
	}
}

// TestAceMusicDSparkGreedyEqualsPlain needs no reference: a random drafter
// whose Markov head follows the bigrams of plain greedy decoding, written
// here, must leave greedy decoding unchanged while accepting some drafts.
func TestAceMusicDSparkGreedyEqualsPlain(t *testing.T) {
	lm, err := LoadAceMusicLM("testdata/ace-music-lm/lm", device.CPU(), dtype.F32, 0)
	if err != nil {
		t.Fatal(err)
	}
	prompt := []int64{5, 17, 3, 88, 42, 9, 61, 30, 2}
	const n = 30
	cache := NewKVCache(lm.NumLayers())
	logits, err := lm.lastLogits(prompt, cache)
	if err != nil {
		t.Fatal(err)
	}
	var plain []int64
	for len(plain) < n {
		plain = append(plain, int64(aceArgmax(logits)))
		if logits, err = lm.lastLogits(plain[len(plain)-1:], cache); err != nil {
			t.Fatal(err)
		}
	}
	D, V := lm.Cfg.HiddenSize, lm.Cfg.VocabSize
	rng := rand.New(rand.NewPCG(1, 2))
	randn := func(scale float64, shape ...int) *tensor.Tensor {
		size := 1
		for _, s := range shape {
			size *= s
		}
		v := make([]float32, size)
		for i := range v {
			v[i] = float32(rng.NormFloat64() * scale)
		}
		x, err := tensor.New(v, shape, device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		return x
	}
	const H, KV, HD, I = 2, 1, 16, 48
	w := map[string]*tensor.Tensor{
		"fc.weight":          randn(1/math.Sqrt(5*float64(D)), D, 5*D),
		"hidden_norm.weight": randn(0.1, D),
		"norm.weight":        randn(0.1, D),
	}
	for i := range 2 {
		p := "layers." + strconv.Itoa(i) + "."
		for _, l := range []struct {
			name    string
			out, in int
		}{{"self_attn.q_proj", H * HD, D}, {"self_attn.k_proj", KV * HD, D}, {"self_attn.v_proj", KV * HD, D},
			{"self_attn.o_proj", D, H * HD}, {"mlp.gate_proj", I, D}, {"mlp.up_proj", I, D}, {"mlp.down_proj", D, I}} {
			w[p+l.name+".weight"] = randn(1/math.Sqrt(float64(l.in)), l.out, l.in)
		}
		for _, l := range []struct {
			name string
			size int
		}{{"input_layernorm", D}, {"post_attention_layernorm", D}, {"self_attn.q_norm", HD}, {"self_attn.k_norm", HD}} {
			w[p+l.name+".weight"] = randn(0.1, l.size)
		}
	}
	w1 := tensor.MustSlice[float32](randn(0.05, V, V))
	for i := range V {
		w1[i*V+i]++
	}
	w2 := tensor.MustSlice[float32](randn(0.1, V, V))
	chain := append([]int64{prompt[len(prompt)-1]}, plain...)
	for i := 0; i+1 < len(chain); i++ {
		w2[int(chain[i+1])*V+int(chain[i])] = 8
	}
	var err1, err2 error
	if w["markov_head.markov_w1.weight"], err1 = tensor.New(w1, []int{V, V}, device.CPU()); err1 != nil {
		t.Fatal(err1)
	}
	if w["markov_head.markov_w2.weight"], err2 = tensor.New(w2, []int{V, V}, device.CPU()); err2 != nil {
		t.Fatal(err2)
	}
	dir := t.TempDir()
	f, err := os.Create(filepath.Join(dir, "model.safetensors"))
	if err != nil {
		t.Fatal(err)
	}
	if err := safetensors.Write(f, w, nil); err != nil {
		t.Fatal(err)
	}
	f.Close()
	cfg := `{"block_size": 8, "head_dim": 16, "hidden_size": ` + strconv.Itoa(D) + `, "mask_token_id": ` + strconv.Itoa(V-1) +
		`, "num_attention_heads": 2, "num_key_value_heads": 1, "rms_norm_eps": 1e-6,
		"rope_parameters": {"rope_theta": 10000000.0}, "target_layer_ids": [1, 6, 23, 26, 29],
		"target_layer_ids_by_depth": {"2": [1, 6, 23, 26, 29]}}`
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(cfg), 0o644); err != nil {
		t.Fatal(err)
	}
	d, err := LoadAceMusicDrafter(dir, lm)
	if err != nil {
		t.Fatal(err)
	}
	tokens, rounds, err := lm.AceMusicGreedyDraft(d, prompt, n, 7)
	if err != nil {
		t.Fatal(err)
	}
	accepted := 0
	for _, r := range rounds {
		accepted += r.Accepted
	}
	t.Logf("%d tokens in %d rounds, %d drafts accepted", n, len(rounds), accepted)
	if !slices.Equal(tokens, plain) {
		t.Errorf("tokens %v,\nplain greedy %v", tokens, plain)
	}
	if accepted == 0 {
		t.Error("no draft accepted")
	}
}
