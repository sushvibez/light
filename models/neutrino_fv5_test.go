package models

import (
	"math"
	"os"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// neutrinoFV5Tiny is a random Qwen3 (hidden 256, 2 layers, vocab 320, heads of 128) laid
// out like the Neutrino-8B GGUF pack: linears FV5, token_embd / output FV5B,
// norms F32, the release's chat template and a byte-level BPE in the
// metadata. ref.safetensors: transformers F32 logits of the same model with
// the weights dequantized by the fork's NumPy code, and its greedy path
// (scripts/verify/make_fv5_fixtures.py).
const neutrinoFV5Tiny = "testdata/neutrino-fv5-tiny"

func TestNeutrinoFV5TinyGGUF(t *testing.T) {
	path := neutrinoFV5Tiny + "/model.gguf"
	arch, err := GGUFArchitecture(path)
	if err != nil || arch != "qwen3" {
		t.Fatalf("architecture %q, %v", arch, err)
	}
	lm, err := LoadChatModelGGUF(path, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	m, ok := lm.(*Llama)
	if !ok {
		t.Fatalf("loader returned %T", lm)
	}
	if !m.Cfg.QKNorm || m.Cfg.TieEmbed || m.Cfg.NumLayers != 2 || m.Cfg.VocabSize != 320 || m.Cfg.HeadDim != 128 {
		t.Fatalf("config %+v", m.Cfg)
	}
	// The packed weights stay packed: no F32 copy of any matrix.
	if dt := m.Blocks[1].DownProj.W.DType(); dt != dtype.FV5 {
		t.Fatalf("ffn_down kept as %v", dt)
	}
	if a, b := m.TokenEmb.Weight.DType(), m.LMHead.W.DType(); a != dtype.FV5B || b != dtype.FV5B {
		t.Fatalf("embedding %v, head %v", a, b)
	}

	fh, err := os.Open(neutrinoFV5Tiny + "/ref.safetensors")
	if err != nil {
		t.Fatal(err)
	}
	defer fh.Close()
	ref, _, err := safetensors.Load(fh, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	pids := tensor.MustSlice[int64](ref["prompt_ids"])
	want := tensor.MustSlice[float32](ref["logits"])
	V := m.Cfg.VocabSize

	// Teacher-forced: every position of the prompt in one forward.
	x, _ := tensor.New(pids, []int{1, len(pids)}, device.CPU())
	logits, err := m.ForwardWithCache(x, NewKVCache(m.NumLayers()))
	if err != nil {
		t.Fatal(err)
	}
	got := tensor.MustSlice[float32](logits)
	var maxD, maxRef float64
	for i := range want {
		maxD = max(maxD, math.Abs(float64(got[i]-want[i])))
		maxRef = max(maxRef, math.Abs(float64(want[i])))
	}
	t.Logf("prompt logits: max |diff| %.2e (max |logit| %.2f, %d positions)", maxD, maxRef, len(pids))
	if maxD > 1e-3 {
		t.Errorf("prompt logits differ by %.2e", maxD)
	}

	// Free-running greedy with the KV cache equals transformers' path.
	wantIDs := tensor.MustSlice[int64](ref["greedy_ids"])
	wantG := tensor.MustSlice[float32](ref["greedy_logits"])
	cache := NewKVCache(m.NumLayers())
	row := lastLogits(t, m, pids, cache, device.CPU())
	var gen []int64
	maxD = 0
	for s := range wantIDs {
		best := 0
		for i, v := range row {
			if v > row[best] {
				best = i
			}
			maxD = max(maxD, math.Abs(float64(v-wantG[s*V+i])))
		}
		gen = append(gen, int64(best))
		if s+1 < len(wantIDs) {
			row = lastLogits(t, m, []int64{int64(best)}, cache, device.CPU())
		}
	}
	t.Logf("greedy %v (reference %v), max |diff| %.2e", gen, wantIDs, maxD)
	for i := range wantIDs {
		if gen[i] != wantIDs[i] {
			t.Fatalf("greedy token %d = %d, want %d", i, gen[i], wantIDs[i])
		}
	}
	if maxD > 1e-3 {
		t.Errorf("greedy logits differ by %.2e", maxD)
	}
}
