package models

import (
	"testing"

	"light/device"
	"light/dtype"
	"light/tensor"
)

func TestPrefillChunk(t *testing.T) {
	t.Setenv("LIGHT_PREFILL_CHUNK", "")
	// Short prompts run whole; long ones stay within the score budget, in
	// powers of two but for the last chunk.
	if n := PrefillChunk(32, 0, 5000, prefillScoreBudget); n != 5000 {
		t.Errorf("5000 tokens, 32 heads: first chunk %d, want all", n)
	}
	for _, heads := range []int{8, 16, 32} {
		for _, total := range []int{16 << 10, 130560, 262144} {
			off, chunks := 0, 0
			for off < total {
				n := PrefillChunk(heads, off, total-off, prefillScoreBudget)
				if n < 1 || (heads*n*(off+n) > prefillScoreBudget && n > 64) {
					t.Fatalf("%d heads, %d of %d: chunk %d", heads, off, total, n)
				}
				if off+n < total && n&(n-1) != 0 {
					t.Fatalf("%d heads, %d of %d: chunk %d is not a power of two", heads, off, total, n)
				}
				off += n
				chunks++
			}
			t.Logf("%d heads, %d tokens: %d chunks", heads, total, chunks)
		}
	}
	if b := budgetFor(16 << 30); b != 1<<29 || budgetFor(80<<30) != prefillScoreBudget || PrefillChunk(32, 0, 5000, b) != 4096 {
		t.Errorf("16 GB card: budget %d, first of 5000 tokens %d", b, PrefillChunk(32, 0, 5000, b))
	}
	t.Setenv("LIGHT_PREFILL_CHUNK", "100")
	if n := PrefillChunk(32, 0, 5000, prefillScoreBudget); n != 100 {
		t.Errorf("LIGHT_PREFILL_CHUNK=100: chunk %d", n)
	}
}

// A prompt prefilled in chunks gives the logits of one forward over it, and
// leaves the cache in a state decoding continues from alike, for every
// attention kind that is split: full, GQA with a sliding window, scaled
// RoPE, and Gated DeltaNet (whose conv and delta-rule state cross chunks).
func TestPrefillChunkedMatchesWhole(t *testing.T) {
	cpu := device.CPU()
	base := LlamaConfig{VocabSize: 64, HiddenSize: 32, IntermediateSize: 48, NumLayers: 2, NumHeads: 4, NumKVHeads: 2,
		HeadDim: 8, MaxPosition: 512, RopeBase: 10000, RmsEps: 1e-6, WeightDType: dtype.F32, QKNorm: true}
	window, scaled := base, base
	window.SlidingWindow = 24
	scaled.RopeScaling = &RopeScaling{Type: "llama3", Factor: 32, LowFreqFactor: 1, HighFreqFactor: 4, OriginalMaxPositions: 128}
	ms := map[string]CausalLM{}
	for name, cfg := range map[string]LlamaConfig{"full": base, "window": window, "llama3 rope": scaled} {
		m, err := NewLlama(cfg, cpu)
		if err != nil {
			t.Fatal(err)
		}
		ms[name] = m
	}
	q, err := LoadQwen35FromHF(qwen35TinyDir, cpu, dtype.F32)
	if err != nil {
		t.Fatal(err)
	}
	ms["qwen3.5"] = q
	prompt := make([]int64, 211)
	for i := range prompt {
		prompt[i] = int64((37*i + 11) % 64)
	}
	for name, m := range ms {
		want := lastLogits(t, m, prompt, NewKVCache(m.NumLayers()), cpu)
		wantNext := func() []float32 {
			c := NewKVCache(m.NumLayers())
			lastLogits(t, m, prompt, c, cpu)
			return lastLogits(t, m, []int64{5}, c, cpu)
		}()
		for _, chunk := range []string{"1", "64", "50", "1000"} {
			t.Setenv("LIGHT_PREFILL_CHUNK", chunk)
			c := NewKVCache(m.NumLayers())
			c.MinCapacity = len(prompt) + 8
			row, err := Prefill(m, prompt, c, cpu)
			if err != nil {
				t.Fatalf("%s chunk %s: %v", name, chunk, err)
			}
			if row.Dim(0) != 1 || row.Dim(1) != m.VocabSize() || c.Len != len(prompt) {
				t.Fatalf("%s chunk %s: logits %v, cache.Len %d", name, chunk, row.Shape(), c.Len)
			}
			if d := maxAbsDiff(want, tensor.MustSlice[float32](row)); d > 1e-4 {
				t.Errorf("%s chunk %s: prompt logits differ by %.2g", name, chunk, d)
			}
			if d := maxAbsDiff(wantNext, lastLogits(t, m, []int64{5}, c, cpu)); d > 1e-4 {
				t.Errorf("%s chunk %s: next-token logits differ by %.2g", name, chunk, d)
			}
			if name != "window" && c.Capacity() != 256 {
				t.Errorf("%s chunk %s: capacity %d, want one allocation of 256", name, chunk, c.Capacity())
			}
		}
	}
}

// LongRoPE models are not split: their factors depend on the whole length.
func TestPrefillLongRoPEWhole(t *testing.T) {
	m := &Llama{Cfg: LlamaConfig{NumHeads: 4, RopeScaling: &RopeScaling{Type: "longrope"}}}
	if m.prefillHeads() != 0 {
		t.Error("a LongRoPE prompt would be split")
	}
}

func TestFlashFits(t *testing.T) {
	const gb = 1 << 30
	for _, c := range []struct {
		name                   string
		T, width, major, total int
		want                   bool
	}{
		{"Llama-3.2-1B, 128k, 16 GB", 128 << 10, 2048, 12, 159 * gb / 10, true},
		{"8B, 128k, 16 GB", 128 << 10, 4096, 12, 16 * gb, false},
		{"8B, 128k, 32 GB", 128 << 10, 4096, 12, 32 * gb, true},
		{"T4 (7.5)", 2048, 2048, 7, 16 * gb, false},
	} {
		if got := flashFits(c.T, c.width, c.major, c.total); got != c.want {
			t.Errorf("%s: %v, want %v", c.name, got, c.want)
		}
	}
}

// The feed-forward in slices gives what it gives whole.
func TestFeedForwardRows(t *testing.T) {
	cpu := device.CPU()
	m, err := NewLlama(LlamaConfig{VocabSize: 64, HiddenSize: 32, IntermediateSize: 48, NumLayers: 1, NumHeads: 4, NumKVHeads: 2,
		HeadDim: 8, MaxPosition: 64, RopeBase: 10000, RmsEps: 1e-6, WeightDType: dtype.F32}, cpu)
	if err != nil {
		t.Fatal(err)
	}
	ids := make([]int64, 2*23)
	for i := range ids {
		ids[i] = int64(i * 7 % 64)
	}
	x, err := tensor.New(ids, []int{2, 23}, cpu)
	if err != nil {
		t.Fatal(err)
	}
	h, err := m.Embed(x)
	if err != nil {
		t.Fatal(err)
	}
	whole, err := m.feedForward(m.Blocks[0], h)
	if err != nil {
		t.Fatal(err)
	}
	for _, rows := range []int{1, 5, 23} {
		sliced, err := m.feedForwardRows(m.Blocks[0], h, rows)
		if err != nil {
			t.Fatal(err)
		}
		if !sliced.Shape().Equal(whole.Shape()) {
			t.Fatalf("%d rows: shape %v, want %v", rows, sliced.Shape(), whole.Shape())
		}
		if d := maxAbsDiff(tensor.MustSlice[float32](whole), tensor.MustSlice[float32](sliced)); d > 1e-6 {
			t.Errorf("%d rows: largest difference %g", rows, d)
		}
	}
}

// On a CUDA card that takes it, the flash prefill (the default) gives the
// chunked prefill's logits, over more rows than one feed-forward slice.
func TestFlashPrefillMatchesChunkedCUDA(t *testing.T) {
	gpu, err := device.CUDA(0)
	if err != nil {
		t.Skipf("no CUDA: %v", err)
	}
	t.Setenv("LIGHT_PREFILL_CHUNK", "")
	t.Setenv("LIGHT_FLASH_PREFILL", "")
	m, err := NewLlama(LlamaConfig{VocabSize: 64, HiddenSize: 256, IntermediateSize: 512, NumLayers: 2, NumHeads: 4, NumKVHeads: 2,
		HeadDim: 64, MaxPosition: 8192, RopeBase: 10000, RmsEps: 1e-6, WeightDType: dtype.BF16, QKNorm: true}, gpu)
	if err != nil {
		t.Fatal(err)
	}
	prompt := make([]int64, 5003)
	for i := range prompt {
		prompt[i] = int64((i*i + 3*i) % 64)
	}
	if !m.wholePrefill(len(prompt), gpu) {
		t.Skip("this card does not take the flash prefill")
	}
	run := func() []float32 {
		row, err := Prefill(m, prompt, NewKVCache(m.NumLayers()), gpu)
		if err != nil {
			t.Fatal(err)
		}
		if row, err = row.To(device.CPU()); err != nil {
			t.Fatal(err)
		}
		return tensor.MustSlice[float32](row)
	}
	flash := run()
	t.Setenv("LIGHT_FLASH_PREFILL", "0")
	if m.wholePrefill(len(prompt), gpu) {
		t.Fatal("LIGHT_FLASH_PREFILL=0 did not turn it off")
	}
	d := maxAbsDiff(run(), flash)
	t.Logf("largest logit difference %g", d)
	if d > 0.1 {
		t.Errorf("largest logit difference %g", d)
	}
}
