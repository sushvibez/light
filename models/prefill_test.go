package models

import (
	"math"
	"math/rand/v2"
	"testing"

	"light/device"
	"light/dtype"
	"light/ops"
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
func TestFeedForwardByRows(t *testing.T) {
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
		sliced, err := byRows(h, rows, func(h *tensor.Tensor) (*tensor.Tensor, error) { return m.feedForward(m.Blocks[0], h) })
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

// randomWeights fills a model's weights: the constructors leave BF16
// embeddings and Qwen3.5's projections at zero.
func randomWeights(t *testing.T, ps []*tensor.Tensor) {
	t.Helper()
	rng := rand.New(rand.NewPCG(3, 4))
	for _, p := range ps {
		v := make([]float32, p.NumElements())
		for i := range v {
			if p.Rank() == 1 { // norm gains
				v[i] = float32(1 + 0.2*rng.NormFloat64())
			} else {
				v[i] = float32(rng.NormFloat64() / math.Sqrt(float64(p.Dim(1))))
			}
		}
		setWeight(t, p, v)
	}
}

func setWeight(t *testing.T, p *tensor.Tensor, v []float32) {
	t.Helper()
	x, err := tensor.New(v, p.Shape().Dims(), device.CPU())
	if err == nil {
		x, err = ops.Cast(x, p.DType())
	}
	if err == nil {
		x, err = x.To(p.Device())
	}
	if err == nil {
		err = p.CopyFrom(x)
	}
	if err != nil {
		t.Fatal(err)
	}
}

// flashLlama and flashQwen35 are small random BF16 models the flash prefill
// takes; Qwen3.5's has its real head dims and a decay within the real range.
func flashLlama(t *testing.T, dev device.Device) *Llama {
	m, err := NewLlama(LlamaConfig{VocabSize: 64, HiddenSize: 128, IntermediateSize: 256, NumLayers: 2, NumHeads: 4, NumKVHeads: 2,
		HeadDim: 64, MaxPosition: 8192, RopeBase: 10000, RmsEps: 1e-6, WeightDType: dtype.BF16, QKNorm: true}, dev)
	if err != nil {
		t.Fatal(err)
	}
	randomWeights(t, m.Parameters())
	return m
}

func flashQwen35(t *testing.T, dev device.Device) *Qwen35 {
	m, err := NewQwen35(Qwen35Config{VocabSize: 64, HiddenSize: 64, IntermediateSize: 128, NumLayers: 4, LinearLayers: []bool{true, false, true, false},
		NumHeads: 4, NumKVHeads: 2, HeadDim: 256, PartialRotary: 0.25, RopeBase: 1e7, AttnOutputGate: true,
		LinearKHeads: 2, LinearVHeads: 2, LinearKDim: 128, LinearVDim: 128, ConvKernel: 4,
		RmsEps: 1e-6, MaxPosition: 8192, TieEmbed: true, WeightDType: dtype.BF16}, dev)
	if err != nil {
		t.Fatal(err)
	}
	randomWeights(t, m.Parameters())
	for _, b := range m.Blocks {
		if b.linear {
			setWeight(t, b.NegA, []float32{-1, -8})
			setWeight(t, b.DtBias, []float32{-6, -3})
		}
	}
	return m
}

// testFlashPrefill compares the flash prefill of an n-token prompt, and a
// decode step on its cache, with materialised scores.
func testFlashPrefill(t *testing.T, m interface {
	CausalLM
	longPrefiller
}, dev device.Device, n int, tol float64) {
	t.Helper()
	prompt := make([]int64, n)
	for i := range prompt {
		prompt[i] = int64((i*i + 3*i) % 64)
	}
	run := func(env string, want bool) [2][]float32 {
		t.Setenv("LIGHT_FLASH_PREFILL", env)
		if m.wholePrefill(n, dev) != want {
			t.Fatalf("LIGHT_FLASH_PREFILL=%s: flash prefill is not %v", env, want)
		}
		c := NewKVCache(m.NumLayers())
		row, err := Prefill(m, prompt, c, dev)
		if err != nil {
			t.Fatal(err)
		}
		if row, err = row.To(device.CPU()); err != nil {
			t.Fatal(err)
		}
		return [2][]float32{tensor.MustSlice[float32](row), lastLogits(t, m, []int64{5}, c, dev)}
	}
	want, got := run("0", false), run("1", true)
	for i, what := range []string{"prompt", "next token"} {
		d, size := maxAbsDiff(want[i], got[i]), maxAbsDiff(want[i], make([]float32, len(want[i])))
		t.Logf("%s: largest logit %.3g, largest difference %.3g", what, size, d)
		if size < 0.5 || d > tol || math.IsNaN(d) {
			t.Errorf("%s: largest logit %g, largest difference %g", what, size, d)
		}
	}
}

func takesFlash(t *testing.T) device.Device {
	gpu, err := device.CUDA(0)
	if err != nil {
		t.Skipf("no CUDA: %v", err)
	}
	if major, total, ok := flashCard(gpu); !ok || !flashFits(8192, 1024, major, total) {
		t.Skip("this card does not take the flash prefill")
	}
	t.Setenv("LIGHT_PREFILL_CHUNK", "")
	return gpu
}

// On a CUDA card the flash prefill gives the logits of materialised scores,
// over more rows than one slice of the other layers.
func TestFlashPrefillMatchesChunkedCUDA(t *testing.T) {
	gpu := takesFlash(t)
	testFlashPrefill(t, flashLlama(t, gpu), gpu, 5003, 0.1)
}

func TestQwen35FlashPrefillMatchesChunkedCUDA(t *testing.T) {
	gpu := takesFlash(t)
	testFlashPrefill(t, flashQwen35(t, gpu), gpu, 5003, 0.1)
}

// The same on the CPU with a reference version of the kernel: the Go side of
// the path, head repeat and layouts included.
func TestFlashPrefillCPUKernel(t *testing.T) {
	if !h3WithCPUKernels(t) {
		return
	}
	card := flashCard
	defer func() { flashCard = card }()
	flashCard = func(device.Device) (int, int, bool) { return 12, 16 << 30, true }
	t.Setenv("LIGHT_PREFILL_CHUNK", "")
	cpu := device.CPU()
	for _, m := range []interface {
		CausalLM
		longPrefiller
	}{flashLlama(t, cpu), flashQwen35(t, cpu)} {
		h3FlashCalls = 0
		testFlashPrefill(t, m, cpu, 1100, 0.1)
		if h3FlashCalls != 2 { // both models have two full-attention layers
			t.Errorf("%T: the kernel ran %d times", m, h3FlashCalls)
		}
	}
}

// What the flash prefill is chosen for: Llama by default, Qwen3.5 on request.
func TestFlashPrefillGates(t *testing.T) {
	card := flashCard
	defer func() { flashCard = card }()
	flashCard = func(device.Device) (int, int, bool) { return 12, 16 << 30, true }
	cpu := device.CPU()
	l, q := flashLlama(t, cpu), flashQwen35(t, cpu)
	q2 := *q
	q2.mrope = &[2]*tensor.Tensor{}
	q3 := *q
	q3.attnScaleVal = 1
	q4 := *q
	q4.Cfg.WeightDType = dtype.F32
	q5 := *q
	q5.Cfg.HeadDim = 96
	for _, c := range []struct {
		flash, chunk string
		m            longPrefiller
		T            int
		want         bool
	}{
		{"", "", l, 1024, true}, {"1", "", l, 1024, true}, {"0", "", l, 1024, false}, {"", "512", l, 1024, false}, {"", "", l, 1023, false},
		{"", "", q, 1024, false}, {"1", "", q, 1024, true}, {"0", "", q, 1024, false}, {"1", "512", q, 1024, false}, {"1", "", q, 1023, false},
		{"1", "", q, 1 << 20, false}, // past a third of the card
		{"1", "", &q2, 1024, false}, {"1", "", &q3, 1024, false}, {"1", "", &q4, 1024, false}, {"1", "", &q5, 1024, false},
	} {
		t.Setenv("LIGHT_FLASH_PREFILL", c.flash)
		t.Setenv("LIGHT_PREFILL_CHUNK", c.chunk)
		if got := c.m.wholePrefill(c.T, cpu); got != c.want {
			t.Errorf("%T, %d tokens, LIGHT_FLASH_PREFILL=%q, LIGHT_PREFILL_CHUNK=%q: %v", c.m, c.T, c.flash, c.chunk, got)
		}
	}
}

// Gated DeltaNet in slices gives the output and leaves the states it gives
// whole, down to a last slice of one token.
func TestDeltaNetByRows(t *testing.T) {
	cpu := device.CPU()
	m, err := LoadQwen35FromHF(qwen35TinyDir, cpu, dtype.F32)
	if err != nil {
		t.Fatal(err)
	}
	ids := qwen35TinyIDs()
	x, err := tensor.New(ids, []int{1, len(ids)}, cpu)
	if err != nil {
		t.Fatal(err)
	}
	h, err := m.TokenEmb.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	run := func(rows int) [3][]float32 {
		c := NewKVCache(m.NumLayers())
		o, err := byRows(h, rows, func(h *tensor.Tensor) (*tensor.Tensor, error) { return m.deltaNet(m.Blocks[0], h, 1, h.Dim(1), c, 0) })
		if err != nil {
			t.Fatal(err)
		}
		var r [3][]float32
		for i, x := range []*tensor.Tensor{o, c.Conv[0], c.Rec[0]} {
			if x, err = x.Contiguous(); err != nil {
				t.Fatal(err)
			}
			r[i] = tensor.MustSlice[float32](x)
		}
		return r
	}
	whole := run(len(ids))
	for _, rows := range []int{1, 16, 23, 64} { // 70 tokens: 23 leaves one
		for i, x := range run(rows) {
			if d := maxAbsDiff(whole[i], x); len(x) != len(whole[i]) || d > 1e-5 {
				t.Errorf("%d rows, tensor %d: largest difference %g", rows, i, d)
			}
		}
	}
}
