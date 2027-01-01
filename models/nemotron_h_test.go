package models

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/devtest"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// A seeded tiny Nemotron-H (4 Mamba-2, 3 MLP, 2 attention layers) against
// transformers in float64 (scripts/verify/ref_nemotron_h.py): the 45-token
// prompt in one forward, with and without a cache, in uneven slices, by
// Prefill in slices of 8, as a prefill with one-token steps, and a greedy
// continuation; F32 everywhere, BF16 on the CPU and CUDA within the
// reference's own BF16 drift.
func TestNemotronHTinyMatchesReference(t *testing.T) {
	raw, err := os.ReadFile("testdata/nemotron_h/tiny.json")
	if err != nil {
		t.Fatal(err)
	}
	var ref struct {
		Vocab     int       `json:"vocab"`
		IDs       []int64   `json:"ids"`
		Uneven    []int     `json:"uneven"`
		Prefill   int       `json:"prefill"`
		Greedy    []int64   `json:"greedy"`
		DriftBF16 float64   `json:"drift_bf16"`
		Logits    []float32 `json:"logits"`
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	V, T := ref.Vocab, len(ref.IDs)
	steps := []int{ref.Prefill}
	for range T - ref.Prefill {
		steps = append(steps, 1)
	}
	// run checks dev at dt against the reference and returns the logits of
	// the forward without a cache.
	run := func(t *testing.T, dev device.Device, dt dtype.DType, tol float64) []float32 {
		m, err := LoadChatModelFromHF("testdata/nemotron_h/tiny", dev, dt)
		if err != nil {
			t.Fatal(err)
		}
		forward := func(ids []int64, cache *KVCache) []float32 {
			x, err := tensor.New(ids, []int{1, len(ids)}, dev)
			if err != nil {
				t.Fatal(err)
			}
			y, err := m.ForwardWithCache(x, cache)
			if err != nil {
				t.Fatal(err)
			}
			if y, err = y.To(device.CPU()); err != nil {
				t.Fatal(err)
			}
			return tensor.MustSlice[float32](y)
		}
		check := func(what string, got, want []float32) {
			t.Helper()
			d := maxAbsDiff(want, got)
			t.Logf("%s: largest difference %.3g", what, d)
			if len(got) != len(want) || !(d <= tol) {
				t.Errorf("%s: %d logits differ by up to %g, want %d within %g", what, len(got), d, len(want), tol)
			}
		}
		noCache := forward(ref.IDs, nil)
		check("no cache", noCache, ref.Logits)
		for _, pieces := range []struct {
			name string
			n    []int
		}{{"one forward", []int{T}}, {"uneven slices", ref.Uneven}, {"prefill and steps", steps}} {
			cache, off := NewKVCache(m.NumLayers()), 0
			var got []float32
			for _, n := range pieces.n {
				got = append(got, forward(ref.IDs[off:off+n], cache)...)
				off += n
			}
			check(pieces.name, got, ref.Logits)
			if cache.Len != T || cache.Truncate(T-1) == nil {
				t.Errorf("%s: cache holds %d positions and truncates", pieces.name, cache.Len)
			}
		}
		t.Setenv("LIGHT_PREFILL_CHUNK", "8")
		cache := NewKVCache(m.NumLayers())
		row, err := Prefill(m, ref.IDs, cache, dev)
		if err == nil {
			row, err = row.To(device.CPU())
		}
		if err != nil {
			t.Fatal(err)
		}
		last := tensor.MustSlice[float32](row)
		check("Prefill by 8", last, ref.Logits[(T-1)*V:])
		if dt != dtype.F32 {
			return noCache // a random model's top two are closer than BF16 resolves
		}
		for i, want := range ref.Greedy {
			got := argmaxF32(last)
			if got != want {
				t.Fatalf("greedy token %d: %d, want %d", i, got, want)
			}
			last = forward([]int64{got}, cache)
		}
		return noCache
	}
	t.Run("cpu", func(t *testing.T) { run(t, device.CPU(), dtype.F32, 3e-5) })
	var cpu16 []float32
	t.Run("cpu bf16", func(t *testing.T) { cpu16 = run(t, device.CPU(), dtype.BF16, 1.5*ref.DriftBF16) })
	if g := devtest.Metal(); g != nil {
		// The 16-bit kernels on Metal: against the reference as the CPU,
		// and against the CPU's BF16 logits within the reference's own
		// BF16 drift (the same roundings up to F32 summation order).
		// Every op has a Metal kernel: no CPU fallback.
		t.Run("metal bf16", func(t *testing.T) {
			devtest.TraceFallbacks(t, g)
			got := run(t, g, dtype.BF16, 1.5*ref.DriftBF16)
			devtest.NoFallbacks(t)
			if len(cpu16) != len(got) {
				t.Fatalf("CPU BF16 gave %d logits, Metal %d", len(cpu16), len(got))
			}
			d := maxAbsDiff(cpu16, got)
			t.Logf("Metal BF16 vs CPU BF16 (no cache): largest difference %.3g", d)
			if !(d <= ref.DriftBF16) {
				t.Errorf("Metal BF16 logits differ from the CPU's by %.3g, want within %.3g", d, ref.DriftBF16)
			}
		})
	}
	if dev, err := device.WebGPU(0); err == nil {
		t.Run("webgpu", func(t *testing.T) { run(t, dev, dtype.F32, 1e-4) })
	}
	if dev, err := device.CUDA(0); err == nil {
		t.Run("cuda", func(t *testing.T) { run(t, dev, dtype.F32, 1e-4) })
		t.Run("cuda bf16", func(t *testing.T) { run(t, dev, dtype.BF16, 1.5*ref.DriftBF16) })
	}
}

// The numbers of the two dense checkpoints (from their config.json), and what
// is refused.
func TestNemotronHConfig(t *testing.T) {
	nano4 := `{"model_type":"nemotron_h","vocab_size":131072,"hidden_size":3136,"intermediate_size":12544,"num_hidden_layers":42,
"hybrid_override_pattern":"M-M-M-MM-M-M*-M-M*-M-M-M*-M-M-MM*-MMM-M-M-","num_attention_heads":40,"num_key_value_heads":8,"head_dim":128,
"mamba_num_heads":96,"mamba_head_dim":80,"n_groups":8,"ssm_state_size":128,"conv_kernel":4,"expand":2,"mlp_hidden_act":"relu2",
"mamba_hidden_act":"silu","use_conv_bias":true,"layer_norm_epsilon":1e-05,"max_position_embeddings":262144}`
	c, err := parseNemotronHConfig([]byte(nano4))
	if err != nil {
		t.Fatal(err)
	}
	count := map[NemotronHLayer]int{}
	for _, l := range c.Layers {
		count[l]++
	}
	if c.Mamba.Width() != 17504 || c.Mamba.ConvDim() != 9728 || c.Mamba.Inner() != 7680 || count['M'] != 21 || count['-'] != 17 || count['*'] != 4 {
		t.Errorf("4B: %+v, layers %v", c, count)
	}
	for want, edit := range map[string][2]string{
		"mixture-of-experts": {`"M-M-M-MM`, `"MEM-M-MM`},
		"unknown type":       {`"M-M-M-MM`, `"MXM-M-MM`},
		"biases":             {`"expand":2`, `"mlp_bias":true`},
		"layer types for":    {`"num_hidden_layers":42`, `"num_hidden_layers":41`},
		"activations":        {`"relu2"`, `"gelu"`},
	} {
		if _, err := parseNemotronHConfig([]byte(strings.Replace(nano4, edit[0], edit[1], 1))); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%s -> %s: error %v", edit[0], edit[1], err)
		}
	}
	// transformers 5's layer names.
	list, err := parseNemotronHConfig([]byte(`{"hidden_size":8,"intermediate_size":[16],"layer_types":["linear_attention","mlp","full_attention"]}`))
	if err != nil || string([]byte{byte(list.Layers[0]), byte(list.Layers[1]), byte(list.Layers[2])}) != "M-*" || list.IntermediateSize != 16 {
		t.Errorf("layer_types: %+v, %v", list, err)
	}
	if _, err := parseNemotronHConfig([]byte(`{"intermediate_size":16,"layers_block_type":["mamba","moe","attention"]}`)); err == nil {
		t.Error("moe in layers_block_type accepted")
	}
}

// nemotronHRandom is a random model with the given layers. Its recurrence has
// the decay rates of a fresh Mamba-2 (A 1 to 16, dt 1e-3 to 0.1).
func nemotronHRandom(t testing.TB, cfg NemotronHConfig, dev device.Device) *NemotronH {
	t.Helper()
	m, err := NewNemotronH(cfg, dev)
	if err != nil {
		t.Fatal(err)
	}
	seed := uint32(1)
	fill := func(p *tensor.Tensor, center, spread float64) {
		// An xorshift: the real sizes have 10^8 values a layer.
		v := make([]float32, p.NumElements())
		for i := range v {
			seed ^= seed << 13
			seed ^= seed >> 17
			seed ^= seed << 5
			v[i] = float32(center + spread*(float64(seed)/(1<<31)-1))
		}
		x, err := tensor.New(v, p.Shape().Dims(), device.CPU())
		if err == nil && p.DType() != dtype.F32 {
			x, err = ops.Cast(x, p.DType())
		}
		if err == nil {
			x, err = x.To(dev)
		}
		if err == nil {
			err = p.CopyFrom(x)
		}
		if err != nil {
			t.Fatal(err)
		}
	}
	for _, p := range m.Parameters() {
		if p.Rank() == 2 {
			fill(p, 0, 1.7/math.Sqrt(float64(p.Dim(1))))
		} else {
			fill(p, 1, 0.2)
		}
	}
	fill(m.TokenEmb.Weight, 0, 1.7)
	for _, b := range m.Blocks {
		if b.kind == NemotronHMamba {
			fill(b.ConvW, 0, 0.8)
			fill(b.ConvB, 0, 0.1)
			fill(b.NegA, -8.5, 7.5)
			fill(b.DtBias, -4.5, 2.3)
		}
	}
	return m
}

// nemotronHReal is the shape of Nemotron 3 Nano 4B with other layers and a
// small vocabulary.
func nemotronHReal(layers string, dt dtype.DType) NemotronHConfig {
	return NemotronHConfig{VocabSize: 1024, HiddenSize: 3136, IntermediateSize: 12544, Layers: []NemotronHLayer(layers),
		NumHeads: 40, NumKVHeads: 8, HeadDim: 128, Mamba: ops.Mamba2{Heads: 96, HeadDim: 80, Groups: 8, State: 128},
		ConvKernel: 4, NormEps: 1e-5, MaxPosition: 262144, WeightDType: dt}
}

// testNemotronHFlash compares a prompt prefilled through flash attention, in
// slices, with materialised scores, and the next token's logits after both.
func testNemotronHFlash(t *testing.T, dev device.Device, n int, tol float64) {
	cfg := nemotronHReal("M*-M*", dtype.BF16)
	cfg.VocabSize, cfg.HiddenSize, cfg.IntermediateSize, cfg.NumHeads, cfg.NumKVHeads = 64, 64, 96, 4, 2
	cfg.Mamba = ops.Mamba2{Heads: 4, HeadDim: 16, Groups: 2, State: 16}
	m := nemotronHRandom(t, cfg, dev)
	prompt := make([]int64, n)
	for i := range prompt {
		prompt[i] = int64((i*i + 3*i) % 64)
	}
	run := func(flash string) [2][]float32 {
		t.Setenv("LIGHT_FLASH_PREFILL", flash)
		if got := m.flashChunk(0, n, dev) > 0; got != (flash == "1") {
			t.Fatalf("LIGHT_FLASH_PREFILL=%s: flash %v", flash, got)
		}
		c := NewKVCache(m.NumLayers())
		row, err := Prefill(m, prompt, c, dev)
		if err == nil {
			row, err = row.To(device.CPU())
		}
		if err != nil {
			t.Fatal(err)
		}
		return [2][]float32{tensor.MustSlice[float32](row), lastLogits(t, m, []int64{5}, c, dev)}
	}
	want, got := run("0"), run("1")
	for i, what := range []string{"prompt", "next token"} {
		d, size := maxAbsDiff(want[i], got[i]), maxAbsDiff(want[i], make([]float32, len(want[i])))
		t.Logf("%s: largest logit %.3g, largest difference %.3g", what, size, d)
		if size < 0.5 || !(d <= tol) {
			t.Errorf("%s: largest logit %g, largest difference %g", what, size, d)
		}
	}
}

// Slices of 4096 tokens: the second attends to cached keys.
func TestNemotronHFlashPrefillCUDA(t *testing.T) {
	gpu := takesFlash(t)
	testNemotronHFlash(t, gpu, 9003, 0.1)
}

func TestNemotronHFlashPrefillCPUKernel(t *testing.T) {
	if !h3WithCPUKernels(t) {
		return
	}
	card := flashCard
	defer func() { flashCard = card }()
	flashCard = func(device.Device) (int, int, bool) { return 12, 16 << 30, true }
	t.Setenv("LIGHT_PREFILL_CHUNK", "500")
	h3FlashCalls = 0
	testNemotronHFlash(t, device.CPU(), 1300, 0.1)
	// 1300 tokens are slices of 500, 500 and 300, two attention layers each;
	// only the last sees flashPrefillMin keys.
	if h3FlashCalls != 2 {
		t.Errorf("%d flash attention calls, want 2", h3FlashCalls)
	}
}

// The decode step captured as a CUDA graph gives the eager step's logits,
// past a growth of the KV buffers, on the real layer shapes.
func TestNemotronHDecodeGraphCUDA(t *testing.T) {
	dev, err := device.CUDA(0)
	if err != nil {
		t.Skip(err)
	}
	cfg := nemotronHReal("M-*M", dtype.BF16)
	cfg.HiddenSize, cfg.IntermediateSize = 256, 512
	m := nemotronHRandom(t, cfg, dev)
	ids := make([]int64, 70)
	for i := range ids {
		ids[i] = int64(i * 13)
	}
	const steps = 80
	eager, cache := NewKVCache(m.NumLayers()), NewKVCache(m.NumLayers())
	lastLogits(t, m, ids, eager, dev)
	lastLogits(t, m, ids, cache, dev)
	g, err := NewDecodeGraph(m, cache, dev, len(ids)+1)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	worst := 0.0
	for i := range steps {
		tok := int64(i * 7)
		want := lastLogits(t, m, []int64{tok}, eager, dev)
		y, err := g.Step(tok)
		if err == nil {
			y, err = y.To(device.CPU())
		}
		if err != nil {
			t.Fatal(err)
		}
		worst = max(worst, maxAbsDiff(want, tensor.MustSlice[float32](y)))
	}
	t.Logf("%d graph nodes, largest difference %.3g over %d steps", g.Nodes(), worst, steps)
	if worst != 0 {
		t.Errorf("graph and eager steps differ by %g", worst)
	}
}

// BenchmarkNemotronH times a random model with the layer shapes of Nemotron 3
// Nano 4B, in BF16 on CUDA: 5 of the 42 layers (2 Mamba-2, 2 MLP, 1
// attention; 1 GB of memory), prefill of 1k, 8k and 32k tokens and the decode
// steps after it, then stacks of one kind of layer. The model has 21, 17 and 4
// of them, so it takes 21 M + 17 - + 4 * of their times per layer.
//
//	go test ./models -run xxx -bench NemotronH -benchtime 5x -timeout 8m
func BenchmarkNemotronH(b *testing.B) {
	dev, err := device.CUDA(0)
	if err != nil {
		b.Skip(err)
	}
	sync := func(x *tensor.Tensor) {
		if x, err = x.Narrow(x.Rank()-1, 0, 1); err == nil {
			_, err = x.To(device.CPU())
		}
		if err != nil {
			b.Fatal(err)
		}
	}
	for _, stack := range []string{"M-M*-", "MMMM", "----", "**"} {
		m := nemotronHRandom(b, nemotronHReal(stack, dtype.BF16), dev)
		for _, n := range []int{1024, 8192, 32768} {
			prompt := make([]int64, n)
			for i := range prompt {
				prompt[i] = int64(i*7919) % 1024
			}
			b.Run(fmt.Sprintf("%s/%d", stack, n), func(b *testing.B) {
				const steps = 32
				var prefill, decode time.Duration
				for i := range b.N + 1 { // the first run warms the allocator
					cache := NewKVCache(m.NumLayers())
					cache.MinCapacity = n + steps
					t0 := time.Now()
					y, err := Prefill(m, prompt, cache, dev)
					if err != nil {
						b.Fatal(err)
					}
					sync(y)
					t1 := time.Now()
					for s := range steps {
						x, err := tensor.New([]int64{int64(s)}, []int{1, 1}, dev)
						if err == nil {
							y, err = m.ForwardWithCache(x, cache)
						}
						if err != nil {
							b.Fatal(err)
						}
						sync(y)
					}
					if i > 0 {
						prefill += t1.Sub(t0)
						decode += time.Since(t1)
					}
				}
				layers := float64(len(stack))
				b.ReportMetric(0, "ns/op")
				b.ReportMetric(float64(prefill.Microseconds())/float64(b.N)/1e3, "prefill-ms")
				b.ReportMetric(float64(prefill.Microseconds())/float64(b.N)/float64(n)/layers, "prefill-us/token/layer")
				b.ReportMetric(float64(decode.Microseconds())/float64(b.N)/steps/layers, "decode-us/token/layer")
			})
		}
	}
}
