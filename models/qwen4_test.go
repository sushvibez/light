package models

import (
	"compress/gzip"
	"encoding/json"
	"fmt"
	"github.com/sushvibez/light/internal/testfix"
	"io"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/testtmp"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// Seeded tiny Qwen4 checkpoints and what transformers computes on them
// (scripts/verify/ref_qwen4.py): six layers, two of them attention with an
// indexer budget of 24 tokens (the prompt has 71) and two with n-gram
// embeddings; tiny in BF16, tiny-fp8 with FP8 experts and n-gram table.
var (
	qwen4Tiny    = testfix.Path("testdata/qwen4/tiny")
	qwen4TinyFP8 = testfix.Path("testdata/qwen4/tiny-fp8")
)

var qwen4Tags = map[string]string{qwen4Tiny: "bf16.", qwen4TinyFP8: "fp8."}

func qwen4Ref(t *testing.T) map[string]*tensor.Tensor {
	t.Helper()
	f, err := os.Open(testfix.Path("testdata/qwen4/ref.safetensors"))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	ref, _, err := safetensors.Load(f, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	return ref
}

func loadQwen4(t *testing.T, dir string, dev device.Device, dt dtype.DType) *Qwen35 {
	t.Helper()
	m, err := LoadChatModelFromHF(dir, dev, dt)
	if err != nil {
		t.Fatal(err)
	}
	return m.(*Qwen35)
}

func qwen4Tol(dev device.Device) float64 {
	if device.IsCPU(dev) {
		return 3e-5
	}
	return 1.5e-4
}

// diffs are the largest and the mean difference.
func diffs(a, b []float32) (most, mean float64) {
	for i := range a {
		d := math.Abs(float64(a[i] - b[i]))
		most, mean = max(most, d), mean+d/float64(len(a))
	}
	return most, mean
}

// The prompt in one forward, with and without a cache, in uneven slices, by
// Prefill in slices of 8, and as a prefill and one-token steps, across the
// indexer's budget. F32 is judged by the largest difference. BF16 is judged by
// the mean one, against 1.5 times the mean difference of the reference's own
// BF16 run: the largest is a matter of which near ties rounding turned over.
// In tiny-fp8, 6 of our 426 routings (two of four experts, router logits 0.001
// apart) differ between F32 and BF16, and one of them moves its position's
// logits by 0.35 where the median position is off by 0.01.
func TestQwen4MatchesReference(t *testing.T) {
	testfix.Need(t)
	ref := qwen4Ref(t)
	for dir, tag := range qwen4Tags {
		ids, want := tensor.MustSlice[int64](ref[tag+"ids"]), tensor.MustSlice[float32](ref[tag+"logits"])
		for _, dev := range mtpTestDevices(t) {
			for _, dt := range []dtype.DType{dtype.F32, dtype.BF16} {
				t.Run(fmt.Sprintf("%s/%v/%v", filepath.Base(dir), dev, dt), func(t *testing.T) {
					tol, mean := qwen4Tol(dev), math.Inf(1)
					if dt == dtype.BF16 {
						tol, mean = math.Inf(1), 1.5*float64(tensor.MustSlice[float32](ref[tag+"drift_bf16"])[0])
					}
					testQwen4Logits(t, loadQwen4(t, dir, dev, dt), dev, ids, want, tol, mean)
				})
			}
		}
	}
}

func testQwen4Logits(t *testing.T, m *Qwen35, dev device.Device, ids []int64, want []float32, tol, tolMean float64) {
	T, V := len(ids), m.VocabSize()
	check := func(what string, got, want []float32) {
		t.Helper()
		if len(got) != len(want) {
			t.Fatalf("%s: %d logits, want %d", what, len(got), len(want))
		}
		d, mean := diffs(got, want)
		t.Logf("%s: largest difference %.3g, mean %.3g", what, d, mean)
		if !(d <= tol) || !(mean <= tolMean) {
			t.Errorf("%s: logits differ by up to %g, %g in the mean; want %g, %g", what, d, mean, tol, tolMean)
		}
	}
	steps := []int{20}
	for range T - 20 {
		steps = append(steps, 1)
	}
	for name, pieces := range map[string][]int{"no cache": nil, "one forward": {T}, "uneven slices": {3, 1, 13, 8, 2, 30, 14}, "prefill and steps": steps} {
		if pieces == nil {
			check(name, qwen4Forward(t, m, ids, nil, dev), want)
			continue
		}
		cache, off := NewKVCache(m.NumLayers()), 0
		var got []float32
		for _, n := range pieces {
			got = append(got, qwen4Forward(t, m, ids[off:off+n], cache, dev)...)
			off += n
		}
		check(name, got, want)
		if cache.Len != T || cache.Truncate(T-1) == nil {
			t.Errorf("%s: cache holds %d positions and truncates", name, cache.Len)
		}
		// The next prompt on the same cache.
		cache.Reset()
		if tol < 1 {
			check(name+", again", qwen4Forward(t, m, ids[:30], cache, dev), want[:30*V])
		}
	}
	t.Setenv("LIGHT_PREFILL_CHUNK", "8")
	row, err := Prefill(m, ids, NewKVCache(m.NumLayers()), dev)
	if err != nil {
		t.Fatal(err)
	}
	if tol > 1 {
		return // one row has no mean to speak of
	}
	check("Prefill by 8", hostF32s(t, row), want[(T-1)*V:])
}

func qwen4Forward(t *testing.T, m *Qwen35, ids []int64, cache *KVCache, dev device.Device) []float32 {
	t.Helper()
	x, err := tensor.New(ids, []int{1, len(ids)}, dev)
	if err != nil {
		t.Fatal(err)
	}
	y, err := m.ForwardWithCache(x, cache)
	if err != nil {
		t.Fatal(err)
	}
	return hostF32s(t, y)
}

// The n-gram rows of a token list with end-of-texts in it, from the second
// embedding of the model, in one piece and token by token.
func TestQwen4Ngrams(t *testing.T) {
	testfix.Need(t)
	ref := qwen4Ref(t)
	cfg, err := fetchQwen35Config(qwen4Tiny)
	if err != nil {
		t.Fatal(err)
	}
	g := newQwen4Ngram(cfg.Qwen4, cfg.VocabSize, 1)
	toks, want := tensor.MustSlice[int64](ref["ngram.tokens"]), tensor.MustSlice[int64](ref["ngram.ids"])
	if got := g.ids(nil, toks); !slices.Equal(got, want) {
		t.Errorf("rows %v, want %v", got, want)
	}
	var got []int64
	for i := range toks {
		got = append(got, g.ids(toks[:i], toks[i:i+1])...)
	}
	if !slices.Equal(got, want) {
		t.Errorf("token by token %v, want %v", got, want)
	}
}

// The draft head on the main model's streams, as one prompt, as a prompt with
// steps, and what it proposes.
func TestQwen4MTPMatchesReference(t *testing.T) {
	testfix.Need(t)
	ref := qwen4Ref(t)
	for dir, tag := range qwen4Tags {
		ids := tensor.MustSlice[int64](ref[tag+"ids"])
		T := len(ids) - 1
		for _, dev := range mtpTestDevices(t) {
			t.Run(fmt.Sprintf("%s/%v", filepath.Base(dir), dev), func(t *testing.T) {
				m := loadQwen4(t, dir, dev, dtype.F32)
				if err := m.LoadMTP(dir); err != nil {
					t.Fatal(err)
				}
				tol := qwen4Tol(dev)
				var own *tensor.Tensor
				m.onHidden = func(h *tensor.Tensor) { own = h }
				qwen4Forward(t, m, ids, nil, dev)
				m.onHidden = nil
				if d := maxAbsDiff(hostF32s(t, own), tensor.MustSlice[float32](ref[tag+"mtp.streams"])); d > 5*tol {
					t.Errorf("the streams differ by %g", d)
				}
				streams, err := ref[tag+"mtp.streams"].Reshape(1, T+1, own.Dim(2))
				if err == nil {
					streams, err = streams.To(dev)
				}
				if err != nil {
					t.Fatal(err)
				}
				for _, pieces := range [][]int{{T}, {1, 30, 5, 1, 1, 7, 25}} {
					cache, off := NewKVCache(1), 0
					var hidden, logits []float32
					for _, n := range pieces {
						part, err := narrowContig(streams, 1, off, n)
						if err != nil {
							t.Fatal(err)
						}
						h, err := m.mtpForward(part, ids[off+1:off+1+n], cache)
						if err != nil {
							t.Fatal(err)
						}
						l, err := m.LMHead.Forward(h)
						if err != nil {
							t.Fatal(err)
						}
						hidden, logits, off = append(hidden, hostF32s(t, h)...), append(logits, hostF32s(t, l)...), off+n
					}
					for _, c := range []struct {
						what string
						got  []float32
					}{{"hidden", hidden}, {"logits", logits}} {
						d := maxAbsDiff(c.got, tensor.MustSlice[float32](ref[tag+"mtp."+c.what]))
						t.Logf("%v %s: largest difference %.3g", pieces, c.what, d)
						if d > tol {
							t.Errorf("%v %s differ by %g", pieces, c.what, d)
						}
					}
				}
			})
		}
	}
}

// Speculative decoding gives the tokens of plain decoding, with drafts kept
// (scripted to be right) and drafts thrown away, across the indexer's budget.
func TestQwen4Speculate(t *testing.T) {
	testfix.Need(t)
	ids := tensor.MustSlice[int64](qwen4Ref(t)["bf16.ids"])[:14]
	for _, dev := range mtpTestDevices(t) {
		m := loadQwen4(t, qwen4Tiny, dev, dtype.F32)
		if err := m.LoadMTP(qwen4Tiny); err != nil {
			t.Fatal(err)
		}
		const N = 48
		var want []int64
		cache := NewKVCache(m.NumLayers())
		row := lastLogits(t, m, ids, cache, dev)
		for range N {
			want = append(want, argmaxF32(row))
			row = lastLogits(t, m, want[len(want)-1:], cache, dev)
		}
		for name, good := range map[string]func(i int) bool{"own": nil, "right": func(int) bool { return true },
			"wrong": func(int) bool { return false }, "mixed": func(i int) bool { return i%3 != 0 }} {
			var got []int64
			o := SpecOptions{MaxNew: N, Drafts: 1, Emit: func(x int64) bool { got = append(got, x); return true }}
			if good != nil {
				o.script = func(d []int64) {
					if len(d) != 1 {
						t.Fatalf("%d drafts", len(d))
					}
					if d[0] = want[len(got)]; !good(len(got)) {
						d[0] = (d[0] + 1) % 128
					}
				}
			}
			st, err := m.Speculate(ids, o)
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(got, want) {
				t.Errorf("%v %s: %v, want %v", dev, name, got, want)
			}
			t.Logf("%v %s: %+v", dev, name, st)
		}
	}
}

// Two images between text: the vision tower, the positions, the prompt's
// logits (n-grams of the placeholder ids; blocks whose tokens have image
// positions) and the steps after it.
func TestQwen4ImagePromptMatchesReference(t *testing.T) {
	testfix.Need(t)
	ref := qwen4Ref(t)
	for dir, tag := range qwen4Tags {
		tag += "vl."
		ids, want := tensor.MustSlice[int64](ref[tag+"ids"]), tensor.MustSlice[float32](ref[tag+"logits"])
		P := int(tensor.MustSlice[int64](ref[tag+"prompt"])[0])
		var grids [][3]int
		for g := range slices.Chunk(tensor.MustSlice[int64](ref[tag+"grid"]), 3) {
			grids = append(grids, [3]int{int(g[0]), int(g[1]), int(g[2])})
		}
		for _, dev := range mtpTestDevices(t) {
			t.Run(fmt.Sprintf("%s/%v", filepath.Base(dir), dev), func(t *testing.T) {
				m, tol := loadQwen4(t, dir, dev, dtype.F32), qwen4Tol(dev)
				logitTol := tol
				if device.IsCPU(dev) {
					// Through the vision tower and the text model the CPU
					// sums in an order that follows the thread count: the
					// logits (|logit| up to 1.35) land 1.1e-5 to 3.7e-5 from
					// the reference as GOMAXPROCS goes from 1 to 16.
					logitTol = 5e-5
				}
				v, err := LoadQwen35VisionFromHF(dir, dev)
				if err != nil {
					t.Fatal(err)
				}
				px, err := ref[tag+"pixels"].To(dev)
				if err != nil {
					t.Fatal(err)
				}
				image, err := v.Forward(px, grids)
				if err != nil {
					t.Fatal(err)
				}
				if d := maxAbsDiff(hostF32s(t, image), tensor.MustSlice[float32](ref[tag+"merged"])); d > tol {
					t.Errorf("image tokens differ by %g", d)
				}
				pos, delta, err := Qwen35RopeIndex(ids[:P], m.Cfg.ImageTokenID, grids, v.Cfg.SpatialMergeSize)
				if err != nil {
					t.Fatal(err)
				}
				if got := slices.Concat(pos[0], pos[1], pos[2]); !slices.Equal(got, tensor.MustSlice[int64](ref[tag+"pos"])) || delta != tensor.MustSlice[int64](ref[tag+"delta"])[0] {
					t.Errorf("positions %v, delta %d", pos, delta)
				}
				cache := NewKVCache(m.NumLayers())
				var got []float32
				run := func(ids []int64, image *tensor.Tensor, pos [3][]int64) {
					x, err := tensor.New(ids, []int{1, len(ids)}, dev)
					if err != nil {
						t.Fatal(err)
					}
					y, err := m.ForwardMultimodal(x, image, pos, cache)
					if err != nil {
						t.Fatal(err)
					}
					got = append(got, hostF32s(t, y)...)
				}
				run(ids[:P], image, pos)
				for i := P; i < len(ids); i++ {
					p := []int64{int64(i) + delta}
					run(ids[i:i+1], nil, [3][]int64{p, p, p})
				}
				d := maxAbsDiff(got, want)
				t.Logf("logits: largest difference %.3g", d)
				if len(got) != len(want) || d > logitTol {
					t.Errorf("%d logits differ by up to %g, want %d within %g", len(got), d, len(want), logitTol)
				}
			})
		}
	}
}

// Streamed experts are the resident ones.
func TestQwen4StreamedExperts(t *testing.T) {
	testfix.Need(t)
	ref := qwen4Ref(t)
	for dir, tag := range qwen4Tags {
		t.Setenv("LIGHT_EXPERT_SLOTS", "3")
		for _, dev := range mtpTestDevices(t) {
			m := loadQwen4(t, dir, dev, dtype.F32)
			if m.Blocks[0].MoE.Stream == nil {
				t.Fatal("the experts are resident")
			}
			d := maxAbsDiff(qwen4Forward(t, m, tensor.MustSlice[int64](ref[tag+"ids"]), nil, dev), tensor.MustSlice[float32](ref[tag+"logits"]))
			t.Logf("%s %v: largest difference %.3g", dir, dev, d)
			if d > qwen4Tol(dev) {
				t.Errorf("%s %v: logits differ by %g", dir, dev, d)
			}
		}
	}
}

// Both ways to the sparse mask, and the one query's way, pick the same.
func TestQwen4SparseMasks(t *testing.T) {
	cfg := Qwen35Config{Qwen4: &Qwen4Config{IndexBudget: 12, IndexRatio: 4}}
	rng := rand.New(rand.NewPCG(1, 2))
	for _, tc := range [][2]int{{0, 17}, {0, 64}, {3, 30}, {4, 13}, {15, 1}, {16, 2}, {30, 33}, {47, 5}, {61, 64}} {
		for _, dev := range mtpTestDevices(t) {
			prior, T := tc[0], tc[1]
			N := (prior + T) / 4
			v := make([]float32, T*N)
			for i := range v {
				v[i] = rng.Float32()
			}
			s, err := tensor.New(v, []int{T, N}, dev)
			if err != nil {
				t.Fatal(err)
			}
			m := &Qwen35{Cfg: cfg, q4: &qwen4Pass{prior: prior}}
			a, err := m.sparseMaskOnHost(s, prior)
			if err != nil {
				t.Fatal(err)
			}
			b, err := m.sparseMaskOnDevice(s, prior)
			if err != nil {
				t.Fatal(err)
			}
			ga, gb := hostF32s(t, a), hostF32s(t, b)
			if !slices.Equal(ga, gb) {
				t.Errorf("%v: %d tokens after %d: the masks differ", dev, T, prior)
			}
			for t2 := range T {
				seen := 0
				for _, x := range ga[t2*(prior+T) : (t2+1)*(prior+T)] {
					if x == 0 {
						seen++
					}
				}
				if p := prior + t2; seen != min((p+1)/4, 3)*4+(p+1)%4 {
					t.Errorf("query %d sees %d tokens", p, seen)
				}
			}
		}
	}
	// Ties go to the earlier block; any order of equal and unequal scores.
	for range 2000 {
		s := make([]float32, 1+rng.IntN(40))
		for i := range s {
			s[i] = float32(rng.IntN(6))
		}
		order := make([]int64, len(s))
		for i := range order {
			order[i] = int64(i)
		}
		slices.SortStableFunc(order, func(a, b int64) int { return int(s[b] - s[a]) })
		k := 1 + rng.IntN(len(s))
		want := order[:k]
		slices.Sort(want)
		if got := bestBlocks(s, k); !slices.Equal(got, want) {
			t.Fatalf("best %d of %v: %v, want %v", k, s, got, want)
		}
	}
}

// What a config may not ask for.
func TestQwen4Config(t *testing.T) {
	testfix.Need(t)
	b, err := os.ReadFile(qwen4Tiny + "/config.json")
	if err != nil {
		t.Fatal(err)
	}
	// A Windows checkout with core.autocrlf has CRLF line ends here.
	raw := strings.ReplaceAll(string(b), "\r\n", "\n")
	for want, edit := range map[string][2]string{
		"which is not a linear-attention layer": {"   2,\n   5\n", "   3\n"},
		"2 key heads":                           {`"indexer_kv_heads": 1`, `"indexer_kv_heads": 2`},
		`output gate "tanh"`:                    {`"output_gate_type": "sigmoid"`, `"output_gate_type": "tanh"`},
		"no eos_token_id":                       {"\"eos_token_id\": 5,\n  \"", "\""},
	} {
		dir := testtmp.Dir(t)
		s := strings.Replace(raw, edit[0], edit[1], 1)
		if s == raw {
			t.Fatalf("%q is not in the config", edit[0])
		}
		if err := os.WriteFile(dir+"/config.json", []byte(s), 0o644); err != nil {
			t.Fatal(err)
		}
		if _, err := fetchQwen35Config(dir); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%s: %v", want, err)
		}
	}
}

// qwen4Tensors are the names and shapes of everything a Qwen4 checkpoint with
// cfg and the vision tower v has; an n-gram table's rows go up to a multiple of
// pad, shared out evenly over its parts.
func qwen4Tensors(cfg Qwen35Config, v Qwen35VisionConfig, pad int) map[string][]int {
	q, D, out := cfg.Qwen4, cfg.HiddenSize, map[string][]int{}
	S, I := q.Streams*D, cfg.MoEIntermediate
	set := func(p string, shapes map[string][]int) {
		for name, s := range shapes {
			out[p+name] = s
		}
	}
	residual := func(p string, inject bool) {
		set(p, map[string][]int{"hc_norm.weight": {S}, "input_mix_weight_down.weight": {q.Rank, S}, "input_mix_weight_up.weight": {S, q.Rank}})
		if inject {
			set(p, map[string][]int{"block_inject_weight.weight": {q.Streams, S}})
		}
	}
	layer := func(p string, linear bool) {
		residual(p+"attn_hyper_connection.", true)
		residual(p+"mlp_hyper_connection.", true)
		set(p+"mlp.", map[string][]int{"gate.weight": {cfg.NumExperts, D}, "shared_expert_gate.weight": {1, D},
			"shared_expert.gate_proj.weight": {cfg.IntermediateSize, D}, "shared_expert.up_proj.weight": {cfg.IntermediateSize, D}, "shared_expert.down_proj.weight": {D, cfg.IntermediateSize}})
		if b := cfg.fp8Block; b[0] == 0 {
			set(p+"mlp.experts.", map[string][]int{"gate_up_proj": {cfg.NumExperts, 2 * I, D}, "down_proj": {cfg.NumExperts, D, I}})
		} else {
			for e := range cfg.NumExperts {
				for n, s := range map[string][]int{"gate_proj": {I, D}, "up_proj": {I, D}, "down_proj": {D, I}} {
					set(fmt.Sprintf("%smlp.experts.%d.%s.", p, e, n), map[string][]int{"weight": s, "weight_scale_inv": {s[0] / b[0], s[1] / b[1]}})
				}
			}
		}
		if linear {
			V := cfg.LinearVHeads * cfg.LinearVDim
			set(p+"linear_attn.", map[string][]int{"in_proj_qkv.weight": {cfg.convChannels(), D}, "in_proj_z.weight": {V, D}, "in_proj_a.weight": {cfg.LinearVHeads, D},
				"in_proj_b.weight": {cfg.LinearVHeads, D}, "out_proj.weight": {D, V}, "conv1d.weight": {cfg.convChannels(), 1, cfg.ConvKernel},
				"norm.weight": {cfg.LinearVDim}, "A_log": {cfg.LinearVHeads}, "dt_bias": {cfg.LinearVHeads}})
			return
		}
		Q, K := cfg.NumHeads*cfg.HeadDim, cfg.NumKVHeads*cfg.HeadDim
		set(p+"self_attn.", map[string][]int{"q_proj.weight": {2 * Q, D}, "k_proj.weight": {K, D}, "v_proj.weight": {K, D}, "o_proj.weight": {D, Q},
			"q_norm.weight": {cfg.HeadDim}, "k_norm.weight": {cfg.HeadDim}, "indexer.index_qk_proj.weight": {(q.IndexHeads + 1) * q.IndexDim, D},
			"indexer.q_layernorm.weight": {q.IndexDim}, "indexer.k_layernorm.weight": {q.IndexDim}})
	}
	const p = "model.language_model."
	set("", map[string][]int{"lm_head.weight": {cfg.VocabSize, D}, p + "embed_tokens.weight": {cfg.VocabSize, D}})
	residual(p+"hyper_connection_mixer.", false)
	for i, linear := range cfg.LinearLayers {
		lp := fmt.Sprintf("%slayers.%d.", p, i)
		layer(lp, linear)
		k := slices.Index(q.PLELayers, i)
		if k < 0 {
			continue
		}
		g := newQwen4Ngram(q, cfg.VocabSize, k)
		heads, lp := len(g.primes), lp+"ple."
		set(lp, map[string][]int{"key_proj.weight": {S, q.PLEDim}, "value_proj.weight": {D, q.PLEDim}, "conv1d.weight": {S, 1, q.PLEConv},
			"norm_key.weight": {S}, "norm_query.weight": {S}, "norm_conv.weight": {S}})
		set(lp+"ple_embedding.", map[string][]int{"layer_multipliers": {q.NgramSize}, "ngram_heads_vocab_sizes": {heads}, "ngram_heads_offsets": {heads}})
		if cfg.fp8Block[0] > 0 {
			set(lp+"ple_embedding.", map[string][]int{"ngram_embedding.weight_scale": {1}})
		}
		rows := (int(g.total) + pad - 1) / pad * pad / q.NgramParts
		for s := range q.NgramParts {
			set(lp+"ple_embedding.", map[string][]int{fmt.Sprintf("ngram_embedding.shard_%d.weight", s): {rows, g.dim}})
		}
	}
	set("mtp.", map[string][]int{"fc_embedding.weight": {D, D}, "fc_hidden.weight": {D, D}, "pre_fc_norm_embedding.weight": {D}, "pre_fc_norm_hidden.weight": {S}})
	residual("mtp.hyper_connection_mixer.", false)
	layer("mtp.layers.0.", false)

	H, merged := v.HiddenSize, v.HiddenSize*v.SpatialMergeSize*v.SpatialMergeSize
	module := func(name string, w ...int) {
		set("model.visual."+name, map[string][]int{".weight": w, ".bias": w[:1]})
	}
	module("patch_embed.proj", H, v.InChannels, v.TemporalPatchSize, v.PatchSize, v.PatchSize)
	out["model.visual.pos_embed.weight"] = []int{v.NumPosEmbeddings, H}
	for i := range v.Depth {
		b := fmt.Sprintf("blocks.%d.", i)
		module(b+"norm1", H)
		module(b+"norm2", H)
		module(b+"attn.qkv", 3*H, H)
		module(b+"attn.proj", H, H)
		module(b+"mlp.linear_fc1", v.IntermediateSize, H)
		module(b+"mlp.linear_fc2", H, v.IntermediateSize)
	}
	module("merger.norm", H)
	module("merger.linear_fc1", merged, merged)
	module("merger.linear_fc2", v.OutHiddenSize, merged)
	return out
}

// The published checkpoints have the tensors that the tiny ones, which the
// loader takes whole, have by the same rules: same names, same shapes, nothing
// more. The n-gram hash constants and sizes come out of the configs alone.
func TestQwen4CheckpointTensors(t *testing.T) {
	testfix.Need(t)
	for _, dir := range []string{"tiny", "tiny-fp8", "Qwen4-35B-A3B", "Qwen4-35B-A3B-FP8", "Qwen3.8-Flash-Next"} {
		dir := testfix.Path("testdata/qwen4/") + dir
		cfg, err := fetchQwen35Config(dir)
		if err != nil {
			t.Fatal(err)
		}
		raw, err := os.ReadFile(dir + "/config.json")
		if err != nil {
			t.Fatal(err)
		}
		var v struct {
			Vision Qwen35VisionConfig `json:"vision_config"`
			Text   struct {
				Pad int `json:"make_ngram_vocab_size_divisible_by"`
			} `json:"text_config"`
		}
		if err := json.Unmarshal(raw, &v); err != nil {
			t.Fatal(err)
		}
		got := map[string]string{}
		if f, err := os.Open(dir + "/tensors.txt.gz"); err == nil {
			z, err := gzip.NewReader(f)
			if err != nil {
				t.Fatal(err)
			}
			lines, err := io.ReadAll(z)
			f.Close()
			if err != nil {
				t.Fatal(err)
			}
			for l := range strings.Lines(string(lines)) {
				f := strings.Fields(l)
				got[f[0]] = f[1] + " " + f[2]
			}
		} else {
			hf, _, err := safetensors.LoadFiles([]string{dir + "/model.safetensors"}, device.CPU())
			if err != nil {
				t.Fatal(err)
			}
			names := map[dtype.DType]string{dtype.BF16: "BF16", dtype.F8E4M3: "F8_E4M3", dtype.I64: "I64", dtype.F32: "F32"}
			for n, x := range hf {
				got[n] = names[x.DType()] + " " + dimText(x.Shape().Dims())
			}
		}
		parts := map[string]int{}
		for n, s := range qwen4Tensors(cfg, v.Vision, v.Text.Pad) {
			dt := "BF16"
			switch {
			case strings.HasSuffix(n, "weight_scale_inv"):
				dt = "F32"
			case cfg.fp8Block[0] > 0 && (strings.Contains(n, ".experts.") || strings.Contains(n, ".shard_")):
				dt = "F8_E4M3"
			case strings.Contains(n, "ngram_heads_") || strings.Contains(n, "layer_multipliers"):
				dt = "I64"
			}
			if w := dt + " " + dimText(s); got[n] != w {
				t.Errorf("%s: %s is %q, want %s", dir, n, got[n], w)
			}
			delete(got, n)
			switch {
			case strings.HasPrefix(n, "mtp."):
				parts["draft head (LoadMTP)"]++
			case strings.HasPrefix(n, "model.visual."):
				parts["vision tower (LoadQwen35VisionFromHF)"]++
			default:
				parts["text model"]++
			}
		}
		for n, s := range got {
			t.Errorf("%s: nothing reads %s %s", dir, n, s)
		}
		t.Logf("%s: %v, skipped: none", dir, parts)
	}
}

func dimText(dims []int) string {
	s := make([]string, len(dims))
	for i, d := range dims {
		s[i] = fmt.Sprint(d)
	}
	return strings.Join(s, "x")
}

// An MLX checkpoint has its norms stored otherwise: it is refused, not misread.
func TestQwen4RefusesMLX(t *testing.T) {
	testfix.Need(t)
	dir := testtmp.Dir(t)
	for _, f := range []string{"config.json", "model.safetensors"} {
		b, err := os.ReadFile(qwen4Tiny + "/" + f)
		if err != nil {
			t.Fatal(err)
		}
		if f == "config.json" {
			b = []byte(strings.Replace(string(b), "{", `{"quantization": {"group_size": 64, "bits": 4},`, 1))
		}
		if err := os.WriteFile(dir+"/"+f, b, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := LoadChatModelFromHF(dir, device.CPU(), dtype.F32); err == nil || !strings.Contains(err.Error(), "MLX") {
		t.Errorf("%v", err)
	}
}
