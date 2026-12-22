package models

import (
	"errors"
	"fmt"
	"github.com/sushvibez/light/internal/testfix"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// Tiny-random Qwen3.5 checkpoints with an MTP head (dense, and qwen3_5_moe)
// and the head's reference outputs, written by
// scripts/verify/ref_qwen35_mtp.py (vLLM's / SGLang's definition around
// transformers' own decoder layer).
var qwen35MTPTiny = []string{testfix.Path("testdata/qwen35/tiny-mtp"), testfix.Path("testdata/qwen35/tiny-mtp-moe")}

func loadQwen35MTPTiny(t *testing.T, dir string, dev device.Device, dt dtype.DType) *Qwen35 {
	t.Helper()
	m, err := LoadQwen35FromHF(dir, dev, dt)
	if err != nil {
		t.Fatal(err)
	}
	if m.MTP != nil {
		t.Fatal("the head was loaded without being asked for")
	}
	if err := m.LoadMTP(dir); err != nil {
		t.Fatal(err)
	}
	return m
}

// mtpTestDevices is the CPU and, where there is one, the CUDA card.
func mtpTestDevices(t *testing.T) []device.Device {
	devs := []device.Device{device.CPU()}
	if device.CUDAAvailable() {
		gpu, err := device.CUDA(0)
		if err != nil {
			t.Fatal(err)
		}
		devs = append(devs, gpu)
	}
	return devs
}

func hostF32s(t *testing.T, x *tensor.Tensor) []float32 {
	t.Helper()
	x, err := x.Contiguous()
	if err != nil {
		t.Fatal(err)
	}
	if x, err = x.To(device.CPU()); err != nil {
		t.Fatal(err)
	}
	if x.DType() != dtype.F32 {
		if x, err = ops.Cast(x, dtype.F32); err != nil {
			t.Fatal(err)
		}
	}
	return tensor.MustSlice[float32](x)
}

func TestQwen35MTPMatchesReference(t *testing.T) {
	testfix.Need(t)
	for _, dir := range qwen35MTPTiny {
		f, err := os.Open(dir + ".ref.safetensors")
		if err != nil {
			t.Fatal(err)
		}
		ref, _, err := safetensors.Load(f, device.CPU())
		f.Close()
		if err != nil {
			t.Fatal(err)
		}
		ids := tensor.MustSlice[int64](ref["ids"])
		T := len(ids) - 1
		for _, dev := range mtpTestDevices(t) {
			for _, tc := range []struct {
				tag string
				dt  dtype.DType
				tol float64
			}{{"f32", dtype.F32, 2e-5}, {"bf16", dtype.BF16, 0.12}} {
				t.Run(fmt.Sprintf("%s/%v/%s", filepath.Base(dir), dev, tc.tag), func(t *testing.T) {
					m := loadQwen35MTPTiny(t, dir, dev, tc.dt)
					tol := tc.tol
					if device.IsCUDA(dev) {
						tol *= 5
					}
					var own *tensor.Tensor
					m.onHidden = func(h *tensor.Tensor) { own = h }
					lastLogits(t, m, ids, NewKVCache(m.NumLayers()), dev)
					m.onHidden = nil
					check := func(what string, got *tensor.Tensor, want []float32) {
						t.Helper()
						d := maxAbsDiff(hostF32s(t, got), want)
						if d > tol {
							t.Errorf("%s differs from the reference by %.2e", what, d)
						}
						t.Logf("%s: max difference %.2e", what, d)
					}
					t.Logf("main model's hidden states: max difference %.2e", maxAbsDiff(hostF32s(t, own), tensor.MustSlice[float32](ref[tc.tag+".main"])))
					// The head runs on the reference's, so that only its own
					// rounding is compared.
					hidden, err := tensor.New(tensor.MustSlice[float32](ref[tc.tag+".main"]), []int{1, len(ids), m.Cfg.HiddenSize}, dev)
					if err != nil {
						t.Fatal(err)
					}
					if hidden, err = ops.Cast(hidden, tc.dt); err != nil {
						t.Fatal(err)
					}
					part := func(a, b int) *tensor.Tensor {
						h, err := narrowContig(hidden, 1, a, b-a)
						if err != nil {
							t.Fatal(err)
						}
						return h
					}
					wantH, D := tensor.MustSlice[float32](ref[tc.tag+".hidden"]), m.Cfg.HiddenSize
					h, err := m.mtpForward(part(0, T), ids[1:], NewKVCache(1))
					if err != nil {
						t.Fatal(err)
					}
					check("hidden states", h, wantH)
					logits, err := m.LMHead.Forward(h)
					if err != nil {
						t.Fatal(err)
					}
					check("logits", logits, tensor.MustSlice[float32](ref[tc.tag+".logits"]))

					// A prompt, then a few pairs one position at a time, then
					// three drafts.
					dr := &specDrafter{m: m, cache: NewKVCache(1)}
					if h, err = m.mtpForward(part(0, 12), ids[1:13], dr.cache); err != nil {
						t.Fatal(err)
					}
					check("12 pairs", h, wantH[:12*D])
					if h, err = m.mtpForward(part(12, 17), ids[13:18], dr.cache); err != nil {
						t.Fatal(err)
					}
					check("5 pairs after them", h, wantH[12*D:17*D])
					for range 2 { // twice: drafting leaves the head's cache at the true pairs
						dr.add(part(17, T), ids[18:])
						got, err := dr.draft(3)
						if err != nil {
							t.Fatal(err)
						}
						if want := tensor.MustSlice[int64](ref[tc.tag+".draft"]); !slices.Equal(got, want) {
							t.Errorf("drafts %v, want %v", got, want)
						}
						if dr.cache.Len != T {
							t.Fatalf("the head's cache holds %d pairs, want %d", dr.cache.Len, T)
						}
						if err := dr.cache.Truncate(17); err != nil {
							t.Fatal(err)
						}
					}
				})
			}
		}
	}
}

// A checkpoint without the head says so.
func TestQwen35NoMTP(t *testing.T) {
	testfix.Need(t)
	m, err := LoadQwen35FromHF(qwen35TinyDir, device.CPU(), dtype.F32)
	if err != nil {
		t.Fatal(err)
	}
	if err := m.LoadMTP(qwen35TinyDir); !errors.Is(err, ErrNoMTP) {
		t.Errorf("LoadMTP: %v", err)
	}
	if _, err := m.Speculate([]int64{1}, SpecOptions{MaxNew: 1, Emit: func(int64) bool { return true }}); !errors.Is(err, ErrNoMTP) {
		t.Errorf("Speculate: %v", err)
	}
}

// After a verify pass over four tokens, committing n of them leaves the
// cache as n single steps do: recurrent states, keys, values, length and the
// logits that follow. With every n, after a rollback the cache goes on to
// serve.
func TestQwen35SpecCommit(t *testing.T) {
	testfix.Need(t)
	prompt := make([]int64, 37)
	for i := range prompt {
		prompt[i] = int64((29*i + 5) % 128)
	}
	next := []int64{17, 99, 3, 64}
	for _, dir := range qwen35MTPTiny {
		for _, dev := range mtpTestDevices(t) {
			for _, dt := range []dtype.DType{dtype.F32, dtype.BF16} {
				t.Run(fmt.Sprintf("%s/%v/%v", filepath.Base(dir), dev, dt), func(t *testing.T) {
					m := loadQwen35MTPTiny(t, dir, dev, dt)
					tol := 1e-5
					if dt == dtype.BF16 {
						tol = 0.1
					}
					for n := 1; n <= len(next); n++ {
						a, b := NewKVCache(m.NumLayers()), NewKVCache(m.NumLayers())
						lastLogits(t, m, prompt, a, dev)
						lastLogits(t, m, prompt, b, dev)
						ver := &specVerifier{m: m, cache: a, dev: dev, ran: map[int]bool{}, eager: true}
						_, logits, pass, _, err := ver.run(next)
						if err != nil {
							t.Fatal(err)
						}
						rs, err := rows(logits)
						if err != nil {
							t.Fatal(err)
						}
						for i, x := range next[:n] {
							if d := maxAbsDiff(rs[i], lastLogits(t, m, []int64{x}, b, dev)); d > 3*tol {
								t.Errorf("token %d: verify logits differ from a step's by %.2e", i, d)
							}
						}
						if a.Len != len(prompt) {
							t.Fatalf("verify advanced the cache to %d", a.Len)
						}
						if err := m.specCommit(pass, n, a); err != nil {
							t.Fatal(err)
						}
						if a.Len != b.Len {
							t.Fatalf("length %d, want %d", a.Len, b.Len)
						}
						for i := range m.Blocks {
							for _, p := range []struct {
								what      string
								got, want *tensor.Tensor
							}{{"conv state", a.Conv[i], b.Conv[i]}, {"delta state", a.Rec[i], b.Rec[i]}, {"keys", a.K[i], b.K[i]}, {"values", a.V[i], b.V[i]}} {
								if (p.got == nil) != (p.want == nil) {
									t.Fatalf("layer %d %s: one side is missing", i, p.what)
								}
								if p.got == nil {
									continue
								}
								if !p.got.Shape().Equal(p.want.Shape()) {
									t.Fatalf("layer %d %s: %v, want %v", i, p.what, p.got.Shape(), p.want.Shape())
								}
								// Relative to the largest value: the states' sizes
								// run from 0.01 (delta) to 6 (values).
								want := hostF32s(t, p.want)
								top := maxAbsDiff(want, make([]float32, len(want)))
								if d := maxAbsDiff(hostF32s(t, p.got), want); d > tol*top {
									t.Errorf("%d of 4 kept, layer %d: %s differ by %.2e of at most %.2e", n, i, p.what, d, top)
								}
							}
						}
						if d := maxAbsDiff(lastLogits(t, m, []int64{7}, a, dev), lastLogits(t, m, []int64{7}, b, dev)); d > 3*tol {
							t.Errorf("%d of 4 kept: the next logits differ by %.2e", n, d)
						}
					}
				})
			}
		}
	}
}

// On CUDA the second verify pass of each length is a captured graph, and
// gives the eager pass's numbers while the cache moves on under it.
func TestQwen35SpecGraphCUDA(t *testing.T) {
	if !device.CUDAAvailable() {
		t.Skip("needs CUDA")
	}
	gpu, err := device.CUDA(0)
	if err != nil {
		t.Fatal(err)
	}
	for _, dt := range []dtype.DType{dtype.F32, dtype.BF16} {
		m := loadQwen35MTPTiny(t, qwen35MTPTiny[0], gpu, dt)
		vers := make([]*specVerifier, 2) // graphs, eager
		for i := range vers {
			c := NewKVCache(m.NumLayers())
			c.MinCapacity = 128
			lastLogits(t, m, []int64{5, 17, 100, 42, 9, 77}, c, gpu)
			vers[i] = &specVerifier{m: m, cache: c, dev: gpu, graphs: map[int]*specGraph{}, ran: map[int]bool{}, eager: i == 1}
		}
		for step := range 18 {
			T := 2 + step%3
			tokens := []int64{int64(7*step) % 128, 3, int64(90 + step), 64}[:T]
			var got [2][]float32
			for i, v := range vers {
				_, logits, pass, _, err := v.run(tokens)
				if err != nil {
					t.Fatal(err)
				}
				got[i] = hostF32s(t, logits)
				if err := m.specCommit(pass, 1+step%T, v.cache); err != nil {
					t.Fatal(err)
				}
			}
			if d := maxAbsDiff(got[0], got[1]); d > 1e-4 {
				t.Errorf("%v step %d, %d tokens: graph and eager logits differ by %.2e", dt, step, T, d)
			}
		}
		if len(vers[0].graphs) != 3 {
			t.Errorf("%v: %d graphs captured, want 3 (eager: %v)", dt, len(vers[0].graphs), vers[0].eager)
		}
		vers[0].close()
	}
}

// plainDecode is one token per forward; sample nil is greedy.
func plainDecode(t *testing.T, m *Qwen35, prompt []int64, n int, dev device.Device, sample func([]float32) int64) []int64 {
	t.Helper()
	if sample == nil {
		sample = argmaxRow
	}
	cache := NewKVCache(m.NumLayers())
	row := lastLogits(t, m, prompt, cache, dev)
	var out []int64
	for {
		out = append(out, sample(row))
		if len(out) == n {
			return out
		}
		row = lastLogits(t, m, out[len(out)-1:], cache, dev)
	}
}

// Speculative decoding gives plain decoding's tokens in F32, greedy and
// sampled, whatever the drafts: the (random) head's own, and scripted ones
// that are right for 0, 1, 2 or all of a round, over prompts prefilled whole
// and in chunks.
func TestQwen35SpeculateEqualsPlain(t *testing.T) {
	testfix.Need(t)
	const n = 48
	for _, dir := range qwen35MTPTiny {
		for _, dev := range mtpTestDevices(t) {
			m := loadQwen35MTPTiny(t, dir, dev, dtype.F32)
			for _, tc := range []struct {
				prompt int
				chunk  string
			}{{1, ""}, {9, ""}, {70, ""}, {70, "13"}} {
				t.Setenv("LIGHT_PREFILL_CHUNK", tc.chunk)
				prompt := make([]int64, tc.prompt)
				for i := range prompt {
					prompt[i] = int64((37*i + 11) % 128)
				}
				for _, sampled := range []bool{false, true} {
					sampler := func() func([]float32) int64 {
						if !sampled {
							return nil
						}
						o := SampleOpts{Temperature: 0.8, TopK: 20, TopP: 0.95, Rng: rand.New(rand.NewPCG(7, 8))}
						return func(row []float32) int64 { return int64(SampleLogits(row, o)) }
					}
					want := plainDecode(t, m, prompt, n, dev, sampler())
					for _, drafts := range []int{1, 2, 3, 0} {
						for _, right := range []int{-1, 0, 1, 2, 3, 4} { // -1: the head's own drafts, 4: cycle
							var got []int64
							round := 0
							o := SpecOptions{MaxNew: n, Drafts: drafts, Emit: func(x int64) bool { got = append(got, x); return true }}
							if s := sampler(); s != nil {
								o.Sample = func(row *tensor.Tensor) (int64, error) { return s(hostF32s(t, row)), nil }
							}
							if right >= 0 {
								o.script = func(d []int64) {
									good := right
									if right == 4 {
										good = round % 4
									}
									round++
									for i := range d {
										d[i] = want[len(got)+i]
										if i >= good {
											d[i] = (d[i] + 1) % 128
										}
									}
								}
							}
							st, err := m.Speculate(prompt, o)
							if err != nil {
								t.Fatal(err)
							}
							name := fmt.Sprintf("%s/%v: prompt %d chunk %q sampled %v, %d drafts, %d right", filepath.Base(dir), dev, tc.prompt, tc.chunk, sampled, drafts, right)
							if !slices.Equal(got, want) {
								t.Fatalf("%s:\n got %v\nwant %v", name, got, want)
							}
							if st.Emitted != n || 1+st.Plain+st.Rounds+st.Accepted != n {
								t.Errorf("%s: %+v do not add up to %d tokens", name, st, n)
							}
							switch {
							case drafts == 0:
							case right == 0 && st.Accepted != 0, right >= drafts && right < 4 && st.Accepted != st.Drafted,
								drafts == 3 && right == 3 && st.Rounds != 12: // 47 tokens, up to 4 a round
								t.Errorf("%s: %+v", name, st)
							}
						}
					}
				}
			}
		}
	}
}

// A stop in the middle of a round's accepted drafts ends the output there.
func TestQwen35SpeculateStops(t *testing.T) {
	testfix.Need(t)
	dev := device.CPU()
	m := loadQwen35MTPTiny(t, qwen35MTPTiny[0], dev, dtype.F32)
	prompt := []int64{5, 17, 100, 42}
	want := plainDecode(t, m, prompt, 12, dev, nil)
	for stop := 1; stop <= 9; stop++ {
		var got []int64
		o := SpecOptions{MaxNew: 12, Drafts: 3, Emit: func(x int64) bool { got = append(got, x); return len(got) < stop }}
		o.script = func(d []int64) { copy(d, want[len(got):]) }
		if _, err := m.Speculate(prompt, o); err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(got, want[:stop]) {
			t.Errorf("stop at %d: %v, want %v", stop, got, want[:stop])
		}
	}
	// The context limit holds whatever is asked for.
	long := make([]int64, m.Cfg.MaxPosition-5)
	n := 0
	if _, err := m.Speculate(long, SpecOptions{MaxNew: 100, Drafts: 3, Emit: func(int64) bool { n++; return true }}); err != nil || n != 5 {
		t.Errorf("at the context limit: %d tokens, %v", n, err)
	}
}

func TestSpecPolicy(t *testing.T) {
	ms := func(x float64) time.Duration { return time.Duration(x * float64(time.Millisecond)) }
	// run simulates a reply: a plain step of 10 ms, a draft of draft ms that
	// adds verify ms to the verify pass, and drafts right with probability p.
	run := func(seed uint64, p, draft, verify float64) (k int, off bool) {
		rng := rand.New(rand.NewPCG(seed, 2))
		pol := &specPolicy{}
		for range 200 {
			if k = pol.drafts(); k == 0 {
				pol.plainStep(ms(10))
				continue
			}
			ok := 0
			for ok < k && rng.Float64() < p {
				ok++
			}
			d := draft * float64(k)
			pol.round(k, ok, ms(d), ms(d+10+verify*float64(k)), true)
		}
		return k, pol.off
	}
	for _, tc := range []struct {
		p, draft, verify float64
		k                int
		off              bool
	}{
		{0.9, 0.5, 0.2, 3, false}, // a big model: drafts are nearly free
		{0.42, 2, 0.5, 1, false},  // worth one
		{0.1, 2, 0.5, 0, true},    // head mostly wrong
		{0.8, 9, 3, 0, true},      // a draft costs more than a step
	} {
		right := 0 // the acceptance is random: nearly every reply, not all
		for seed := range uint64(100) {
			if k, off := run(seed, tc.p, tc.draft, tc.verify); k == tc.k && off == tc.off {
				right++
			}
		}
		t.Logf("acceptance %.2f, draft %.1f + %.1f ms: %d of 100 replies end at %d drafts, off %v", tc.p, tc.draft, tc.verify, right, tc.k, tc.off)
		if right < 85 {
			t.Errorf("acceptance %.2f, draft %.1f + %.1f ms: only %d of 100", tc.p, tc.draft, tc.verify, right)
		}
	}
	if pol := (&specPolicy{fixed: 2}); pol.drafts() != 2 {
		t.Error("a fixed count is not used from the first round")
	}
}
