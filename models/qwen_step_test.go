package models

import (
	"github.com/sushvibez/light/internal/testfix"
	"math"
	"path/filepath"
	"slices"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/cudart"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// stepCase is a tiny checkpoint the fused step takes.
type stepCase struct {
	name string
	load func(dt dtype.DType) *Qwen35
	ids  []int64
	dir  string
}

func stepCases(t *testing.T, dev device.Device) []stepCase {
	nvDir, _ := writeQwen4NVFP4(t, t.TempDir())
	ids := tensor.MustSlice[int64](qwen4Ref(t)["bf16.ids"])
	return []stepCase{
		{"qwen4 nvfp4", func(dt dtype.DType) *Qwen35 { return loadQwen4(t, nvDir, dev, dt) }, ids[:14], nvDir},
		{"qwen3.5", func(dt dtype.DType) *Qwen35 {
			return loadQwen35MTPTiny(t, filepath.Join(testfix.Path("testdata/qwen35"), "tiny-mtp"), dev, dt)
		}, ids[:14], filepath.Join(testfix.Path("testdata/qwen35"), "tiny-mtp")},
	}
}

func rms(a, b []float32) float64 {
	var s float64
	for i := range a {
		d := float64(a[i] - b[i])
		s += d * d
	}
	return math.Sqrt(s / float64(len(a)))
}

// On CUDA: the fused decode step (qwen_step.go) is as close to the F32 model
// as the separate ops at BF16 are, at every position and for windows of 1 to 8
// tokens of which only some are kept.
func TestQwenStepMatchesOps(t *testing.T) {
	if !device.CUDAAvailable() {
		t.Skip("no CUDA")
	}
	dev, err := device.CUDA(0)
	if err != nil {
		t.Fatal(err)
	}
	const steps = 48
	for _, tc := range stepCases(t, dev) {
		t.Run(tc.name, func(t *testing.T) {
			// The continuation and its logits in F32, by the separate ops.
			exact := tc.load(dtype.F32)
			cache := NewKVCache(exact.NumLayers())
			want := [][]float32{lastLogits(t, exact, tc.ids, cache, dev)}
			var toks []int64
			for range steps {
				toks = append(toks, argmaxF32(want[len(want)-1]))
				want = append(want, lastLogits(t, exact, toks[len(toks)-1:], cache, dev))
			}
			want = want[1:]
			m := tc.load(dtype.BF16)
			single := func(off bool) (rows [][]float32, launches uint64) {
				m.noStep = off
				defer func() { m.noStep = false }()
				cache := NewKVCache(m.NumLayers())
				lastLogits(t, m, tc.ids, cache, dev)
				for i := range toks {
					before := cudart.ReadCounters()
					rows = append(rows, lastLogits(t, m, toks[i:i+1], cache, dev))
					launches = cudart.ReadCounters().Sub(before).Launches
				}
				return rows, launches
			}
			sep, n0 := single(true)
			fused, n1 := single(false)
			if err := m.stepOK(); err != nil {
				t.Fatalf("not fused: %v", err)
			}
			check := func(name string, got [][]float32) {
				t.Helper()
				var eg, es, size float64
				for i := range got {
					eg, es, size = eg+rms(got[i], want[i]), es+rms(sep[i], want[i]), size+rms(want[i], make([]float32, len(want[i])))
				}
				k := float64(len(got))
				t.Logf("%s: error %.4g, the separate ops' %.4g, logits %.4g (rms)", name, eg/k, es/k, size/k)
				if eg > 1.3*es+1e-4*size {
					t.Errorf("%s: error %.4g, the separate ops' %.4g", name, eg/k, es/k)
				}
			}
			t.Logf("%d launches a step, %d as separate ops", n1, n0)
			if n1 >= n0 {
				t.Errorf("%d launches, %d unfused", n1, n0)
			}
			check("one token", fused)

			// Windows: T tokens run, n of them kept, the rest wrong.
			for _, w := range [][2]int{{2, 1}, {2, 2}, {3, 2}, {5, 1}, {8, 3}, {8, 8}} {
				T, n := w[0], w[1]
				cache := NewKVCache(m.NumLayers())
				lastLogits(t, m, tc.ids, cache, dev)
				if err := cache.Reserve(len(tc.ids) + steps + 8); err != nil {
					t.Fatal(err)
				}
				var got [][]float32
				for i := 0; i < len(toks); {
					keep := min(n, len(toks)-i)
					win := slices.Clone(toks[i : i+keep])
					for len(win) < T {
						win = append(win, (win[len(win)-1]+7)%100)
					}
					x, err := tensor.New(win, []int{1, T}, dev)
					if err != nil {
						t.Fatal(err)
					}
					pos, err := positions(cache.Len, T, dev)
					if err != nil {
						t.Fatal(err)
					}
					_, logits, pass, err := m.specForward(x, pos, cache)
					if err != nil {
						t.Fatal(err)
					}
					if pass.step == nil {
						t.Fatal("not fused")
					}
					all := hostF32s(t, logits)
					V := len(all) / T
					for j := range keep {
						got = append(got, all[j*V:(j+1)*V])
					}
					if err := m.specCommit(pass, keep, cache); err != nil {
						t.Fatal(err)
					}
					i += keep
				}
				check("window "+string(rune('0'+T))+" keeping "+string(rune('0'+n)), got)
			}
		})
	}
}

// On CUDA: a prompt whose sparse attention runs in the step's kernels gives
// the logits of the masked scores, whole and after cached tokens, and the int8
// projections give those of separate ops over weights rounded the same way.
func TestQwen4SparsePromptMatchesMask(t *testing.T) {
	if !device.CUDAAvailable() {
		t.Skip("no CUDA")
	}
	dev, err := device.CUDA(0)
	if err != nil {
		t.Fatal(err)
	}
	nvDir, _ := writeQwen4NVFP4(t, t.TempDir())
	ids := tensor.MustSlice[int64](qwen4Ref(t)["bf16.ids"])
	for len(ids) < 90 {
		ids = append(ids, ids...)
	}
	ids = ids[:90]
	exact, m := loadQwen4(t, nvDir, dev, dtype.F32), loadQwen4(t, nvDir, dev, dtype.BF16)
	run := func(m *Qwen35, first int) []float32 {
		cache := NewKVCache(m.NumLayers())
		rows := qwen4Forward(t, m, ids[:first], cache, dev)
		return append(rows, qwen4Forward(t, m, ids[first:], cache, dev)...)
	}
	for _, first := range []int{10, 40, 61} {
		want := run(exact, first)
		m.noStep = true
		mask := run(m, first)
		m.noStep = false
		if !m.sparseFlashOK() {
			t.Fatal("the kernels are not used")
		}
		eg, es, size := rms(run(m, first), want), rms(mask, want), rms(want, make([]float32, len(want)))
		t.Logf("%d + %d tokens: error %.4g, with masked scores %.4g, logits %.4g (rms)", first, len(ids)-first, eg, es, size)
		if eg > 1.3*es+1e-4*size {
			t.Errorf("%d + %d tokens: error %.4g, with masked scores %.4g", first, len(ids)-first, eg, es)
		}
	}
	// The int8 projections: the same tokens through the F32 model whose weights
	// were rounded to int8 rows here, by the separate ops.
	steps := func(m *Qwen35) []float32 {
		cache := NewKVCache(m.NumLayers())
		rows := qwen4Forward(t, m, ids[:30], cache, dev)[:0]
		for i := 30; i < len(ids); i++ {
			rows = append(rows, qwen4Forward(t, m, ids[i:i+1], cache, dev)...)
		}
		return rows
	}
	// The prompt runs in BF16 weights on one side and int8 on the other, so the
	// prompt of both takes the rounded weights.
	rounded, plain := loadQwen4(t, nvDir, dev, dtype.F32), steps(exact)
	roundInt8(t, rounded)
	want := steps(rounded)
	m16 := loadQwen4(t, nvDir, dev, dtype.BF16)
	roundInt8(t, m16)
	m16.noStep = true
	sep := steps(m16)
	m16.noStep, m16.stepInt8, m16.stepChecked = false, true, false
	got := steps(m16)
	if err := m16.stepOK(); err != nil || len(m16.step8) == 0 {
		t.Fatalf("int8 step: %v, %d weights", err, len(m16.step8))
	}
	eg, es, rounding := rms(got, want), rms(sep, want), rms(want, plain)
	t.Logf("int8 projections: error %.4g, the separate ops' with the same rounded weights %.4g, the rounding itself %.4g", eg, es, rounding)
	if eg > 1.3*es {
		t.Errorf("int8 projections: error %.4g, the separate ops' %.4g", eg, es)
	}
}

// roundInt8 rounds the model's projections to int8 rows, the scale a row's
// largest value over 127.
func roundInt8(t *testing.T, m *Qwen35) {
	t.Helper()
	ls := []*nn.Linear{m.LMHead, m.Mixer.Down, m.Mixer.Up}
	for _, b := range m.Blocks {
		ls = append(ls, b.Gate, b.Up, b.Down, b.InQKV, b.InZ, b.InB, b.InA, b.OutProj, b.QProj, b.KProj, b.VProj, b.OProj)
		ls = append(ls, b.q4.linears()...)
		if b.MoE != nil {
			ls = append(ls, b.SharedGate, b.MoE.Gate)
		}
	}
	for _, l := range ls {
		if l == nil || l.W == nil {
			continue
		}
		f, err := ops.Cast(l.W, dtype.F32)
		if err != nil {
			t.Fatal(err)
		}
		if f, err = f.To(device.CPU()); err != nil {
			t.Fatal(err)
		}
		v, K := slices.Clone(tensor.MustSlice[float32](f)), f.Dim(1)
		for r := 0; r < len(v); r += K {
			row, top := v[r:r+K], 0.0
			for _, x := range row {
				top = math.Max(top, math.Abs(float64(x)))
			}
			if top == 0 {
				continue
			}
			for i, x := range row {
				row[i] = float32(math.RoundToEven(float64(x)/(top/127)) * (top / 127))
			}
		}
		w, err := tensor.New(v, []int{len(v) / K, K}, l.W.Device())
		if err != nil {
			t.Fatal(err)
		}
		if l.W, err = ops.Cast(w, l.W.DType()); err != nil {
			t.Fatal(err)
		}
	}
}

// On CUDA: the fused draft head, eager and as a graph, gives the hidden states
// and tokens of the separate ops, both against the head in F32.
func TestQwenStepDraftMatchesOps(t *testing.T) {
	if !device.CUDAAvailable() {
		t.Skip("no CUDA")
	}
	dev, err := device.CUDA(0)
	if err != nil {
		t.Fatal(err)
	}
	// Runs of pairs after the first 10: each length eagerly, then as a graph.
	pieces := []int{1, 2, 1, 2, 4, 1, 4, 2}
	for _, c := range stepCases(t, dev) {
		t.Run(c.name, func(t *testing.T) {
			ids := c.ids
			for len(ids) < 28 {
				ids = append(ids, ids...)
			}
			var hidden []float32 // the F32 model's, for every head
			run := func(dt dtype.DType, fused bool) (out []float32, toks []int64) {
				m := c.load(dt)
				if err := m.LoadMTP(c.dir); err != nil {
					t.Fatal(err)
				}
				if hidden == nil {
					m.onHidden = func(h *tensor.Tensor) { hidden = hostF32s(t, h) }
					qwen4Forward(t, m, ids, nil, dev)
					m.onHidden = nil
				}
				W, cache := len(hidden)/len(ids), NewKVCache(1)
				cache.MinCapacity = 64
				part := func(a, n int) *tensor.Tensor {
					h, err := tensor.New(hidden[a*W:(a+n)*W], []int{1, n, W}, dev)
					if err != nil {
						t.Fatal(err)
					}
					if h, err = ops.Cast(h, dt); err != nil {
						t.Fatal(err)
					}
					return h
				}
				if _, err := m.mtpForward(part(0, 10), ids[1:11], cache); err != nil {
					t.Fatal(err)
				}
				if cudart.Stream() == 0 {
					st, err := cudart.StreamCreate()
					if err != nil {
						t.Fatal(err)
					}
					cudart.SetStream(st)
				}
				step, at := &mtpStepper{m: m, cache: cache, graphs: map[int]*mtpGraph{}}, 10
				defer step.close()
				for _, n := range pieces {
					next := ids[at+1 : at+1+n]
					var h *tensor.Tensor
					var tok int64
					if fused {
						if !m.mtpStepOK(cache) {
							t.Fatal("the fused head is not used")
						}
						if tok, h, err = step.run(part(at, n), next); err != nil {
							t.Fatal(err)
						}
					} else {
						if h, err = m.mtpForward(part(at, n), next, cache); err == nil {
							h, err = lastPosition(h)
						}
						if err != nil {
							t.Fatal(err)
						}
						l, err := m.LMHead.Forward(h)
						if err == nil {
							l, err = ops.Cast(l, dtype.F32)
						}
						if err != nil {
							t.Fatal(err)
						}
						tk, err := argmaxTokens(l)
						if err != nil {
							t.Fatal(err)
						}
						tok = tk[0]
					}
					out, toks, at = append(out, hostF32s(t, h)...), append(toks, tok), at+n
				}
				if fused && (step.eager || len(step.graphs) != 3) {
					t.Errorf("no graphs: eager %v, %d lengths", step.eager, len(step.graphs))
				}
				return out, toks
			}
			want, wantT := run(dtype.F32, false)
			sep, sepT := run(dtype.BF16, false)
			got, gotT := run(dtype.BF16, true)
			es, eg := rms(sep, want), rms(got, want)
			t.Logf("hidden states: error %.4g, the separate ops' %.4g; drafts %v, the separate ops' %v, F32 %v", eg, es, gotT, sepT, wantT)
			if eg > 1.3*es {
				t.Errorf("hidden states: error %.4g, the separate ops' %.4g", eg, es)
			}
		})
	}
}
