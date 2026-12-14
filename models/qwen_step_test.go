package models

import (
	"math"
	"path/filepath"
	"slices"
	"testing"

	"light/device"
	"light/dtype"
	"light/internal/cudart"
	"light/tensor"
)

// stepCase is a tiny checkpoint the fused step takes.
type stepCase struct {
	name string
	load func(dt dtype.DType) *Qwen35
	ids  []int64
}

func stepCases(t *testing.T, dev device.Device) []stepCase {
	nvDir, _ := writeQwen4NVFP4(t, t.TempDir())
	ids := tensor.MustSlice[int64](qwen4Ref(t)["bf16.ids"])
	return []stepCase{
		{"qwen4 nvfp4", func(dt dtype.DType) *Qwen35 { return loadQwen4(t, nvDir, dev, dt) }, ids[:14]},
		{"qwen3.5", func(dt dtype.DType) *Qwen35 {
			return loadQwen35MTPTiny(t, filepath.Join("testdata", "qwen35", "tiny-mtp"), dev, dt)
		}, ids[:14]},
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
// projections stay near them.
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
	steps := func(int8 bool) []float32 {
		m.stepInt8, m.stepChecked, m.step8 = int8, false, nil
		cache := NewKVCache(m.NumLayers())
		rows := qwen4Forward(t, m, ids[:30], cache, dev)
		for i := 30; i < len(ids); i++ {
			rows = append(rows, qwen4Forward(t, m, ids[i:i+1], cache, dev)...)
		}
		if err := m.stepOK(); err != nil || (len(m.step8) > 0) != int8 {
			t.Fatalf("int8 %v: %v, %d weights", int8, err, len(m.step8))
		}
		return rows
	}
	want, got := steps(false), steps(true)
	if e, size := rms(got, want), rms(want, make([]float32, len(want))); e > 0.05*size {
		t.Errorf("int8 projections: error %.4g of %.4g", e, size)
	} else {
		t.Logf("int8 projections: error %.4g of %.4g", e, size)
	}
}
