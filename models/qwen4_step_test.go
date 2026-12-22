package models

import (
	"errors"
	"fmt"
	"github.com/sushvibez/light/internal/testfix"
	"math"
	"slices"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/cudart"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// forceQwen4Device makes m take the device step on the CPU, its n-gram tables
// read where they are.
func forceQwen4Device(m *Qwen35) {
	m.q4ForceDevice = true
	for _, b := range m.Blocks {
		if b.q4 != nil && b.q4.ple != nil {
			b.q4.ple.table.dev = b.q4.ple.table.hostTable()
		}
	}
}

// The n-gram rows of the device step (ops.NgramEmbed over a token history)
// are the host lookup's, token by token and three at a time, for the BF16 and
// the FP8 table.
func TestQwen4NgramEmbedMatchesHost(t *testing.T) {
	testfix.Need(t)
	ref := qwen4Ref(t)
	toks := tensor.MustSlice[int64](ref["ngram.tokens"])
	for _, dir := range []string{qwen4Tiny, qwen4TinyFP8} {
		m := loadQwen4(t, dir, device.CPU(), dtype.F32)
		for i, b := range m.Blocks {
			if b.q4 == nil || b.q4.ple == nil {
				continue
			}
			g := b.q4.ple.table
			for _, act := range []dtype.DType{dtype.F32, dtype.BF16} {
				want, err := g.rows(g.ids(nil, toks), act)
				if err != nil {
					t.Fatal(err)
				}
				for _, n := range []int{1, 3} {
					hist, err := tensor.Zeros(dtype.I64, []int{len(toks) + 4}, device.CPU())
					if err != nil {
						t.Fatal(err)
					}
					var got []float32
					for at := 0; at < len(toks); at += n {
						k := min(n, len(toks)-at)
						tok, _ := tensor.New(toks[at:at+k], []int{1, k}, device.CPU())
						pos, _ := positions(at, k, device.CPU())
						e, err := ops.NgramEmbed(g.hostTable(), hist, tok, pos, act)
						if err != nil {
							t.Fatal(err)
						}
						got = append(got, hostF32s(t, e)...)
					}
					if w := hostF32s(t, want); !slices.Equal(got, w) {
						t.Errorf("%s layer %d %v, %d at a time: the rows differ (largest by %g)", dir, i, act, n, maxAbsDiff(got, w))
					}
				}
			}
		}
	}
}

// The device step on the CPU against the host step: decode steps across the
// indexer's budget (sparse attention from position 24 on), with a prompt
// piece between them, whose host step reads the token ids back from the
// device history.
func TestQwen4DeviceStepMatchesHost(t *testing.T) {
	testfix.Need(t)
	ids := tensor.MustSlice[int64](qwen4Ref(t)["bf16.ids"])
	pieces := []int{12, 1, 1, 1, 5}
	for len(pieces) < 40 {
		pieces = append(pieces, 1)
	}
	for _, dir := range []string{qwen4Tiny, qwen4TinyFP8} {
		run := func(force bool) [][]float32 {
			m := loadQwen4(t, dir, device.CPU(), dtype.F32)
			if force {
				forceQwen4Device(m)
			}
			cache, off := NewKVCache(m.NumLayers()), 0
			var rows [][]float32
			for _, n := range pieces {
				rows = append(rows, lastLogits(t, m, ids[off:off+n], cache, device.CPU()))
				off += n
			}
			if st := cache.State.(*qwen4State); force != (st.hist != nil) {
				t.Fatalf("%s: device step %v, history %v", dir, force, st.hist != nil)
			}
			return rows
		}
		host, dev := run(false), run(true)
		var worst, scale float64
		for i := range host {
			worst = math.Max(worst, maxAbsDiff(host[i], dev[i]))
			for _, v := range host[i] {
				scale = math.Max(scale, math.Abs(float64(v)))
			}
			if argmaxF32(host[i]) != argmaxF32(dev[i]) {
				t.Errorf("%s piece %d: top token %d, the host step's %d", dir, i, argmaxF32(dev[i]), argmaxF32(host[i]))
			}
		}
		t.Logf("%s: largest difference %.3g of logits up to %.3g", dir, worst, scale)
		if worst > 1e-5*scale {
			t.Errorf("%s: the device step differs from the host step by %g", dir, worst)
		}
	}
}

// Speculative decoding through the device step (on the CPU) gives the tokens
// of plain decoding, drafts kept and drafts thrown away, across the budget.
func TestQwen4SpeculateDeviceStep(t *testing.T) {
	testfix.Need(t)
	ids := tensor.MustSlice[int64](qwen4Ref(t)["bf16.ids"])[:14]
	m := loadQwen4(t, qwen4Tiny, device.CPU(), dtype.F32)
	if err := m.LoadMTP(qwen4Tiny); err != nil {
		t.Fatal(err)
	}
	const N = 40
	var want []int64
	cache := NewKVCache(m.NumLayers())
	row := lastLogits(t, m, ids, cache, device.CPU())
	for range N {
		want = append(want, argmaxF32(row))
		row = lastLogits(t, m, want[len(want)-1:], cache, device.CPU())
	}
	forceQwen4Device(m)
	for name, good := range map[string]func(i int) bool{"right": func(int) bool { return true },
		"wrong": func(int) bool { return false }, "mixed": func(i int) bool { return i%3 != 0 }} {
		var got []int64
		o := SpecOptions{MaxNew: N, Drafts: 1, Emit: func(x int64) bool { got = append(got, x); return true }}
		o.script = func(d []int64) {
			if d[0] = want[len(got)]; !good(len(got)) {
				d[0] = (d[0] + 1) % 128
			}
		}
		if _, err := m.Speculate(ids, o); err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(got, want) {
			t.Errorf("%s: %v, want %v", name, got, want)
		}
	}
}

// On CUDA: the eager device step reads nothing back to the host, and the
// captured step replays it: the same logits as eager decoding at every
// position, across the indexer's budget (a re-capture), for BF16 and NVFP4
// experts (the fused decode kernels).
func TestQwen4DecodeGraphMatchesEager(t *testing.T) {
	if !device.CUDAAvailable() {
		t.Skip("no CUDA")
	}
	dev, err := device.CUDA(0)
	if err != nil {
		t.Fatal(err)
	}
	nvDir, _ := writeQwen4NVFP4(t, t.TempDir())
	ids := tensor.MustSlice[int64](qwen4Ref(t)["bf16.ids"])[:16]
	const steps = 40
	for _, dir := range []string{qwen4Tiny, nvDir} {
		for _, dt := range []dtype.DType{dtype.F32, dtype.BF16} {
			t.Run(fmt.Sprintf("%s/%v", dir, dt), func(t *testing.T) {
				m := loadQwen4(t, dir, dev, dt)
				if err := m.DecodeGraphOK(); err != nil {
					t.Fatal(err)
				}
				eager := NewKVCache(m.NumLayers())
				row := lastLogits(t, m, ids, eager, dev)
				toks, rows := []int64{argmaxF32(row)}, [][]float32{row}
				for i := range steps {
					x, err := tensor.New(toks[i:i+1], []int{1, 1}, dev)
					if err != nil {
						t.Fatal(err)
					}
					before := cudart.ReadCounters()
					logits, err := m.ForwardWithCache(x, eager)
					if err != nil {
						t.Fatal(err)
					}
					// The first step uploads, once, the position and the prompt's
					// token ids (a sync each on a stream); no step reads back.
					if after := cudart.ReadCounters(); after.DtoH != before.DtoH || (i > 0 && after.Syncs != before.Syncs) {
						t.Fatalf("step %d: %d reads back and %d syncs", i, after.DtoH-before.DtoH, after.Syncs-before.Syncs)
					}
					rows = append(rows, hostF32s(t, logits))
					toks = append(toks, argmaxF32(rows[len(rows)-1]))
				}

				cache := NewKVCache(m.NumLayers())
				lastLogits(t, m, ids, cache, dev)
				g, err := NewDecodeGraph(m, cache, dev, len(ids)+steps+1)
				if err != nil {
					t.Fatal(err)
				}
				defer g.Close()
				t.Logf("%d nodes a step", g.Nodes())
				for i := range steps {
					before := cudart.ReadCounters()
					logits, err := g.Step(toks[i])
					if err != nil {
						t.Fatal(err)
					}
					after := cudart.ReadCounters()
					if i > 0 && after.DtoH != before.DtoH {
						t.Errorf("graph step %d reads back %d times", i, after.DtoH-before.DtoH)
					}
					got := hostF32s(t, logits)
					var scale float64
					for _, v := range rows[i+1] {
						scale = math.Max(scale, math.Abs(float64(v)))
					}
					if d := maxAbsDiff(got, rows[i+1]); d > 1e-5*scale || argmaxF32(got) != toks[i+1] {
						t.Errorf("step %d (position %d): logits differ from eager by %g of %g, top %d, want %d", i, len(ids)+i, d, scale, argmaxF32(got), toks[i+1])
					} else if d != 0 {
						t.Logf("step %d: logits differ from eager by %g", i, d)
					}
				}
				if st := cache.State.(*qwen4State); len(st.tokens) != cache.Len {
					t.Errorf("the host saw %d tokens of %d", len(st.tokens), cache.Len)
				}
			})
		}
	}
}

// A failed capture of Qwen4's device step leaves eager decoding as if none
// was tried: the capture's prepare and pass touch the token history and the
// indexer buffers as well as the cache, and the steps after it, across the
// indexer's budget, give the logits of a run that never captured.
func TestQwen4FailedCaptureCUDA(t *testing.T) {
	if !device.CUDAAvailable() {
		t.Skip("no CUDA")
	}
	dev, err := device.CUDA(0)
	if err != nil {
		t.Fatal(err)
	}
	ids := tensor.MustSlice[int64](qwen4Ref(t)["bf16.ids"])[:16]
	const steps = 20
	m := loadQwen4(t, qwen4Tiny, dev, dtype.F32)
	decode := func(fail bool) ([]int64, [][]float32) {
		cache := NewKVCache(m.NumLayers())
		row := lastLogits(t, m, ids, cache, dev)
		if fail {
			captureFault = func() error { return errors.New("injected capture failure") }
			g, err := NewDecodeGraph(m, cache, dev, len(ids)+steps+1)
			captureFault = nil
			if err == nil {
				g.Close()
				t.Fatal("capture succeeded despite the injected failure")
			}
			if cache.Len != len(ids) {
				t.Fatalf("cache.Len %d after the failed capture, want %d", cache.Len, len(ids))
			}
		}
		toks, rows := []int64{argmaxF32(row)}, [][]float32{row}
		for i := range steps {
			rows = append(rows, lastLogits(t, m, toks[i:i+1], cache, dev))
			toks = append(toks, argmaxF32(rows[len(rows)-1]))
		}
		return toks, rows
	}
	want, wantRows := decode(false)
	got, gotRows := decode(true)
	if !slices.Equal(got, want) {
		t.Fatalf("tokens %v after the failed capture, %v without one", got, want)
	}
	for i := range wantRows {
		if d := maxAbsDiff(gotRows[i], wantRows[i]); d > 1e-5 {
			t.Errorf("step %d: logits differ by %.3g from the run without a capture", i, d)
		}
	}
}
