package models

import (
	"encoding/json"
	"math"
	"os"
	"runtime"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/cudart"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// TestQwenStepProfile times the fused step on real weights (LIGHT_STEP_MODEL):
// each kernel by itself, and whole windows as graphs.
func TestQwenStepProfile(t *testing.T) {
	dir := os.Getenv("LIGHT_STEP_MODEL")
	if dir == "" {
		t.Skip("LIGHT_STEP_MODEL not set")
	}
	dev, err := device.CUDA(0)
	if err != nil {
		t.Fatal(err)
	}
	m, err := LoadQwen35FromHF(dir, dev, dtype.BF16)
	if err != nil {
		t.Fatal(err)
	}
	ids := make([]int64, 2100)
	for i := range ids {
		ids[i] = int64(1000 + i*37%5000)
	}
	cache := NewKVCache(m.NumLayers())
	cache.MinCapacity = 16384
	if _, err := Prefill(m, ids, cache, dev); err != nil {
		t.Fatal(err)
	}
	if err := cache.Reserve(16384); err != nil {
		t.Fatal(err)
	}
	ver := &specVerifier{m: m, cache: cache, dev: dev, graphs: map[int]*specGraph{}, ran: map[int]bool{}}
	defer ver.close()
	for _, T := range []int{1, 2, 4, 8} {
		win := ids[:T]
		before := cudart.ReadCounters()
		for range 3 {
			if _, _, _, _, err := ver.run(win); err != nil {
				t.Fatal(err)
			}
		}
		_ = cudart.DeviceSynchronize()
		d := cudart.ReadCounters().Sub(before)
		t.Logf("%d of %d launches dependent", d.Dependent, d.Launches)
		t0 := time.Now()
		const n = 40
		for range n {
			if _, _, _, _, err := ver.run(win); err != nil {
				t.Fatal(err)
			}
		}
		_ = cudart.DeviceSynchronize()
		t.Logf("window of %d: %.3f ms a pass (graph %v)", T, time.Since(t0).Seconds()*1e3/n, !ver.eager)
	}
	for _, T := range []int{1, 8} {
		x, _ := tensor.New(ids[:T], []int{1, T}, dev)
		pos, _ := positions(cache.Len, T, dev)
		for pass := range 2 {
			if pass == 1 {
				cudart.StartGPUTrace()
			}
			if _, _, _, err := m.specForward(x, pos, cache); err != nil {
				t.Fatal(err)
			}
			if pass == 1 {
				tr, err := cudart.StopGPUTrace()
				if err != nil {
					t.Fatal(err)
				}
				t.Logf("kernels of a window of %d\n%s", T, cudart.GPUTraceTop(tr, 24))
			}
		}
	}
}

// TestQwenStepRealAccuracy compares the fused step with the separate ops on
// real weights (LIGHT_STEP_MODEL), teacher-forced over the token ids in
// LIGHT_STEP_IDS (a JSON array), both against the model in F32.
func TestQwenStepRealAccuracy(t *testing.T) {
	dir, idsPath := os.Getenv("LIGHT_STEP_MODEL"), os.Getenv("LIGHT_STEP_IDS")
	if dir == "" || idsPath == "" {
		t.Skip("LIGHT_STEP_MODEL / LIGHT_STEP_IDS not set")
	}
	raw, err := os.ReadFile(idsPath)
	if err != nil {
		t.Fatal(err)
	}
	var ids []int64
	if err := json.Unmarshal(raw, &ids); err != nil {
		t.Fatal(err)
	}
	dev, err := device.CUDA(0)
	if err != nil {
		t.Fatal(err)
	}
	const prompt = 64
	ids = ids[:min(len(ids), prompt+256)]
	run := func(m *Qwen35) [][]float32 {
		cache := NewKVCache(m.NumLayers())
		cache.MinCapacity = 1024
		rows := [][]float32{lastLogits(t, m, ids[:prompt], cache, dev)}
		for i := prompt; i+1 < len(ids); i++ {
			rows = append(rows, lastLogits(t, m, ids[i:i+1], cache, dev))
		}
		return rows
	}
	load := func(dt dtype.DType) *Qwen35 {
		m, err := LoadQwen35FromHF(dir, dev, dt)
		if err != nil {
			t.Fatal(err)
		}
		return m
	}
	want := run(load(dtype.F32))
	runtime.GC()
	runtime.GC()
	m := load(dtype.BF16)
	report := func(name string, got [][]float32) (kl float64) {
		var e, worst float64
		top := 0
		for i := range got {
			e += rms(got[i], want[i])
			k := klDiv(want[i], got[i])
			kl, worst = kl+k, math.Max(worst, k)
			if argmaxF32(got[i]) == argmaxF32(want[i]) {
				top++
			}
		}
		n := float64(len(got))
		t.Logf("%s: logits off by %.4f rms, KL %.5f (largest %.4f), same top token %d of %d", name, e/n, kl/n, worst, top, len(got))
		return kl / n
	}
	m.noStep = true
	sep := report("separate ops", run(m))
	m.noStep = false
	fused := report("fused step", run(m))
	if fused > 1.25*sep+1e-4 {
		t.Errorf("KL %.5f, the separate ops' %.5f", fused, sep)
	}
	m.stepInt8, m.stepChecked = true, false
	report("fused step, int8 projections", run(m))
}

// klDiv is KL(p || q) of the softmaxes of two rows of logits.
func klDiv(p, q []float32) float64 {
	lse := func(x []float32) float64 {
		m, s := math.Inf(-1), 0.0
		for _, v := range x {
			m = math.Max(m, float64(v))
		}
		for _, v := range x {
			s += math.Exp(float64(v) - m)
		}
		return m + math.Log(s)
	}
	lp, lq, kl := lse(p), lse(q), 0.0
	for i := range p {
		a := float64(p[i]) - lp
		kl += math.Exp(a) * (a - float64(q[i]) + lq)
	}
	return kl
}

// TestQwenDraftProfile times the parts of a speculative round on real weights
// (LIGHT_STEP_MODEL).
func TestQwenDraftProfile(t *testing.T) {
	dir := os.Getenv("LIGHT_STEP_MODEL")
	if dir == "" {
		t.Skip("LIGHT_STEP_MODEL not set")
	}
	dev, err := device.CUDA(0)
	if err != nil {
		t.Fatal(err)
	}
	m, err := LoadQwen35FromHF(dir, dev, dtype.BF16)
	if err != nil {
		t.Fatal(err)
	}
	if err := m.LoadMTP(dir); err != nil {
		t.Fatal(err)
	}
	ids := make([]int64, 300)
	for i := range ids {
		ids[i] = int64(1000 + i*37%5000)
	}
	cache, dr := NewKVCache(m.NumLayers()), NewKVCache(1)
	cache.MinCapacity, dr.MinCapacity = 16384, 16384
	var hidden *tensor.Tensor
	m.onHidden = func(h *tensor.Tensor) { hidden = h }
	if _, err := Prefill(m, ids, cache, dev); err != nil {
		t.Fatal(err)
	}
	m.onHidden = nil
	part, err := narrowContig(hidden, 1, 0, 200)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := m.mtpForward(part, ids[1:201], dr); err != nil {
		t.Fatal(err)
	}
	ver := &specVerifier{m: m, cache: cache, dev: dev, graphs: map[int]*specGraph{}, ran: map[int]bool{}}
	defer ver.close()
	step := &mtpStepper{m: m, cache: dr, graphs: map[int]*mtpGraph{}}
	defer step.close()
	var at [5]time.Duration
	names := []string{"draft", "verify queued", "verify done", "commit", "hidden"}
	const warm, n = 4, 100
	for i := range warm + n {
		if i == warm {
			at = [5]time.Duration{}
		}
		if hidden, err = narrowContig(hidden, 1, 0, 2); err != nil {
			t.Fatal(err)
		}
		t0 := time.Now()
		lap := func(k int) { now := time.Now(); at[k] += now.Sub(t0); t0 = now }
		if _, _, err := step.run(hidden, ids[:2]); err != nil {
			t.Fatal(err)
		}
		lap(0)
		h, logits, pass, _, err := ver.run(ids[:2])
		if err != nil {
			t.Fatal(err)
		}
		lap(1)
		if _, err := specAccept(logits, pass, ids[1:2], nil); err != nil {
			t.Fatal(err)
		}
		lap(2)
		if err := m.specCommit(pass, 2, cache); err != nil {
			t.Fatal(err)
		}
		_ = cudart.DeviceSynchronize()
		lap(3)
		hidden = h
		lap(4)
	}
	for k, d := range at {
		t.Logf("%-14s %.3f ms", names[k], d.Seconds()*1e3/n)
	}
	t.Logf("draft graphs %d, eager %v", len(step.graphs), step.eager)
	x, _ := tensor.New(ids[:2], []int{1, 2}, dev)
	pos, _ := positions(dr.Len, 2, dev)
	h32, err := ops.Cast(hidden, dtype.F32)
	if err != nil {
		t.Fatal(err)
	}
	cudart.StartGPUTrace()
	_, _, err = m.mtpStep(h32, x, pos, dr)
	tr, terr := cudart.StopGPUTrace()
	if err != nil || terr != nil {
		t.Fatal(err, terr)
	}
	t.Logf("kernels of a draft\n%s", cudart.GPUTraceTop(tr, 30))
}
