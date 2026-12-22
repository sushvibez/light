package models

import (
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/cudart"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// TestDecodeStepProfile counts the driver calls behind one decode step of a
// small model on CUDA and times the steady-state step. It is the yardstick
// for the per-token overhead work (ROADMAP: CUDA graphs / per-token
// overhead). Run with -cpuprofile to see where the host time goes.
//
//	LIGHT_HEAVY_TESTS=1 go test ./models -run TestDecodeStepProfile -v
func TestDecodeStepProfile(t *testing.T) {
	if os.Getenv("LIGHT_HEAVY_TESTS") == "" {
		t.Skip("set LIGHT_HEAVY_TESTS=1")
	}
	if !device.CUDAAvailable() {
		t.Skip("no CUDA")
	}
	dev, err := device.CUDA(0)
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		repo string
		load func(string, device.Device, dtype.DType) (CausalLM, error)
	}{
		{"meta-llama/Llama-3.2-1B-Instruct", func(r string, d device.Device, dt dtype.DType) (CausalLM, error) { return LoadCausalLMFromHF(r, d, dt) }},
		{"Qwen/Qwen3.5-0.8B", func(r string, d device.Device, dt dtype.DType) (CausalLM, error) { return LoadQwen35FromHF(r, d, dt) }},
		{"gguf:llama-3.2-1b-instruct-q4_k_m.gguf", func(r string, d device.Device, dt dtype.DType) (CausalLM, error) {
			return LoadLlamaGGUF(filepath.Join(ggufSearchDir(), strings.TrimPrefix(r, "gguf:")), d)
		}},
	} {
		if f := os.Getenv("LIGHT_PROFILE_MODEL"); f != "" && !strings.Contains(tc.repo, f) {
			continue
		}
		if strings.HasPrefix(tc.repo, "gguf:") {
			if _, err := os.Stat(filepath.Join(ggufSearchDir(), strings.TrimPrefix(tc.repo, "gguf:"))); err != nil {
				t.Logf("%s not on disk, skipped", tc.repo)
				continue
			}
		} else if !hfCached(tc.repo) {
			t.Logf("%s not cached, skipped", tc.repo)
			continue
		}
		releaseModelMemory(t)
		m, err := tc.load(tc.repo, dev, dtype.BF16)
		if err != nil {
			t.Fatal(err)
		}
		cache := NewKVCache(m.NumLayers())
		ids := make([]int64, 16)
		for i := range ids {
			ids[i] = int64(1000 + 7*i)
		}
		row := lastLogits(t, m, ids, cache, dev)
		next := int64(argmaxRow(row))
		for i := 0; i < 8; i++ { // warm up: pool, JIT, cache growth
			row = lastLogits(t, m, []int64{next}, cache, dev)
			next = int64(argmaxRow(row))
			runtime.GC()
		}
		const steps = 32
		before := cudart.ReadCounters()
		var issue, drain, read, gc time.Duration
		t0 := time.Now()
		for i := 0; i < steps; i++ {
			// Phases of one engine step: issue the forward (async launches),
			// wait for the GPU, read the logits back, collect the step's garbage.
			t1 := time.Now()
			x, err := tensor.New([]int64{next}, []int{1, 1}, dev)
			if err != nil {
				t.Fatal(err)
			}
			logits, err := m.ForwardWithCache(x, cache)
			if err != nil {
				t.Fatal(err)
			}
			t2 := time.Now()
			if err := cudart.DeviceSynchronize(); err != nil {
				t.Fatal(err)
			}
			t3 := time.Now()
			cpu, _ := logits.To(device.CPU())
			row = tensor.MustSlice[float32](cpu)
			next = int64(argmaxRow(row))
			t4 := time.Now()
			runtime.GC() // as engine.Generate does: returns the step's device buffers to the pool
			t5 := time.Now()
			issue += t2.Sub(t1)
			drain += t3.Sub(t2)
			read += t4.Sub(t3)
			gc += t5.Sub(t4)
		}
		el := time.Since(t0)
		c := cudart.ReadCounters().Sub(before)
		// Attribution in a separate pass: tracing walks the stack per call.
		cudart.StartTrace()
		for i := 0; i < 4; i++ {
			row = lastLogits(t, m, []int64{next}, cache, dev)
			next = int64(argmaxRow(row))
			runtime.GC()
		}
		trace := cudart.StopTrace()
		for k, v := range trace {
			trace[k] = v / 4
		}
		L := uint64(m.NumLayers())
		ms := func(d time.Duration) float64 { return float64(d.Microseconds()) / 1000 / steps }
		t.Logf("%s BF16: %d layers, %.2f ms/step (%.1f tok/s): issue %.2f + GPU drain %.2f + logits read %.2f + GC %.2f ms",
			tc.repo, L, ms(time.Duration(el)), float64(steps)/el.Seconds(), ms(issue), ms(drain), ms(read), ms(gc))
		t.Logf("  per step: launches %d (%d/layer) gemms %d mallocs %d frees %d HtoD %d DtoH %d DtoD %d (same-dtype casts %d) memsets %d syncs %d",
			c.Launches/steps, c.Launches/steps/L, c.Gemms/steps, c.Mallocs/steps, c.Frees/steps, c.HtoD/steps, c.DtoH/steps, c.DtoD/steps, c.CastCopies/steps, c.Memsets/steps, c.Syncs/steps)
		if os.Getenv("LIGHT_PROFILE_TRACE") != "" {
			t.Logf("  driver calls per step:%s", cudart.TraceTop(trace, 64))
		}
		// The same step as a captured graph: one upload and one launch per
		// token, the argmax and its read-back as in the engine.
		if os.Getenv("LIGHT_PROFILE_GPU") != "" {
			// Event pairs around every launch over 4 eager steps (the GPU
			// is the bottleneck in eager mode too, so a span is its
			// kernel's time, not a gap). Captured events cannot be timed.
			cudart.StartGPUTrace()
			for i := 0; i < 4; i++ {
				row = lastLogits(t, m, []int64{next}, cache, dev)
				next = int64(argmaxRow(row))
			}
			gt, err := cudart.StopGPUTrace()
			if err != nil {
				t.Fatal(err)
			}
			for k, v := range gt {
				gt[k] = cudart.GPUTime{Count: v.Count / 4, Micros: v.Micros / 4}
			}
			t.Logf("  GPU time per step:%s", cudart.GPUTraceTop(gt, 40))
		}
		g, err := NewDecodeGraph(m, cache, dev, cache.Len+steps+8)
		if err != nil {
			t.Logf("  graph: %v", err)
		} else {
			for i := 0; i < 4; i++ {
				logits, err := g.Step(next)
				if err != nil {
					t.Fatal(err)
				}
				next = int64(argmaxDevice(t, logits))
			}
			before := cudart.ReadCounters()
			t0 := time.Now()
			for i := 0; i < steps; i++ {
				logits, err := g.Step(next)
				if err != nil {
					t.Fatal(err)
				}
				next = int64(argmaxDevice(t, logits))
			}
			el := time.Since(t0)
			c := cudart.ReadCounters().Sub(before)
			t.Logf("  graph (%d nodes): %.2f ms/step (%.1f tok/s); per step launches %d graph launches %d HtoD %d DtoH %d mallocs %d",
				g.Nodes(), ms(time.Duration(el)), float64(steps)/el.Seconds(), c.Launches/steps, c.GraphLaunches/steps, c.HtoD/steps, c.DtoH/steps, c.Mallocs/steps)
			_ = cudart.DeviceSynchronize()
			g.Close()
		}
		cache.Reset()
	}
}

// argmaxDevice is the engine's greedy sampler: argmax on the device, one
// index read back.
func argmaxDevice(t *testing.T, logits *tensor.Tensor) int {
	t.Helper()
	am, err := ops.Argmax(logits, -1, false)
	if err != nil {
		t.Fatal(err)
	}
	cpu, err := am.To(device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	return int(tensor.MustSlice[int64](cpu)[0])
}

// hfCached reports whether repo has a config.json in the local HF cache.
func hfCached(repo string) bool {
	home, _ := os.UserHomeDir()
	m, _ := filepath.Glob(filepath.Join(home, ".cache/huggingface/hub/models--"+strings.ReplaceAll(repo, "/", "--")+"/snapshots/*/config.json"))
	return len(m) > 0
}
