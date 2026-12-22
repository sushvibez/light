package models

import (
	"errors"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/cudart"
	"github.com/sushvibez/light/tensor"
)

// faultLlama is a small random F32 Llama whose sizes no other test uses,
// so the decode step's shapes reach the process-wide CUDA caches (the
// strided-kernel meta slots) for the first time inside the capture, as
// they do in a real run.
func faultLlama(t *testing.T, dev device.Device) *Llama {
	t.Helper()
	m, err := NewLlama(LlamaConfig{VocabSize: 97, HiddenSize: 160, IntermediateSize: 224, NumLayers: 2, NumHeads: 5, NumKVHeads: 1,
		HeadDim: 32, MaxPosition: 512, RopeBase: 10000, RmsEps: 1e-6, WeightDType: dtype.F32}, dev)
	if err != nil {
		t.Fatal(err)
	}
	randomWeights(t, m.Parameters())
	return m
}

func faultPrompt() []int64 {
	p := make([]int64, 23)
	for i := range p {
		p[i] = int64((13*i + 5) % 97)
	}
	return p
}

// greedyEager decodes steps tokens eagerly from a prefilled cache whose
// last logits are first, and returns the tokens fed and the logits of each
// step.
func greedyEager(t *testing.T, m CausalLM, c *KVCache, dev device.Device, first []float32, steps int) ([]int64, [][]float32) {
	t.Helper()
	next := argmaxRow(first)
	var toks []int64
	var rows [][]float32
	for range steps {
		toks = append(toks, next)
		row := lastLogits(t, m, []int64{next}, c, dev)
		rows = append(rows, row)
		next = argmaxRow(row)
	}
	return toks, rows
}

func prefillRow(t *testing.T, m CausalLM, prompt []int64, c *KVCache, dev device.Device) []float32 {
	t.Helper()
	row, err := Prefill(m, prompt, c, dev)
	if err != nil {
		t.Fatal(err)
	}
	if row, err = row.To(device.CPU()); err != nil {
		t.Fatal(err)
	}
	return tensor.MustSlice[float32](row)
}

// A decode-graph capture that fails (out of memory in cudaGraphInstantiate
// for Jais 3 7B on a 24 GB L4) must leave eager decoding exactly as if no
// capture had been tried: same tokens and logits as LIGHT_CUDA_GRAPHS=0,
// the legacy stream back in place, the cache at the prompt's length. The
// failure used to leave the meta slots the step created during the capture
// unwritten, and every strided copy of the eager steps after it read
// zeroed dims ("imposes imposes ..." from the second token).
func TestDecodeGraphFailedCaptureCUDA(t *testing.T) {
	if !device.CUDAAvailable() {
		t.Skip("no CUDA")
	}
	dev, err := device.CUDA(0)
	if err != nil {
		t.Fatal(err)
	}
	m := faultLlama(t, dev)
	prompt := faultPrompt()
	const steps = 16
	streamBefore := cudart.Stream()

	// The failed capture comes first, before any eager decode step.
	c := NewKVCache(m.NumLayers())
	c.MinCapacity = len(prompt) + steps
	first := prefillRow(t, m, prompt, c, dev)
	captureFault = func() error { return errors.New("injected capture failure") }
	g, gerr := NewDecodeGraph(m, c, dev, len(prompt)+steps)
	captureFault = nil
	if gerr == nil {
		g.Close()
		t.Fatal("capture succeeded despite the injected failure")
	}
	if !errors.Is(gerr, ErrNoGraph) {
		t.Fatalf("capture error %v, want ErrNoGraph", gerr)
	}
	if s := cudart.Stream(); s != streamBefore {
		t.Fatalf("stream %#x after the failed capture, want %#x", s, streamBefore)
	}
	if c.Len != len(prompt) || c.K[0].Dim(2) != len(prompt) {
		t.Fatalf("cache.Len %d, K holds %d, want %d", c.Len, c.K[0].Dim(2), len(prompt))
	}
	got, gotRows := greedyEager(t, m, c, dev, first, steps)

	// LIGHT_CUDA_GRAPHS=0: no capture tried.
	ref := NewKVCache(m.NumLayers())
	ref.MinCapacity = len(prompt) + steps
	want, wantRows := greedyEager(t, m, ref, dev, prefillRow(t, m, prompt, ref, dev), steps)
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("token %d: %d after the failed capture, %d without one (%v / %v)", i, got[i], want[i], got, want)
		}
		if d := maxAbsDiff(gotRows[i], wantRows[i]); d > 1e-5 {
			t.Fatalf("step %d: logits differ by %.3g from the run without a capture", i, d)
		}
	}

	// And independently of any state the two runs share: the last step's
	// logits are one prefill's over the prompt and the tokens fed.
	full := append(append([]int64(nil), prompt...), got...)
	whole := lastLogits(t, m, full, NewKVCache(m.NumLayers()), dev)
	if d, size := maxAbsDiff(gotRows[steps-1], whole), maxAbsDiff(whole, make([]float32, len(whole))); d > 1e-3*max(1, size) {
		t.Fatalf("last step's logits differ by %.3g (largest %.3g) from a prefill of the same tokens", d, size)
	}
	t.Logf("tokens after the failed capture: %v", got)
}

// The cache bookkeeping of a failed recording is device-independent: the
// pass runs the step's host side (Len, the key / value views, the device
// position) and recordStep must put all of it back. On the CPU the pass
// also runs its device work (the position increment, the key / value
// write past the prompt), which the rollback must make harmless too.
func TestRecordStepRollbackCPU(t *testing.T) {
	cpu := device.CPU()
	m := faultLlama(t, cpu)
	prompt := faultPrompt()
	const steps = 8

	c := NewKVCache(m.NumLayers())
	first := prefillRow(t, m, prompt, c, cpu)
	tok, err := tensor.New([]int64{argmaxRow(first)}, []int{1, 1}, cpu)
	if err != nil {
		t.Fatal(err)
	}
	injected := errors.New("injected")
	err = c.recordStep(func() error {
		if _, err := m.ForwardWithCache(tok, c); err != nil {
			return err
		}
		return injected
	})
	if !errors.Is(err, injected) {
		t.Fatalf("recordStep: %v, want the injected error", err)
	}
	if c.Len != len(prompt) || c.capturing {
		t.Fatalf("cache.Len %d (capturing %v), want %d", c.Len, c.capturing, len(prompt))
	}
	for i := range c.K {
		if c.K[i].Dim(2) != len(prompt) || c.V[i].Dim(2) != len(prompt) {
			t.Fatalf("layer %d holds %d / %d positions, want %d", i, c.K[i].Dim(2), c.V[i].Dim(2), len(prompt))
		}
	}
	got, gotRows := greedyEager(t, m, c, cpu, first, steps)

	ref := NewKVCache(m.NumLayers())
	want, wantRows := greedyEager(t, m, ref, cpu, prefillRow(t, m, prompt, ref, cpu), steps)
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("token %d: %d after the failed recording, %d without one", i, got[i], want[i])
		}
		if d := maxAbsDiff(gotRows[i], wantRows[i]); d != 0 {
			t.Fatalf("step %d: logits differ by %.3g", i, d)
		}
	}
}
