package models

import (
	"encoding/json"
	"math"
	"os"
	"slices"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/tensor"
)

// A seeded tiny Mamba-1 (scripts/verify/ref_candle_families.py mamba:
// 2 layers, d_model 48, inner 96, state 8, dt rank 6, conv 4; A_log, D and
// the conv perturbed) against transformers' float64 slow path: one 14-token
// forward, a 5-token prefill then single-token steps through the conv / SSM
// states, and 8 greedy tokens, on the CPU and WebGPU.
func TestMambaTinyMatchesTransformers(t *testing.T) {
	raw, err := os.ReadFile("testdata/mamba-tiny/ref.json")
	if err != nil {
		t.Fatal(err)
	}
	var ref struct {
		IDs    []int64   `json:"ids"`
		Vocab  int       `json:"vocab"`
		Logits []float32 `json:"logits"`
		Greedy []int64   `json:"greedy"`
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	if g, err := device.CUDA(0); err == nil {
		devs = append(devs, g)
	}
	V, T := ref.Vocab, len(ref.IDs)
	for _, dev := range devs {
		t.Run(dev.String(), func(t *testing.T) {
			lm, err := LoadChatModelFromHF("testdata/mamba-tiny", dev, dtype.F32)
			if err != nil {
				t.Fatal(err)
			}
			m, ok := lm.(*MambaLM)
			if !ok {
				t.Fatalf("loaded %T", lm)
			}
			if c := m.Cfg; c.Mixer.Inner != 96 || c.Mixer.State != 8 || c.Mixer.Rank != 6 || c.ConvKernel != 4 || !c.TieEmbed {
				t.Fatalf("config %+v", c)
			}
			diff := func(x *tensor.Tensor, from int) float64 {
				t.Helper()
				x, err := x.To(device.CPU())
				if err != nil {
					t.Fatal(err)
				}
				md := 0.0
				for i, v := range tensor.MustSlice[float32](x) {
					md = math.Max(md, math.Abs(float64(v-ref.Logits[from*V+i])))
				}
				return md
			}
			const tol = 1e-4
			ids, _ := tensor.New(ref.IDs, []int{1, T}, dev)
			logits, err := m.ForwardWithCache(ids, nil)
			if err != nil {
				t.Fatal(err)
			}
			d := diff(logits, 0)
			t.Logf("full forward: max diff %.3g", d)
			if d > tol {
				t.Errorf("full forward: logits differ by %.3g", d)
			}
			cache := NewKVCache(m.NumLayers())
			pre, _ := tensor.New(ref.IDs[:5], []int{1, 5}, dev)
			if logits, err = m.ForwardWithCache(pre, cache); err != nil {
				t.Fatal(err)
			}
			worst := diff(logits, 0)
			for i := 5; i < T; i++ {
				one, _ := tensor.New(ref.IDs[i:i+1], []int{1, 1}, dev)
				if logits, err = m.ForwardWithCache(one, cache); err != nil {
					t.Fatal(err)
				}
				worst = math.Max(worst, diff(logits, i))
			}
			t.Logf("prefill 5 + decode: max diff %.3g", worst)
			if worst > tol {
				t.Errorf("cached logits differ by %.3g", worst)
			}
			x, _ := logits.To(device.CPU())
			step := tensor.MustSlice[float32](x)
			var greedy []int64
			for len(greedy) < len(ref.Greedy) {
				next := int64(top5(step)[0])
				greedy = append(greedy, next)
				step = lastLogits(t, m, []int64{next}, cache, dev)
			}
			if !slices.Equal(greedy, ref.Greedy) {
				t.Errorf("greedy %v, want %v", greedy, ref.Greedy)
			}
		})
	}
	// BF16 linears stay within BF16 noise of F32.
	cpu := device.CPU()
	m32, err := LoadMambaFromHF("testdata/mamba-tiny", cpu, dtype.F32)
	if err != nil {
		t.Fatal(err)
	}
	m16, err := LoadMambaFromHF("testdata/mamba-tiny", cpu, dtype.BF16)
	if err != nil {
		t.Fatal(err)
	}
	if d := maxAbsDiff(lastLogits(t, m32, ref.IDs, nil, cpu), lastLogits(t, m16, ref.IDs, nil, cpu)); d > 0.15 {
		t.Errorf("BF16 vs F32 logits differ by %.3g", d)
	}
}
