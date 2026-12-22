package models

import (
	"encoding/json"
	"github.com/sushvibez/light/internal/testfix"
	"os"
	"slices"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/tensor"
)

// Tiny RWKV v6 (Finch, a BlinkDL .pth) and v5 (Eagle, the RWKV/*-HF
// safetensors layout) against scripts/verify/ref_rwkv.py, a float64 torch
// port of RWKV-LM's x060 / x052 modules whose recurrent, chunked and
// ChatRWKV RNN forms agree to ~1e-14: 2 layers, width 128, 2 heads of 64,
// BF16 weights. Per device (CPU, WebGPU): the logits of a 14-token forward,
// a 5-token prefill then single-token steps through the states, and 8
// greedy tokens; then BF16 weight storage stays near F32.
func TestRWKVTinyMatchesReference(t *testing.T) {
	testfix.Need(t)
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	if g, err := device.CUDA(0); err == nil {
		devs = append(devs, g)
	}
	for _, c := range []struct {
		name, dir, path string
		version         int
	}{
		{"v6", testfix.Path("testdata/rwkv6-tiny"), testfix.Path("testdata/rwkv6-tiny/rwkv6-tiny.pth"), 6},
		{"v5", testfix.Path("testdata/rwkv5-tiny"), testfix.Path("testdata/rwkv5-tiny"), 5},
	} {
		raw, err := os.ReadFile(c.dir + "/ref.json")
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
		V, T := ref.Vocab, len(ref.IDs)
		load := func(dev device.Device, dt dtype.DType) CausalLM {
			t.Helper()
			if c.version == 5 { // through the model_type dispatch, as the engine loads it
				lm, err := LoadChatModelFromHF(c.path, dev, dt)
				if err != nil {
					t.Fatal(err)
				}
				return lm
			}
			m, err := LoadRWKV(c.path, dev, dt)
			if err != nil {
				t.Fatal(err)
			}
			return m
		}
		for _, dev := range devs {
			t.Run(c.name+"/"+dev.String(), func(t *testing.T) {
				lm := load(dev, dtype.F32)
				m, ok := lm.(*RWKV)
				if !ok {
					t.Fatalf("loaded %T", lm)
				}
				if g := m.Cfg; g.Version != c.version || g.Heads != 2 || g.HeadSize != 64 || g.NumLayers != 2 || g.FFN != 192 || g.VocabSize != V {
					t.Fatalf("config %+v", g)
				}
				const tol = 1e-4
				diff := func(x *tensor.Tensor, from int) float64 {
					t.Helper()
					return refRelDiff(t, x, ref.Logits[from*V:from*V+x.NumElements()])
				}
				ids, _ := tensor.New(ref.IDs, []int{1, T}, dev)
				logits, err := m.ForwardWithCache(ids, nil)
				if err != nil {
					t.Fatal(err)
				}
				d := diff(logits, 0)
				t.Logf("full forward: %.3g (relative)", d)
				if d > tol {
					t.Errorf("full forward: logits differ by %.3g (relative)", d)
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
					worst = max(worst, diff(logits, i))
				}
				t.Logf("prefill 5 + steps: %.3g (relative)", worst)
				if worst > tol {
					t.Errorf("cached logits differ by %.3g (relative)", worst)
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
		cpu := device.CPU()
		m32, m16 := load(cpu, dtype.F32), load(cpu, dtype.BF16)
		if d := maxAbsDiff(lastLogits(t, m32, ref.IDs, nil, cpu), lastLogits(t, m16, ref.IDs, nil, cpu)); d > 0.15 {
			t.Errorf("%s: BF16 vs F32 logits differ by %.3g", c.name, d)
		}
	}
}
