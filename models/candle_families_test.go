package models

import (
	"encoding/json"
	"github.com/sushvibez/light/internal/testfix"
	"math"
	"os"
	"slices"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/tensor"
)

// Seeded tiny random checkpoints of the decoder families from Candle's list
// (scripts/verify/ref_candle_families.py, transformers 5.21, eager, the
// reference computed in float64): each family's ref.json holds the logits
// of every position of one 14-token forward and 8 greedy tokens from
// generate. On the CPU and on WebGPU (when present) the Go model must match
// the full forward, a 5-token prefill plus single-token decode steps through
// the KV cache, and the greedy tokens. Gemma 1 runs on the Gemma skeleton
// (Gemma3 with Gemma1 set, as PaliGemma 1's decoder), the others on Llama.
func TestCandleFamiliesTinyMatchTransformers(t *testing.T) {
	testfix.Need(t)
	checks := map[string]func(c LlamaConfig) bool{
		"phi": func(c LlamaConfig) bool {
			return c.LayerNorm && c.ParallelBlock && c.DenseMLP == "gelu_tanh" && c.PartialRotary == 0.5 && c.OBias && c.MLPBias && c.LMHeadBias
		},
		"starcoder2": func(c LlamaConfig) bool {
			return c.LayerNorm && c.DenseMLP == "gelu_tanh" && c.QKVBias && c.OBias && c.MLPBias && c.SlidingWindow == 4 && c.TieEmbed
		},
		"stablelm": func(c LlamaConfig) bool {
			return c.LayerNorm && c.PartialRotary == 0.25 && c.QKVBias && c.QKLayerNorm && c.QKHeadNorm && c.ParallelBlock && !c.TieEmbed
		},
		"olmo2": func(c LlamaConfig) bool { return c.NoPreNorm && c.PostNorms && c.QKNorm && c.QKNormFull },
		"smollm3": func(c LlamaConfig) bool {
			return slices.Equal(c.NoRopeLayers, []bool{false, true, false}) && c.TieEmbed
		},
		"mpt": func(c LlamaConfig) bool {
			return c.Alibi && c.LayerNorm && c.DenseMLP == "gelu" && c.ClipQKV == 1.5 && c.NumHeads == 6 && c.TieEmbed
		},
	}
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	for _, fam := range []string{"phi", "gemma", "starcoder2", "stablelm", "olmo2", "smollm3", "mpt"} {
		dir := testfix.Path("testdata/" + fam + "-tiny")
		raw, err := os.ReadFile(dir + "/ref.json")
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
		for _, dev := range devs {
			t.Run(fam+"/"+dev.String(), func(t *testing.T) {
				m, err := LoadChatModelFromHF(dir, dev, dtype.F32)
				if err != nil {
					t.Fatal(err)
				}
				if fam == "gemma" {
					g, ok := m.(*Gemma3)
					if !ok {
						t.Fatalf("gemma loads as %T, want *Gemma3", m)
					}
					if c := g.Cfg; !c.Gemma1 || !c.NoQKNorm || c.SlidingWindow != 0 || c.NumKVHeads != 1 || c.HeadDim != 24 {
						t.Fatalf("config %+v", c)
					}
				} else if l, ok := m.(*Llama); !ok || !checks[fam](l.Cfg) {
					t.Fatalf("%T, config %+v", m, m)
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
	}
}

// The BF16 path of the new switches (LayerNorm parameters at the
// activation dtype, ALiBi bias cast, per-head norm weights) stays within
// BF16 noise of F32 on the CPU.
func TestCandleFamiliesTinyBF16(t *testing.T) {
	cpu := device.CPU()
	ids := []int64{5, 17, 200, 42, 8, 199, 13, 77}
	for _, fam := range []string{"phi", "gemma", "starcoder2", "stablelm", "olmo2", "mpt"} {
		t.Run(fam, func(t *testing.T) {
			dir := testfix.Path("testdata/" + fam + "-tiny")
			m, err := LoadChatModelFromHF(dir, cpu, dtype.F32)
			if err != nil {
				t.Fatal(err)
			}
			mb, err := LoadChatModelFromHF(dir, cpu, dtype.BF16)
			if err != nil {
				t.Fatal(err)
			}
			if l, ok := mb.(*Llama); ok && l.FinalLN != nil && l.FinalLN.Gamma.DType() != dtype.BF16 {
				t.Fatalf("BF16 model has a %v LayerNorm", l.FinalLN.Gamma.DType())
			}
			full := lastLogits(t, m, ids, NewKVCache(m.NumLayers()), cpu)
			half := lastLogits(t, mb, ids, NewKVCache(mb.NumLayers()), cpu)
			d := maxAbsDiff(full, half)
			t.Logf("BF16 vs F32: %.3g", d)
			if d > 0.15 {
				t.Errorf("BF16 vs F32 logits differ by %.3g", d)
			}
		})
	}
}
