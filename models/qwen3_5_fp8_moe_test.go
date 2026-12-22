package models

import (
	"encoding/json"
	"github.com/sushvibez/light/internal/testfix"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/testtmp"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// writeQwen35FP8MoE writes a tiny fine-grained FP8 Qwen3.5-MoE checkpoint
// into dir, built from the dense FP8 fixture: each layer's MLP becomes the
// shared expert, beside a router, a shared-expert gate and four routed
// experts (32 wide) whose F8E4M3 codes carry per-16×16-block
// weight_scale_inv, as in Qwen/Qwen3.5-35B-A3B-FP8. With widened set the
// routed experts are written as the F32 values those codes and scales
// stand for (no scale), the reference the FP8 path must reproduce.
func writeQwen35FP8MoE(t *testing.T, dir string, widened bool) {
	t.Helper()
	const E, I, blk = 4, 32, 16
	raw, err := os.ReadFile(filepath.Join(qwen35TinyFP8Dir, "config.json"))
	if err != nil {
		t.Fatal(err)
	}
	var cfg map[string]any
	if err := json.Unmarshal(raw, &cfg); err != nil {
		t.Fatal(err)
	}
	cfg["num_experts"], cfg["num_experts_per_tok"] = E, 2
	cfg["moe_intermediate_size"], cfg["shared_expert_intermediate_size"] = I, cfg["intermediate_size"]
	out, _ := json.Marshal(cfg)
	if err := os.WriteFile(filepath.Join(dir, "config.json"), out, 0o644); err != nil {
		t.Fatal(err)
	}
	f, err := os.Open(filepath.Join(qwen35TinyFP8Dir, "model.safetensors"))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	src, _, err := safetensors.Load(f, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	H := int(cfg["hidden_size"].(float64))
	L := int(cfg["num_hidden_layers"].(float64))
	ts := map[string]*tensor.Tensor{}
	for n, v := range src {
		if i := strings.Index(n, ".mlp."); i >= 0 {
			n = n[:i] + ".mlp.shared_expert." + n[i+len(".mlp."):]
		}
		ts[n] = v
	}
	rng := rand.New(rand.NewPCG(35, 8))
	f32 := func(rows, cols int, a float32) *tensor.Tensor {
		v := make([]float32, rows*cols)
		for i := range v {
			v[i] = (rng.Float32()*2 - 1) * a
		}
		return mustT(v, []int{rows, cols}, device.CPU())
	}
	// fp8 returns block-scaled codes for a random (rows, cols) matrix and
	// the F32 matrix they stand for.
	fp8 := func(rows, cols int) (codes, scale, value *tensor.Tensor) {
		w := tensor.MustSlice[float32](f32(rows, cols, 0.25))
		gr, gc := rows/blk, cols/blk
		sc := make([]float32, gr*gc)
		cb := make([]byte, rows*cols)
		val := make([]float32, rows*cols)
		for bi := range gr {
			for bj := range gc {
				var amax float32
				for r := bi * blk; r < (bi+1)*blk; r++ {
					for c := bj * blk; c < (bj+1)*blk; c++ {
						amax = max(amax, float32(math.Abs(float64(w[r*cols+c]))))
					}
				}
				s := amax / 448 * (0.5 + rng.Float32()) // some codes saturate, as in real checkpoints
				sc[bi*gc+bj] = s
				for r := bi * blk; r < (bi+1)*blk; r++ {
					for c := bj * blk; c < (bj+1)*blk; c++ {
						q := dtype.F8FromF32(w[r*cols+c] / s)
						cb[r*cols+c] = byte(q)
						val[r*cols+c] = q.ToF32() * s
					}
				}
			}
		}
		codes, err := tensor.FromBytes(cb, dtype.F8E4M3, []int{rows, cols}, device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		return codes, mustT(sc, []int{gr, gc}, device.CPU()), mustT(val, []int{rows, cols}, device.CPU())
	}
	for l := range L {
		p := "model.layers." + strconv.Itoa(l) + ".mlp."
		ts[p+"gate.weight"] = f32(E, H, 0.5)
		ts[p+"shared_expert_gate.weight"] = f32(1, H, 0.2)
		for e := range E {
			pe := p + "experts." + strconv.Itoa(e) + "."
			for _, m := range []struct {
				name       string
				rows, cols int
			}{{"gate_proj", I, H}, {"up_proj", I, H}, {"down_proj", H, I}} {
				codes, scale, value := fp8(m.rows, m.cols)
				if widened {
					ts[pe+m.name+".weight"] = value
				} else {
					ts[pe+m.name+".weight"], ts[pe+m.name+".weight_scale_inv"] = codes, scale
				}
			}
		}
	}
	w, err := os.Create(filepath.Join(dir, "model.safetensors"))
	if err != nil {
		t.Fatal(err)
	}
	if err := safetensors.Write(w, ts, nil); err != nil {
		t.Fatal(err)
	}
	if err := w.Close(); err != nil {
		t.Fatal(err)
	}
}

// TestQwen35FP8MoEMatchesWidened: block-scaled FP8 routed experts stay FP8
// (resident: SparseMoE.GateUpF8; streamed: an FP8 ExpertStream) and give the
// logits of the same experts widened to F32 at load, over a prefill and
// greedy decode steps.
func TestQwen35FP8MoEMatchesWidened(t *testing.T) {
	testfix.Need(t)
	fp8Dir, refDir := testtmp.Dir(t), testtmp.Dir(t)
	writeQwen35FP8MoE(t, fp8Dir, false)
	writeQwen35FP8MoE(t, refDir, true)
	devs := []device.Device{device.CPU()} // WebGPU has no top-k routing kernel (MoE layers cannot run there)
	if device.CUDAAvailable() {
		if g, err := device.CUDA(0); err == nil {
			devs = append(devs, g)
		}
	}
	ids := qwen35TinyIDs()
	run := func(t *testing.T, dir string, dev device.Device, check func(*Qwen35)) [][]float32 {
		m, err := LoadQwen35FromHF(dir, dev, dtype.F32)
		if err != nil {
			t.Fatal(err)
		}
		if check != nil {
			check(m)
		}
		cache := NewKVCache(m.NumLayers())
		rows := [][]float32{slices.Clone(lastLogits(t, m, ids, cache, dev))}
		for range 4 {
			next := int64(top5(rows[len(rows)-1])[0])
			rows = append(rows, slices.Clone(lastLogits(t, m, []int64{next}, cache, dev)))
		}
		return rows
	}
	for _, dev := range devs {
		for _, slots := range []string{"", "2"} {
			name := dev.String()
			if slots != "" {
				name += "/streamed"
			}
			t.Run(name, func(t *testing.T) {
				t.Setenv("LIGHT_EXPERT_SLOTS", slots)
				want := run(t, refDir, dev, nil)
				got := run(t, fp8Dir, dev, func(m *Qwen35) {
					for i, b := range m.Blocks {
						if slots == "" && (b.MoE.GateUpF8 == nil || b.MoE.GateUp != nil || b.MoE.GateUpF8[0].W.DType() != dtype.F8E4M3) {
							t.Fatalf("layer %d: experts not kept FP8", i)
						}
						if slots != "" && (b.MoE.Stream == nil || !b.MoE.Stream.F8()) {
							t.Fatalf("layer %d: no FP8 expert stream", i)
						}
					}
				})
				var worst, scale float64
				for s := range want {
					if !slices.Equal(top5(got[s]), top5(want[s])) {
						t.Errorf("step %d: top-5 %v, widened %v", s, top5(got[s]), top5(want[s]))
					}
					for i, v := range want[s] {
						worst = max(worst, math.Abs(float64(got[s][i]-v)))
						scale = max(scale, math.Abs(float64(v)))
					}
				}
				t.Logf("max |Δ| %.3g (max |logit| %.3g) over %d steps", worst, scale, len(want))
				if worst > 1e-4*max(1, scale) {
					t.Errorf("max |Δ| %.3g vs the widened experts", worst)
				}
			})
		}
	}
}

func mustT(v []float32, dims []int, dev device.Device) *tensor.Tensor {
	t, err := tensor.New(v, dims, dev)
	if err != nil {
		panic(err)
	}
	return t
}
