package models

import (
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// TestMixtralMatchesTransformers checks model_type mixtral against
// transformers' MixtralForCausalLM (scripts/verify/ref_mixtral_tiny.py): the
// Hub layout (block_sparse_moe.gate, experts.{e}.w1 / w2 / w3) through
// LoadChatModelFromHF, and the same weights as a llama.cpp GGUF (arch llama,
// stacked experts), both routed as MixtralTopKRouter routes (softmax in F32,
// top-2, renormalised). Prompt logits within 1e-4 and greedy tokens through
// the KV cache, CPU and WebGPU.
func TestMixtralMatchesTransformers(t *testing.T) {
	const dir = "testdata/mixtral-tiny"
	moe := func(t *testing.T, m CausalLM) {
		l, ok := m.(*Llama)
		if !ok {
			t.Fatalf("loaded %T", m)
		}
		for i, b := range l.Blocks {
			if b.MoE == nil || b.MoE.TopK != 2 || !b.MoE.NormTopK || b.MoE.Router != nil {
				t.Fatalf("layer %d: not a renormalised top-2 MoE (%+v)", i, b.MoE)
			}
		}
	}
	t.Run("hf", func(t *testing.T) {
		checkLMRef(t, dir, 1e-4, func(dev device.Device) (CausalLM, error) {
			m, err := LoadChatModelFromHF(dir, dev, dtype.F32)
			if err == nil {
				moe(t, m)
			}
			return m, err
		})
	})
	t.Run("gguf", func(t *testing.T) {
		checkLMRef(t, dir, 1e-4, func(dev device.Device) (CausalLM, error) {
			m, err := LoadChatModelGGUF(dir+"/model.gguf", dev)
			if err == nil {
				moe(t, m)
			}
			return m, err
		})
	})
}

// TestMixtralRealLayers compares a real Mixtral checkpoint layer by layer
// with scripts/verify/ref_mixtral_real_layers.py's output (LIGHT_MIXTRAL_REF
// = its out_dir, LIGHT_MIXTRAL_REPO = the repo or a local copy;
// LIGHT_MIXTRAL_DEVICE=cuda for the GPU): every hidden state, relative to
// the layer's largest value, and the last position's argmax. It logs each
// layer so the first one that drifts is named.
func TestMixtralRealLayers(t *testing.T) {
	dir, repo := os.Getenv("LIGHT_MIXTRAL_REF"), os.Getenv("LIGHT_MIXTRAL_REPO")
	if dir == "" || repo == "" {
		t.Skip("LIGHT_MIXTRAL_REF / LIGHT_MIXTRAL_REPO not set (scripts/verify/ref_mixtral_real_layers.py)")
	}
	ref, _, err := safetensors.LoadFiles([]string{filepath.Join(dir, "ref.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	dev := device.CPU()
	if os.Getenv("LIGHT_MIXTRAL_DEVICE") == "cuda" {
		if dev, err = device.CUDA(0); err != nil {
			t.Skip("no CUDA device")
		}
	}
	m, err := LoadCausalLMFromHF(repo, dev, dtype.F32)
	if err != nil {
		t.Fatal(err)
	}
	ids := tensor.MustSlice[int64](ref["ids"])
	x, err := tensor.New(ids, []int{1, len(ids)}, dev)
	if err != nil {
		t.Fatal(err)
	}
	hid := ref["hidden"] // (n+1, T, H)
	n := hid.Dim(0) - 1
	layers := make([]int, n+1)
	for i := range layers {
		layers[i] = i
	}
	got, err := m.HiddenStates(x, layers, 0)
	if err != nil {
		t.Fatal(err)
	}
	want := tensor.MustSlice[float32](hid)
	per := hid.Dim(1) * hid.Dim(2)
	for k := range layers {
		g, err := kHost(got[k])
		if err != nil {
			t.Fatal(err)
		}
		w := want[k*per : (k+1)*per]
		md := 0.0
		for i := range w {
			md = math.Max(md, math.Abs(float64(g[i]-w[i])))
		}
		rel := md / math.Max(maxAbs(w), 1e-30)
		t.Logf("hidden %2d: max diff %.3g (relative %.3g)", k, md, rel)
		if rel > 1e-4 || math.IsNaN(rel) {
			t.Errorf("hidden state %d differs: max diff %.3g, relative %.3g", k, md, rel)
		}
	}
	logits, err := m.ForwardWithCache(x, nil)
	if err != nil {
		t.Fatal(err)
	}
	lg, err := kHost(logits)
	if err != nil {
		t.Fatal(err)
	}
	V := m.VocabSize()
	wl := tensor.MustSlice[float32](ref["logits"])
	if a, b := top5(lg[len(lg)-V:])[0], top5(wl[len(wl)-V:])[0]; a != b {
		t.Errorf("last position argmax %d, transformers %d", a, b)
	}
}

// renameMixtralMoE maps every tensor of the Hub layout, quantized suffixes
// included, and leaves other names alone.
func TestRenameMixtralMoE(t *testing.T) {
	x, err := tensor.Zeros(dtype.F32, []int{1}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	in := []string{
		"model.layers.0.block_sparse_moe.gate.weight",
		"model.layers.0.block_sparse_moe.experts.7.w1.weight",
		"model.layers.3.block_sparse_moe.experts.0.w2.qweight",
		"model.layers.3.block_sparse_moe.experts.12.w3.scales",
		"model.layers.0.self_attn.q_proj.weight",
		"model.layers.1.mlp.experts.gate_up_proj",
	}
	want := []string{
		"model.layers.0.mlp.gate.weight",
		"model.layers.0.mlp.experts.7.gate_proj.weight",
		"model.layers.3.mlp.experts.0.down_proj.qweight",
		"model.layers.3.mlp.experts.12.up_proj.scales",
		"model.layers.0.self_attn.q_proj.weight",
		"model.layers.1.mlp.experts.gate_up_proj",
	}
	hf := map[string]*tensor.Tensor{}
	for _, k := range in {
		hf[k] = x
	}
	renameMixtralMoE(hf)
	if len(hf) != len(want) {
		t.Fatalf("%d tensors after renaming, want %d: %v", len(hf), len(want), hf)
	}
	for _, k := range want {
		if hf[k] == nil {
			t.Errorf("missing %s", k)
		}
	}
}
