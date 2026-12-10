package models

import (
	"testing"

	"light/device"
	"light/dtype"
	"light/tensor"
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
