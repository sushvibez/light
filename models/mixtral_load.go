package models

import (
	"regexp"

	"github.com/sushvibez/light/tensor"
)

// Mixtral (model_type "mixtral") is the Llama / Mistral decoder with a
// routed MoE FFN in every layer; LoadCausalLMFromHF loads it with
// loadLlama3. fetchQwenConfig sets its routing (MixtralTopKRouter in
// transformers: softmax over all experts in F32, top-k, renormalised; the
// router linear runs at the activation dtype like nn.SparseMoE's default;
// router_jitter_noise applies in training only) and the expert width
// (intermediate_size).

// mixtralMoEKey matches a tensor of Mixtral's Hub layout:
// block_sparse_moe.gate (the router) and block_sparse_moe.experts.{e}.w1 /
// w2 / w3 (gate / down / up), with any suffix (.weight, or GPTQ / AWQ's
// .qweight, .qzeros, .scales, .g_idx).
var mixtralMoEKey = regexp.MustCompile(`^(.*\.)block_sparse_moe\.(gate\.|experts\.(\d+)\.(w[123])\.)(.*)$`)

var mixtralExpertProj = map[string]string{"w1": "gate_proj", "w2": "down_proj", "w3": "up_proj"}

// renameMixtralMoE rewrites Mixtral's Hub tensor names into the
// mlp.gate / mlp.experts.{e}.{gate,up,down}_proj names the Llama loaders
// read (transformers' own conversion does the same renaming before fusing
// the experts). Checkpoints already in the mlp.* layout (transformers 5's
// fused experts.gate_up_proj) are left as they are.
func renameMixtralMoE(hf map[string]*tensor.Tensor) {
	for k, t := range hf {
		m := mixtralMoEKey.FindStringSubmatch(k)
		if m == nil {
			continue
		}
		name := m[1] + "mlp.gate." + m[5]
		if m[3] != "" {
			name = m[1] + "mlp.experts." + m[3] + "." + mixtralExpertProj[m[4]] + "." + m[5]
		}
		delete(hf, k)
		hf[name] = t
	}
}
