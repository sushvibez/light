"""Reference config for Light's Mistral 5 (NemoChonk) params.json parser.

Usage: python ref_mistral5_config.py <fork checkout> <params.json> <index.json> <out dir>

<fork checkout> holds the Mistral 5 vLLM fork's (github.com/mistral/Mistral5-NemoChonk-Preview)
vllm/transformers_utils/configs/mistral.py and vllm/models/mistral/common/layer_pattern.py.
They are loaded on the CPU with stand-ins for vllm.logger and the package
imports (the rest of vLLM needs CUDA), and run as vLLM runs them on the release's
params.json: adapt_config_dict, then get_ml5_layer_specs and
get_mistral_large_5_mtp_config. Writes into <out dir>:
  params.json      the release's params.json
  config_ref.json  the adapted text, vision, MTP and quantization configs and
                   the per-block specs
  names.json       the consolidated checkpoint's tensor names (from the
                   safetensors index) with expert numbers folded to "N", and
                   the expert count per layer
"""

import importlib.util
import json
import logging
import os
import re
import shutil
import sys
import types


def load_fork(root: str):
    vllm = types.ModuleType("vllm")
    vllm.__path__ = []
    logger_mod = types.ModuleType("vllm.logger")

    class _Logger(logging.Logger):
        def warning_once(self, *a, **k):
            self.warning(*a)

        def info_once(self, *a, **k):
            self.info(*a)

    def init_logger(name):
        return _Logger(name)

    logger_mod.init_logger = init_logger
    sys.modules["vllm"] = vllm
    sys.modules["vllm.logger"] = logger_mod
    for pkg in ("vllm.models", "vllm.models.mistral", "vllm.models.mistral.common"):
        m = types.ModuleType(pkg)
        m.__path__ = []
        sys.modules[pkg] = m

    def load(name, rel):
        spec = importlib.util.spec_from_file_location(name, os.path.join(root, rel))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod

    layer_pattern = load("vllm.models.mistral.common.layer_pattern", "vllm/models/mistral/common/layer_pattern.py")
    configs = load("fork_mistral_configs", "vllm/transformers_utils/configs/mistral.py")
    return configs, layer_pattern


def main() -> None:
    root, params_path, index_path, out = sys.argv[1:5]
    os.makedirs(out, exist_ok=True)
    configs, layer_pattern = load_fork(root)
    with open(params_path, encoding="utf-8") as f:
        params = json.load(f)
    cfg = configs.adapt_config_dict(json.loads(json.dumps(params)), {})
    text = cfg.text_config
    specs = layer_pattern.get_ml5_layer_specs(text)
    mtp = configs.get_mistral_large_5_mtp_config(text)

    def pick(c, keys):
        return {k: getattr(c, k) for k in keys if hasattr(c, k)}

    text_keys = [
        "hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "head_dim",
        "intermediate_size", "vocab_size", "rms_norm_eps", "tie_word_embeddings", "max_position_embeddings",
        "hidden_act", "activation_tanh_clamp_scale", "layer_types", "ffn_layer_types", "first_k_dense_replace",
        "linear_attention_type", "linear_num_key_heads", "linear_num_value_heads", "linear_key_head_dim",
        "linear_value_head_dim", "linear_conv_kernel_dim", "linear_num_householder", "linear_decay_lower_bound",
        "num_residual_streams", "wide_residual_max_forget", "n_routed_experts", "num_experts_per_tok",
        "moe_intermediate_size", "moe_latent_size", "n_shared_experts", "routed_scaling_factor", "n_group",
        "topk_group", "use_load_balancing_bias", "router_bias_space", "scoring_func", "norm_topk_prob",
        "index_topk", "index_n_heads", "index_head_dim", "indexer_norm_eps", "dsa_fp8_indexer",
        "dsa_fp8_kv_cache", "index_topk_pattern", "head_dtype", "nope", "rope_theta", "model_type",
    ]
    ref = {
        "architectures": cfg.architectures,
        "text": pick(text, text_keys),
        "vision": cfg.vision_config.to_dict(),
        "quantization_config": getattr(cfg, "quantization_config", None),
        "head_dtype": getattr(cfg, "head_dtype", None),
        "mtp": pick(mtp, ["num_hidden_layers", "mtp_depth", "layer_types", "ffn_layer_types", "num_residual_streams",
                          "latent_moe_shortcut", "mtp_norm_strategy", "index_topk", "index_topk_pattern",
                          "dsa_fp8_kv_cache"]),
        "blocks": [
            {"mixer": s.mixer_type, "ffn": s.ffn_type, "sparse": s.use_sparse, "indexer": s.has_indexer} for s in specs
        ],
    }
    for k in ("transformers_version", "_name_or_path"):
        ref["vision"].pop(k, None)
    with open(os.path.join(out, "config_ref.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(ref, f, indent=1, default=str)
    shutil.copyfile(params_path, os.path.join(out, "params.json"))

    with open(index_path, encoding="utf-8") as f:
        names = list(json.load(f)["weight_map"])
    folded = set()
    experts: dict[str, int] = {}
    for n in names:
        m = re.match(r"(.*)\.experts\.(\d+)\.(.*)", n)
        if m:
            folded.add(f"{m.group(1)}.experts.N.{m.group(3)}")
            experts[m.group(1)] = max(experts.get(m.group(1), 0), int(m.group(2)) + 1)
        else:
            folded.add(n)
    with open(os.path.join(out, "names.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump({"count": len(names), "names": sorted(folded), "experts": experts}, f, indent=0)


if __name__ == "__main__":
    main()
