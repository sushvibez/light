"""Tiny-weight reference for Light's ACE Music looped LM.

Builds a small random Qwen3.5 text model with the release's 24 layers, in the
release's LM folder layout (config.json with text_config, model.language_model.*
weights, loop/config.json and loop/weights.safetensors), then runs it with the
ACE Music V1 Flash code's own loader (load_looped_model, depth 2, orthogonal
injection): the logits of a 7-token prompt, then three single-token steps on the
cache. Everything in float32.

Usage: python -I ref_ace_music_lm.py <ace-music-code-dir> <out-dir>
"""

import json
import os
import sys
from pathlib import Path

os.environ["ACEMUSIC_LOOP_DEPTH"] = "2"

import numpy as np
import torch
from safetensors.torch import save_file

code, out = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(code))
from acemusic.backend.pytorch.lm_transformers import cache_keyword, load_looped_model  # noqa: E402

torch.manual_seed(0)
D, V = 32, 97
layer_types = ["linear_attention" if (i + 1) % 4 else "full_attention" for i in range(24)]
text = {
    "attention_bias": False,
    "attn_output_gate": True,
    "full_attention_interval": 4,
    "head_dim": 16,
    "hidden_act": "silu",
    "hidden_size": D,
    "intermediate_size": 8,
    "layer_types": layer_types,
    "linear_conv_kernel_dim": 4,
    "linear_key_head_dim": 8,
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 2,
    "linear_value_head_dim": 8,
    "max_position_embeddings": 4096,
    "model_type": "qwen3_5_text",
    "num_attention_heads": 2,
    "num_hidden_layers": 24,
    "num_key_value_heads": 1,
    "partial_rotary_factor": 0.25,
    "rms_norm_eps": 1e-6,
    "rope_parameters": {"mrope_interleaved": True, "mrope_section": [1, 1, 0], "partial_rotary_factor": 0.25,
                        "rope_theta": 10000000, "rope_type": "default"},
    "tie_word_embeddings": True,
    "vocab_size": V,
}
config = {"architectures": ["Qwen3_5ForConditionalGeneration"], "model_type": "qwen3_5", "tie_word_embeddings": True,
          "text_config": text}

# Random weights through the stock text model, saved under the release's prefix.
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig  # noqa: E402

base = Qwen3_5ForCausalLM(Qwen3_5TextConfig(**text)).float()
with torch.no_grad():
    for name, p in base.named_parameters():
        if "A_log" in name:
            p.copy_(torch.log(torch.rand_like(p) * 4 + 0.5))
        elif "dt_bias" in name:
            p.copy_(torch.randn_like(p) * 0.5)
        elif name.endswith("linear_attn.norm.weight"):  # gated norm: weight as is
            p.copy_(1 + 0.1 * torch.randn_like(p))
        elif p.ndim == 1:  # the other RMSNorms scale by 1 + weight
            p.copy_(0.1 * torch.randn_like(p))
        else:
            p.copy_(torch.randn_like(p) * 0.2)
state = {}
for k, v in base.state_dict().items():
    if k == "lm_head.weight":
        continue
    state["model.language_model." + k.removeprefix("model.")] = v.contiguous()

lm = out / "lm"
(lm / "loop").mkdir(parents=True, exist_ok=True)
save_file(state, str(lm / "model.safetensors"))
(lm / "config.json").write_text(json.dumps(config, indent=1))
(lm / "loop" / "config.json").write_text(json.dumps({"layout": [8, 8, 8], "depth": 2, "injection": "orthoinj",
                                                     "ortho_eps": 1e-06}))
save_file({"projection.weight": torch.randn(D, D) * 0.3, "log_a": torch.randn(D) * 0.5,
           "dt_bias": torch.randn(D)}, str(lm / "loop" / "weights.safetensors"))

model, _ = load_looped_model(lm, device=torch.device("cpu"), dtype=torch.float32)
key = cache_keyword(model.forward)
prompt = torch.tensor([[5, 17, 3, 88, 42, 9, 61]])
steps = [23, 7, 70]
with torch.inference_mode():
    o = model(input_ids=prompt, use_cache=True)
    logits = [o.logits[0].float()]
    cache = o.past_key_values
    pos = prompt.shape[1]
    for t in steps:
        o = model(input_ids=torch.tensor([[t]]), position_ids=torch.tensor([[pos]]), use_cache=True, **{key: cache})
        cache = o.past_key_values
        logits.append(o.logits[0].float())
        pos += 1
np.save(out / "prompt_logits.npy", logits[0].numpy())
np.save(out / "step_logits.npy", torch.cat(logits[1:]).numpy())
(out / "case.json").write_text(json.dumps({"prompt": prompt[0].tolist(), "steps": steps}))
print("logical layers", len(model.model.layers), "prompt rms", float(logits[0].pow(2).mean().sqrt()))
