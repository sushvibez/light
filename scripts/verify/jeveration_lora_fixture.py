"""Writes models/testdata/jeveration/generator.pt: a jeveration.pt-shaped
torch.save checkpoint for the converter tests. Top level {ema, lat_mean,
lat_std}; ema holds head.pt's heads, rank-2 LoRA factors for every released
adapter target of models/testdata/qwen35/tiny (lm.layers.N.<module>.lora_A /
lora_B), tensors the converter must skip (an lm.* base weight, visual.*,
dense_*), a strided (transposed) view, and mask_emb / z_pos. Random,
seeded; nothing here is upstream output.

    python -I scripts/verify/jeveration_lora_fixture.py
"""
from pathlib import Path

import torch
from safetensors import safe_open

root = Path(__file__).resolve().parents[2]
torch.manual_seed(7)
ema = dict(torch.load(root / "models/testdata/jeveration/head.pt")["ema"])
tiny = safe_open(str(root / "models/testdata/qwen35/tiny/model.safetensors"), "pt")
targets = ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj", "linear_attn.in_proj_qkv", "linear_attn.in_proj_z",
           "linear_attn.out_proj", "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj")
for name in sorted(tiny.keys()):
    mod = name.removeprefix("model.").removesuffix(".weight")
    if not name.endswith(".weight") or not mod.split(".", 2)[-1] in targets:
        continue
    out, inp = tiny.get_slice(name).get_shape()
    ema[f"lm.{mod}.lora_A"] = torch.randn(2, inp)
    ema[f"lm.{mod}.lora_B"] = torch.randn(out, 2)
ema["lm.layers.0.mlp.gate_proj.weight"] = torch.randn(128, 64)  # frozen base: skipped
ema["visual.patch.weight"] = torch.randn(3, 4)  # skipped
ema["dense_heads.0.weight"] = torch.randn(3, 4)  # skipped
ema["mask_emb"] = torch.randn(4)
ema["z_pos"] = torch.randn(5, 12).t()  # strided view, (12, 5)
ema["cond.0.weight"] = torch.randn(6, 3)
torch.save({"ema": ema, "lat_mean": torch.randn(4), "lat_std": torch.rand(4) + 0.5},
           root / "models/testdata/jeveration/generator.pt")
