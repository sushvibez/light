"""Which layers diffusers puts Wan2.2-Lightning's LoRA on, against the 400
pairs in the file Light applies. Builds the A14B transformer on the meta
device from its config (no base weights), loads the high-noise LoRA the way
WanPipeline.load_lora_weights does, and prints the file's module groups that
end up without an adapter, and the adapters' scaling.
    python scripts/colab/wan22_lightning_lora_cover.py
"""
import re
import torch
from accelerate import init_empty_weights
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from diffusers import WanTransformer3DModel
from diffusers.loaders.lora_conversion_utils import _convert_non_diffusers_wan_lora_to_diffusers

REPO = "Wan-AI/Wan2.2-T2V-A14B-Diffusers"
LORA = hf_hub_download("lightx2v/Wan2.2-Lightning", "Wan2.2-T2V-A14B-4steps-lora-rank64-Seko-V1.1/high_noise_model.safetensors")

raw = load_file(LORA)
pairs = sorted({k[: -len(".lora_down.weight")] for k in raw if k.endswith(".lora_down.weight")})
print("file:", len(pairs), "down/up pairs")

conv = _convert_non_diffusers_wan_lora_to_diffusers(dict(raw))
targets = sorted({k[: -len(".lora_A.weight")] for k in conv if k.endswith(".lora_A.weight")})
print("converted:", len(targets), "lora_A/lora_B pairs")

cfg = WanTransformer3DModel.load_config(REPO, subfolder="transformer")
with init_empty_weights():
    model = WanTransformer3DModel.from_config(cfg)
model.load_lora_adapter(conv, adapter_name="high", prefix="transformer")
have = sorted({n[: -len(".lora_A.high")] for n, _ in model.named_modules() if n.endswith(".lora_A.high")})
print("adapters in the model:", len(have))


def group(n):
    return re.sub(r"\.\d+\.", ".N.", re.sub(r"^transformer\.", "", n))


missing = sorted({group(t) for t in targets} - {group(h) for h in have})
print("converted groups with no adapter in the model:", missing or "none")
extra = sorted({group(h) for h in have} - {group(t) for t in targets})
print("adapter groups not in the file:", extra or "none")
seen = set()
for n, m in model.named_modules():
    if hasattr(m, "scaling") and isinstance(m.scaling, dict) and "high" in m.scaling:
        g = group(n)
        if g not in seen:
            seen.add(g)
            print(f"  {g}: scaling {m.scaling['high']}, r {m.r['high']}, alpha {m.lora_alpha['high']}")
sample = targets[0]
a = conv[sample + ".lora_A.weight"].float()
d = raw[[p for p in pairs][0] + ".lora_down.weight"].float()
print("first pair: converted A norm", a.norm().item(), "file down norm", d.norm().item())
