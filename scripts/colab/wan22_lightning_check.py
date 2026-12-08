#!/usr/bin/env python3
"""Wan2.2-T2V-A14B with lightx2v's 4-step Lightning LoRAs (GPU with ~70 GB
or more) for diffusion/wan22_lightning_real_test.go.
    python scripts/colab/wan22_lightning_check.py <out_dir>
Downloads Wan-AI/Wan2.2-T2V-A14B-Diffusers to <out_dir>/pipe and the
T2V Seko-V1.1 LoRAs from lightx2v/Wan2.2-Lightning, loads them with
diffusers' own Wan LoRA loader (its name conversion, PEFT layers; high-noise
LoRA on transformer, low-noise on transformer_2), and samples as
ModelTC/Wan2.2-Lightning's EulerScheduler does: sigmas linspace(1, 0, 5)
shifted at 5 (1, 0.9375, 0.8333, 0.625, 0), timesteps sigma * 1000, no
guidance, x += (sigma_next - sigma) * v at F32, transformer_2 for
t < 875 (boundary 0.875). Experts BF16, VAE F32, TF32 off; the prompt is
encoded on the CPU at F32.
<out_dir>/lightning.ref.safetensors holds the ids, embeddings, noise, the
latents after each step and the video; lightning.ref.json the settings.
"""
import json, os, sys, time
import torch
from huggingface_hub import hf_hub_download, snapshot_download
from safetensors.torch import save_file
from transformers import AutoTokenizer, UMT5EncoderModel
from diffusers import AutoencoderKLWan, WanPipeline

root = sys.argv[1]
os.makedirs(root, exist_ok=True)
dev = "cuda"
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
F = int(os.environ.get("WAN_FRAMES", 21))
H = int(os.environ.get("WAN_HEIGHT", 480))
W = int(os.environ.get("WAN_WIDTH", 832))
STEPS, SHIFT, BOUNDARY = 4, 5.0, 875.0
PROMPT = "a woman walking along a city sidewalk at dusk, full body, natural gait"
L = 512
local = snapshot_download("Wan-AI/Wan2.2-T2V-A14B-Diffusers", local_dir=os.path.join(root, "pipe"))
folder = "Wan2.2-T2V-A14B-4steps-lora-rank64-Seko-V1.1"
high = hf_hub_download("lightx2v/Wan2.2-Lightning", folder + "/high_noise_model.safetensors")
low = hf_hub_download("lightx2v/Wan2.2-Lightning", folder + "/low_noise_model.safetensors")
print("downloaded", flush=True)

tokenizer = AutoTokenizer.from_pretrained(local, subfolder="tokenizer")
enc = UMT5EncoderModel.from_pretrained(local, subfolder="text_encoder", torch_dtype=torch.float32).eval()
tok = tokenizer([PROMPT], padding="max_length", max_length=L, truncation=True, add_special_tokens=True,
                return_attention_mask=True, return_tensors="pt")
n = int(tok.attention_mask.sum())
with torch.no_grad():
    h = enc(tok.input_ids, tok.attention_mask).last_hidden_state.float()
emb = torch.cat([h[:, :n], h.new_zeros(1, L - n, h.shape[2])], 1)
ids = tok.input_ids[0, :n].clone()
del enc

vae = AutoencoderKLWan.from_pretrained(local, subfolder="vae", torch_dtype=torch.float32)
pipe = WanPipeline.from_pretrained(local, vae=vae, text_encoder=None, tokenizer=tokenizer, torch_dtype=torch.bfloat16)
pipe.load_lora_weights(high, adapter_name="high")
pipe.load_lora_weights(low, adapter_name="low", load_into_transformer_2=True)
pipe.to(dev)
print("loaded; LoRAs on", type(pipe.transformer).__name__, "and transformer_2", flush=True)

g = torch.Generator().manual_seed(42)
init = torch.randn(1, 16, (F - 1) // 4 + 1, H // 8, W // 8, generator=g)
base = torch.linspace(1000, 0, STEPS + 1, dtype=torch.float32) / 1000
sig = SHIFT * base / (1 + (SHIFT - 1) * base)
x = init.to(dev)
e = emb.to(dev, torch.bfloat16)
refs = {"ids": ids.long(), "embeds": emb.contiguous(), "init": init.contiguous(), "sigmas": sig.clone()}
experts, secs = [], []
with torch.no_grad():
    # The first step without the LoRAs (x0_nolora), so a mismatch can be
    # pinned on the base model or on the adapters.
    pipe.disable_lora()
    v = pipe.transformer(hidden_states=x.to(torch.bfloat16), timestep=(sig[0] * 1000).reshape(1).to(dev),
                         encoder_hidden_states=e, return_dict=False)[0]
    refs["x0_nolora"] = (x.float() + (sig[1] - sig[0]).item() * v.float()).cpu().contiguous()
    pipe.enable_lora()
    print("step 0 without LoRAs done", flush=True)
    # The residual stream after some blocks in the first step with the
    # LoRAs (blk<i>), for a per-block comparison.
    BLOCKS = [0, 1, 2, 5, 10, 20, 30, 39]
    hooks = []
    for bi in BLOCKS:
        def hook(mod, inp, out, bi=bi):
            if f"blk{bi}" not in refs:
                refs[f"blk{bi}"] = (out[0] if isinstance(out, tuple) else out).float().cpu().contiguous()
        hooks.append(pipe.transformer.blocks[bi].register_forward_hook(hook))
    for i in range(STEPS):
        t = sig[i] * 1000
        model = pipe.transformer if t >= BOUNDARY else pipe.transformer_2
        experts.append(1 if t >= BOUNDARY else 2)
        torch.cuda.synchronize(); t0 = time.time()
        v = model(hidden_states=x.to(torch.bfloat16), timestep=t.reshape(1).to(dev), encoder_hidden_states=e,
                  return_dict=False)[0]
        x = x.float() + (sig[i + 1] - sig[i]).item() * v.float()
        torch.cuda.synchronize(); secs.append(time.time() - t0)
        refs[f"x{i}"] = x.detach().cpu().contiguous()
        for h in hooks:
            h.remove()
        hooks = []
        print(f"step {i}: t {t.item():.2f}, expert {experts[-1]}, {secs[-1]:.1f}s", flush=True)
    mean = torch.tensor(pipe.vae.config.latents_mean).view(1, -1, 1, 1, 1).to(dev)
    std = torch.tensor(pipe.vae.config.latents_std).view(1, -1, 1, 1, 1).to(dev)
    video = pipe.vae.decode(x.float() * std + mean, return_dict=False)[0]
refs["video"] = (video / 2 + 0.5).clamp(0, 1).float().cpu().contiguous()
save_file(refs, os.path.join(root, "lightning.ref.safetensors"))
json.dump({"prompt": PROMPT, "frames": F, "height": H, "width": W, "steps": STEPS, "shift": SHIFT,
           "max_sequence_length": L, "experts": experts, "step_seconds": secs, "lora_folder": folder},
          open(os.path.join(root, "lightning.ref.json"), "w"), indent=1)
print("wrote", root, flush=True)
