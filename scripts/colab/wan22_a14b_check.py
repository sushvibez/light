#!/usr/bin/env python3
"""Wan2.2 A14B full-pipeline references (Colab A100) for
diffusion/wan22_a14b_real_test.go.

    WAN_MODE=t2v python scripts/colab/wan22_a14b_check.py <out_dir>
    WAN_MODE=i2v python scripts/colab/wan22_a14b_check.py <out_dir>   # after t2v

Downloads Wan-AI/Wan2.2-T2V-A14B-Diffusers (or I2V-A14B) to
<out_dir>/<mode>/pipe (~70 GB) and runs diffusers 0.42 as its model card
does: both experts in BF16 (the time embedder, modulation tables and norms
F32: _keep_in_fp32_modules), the VAE at F32, TF32 off. The prompt is
encoded on the CPU at F32 and passed as embeddings.

  1. the prompt / negative token ids and UMT5 embeddings (512, zero-padded);
  2. the guided run from saved noise, WAN_FRAMES (21) at WAN_HEIGHT x
     WAN_WIDTH (480 x 832), WAN_STEPS (16: both experts run), guidance
     4 / 3 (T2V) or 3.5 / 3.5 (I2V): the latents, the video, which expert
     each step ran and the step times (the switch step excluded);
  3. i2v: from the first frame of t2v's video (saved by the t2v run as
     <out_dir>/a14b_image.png at the output size, so no resize).

When the GPU cannot hold both experts (< 70 GB: an L4), each expert runs
with block-level group offload (CUDA stream), loaded only for its steps.
<out_dir>/<mode>/a14b.ref.safetensors holds the tensors, a14b.ref.json the
settings and timings. Then, with Light on the same machine:

    LIGHT_WAN_A14B_REF=<out_dir>/<mode> go test ./diffusion -run TestWanA14BRealMatchesDiffusers -v -timeout 3h
"""
import gc, json, os, sys, time

import numpy as np
import torch
from huggingface_hub import snapshot_download
from PIL import Image
from safetensors.torch import save_file
from transformers import AutoTokenizer, UMT5EncoderModel
from diffusers import AutoencoderKLWan, WanImageToVideoPipeline, WanPipeline, WanTransformer3DModel

MODE = os.environ.get("WAN_MODE", "t2v")
REPO = {"t2v": "Wan-AI/Wan2.2-T2V-A14B-Diffusers", "i2v": "Wan-AI/Wan2.2-I2V-A14B-Diffusers"}[MODE]
root = sys.argv[1]
out = os.path.join(root, MODE)
os.makedirs(out, exist_ok=True)
dev = "cuda"
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
F = int(os.environ.get("WAN_FRAMES", 21))
H = int(os.environ.get("WAN_HEIGHT", 480))
W = int(os.environ.get("WAN_WIDTH", 832))
STEPS = int(os.environ.get("WAN_STEPS", 16))
G, G2 = (4.0, 3.0) if MODE == "t2v" else (3.5, 3.5)
PROMPT = "a woman walking along a city sidewalk at dusk, full body, natural gait"
NEG = "blurry, low quality, distorted, extra limbs"
L = 512

local = snapshot_download(REPO, local_dir=os.path.join(out, "pipe"))
print("downloaded", flush=True)

# 1. Text on the CPU at F32.
tokenizer = AutoTokenizer.from_pretrained(local, subfolder="tokenizer")
enc = UMT5EncoderModel.from_pretrained(local, subfolder="text_encoder", torch_dtype=torch.float32).eval()


def encode(text):
    tok = tokenizer([text], padding="max_length", max_length=L, truncation=True, add_special_tokens=True,
                    return_attention_mask=True, return_tensors="pt")
    n = int(tok.attention_mask.sum())
    with torch.no_grad():
        h = enc(tok.input_ids, tok.attention_mask).last_hidden_state.float()
    h = torch.cat([h[:, :n], h.new_zeros(1, L - n, h.shape[2])], 1)
    return tok.input_ids[0, :n].clone(), h


t0 = time.time()
ids, emb = encode(PROMPT)
neg_ids, neg_emb = encode(NEG)
secs = {"encode_cpu_f32": time.time() - t0}
print(f"text: {len(ids)} / {len(neg_ids)} tokens, encode {secs['encode_cpu_f32']:.1f}s", flush=True)
del enc
refs = {"ids": ids.long(), "neg_ids": neg_ids.long(), "embeds": emb.contiguous(), "neg_embeds": neg_emb.contiguous()}

# 2. The pipeline: BF16 experts, F32 VAE.
cls = WanPipeline if MODE == "t2v" else WanImageToVideoPipeline
vae = AutoencoderKLWan.from_pretrained(local, subfolder="vae", torch_dtype=torch.float32)
total = torch.cuda.get_device_properties(0).total_memory
offload = total < 70e9


def load_expert(sub):
    m = WanTransformer3DModel.from_pretrained(local, subfolder=sub, torch_dtype=torch.bfloat16)
    if offload:  # one block on the GPU at a time, the next uploading on a side stream
        m.enable_group_offload(onload_device=torch.device(dev), offload_device=torch.device("cpu"),
                               offload_type="block_level", num_blocks_per_group=1, use_stream=True,
                               low_cpu_mem_usage=True)
    else:
        m.to(dev)
    return m


t0 = time.time()
if offload:
    # Host RAM (52 GB on an L4 VM) holds one BF16 expert (28.6 GB): the
    # second loads in on_step, after the last high-noise step, as the
    # first is dropped.
    pipe = cls.from_pretrained(local, vae=vae, text_encoder=None, tokenizer=tokenizer, transformer=load_expert("transformer"),
                               transformer_2=None, torch_dtype=torch.bfloat16)
else:
    pipe = cls.from_pretrained(local, vae=vae, text_encoder=None, tokenizer=tokenizer, torch_dtype=torch.bfloat16)
    pipe.to(dev)
pipe.vae.to(dev)
secs["load"] = time.time() - t0
print(f"pipeline loaded in {secs['load']:.0f}s; boundary {pipe.config.boundary_ratio}, offload {offload}", flush=True)

g = torch.Generator().manual_seed(42 if MODE == "t2v" else 43)
init = torch.randn(1, 16, (F - 1) // 4 + 1, H // 8, W // 8, generator=g)
extra = {}
img_path = os.path.join(root, "a14b_image.png")
if MODE == "i2v":
    extra["image"] = Image.open(img_path).convert("RGB")
step_at, ts_seen = [], []
boundary = pipe.config.boundary_ratio * 1000


def on_step(pipe_, i, t, cb):
    torch.cuda.synchronize()
    step_at.append(time.time())
    ts_seen.append(float(t))
    nxt = pipe_.scheduler.timesteps[i + 1] if i + 1 < len(pipe_.scheduler.timesteps) else None
    if offload and pipe_.transformer_2 is None and nxt is not None and nxt < boundary:
        t0 = time.time()
        # The loop's current_model still references the first expert: empty
        # its tensors in place so host RAM holds one expert.
        for m in pipe_.transformer.modules():
            for p in list(m.parameters(recurse=False)) + list(m.buffers(recurse=False)):
                p.data = torch.empty(0, dtype=p.dtype)
        from diffusers.hooks.group_offloading import ModuleGroup
        for o in gc.get_objects():  # the offload groups' CPU copies (none of transformer_2's exist yet)
            if isinstance(o, ModuleGroup):
                o.cpu_param_dict.clear()
        pipe_.transformer = None
        gc.collect()
        torch.cuda.empty_cache()
        pipe_.transformer_2 = load_expert("transformer_2")
        secs["swap_experts"] = time.time() - t0
        print(f"  expert switch after step {i + 1}: transformer_2 loaded in {secs['swap_experts']:.0f}s", flush=True)
        step_at[-1] = time.time()  # the load is not the step's
    return cb


torch.cuda.reset_peak_memory_stats()
with torch.no_grad():
    t0 = time.time()
    lat = pipe(latents=init.clone().to(dev), prompt_embeds=emb.to(dev, torch.bfloat16),
               negative_prompt_embeds=neg_emb.to(dev, torch.bfloat16), height=H, width=W, num_frames=F,
               num_inference_steps=STEPS, guidance_scale=G, guidance_scale_2=G2, max_sequence_length=L,
               output_type="latent", callback_on_step_end=on_step, **extra).frames.float()
    t1 = time.time()
    pipe.vae.to(dev)
    mean = torch.tensor(pipe.vae.config.latents_mean).view(1, -1, 1, 1, 1).to(dev)
    std = torch.tensor(pipe.vae.config.latents_std).view(1, -1, 1, 1, 1).to(dev)
    vid = pipe.vae.decode(lat.to(dev) * std + mean, return_dict=False)[0]
    vid = (vid / 2 + 0.5).clamp(0, 1).float().cpu()
    torch.cuda.synchronize()
    t2 = time.time()
experts = [1 if t >= boundary else 2 for t in ts_seen]
assert 1 in experts and 2 in experts, experts
sw = experts.index(2)
d = np.diff([t0] + step_at)
same = [d[i] for i in range(1, len(d)) if i not in (sw - 1, sw)]  # not the first step, nor the steps around the switch (expert load)
per = float(np.mean(same))
secs.update({"steps": t1 - t0, "per_step": per, "step_times": d.tolist(), "decode": t2 - t1,
             "peak_gb": torch.cuda.max_memory_allocated() / 1e9})
print(f"{MODE}: {STEPS} steps {t1 - t0:.1f}s ({per:.2f}s / guided step), experts {experts}, decode {t2 - t1:.1f}s, "
      f"peak {secs['peak_gb']:.1f} GB", flush=True)
refs["init"], refs["latents"], refs["video"] = init, lat.cpu(), vid
if MODE == "t2v":
    fr = (vid[0, :, 0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    Image.fromarray(fr).save(img_path)
for k in refs:
    refs[k] = refs[k].contiguous()
save_file(refs, os.path.join(out, "a14b.ref.safetensors"))
json.dump({"repo": REPO, "mode": MODE, "prompt": PROMPT, "negative_prompt": NEG, "frames": F, "height": H, "width": W,
           "steps": STEPS, "guidance": G, "guidance2": G2, "max_sequence_length": L, "experts": experts,
           "timesteps": ts_seen, "offload": offload, "gpu": torch.cuda.get_device_name(0), "seconds": secs},
          open(os.path.join(out, "a14b.ref.json"), "w"), indent=1)
print("wrote", out, flush=True)
