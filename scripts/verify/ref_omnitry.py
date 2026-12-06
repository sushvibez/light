#!/usr/bin/env python3
"""OmniTry (Kunbyte-AI/OmniTry: FLUX.1 Fill with a person / garment LoRA
pair and shared attention) reference on the tiny Fill pipeline, CPU, F32,
for diffusion/omnitry_test.go.

    python scripts/verify/ref_omnitry.py <OmniTry checkout> <diffusion/testdata> <out.json>

Runs OmniTry's own FluxTransformer2DModel, attention processor and
FluxFillPipeline (from the checkout; Apache 2.0) on
diffusion/testdata/flux-fill-tiny-pipe, with the text length its processor
hard-codes (512) set to the tiny pipeline's 16, and each row attending to
exactly its own keys as the demo's flash_attn path does (the CPU fallback's
mask is a float 0 / 1 bias, which lets the garment row attend to padding). Two random rank-4 PEFT
adapters, vtryon_lora and garment_lora, on every target the demo lists,
are applied per row as gradio_demo.py does, and saved in the layout of
omnitry_v1_unified.safetensors (no alpha keys: alpha = rank) to
diffusion/testdata/omnitry-tiny-lora.safetensors.

The person is flux2-ref.png (80 x 64); the garment (written to
omnitry-garment.png) is 48 x 64, so the demo's resize is the identity and
it is padded with white to 80 x 64. 3 steps at guidance 30, explicit noise
for both rows. Records the first transformer call's two velocities and
the person's image.
"""
import inspect, json, os, sys

import numpy as np
import peft
import torch
import torchvision.transforms as T
from peft import LoraConfig
from PIL import Image
from safetensors.torch import save_file

ckpt, td, out_json = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, ckpt)
import omnitry.models.attn_processors as ap
import omnitry.models.transformer_flux as tf
import omnitry.pipelines.pipeline_flux_fill as pf
import omnitry.pipelines.pipeline_flux as pb
from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler
from transformers import CLIPTextModel, CLIPTokenizer, T5EncoderModel, T5TokenizerFast

max_len = 16
src = inspect.getsource(ap.FluxAttnProcessor2_0)
assert src.count("txt_len = 512") == 1
# Without flash_attn the processor masks the padded keys with
# torch.zeros(..., dtype=torch.bool).to(query), which makes the mask a float
# 0 / 1 bias, so the garment row would also attend to its zero padding.
# Attend each row to its own keys instead, as the flash_attn path's lengths
# mean (and through the unmasked SDPA kernel diffusers runs).
old = """            attn_mask = torch.zeros((query.size(0), 1, query.size(2), key.size(2)), dtype=torch.bool).to(query)
            for i, (q_len, k_len) in enumerate(zip(q_lens, k_lens)):
                attn_mask[i, :, :q_len, :k_len] = True

            hidden_states = F.scaled_dot_product_attention(query, key, value, attn_mask=attn_mask, dropout_p=0.0, is_causal=False)"""
new = """            hidden_states = torch.cat([F.scaled_dot_product_attention(query[i:i + 1, :, :ql], key[i:i + 1, :, :kl], value[i:i + 1, :, :kl])
                                       for i, (ql, kl) in enumerate(zip(q_lens.tolist(), k_lens.tolist()))], dim=0)"""
assert src.count(old) == 1, "OmniTry's attention changed"
exec(src.replace("txt_len = 512", "txt_len = %d" % max_len).replace(old, new), ap.__dict__)
tf.FluxAttnProcessor2_0 = ap.FluxAttnProcessor2_0
ap.FLASH_ATTN_AVALIABLE = False

pf.retrieve_latents = lambda enc, generator=None, sample_mode="sample": enc.latent_dist.mode()
fill = os.path.join(td, "flux-fill-tiny-pipe")
base = os.path.join(td, "flux-tiny-pipe")
tr = tf.FluxTransformer2DModel.from_pretrained(os.path.join(fill, "transformer")).eval()
targets = ['x_embedder', 'attn.to_k', 'attn.to_q', 'attn.to_v', 'attn.to_out.0', 'attn.add_k_proj', 'attn.add_q_proj',
           'attn.add_v_proj', 'attn.to_add_out', 'ff.net.0.proj', 'ff.net.2', 'ff_context.net.0.proj', 'ff_context.net.2',
           'norm1_context.linear', 'norm1.linear', 'norm.linear', 'proj_mlp', 'proj_out']
cfg = LoraConfig(r=4, lora_alpha=4, init_lora_weights="gaussian", target_modules=targets)
tr.add_adapter(cfg, adapter_name="vtryon_lora")
tr.add_adapter(cfg, adapter_name="garment_lora")
torch.manual_seed(91)
with torch.no_grad():
    for n, p in tr.named_parameters():
        if "lora_" in n:
            p.normal_(0, 0.15)
lora = {k: v.contiguous() for k, v in tr.state_dict().items() if "lora_" in k}
assert any(".lora_A.vtryon_lora." in k for k in lora) and "proj_out.lora_B.garment_lora.weight" in lora, sorted(lora)[:4]
save_file(lora, os.path.join(td, "omnitry-tiny-lora.safetensors"))


def create_hacked_forward(module):  # gradio_demo.py's
    def lora_forward(self, active_adapter, x, *args, **kwargs):
        result = self.base_layer(x, *args, **kwargs)
        if active_adapter is not None:
            lora_A = self.lora_A[active_adapter]
            lora_B = self.lora_B[active_adapter]
            x = x.to(lora_A.weight.dtype)
            result = result + lora_B(lora_A(self.lora_dropout[active_adapter](x))) * self.scaling[active_adapter]
        return result

    def hacked_lora_forward(self, x, *args, **kwargs):
        return torch.cat((lora_forward(self, 'vtryon_lora', x[:1], *args, **kwargs),
                          lora_forward(self, 'garment_lora', x[1:], *args, **kwargs)), dim=0)
    return hacked_lora_forward.__get__(module, type(module))


n_hacked = 0
for n, m in tr.named_modules():
    if isinstance(m, peft.tuners.lora.layer.Linear):
        m.forward = create_hacked_forward(m)
        n_hacked += 1

pipe = pf.FluxFillPipeline(
    scheduler=FlowMatchEulerDiscreteScheduler.from_pretrained(fill, subfolder="scheduler"),
    vae=AutoencoderKL.from_pretrained(os.path.join(fill, "vae")).eval(), transformer=tr,
    text_encoder=CLIPTextModel.from_pretrained(os.path.join(base, "text_encoder")),
    tokenizer=CLIPTokenizer.from_pretrained(os.path.join(base, "tokenizer")),
    text_encoder_2=T5EncoderModel.from_pretrained(os.path.join(base, "text_encoder_2")),
    tokenizer_2=T5TokenizerFast.from_pretrained(os.path.join(base, "tokenizer_2")))

person = Image.open(os.path.join(td, "flux2-ref.png")).convert("RGB")
rng = np.random.default_rng(92)
yy, xx = np.mgrid[0:64, 0:48]
g = np.stack([120 + 100 * np.sin(xx / 5.0), 60 + 0 * yy, 200 - 2 * yy], -1) + rng.integers(0, 30, (64, 48, 3))
garment = Image.fromarray(np.clip(g, 0, 255).astype(np.uint8), "RGB")
garment.save(os.path.join(td, "omnitry-garment.png"))

# gradio_demo.generate's preprocessing
oW, oH = person.size
ratio = min(1, (1024 * 1024 / (oW * oH)) ** 0.5)
tW, tH = int(oW * ratio) // 16 * 16, int(oH * ratio) // 16 * 16
assert (tW, tH) == (80, 64)
pimg = T.Compose([T.Resize((tH, tW)), T.ToTensor()])(person)
ratio = min(tW / garment.width, tH / garment.height)
gimg = T.Compose([T.Resize((int(garment.height * ratio), int(garment.width * ratio))), T.ToTensor()])(garment)
padded = torch.ones_like(pimg)
nh, nw = gimg.shape[1], gimg.shape[2]
y0, x0 = (tH - nh) // 2, (tW - nw) // 2
padded[:, y0:y0 + nh, x0:x0 + nw] = gimg
prompt = "replacing the top cloth"

torch.manual_seed(93)
noise = torch.randn(2, 2, tH // 2, tW // 2)
latents = pipe._pack_latents(noise, 2, 2, tH // 2, tW // 2)
calls = []
orig = tr.forward


def spy(*a, **k):
    out = orig(*a, **k)
    calls.append(out[0].detach().clone())
    return out


tr.forward = spy
with torch.no_grad():
    img = pipe(prompt=[prompt] * 2, height=tH, width=tW, img_cond=torch.stack([pimg, padded]),
               mask=torch.zeros(2, 3, tH, tW), guidance_scale=30.0, num_inference_steps=3,
               max_sequence_length=max_len, latents=latents, output_type="pt").images
r = lambda a: [round(v, 7) for v in a.flatten().tolist()]
print("hacked linears", n_hacked, "lora tensors", len(lora), "image", tuple(img.shape), "mean", img[0].mean().item(),
      "garment row mean", img[1].mean().item())
json.dump({"prompt": prompt, "width": tW, "height": tH, "steps": 3, "max_seq_len": max_len, "guidance": 30.0,
           "noise": r(noise), "noise_shape": [1, 2, tH // 2, tW // 2],
           "v_person": r(calls[0][0]), "v_garment": r(calls[0][1]), "image": r(img[0]),
           "garment_padded": r(padded)}, open(out_json, "w"))
