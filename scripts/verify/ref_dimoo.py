#!/usr/bin/env python3
"""Tiny Lumina-DiMOO references for models/dimoo_test.go, run through the
release's own code (github.com/Alpha-VLLM/Lumina-DiMOO) and diffusers'
VQModel.

    python -I scripts/verify/ref_dimoo.py <dimoo_code_dir> <out_dir>

<dimoo_code_dir> is a checkout of the release (model/, generators/, utils/,
config.py). Writes <out_dir>/dimoo-tiny: a seeded 3-layer
LLaDAForMultiModalGeneration (config.json, model.safetensors), a seeded
3-level VQModel in the release's geometry otherwise (vqvae/), and ref.json:

  vq: an image's latents and codes (encode_img_with_breaks), the decode of
      codes (decode_vq_to_image), in- and outpainting token layouts
      (encode_img_with_paint);
  logits: the LM's logits of a joint text + image sequence;
  t2i / t2i_greedy / inpaint / i2i: generate_image and generate_i2i on
      CPU with torch.manual_seed, every step's canvas and the final codes;
  mmu: generate_text_understanding (low-confidence remasking, 2 blocks),
      with and without CFG.

The release's token ids are fixed in its code (mask 126336, newline 126084,
image offset 126356, ...); the tiny model uses its own small ids, passed to
the generators' parameters, and the same layouts the inference scripts build.
"""
import json, os, sys

import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file

code, out = sys.argv[1], sys.argv[2]
sys.path.insert(0, code)

from diffusers import VQModel  # noqa: E402

from model import LLaDAForMultiModalGeneration  # noqa: E402
from model.configuration_llada import LLaDAConfig  # noqa: E402
from generators.image_generation_generator import generate_image  # noqa: E402
from generators.image_to_image_generator import generate_i2i  # noqa: E402
from generators.text_understanding_generator import generate_text_understanding  # noqa: E402
from utils.generation_utils import setup_seed  # noqa: E402
from utils.image_utils import add_break_line, decode_vq_to_image, encode_img_with_breaks, encode_img_with_paint  # noqa: E402

torch.set_grad_enabled(False)
d = os.path.join(out, "dimoo-tiny")
os.makedirs(os.path.join(d, "vqvae"), exist_ok=True)
ref = {}


def seed_weights(model, gen, emb=0.5, other=0.15):
    for n, p in model.named_parameters():
        if n.endswith("norm.weight") or "_norm" in n or "ln_f" in n or "norm1" in n or "norm2" in n:
            p.copy_(1 + 0.2 * torch.randn(p.shape, generator=gen))
        elif "wte" in n or "embedding" in n:
            p.copy_(torch.randn(p.shape, generator=gen) * emb)
        else:
            p.copy_(torch.randn(p.shape, generator=gen) * other)


# --- VQ tokenizer -------------------------------------------------------------
vq_cfg = dict(act_fn="silu", block_out_channels=[32, 32, 32], down_block_types=["DownEncoderBlock2D"] * 3,
              in_channels=3, latent_channels=8, layers_per_block=1, lookup_from_codebook=True,
              mid_block_add_attention=False, norm_num_groups=32, norm_type="group", num_vq_embeddings=64,
              out_channels=3, sample_size=32, scaling_factor=0.18215, up_block_types=["UpDecoderBlock2D"] * 3,
              vq_embed_dim=None, force_upcast=True)
vq = VQModel(**vq_cfg).eval()
g = torch.Generator().manual_seed(5)
for n, p in vq.named_parameters():
    if "norm" in n and n.endswith("weight"):
        p.copy_(1 + 0.1 * torch.randn(p.shape, generator=g))
    elif "embedding" in n:
        p.copy_(torch.randn(p.shape, generator=g) * 0.3)
    elif n.endswith("bias"):
        p.copy_(torch.randn(p.shape, generator=g) * 0.05)
    else:
        fan = p[0].numel()
        p.copy_(torch.randn(p.shape, generator=g) / fan ** 0.5)
vq.save_pretrained(os.path.join(d, "vqvae"), safe_serialization=True)
H, W = 16, 24  # scale 4: a 4 x 6 grid
rng = np.random.default_rng(1)
pix = rng.integers(0, 256, (H, W, 3), dtype=np.uint8)
img = Image.fromarray(pix)
x = torch.from_numpy(pix).permute(2, 0, 1)[None].float() / 255
lat = vq.encode(x).latents
toks = encode_img_with_breaks(img, vq, vae_scale_factor=4)  # release ids
codes = torch.randint(0, 64, (1, 4 * 6), generator=torch.Generator().manual_seed(2))
dec = vq.decode(codes.view(1, 4, 6), force_not_quantize=True, shape=(1, 4, 6, 8)).sample
pil = decode_vq_to_image(codes + 126356, None, None, H, W, vqvae=vq)
paint = {}
for mode, hr, wr in (("inpainting", 1.0, 0.4), ("outpainting", 0.5, 0.5)):
    t, _ = encode_img_with_paint(img, vq, mask_h_ratio=hr, mask_w_ratio=wr, mask_mode=mode)
    paint[mode] = {"h_ratio": hr, "w_ratio": wr, "tokens": t}
ref["vq"] = {"image": pix.flatten().tolist(), "height": H, "width": W, "latents": lat.flatten().tolist(),
             "tokens": toks, "codes": codes[0].tolist(), "decoded": dec.flatten().tolist(),
             "png": np.asarray(pil).flatten().tolist(), "paint": paint}
print("vq tokens", toks)

# --- LM -----------------------------------------------------------------------
MASK, NL, BOA, EOA, BOI, EOI, UNC = 100, 101, 102, 103, 104, 105, 106
OFF, CB = 112, 64
V = OFF + CB
cfg = LLaDAConfig(d_model=64, n_heads=4, n_kv_heads=4, n_layers=3, mlp_hidden_size=96, mlp_ratio=4,
                  vocab_size=V, embedding_size=V, max_sequence_length=256, rope=True, rope_theta=500000.0,
                  rope_full_precision=True, block_type="llama", layer_norm_type="rms", rms_norm_eps=1e-5,
                  activation_type="silu", include_bias=False, include_qkv_bias=False, weight_tying=False,
                  alibi=False, flash_attention=False, attention_layer_norm=False, input_emb_norm=False,
                  scale_logits=False, init_device="cpu", mask_token_id=MASK, eos_token_id=1, pad_token_id=1,
                  bias_for_layer_norm=False, layer_norm_with_affine=True, block_group_size=1)
cfg.use_cache = False
model = LLaDAForMultiModalGeneration(cfg).float().eval()
seed_weights(model, torch.Generator().manual_seed(3))
save_file({k: v.contiguous() for k, v in model.state_dict().items()}, os.path.join(d, "model.safetensors"))
c = cfg.to_dict()
c.update(model_type="llada", architectures=["LLaDAForMultiModalGeneration"])
json.dump(c, open(os.path.join(d, "config.json"), "w"), indent=2, default=str)
ref["tokens"] = {"mask": MASK, "newline": NL, "boa": BOA, "eoa": EOA, "boi": BOI, "eoi": EOI, "uncondition": UNC,
                 "image_offset": OFF, "codebook": CB}

GH, GW = 4, 6
prompt = [7, 21, 33, 9, 58, 12, 77, 40, 3]      # "<system>...</system><user>prompt</user>"
uncon = [7, 21, 33, 9, 58, UNC, 40, 3]          # the same with <uncondition>
canvas = add_break_line([MASK] * (GH * GW), GH, GW, new_number=NL)
seq = prompt + [BOA, BOI] + canvas + [EOI, EOA]
x = torch.tensor([seq])
x[0, len(prompt) + 4] = OFF + 17
x[0, len(prompt) + 9] = OFF + 50
ref["logits"] = {"input": x[0].tolist(), "logits": model(x, infer=True).logits[0].flatten().tolist(), "vocab": V}


def record(fn):
    """Runs fn while recording the canvas of every conditional forward."""
    steps = []
    orig = LLaDAForMultiModalGeneration.forward

    def fwd(self, input_ids=None, *a, **k):
        if k.get("cat", "cond") in ("cond", "") and input_ids.shape[1] == state["cond_len"]:
            steps.append(input_ids[0].tolist())
        return orig(self, input_ids, *a, **k)
    LLaDAForMultiModalGeneration.forward = fwd
    try:
        res = fn()
    finally:
        LLaDAForMultiModalGeneration.forward = orig
    return res, steps


state = {}


def t2i(name, seq, seed, steps, cfg_scale, temp, unc):
    code_start = len(seq) - (GH * (GW + 1)) - 2
    state["cond_len"] = len(seq)
    if seed:
        setup_seed(seed)
    vq_ids, states = record(lambda: generate_image(
        model, torch.tensor([seq]), seq_len=GH * GW, newline_every=GW, timesteps=steps, mask_token_id=MASK,
        newline_id=NL, temperature=temp, cfg_scale=cfg_scale, uncon_ids=torch.tensor([unc]),
        code_start=code_start, codebook_size=CB))
    ref[name] = {"seq": seq, "uncond": unc, "code_start": code_start, "seed": seed, "steps": steps,
                 "cfg": cfg_scale, "temperature": temp, "states": states, "codes": vq_ids[0].tolist()}
    print(name, vq_ids[0].tolist())


img_pred = [BOA, BOI] + canvas + [EOI, EOA]
t2i("t2i", prompt + img_pred, 7, 8, 4.0, 1.0, uncon)
t2i("t2i_greedy", prompt + img_pred, 0, 6, 0.0, 0.0, uncon)
part = [MASK if (i % 3) else OFF + (i * 5) % CB for i in range(GH * GW)]
paint_canvas = [BOA, BOI] + add_break_line(part, GH, GW, new_number=NL) + [EOI, EOA]
t2i("inpaint", prompt + paint_canvas, 5, 6, 4.0, 1.0, uncon)

# image to image (inference_i2i.py's layout)
in_img = [BOI] + add_break_line([OFF + (i * 7 + 3) % CB for i in range(GH * GW)], GH, GW, new_number=NL) + [EOI]
con = prompt[:-1] + in_img + prompt[-1:]
unc_text = uncon[:-1] + in_img + uncon[-1:]
unc_img = prompt
code_start = len(con) + 2
seq = con + img_pred
state["cond_len"] = len(seq)
setup_seed(11)
vq_ids, states = record(lambda: generate_i2i(
    model, torch.tensor([seq]), seq_len=GH * GW, newline_every=GW, timesteps=6, mask_token_id=MASK, newline_id=NL,
    temperature=1.0, cfg_scale=2.5, cfg_img=4.0, uncon_text=torch.tensor([unc_text]),
    uncon_image=torch.tensor([unc_img]), code_start=code_start, codebook_size=CB))
ref["i2i"] = {"seq": seq, "uncond_text": unc_text, "uncond_image": unc_img, "code_start": code_start, "seed": 11,
              "steps": 6, "cfg": 2.5, "cfg_img": 4.0, "temperature": 1.0, "states": states,
              "codes": vq_ids[0].tolist()}
print("i2i", vq_ids[0].tolist())

# understanding (inference_mmu.py's layout, its second add_break_line included)
q = [7, 21, 44, 9, 58, 61, 62, 40, 3]
img_tok = [BOI] + add_break_line([OFF + (i * 11 + 1) % CB for i in range(GH * GW)], GH, GW, new_number=NL) + [EOI]
img_tok = add_break_line(img_tok, GH, GW, new_number=NL)
inp = q[:-1] + img_tok + q[-1:]
code_start = len(inp) + 1
G = 16
ref["mmu"] = {"question": q, "image": img_tok, "code_start": code_start, "gen_length": G, "block_length": 8,
              "steps": 8, "gens": {}}
for name, cs in (("greedy", 0.0), ("cfg", 1.5)):
    xx = torch.tensor([inp + [BOA] + [MASK] * G + [EOA]])
    y = generate_text_understanding(model, xx, steps=8, gen_length=G, block_length=8, temperature=0.0,
                                    cfg_scale=cs, remasking="low_confidence", mask_id=MASK, code_start=code_start)
    ref["mmu"]["gens"][name] = {"cfg": cs, "tokens": y[0, code_start:-1].tolist()}
    print("mmu", name, ref["mmu"]["gens"][name]["tokens"])

json.dump(ref, open(os.path.join(d, "ref.json"), "w"))
print("wrote", d)
