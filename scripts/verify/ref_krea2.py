#!/usr/bin/env python3
"""Krea 2 references (diffusers 0.42.1 + transformers, CPU, F32) for
diffusion/krea2_test.go and models/krea2_test.go.

    python -I scripts/verify/ref_krea2.py diffusion/testdata/krea2-tiny

Builds a seeded tiny Krea2Pipeline in <out>/pipe with krea/Krea-2-Turbo's
layout: a Qwen3VLModel text encoder (BF16, "language_model." names), a
Krea2Transformer2DModel (blocks BF16, the rest F32), an
AutoencoderKLQwenImage (its decoder; BF16) and a cut-down Qwen3-VL
tokenizer: the 256 bytes, the special tokens and the merges the texts here
use, so the template still is 34 + 5 tokens. Writes to <out>/ref.safetensors
(one seeded noise, 64 x 48 pixels):

  states / ids      Krea2Pipeline.get_text_hidden_states, real tokens only
                    (the pipeline pads the prompt to 512 and masks the pads)
  dit.*             transformer calls with the padded, masked text, at time
                    0.7 and 0
  turbo / turbo_cfg is_distilled: 4 steps, guidance 0 and 2 (with a negative
                    prompt)
  raw               not distilled: 3 steps, guidance 4.5
  bf16 / bf16_cfg   turbo / turbo_cfg with every linear weight but the text
                    projector's rounded to BF16 (the release keeps those
                    outside the blocks at F32), computed at F32
  fp8 / fp8_bf16    turbo / bf16 with the block weights cast to per-tensor-scaled
                    float8_e4m3fn, as `light convert` does
  lora.*            turbo with a LoRA at 0.7 through pipe.load_lora_weights:
                    peft (every linear, lora_alpha / alpha_pattern in the
                    metadata) and orig (the original module names)

and the two LoRA files. The outputs are the final latents (packed) and
images.
"""
import json, os, shutil, sys
import torch
from diffusers import AutoencoderKLQwenImage, FlowMatchEulerDiscreteScheduler, Krea2Pipeline, Krea2Transformer2DModel
from diffusers.loaders import Krea2LoraLoaderMixin
from huggingface_hub import hf_hub_download
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from transformers import AutoTokenizer, Qwen3VLConfig, Qwen3VLModel

out = sys.argv[1]
pipe_dir = os.path.join(out, "pipe")
if os.path.exists(out):
    shutil.rmtree(out)
os.makedirs(pipe_dir)
PROMPT, NEG = "a red cube on a blue table, studio light", "blurry"
PREFIX = ("<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, "
          "spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n")
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n"


# ---- tokenizer ----
def cut_tokenizer(src, texts, dst):
    full = Tokenizer.from_file(src)
    tj = json.load(open(src, encoding="utf-8"))
    vocab = tj["model"]["vocab"]
    merges = [m.split(" ") if isinstance(m, str) else m for m in tj["model"]["merges"]]
    rank = {tuple(m): i for i, m in enumerate(merges)}
    used = set()
    for text in texts:
        for s in [t["content"] for t in tj["added_tokens"]]:
            text = text.replace(s, "\n\n\n")
        for word, _ in full.pre_tokenizer.pre_tokenize_str(text):
            parts = list(word)
            while len(parts) > 1:
                best = min(((rank.get((a, b), 1 << 40), i) for i, (a, b) in enumerate(zip(parts, parts[1:]))))
                if best[0] == 1 << 40:
                    break
                used.add(best[0])
                parts[best[1]:best[1] + 2] = [parts[best[1]] + parts[best[1] + 1]]
    words = [w for w, i in sorted(vocab.items(), key=lambda kv: kv[1]) if len(w) == 1]
    keep = [merges[i] for i in sorted(used)]
    words += [w for w in dict.fromkeys(a + b for a, b in keep) if w not in words]
    tj["model"]["vocab"] = {w: i for i, w in enumerate(words)}
    tj["model"]["merges"] = keep
    added = [t for t in tj["added_tokens"] if t["content"] in ("<|endoftext|>", "<|im_start|>", "<|im_end|>")]
    for i, t in enumerate(added):
        t["id"] = len(words) + i
    tj["added_tokens"] = added
    os.makedirs(dst)
    json.dump(tj, open(os.path.join(dst, "tokenizer.json"), "w", encoding="utf-8"), ensure_ascii=False)
    json.dump({"tokenizer_class": "Qwen2Tokenizer", "pad_token": "<|endoftext|>", "eos_token": "<|im_end|>", "add_prefix_space": False,
               "model_max_length": 262144, "bos_token": None, "unk_token": None, "errors": "replace", "split_special_tokens": False},
              open(os.path.join(dst, "tokenizer_config.json"), "w"))
    cut = Tokenizer.from_file(os.path.join(dst, "tokenizer.json"))
    for text in texts:
        a, b = cut.encode(text).tokens, full.encode(text).tokens
        assert a == b, (a, b)
    return len(words) + len(added)


src = hf_hub_download("Qwen/Qwen3-VL-4B-Instruct", "tokenizer.json")
V = cut_tokenizer(src, [PREFIX + PROMPT, PREFIX + NEG, PREFIX, SUFFIX], os.path.join(pipe_dir, "tokenizer"))
tok = AutoTokenizer.from_pretrained(os.path.join(pipe_dir, "tokenizer"))
assert len(tok(PREFIX).input_ids) == 34 and len(tok(SUFFIX).input_ids) == 5, "template tokens"
print("vocabulary", V, "padding side", tok.padding_side)


def fill(m, seed, std):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for n, p in m.named_parameters():
            p.copy_(std(n, p) * torch.randn(p.shape, generator=g) + (1.0 if "norm" in n and not isinstance(m, Krea2Transformer2DModel) else 0.0))


def bf16_file(path, want):
    sd = load_file(path)
    save_file({k: (v.to(torch.bfloat16) if want(k) else v.float()).contiguous() for k, v in sd.items()}, path, metadata={"format": "pt"})


# ---- text encoder: 4 layers, the pipeline reads 1, 2 and 3 ----
te = Qwen3VLModel(Qwen3VLConfig(
    text_config=dict(vocab_size=V, hidden_size=32, intermediate_size=48, num_hidden_layers=4, num_attention_heads=4,
                     num_key_value_heads=2, head_dim=8, rms_norm_eps=1e-6, max_position_embeddings=1024, rope_theta=5000000.0,
                     rope_scaling={"rope_type": "default", "mrope_section": [2, 1, 1], "mrope_interleaved": True}),
    vision_config=dict(depth=1, hidden_size=8, intermediate_size=8, num_heads=1, out_hidden_size=32, patch_size=4,
                       num_position_embeddings=16, deepstack_visual_indexes=[0]),
    tie_word_embeddings=True)).eval()
fill(te, 1, lambda n, p: 0.2 if "norm" in n else 0.15)
te.save_pretrained(os.path.join(pipe_dir, "text_encoder"))
bf16_file(os.path.join(pipe_dir, "text_encoder", "model.safetensors"), lambda k: True)

# ---- transformer: 8 heads over 2 key/value heads, three text layers ----
tr = Krea2Transformer2DModel(
    in_channels=64, num_layers=2, attention_head_dim=8, num_attention_heads=8, num_key_value_heads=2, intermediate_size=96,
    text_hidden_dim=32, num_text_layers=3, text_num_attention_heads=4, text_num_key_value_heads=2, text_intermediate_size=48,
    num_layerwise_text_blocks=2, num_refiner_text_blocks=1, axes_dims_rope=(4, 2, 2)).eval()
fill(tr, 2, lambda n, p: 0.5 if "projector" in n else 0.3 if "norm" in n or "table" in n else 0.12)
tr.save_pretrained(os.path.join(pipe_dir, "transformer"))
in_block = lambda k: k.endswith(".weight") and ("_blocks." in k) and "norm" not in k
bf16_file(os.path.join(pipe_dir, "transformer", "diffusion_pytorch_model.safetensors"), in_block)

vae = AutoencoderKLQwenImage(base_dim=4, z_dim=16, num_res_blocks=1).eval()
fill(vae, 3, lambda n, p: 0.1 if "norm" in n or p.dim() < 2 else 0.8 / (p[0].numel() ** 0.5))
vae.save_pretrained(os.path.join(pipe_dir, "vae"))
vf = os.path.join(pipe_dir, "vae", "diffusion_pytorch_model.safetensors")
bf16_file(vf, lambda k: True)

# Reload everything from the files, at F32.
te = Qwen3VLModel.from_pretrained(os.path.join(pipe_dir, "text_encoder"), dtype=torch.float32).eval()
vae = AutoencoderKLQwenImage.from_pretrained(os.path.join(pipe_dir, "vae"), torch_dtype=torch.float32).eval()
tdir = os.path.join(pipe_dir, "transformer")
load_tr = lambda: Krea2Transformer2DModel.from_pretrained(tdir, torch_dtype=torch.float32).eval()
SELECT = (1, 2, 3)
sched = FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True, base_shift=0.5, max_shift=1.15, base_image_seq_len=256, max_image_seq_len=6400)


def mk(transformer, distilled=True):
    p = Krea2Pipeline(scheduler=FlowMatchEulerDiscreteScheduler.from_config(sched.config), vae=vae, text_encoder=te, tokenizer=tok,
                      transformer=transformer, text_encoder_select_layers=SELECT, is_distilled=distilled)
    p.set_progress_bar_config(disable=True)
    return p


pipe = mk(load_tr())
sched.save_pretrained(os.path.join(pipe_dir, "scheduler"))
json.dump({"_class_name": "Krea2Pipeline", **{k: v for k, v in pipe.config.items() if k != "_name_or_path"}}, open(os.path.join(pipe_dir, "model_index.json"), "w"), indent=2)
# The encoder half of the VAE is not used (text to image).
save_file({k: v for k, v in load_file(vf).items() if not k.startswith(("encoder.", "quant_conv."))}, vf, metadata={"format": "pt"})

ref = {}
H, W = 64, 48
latents = torch.randn(1, 16, H // 8, W // 8, generator=torch.Generator().manual_seed(4))
ref["latents"] = latents
with torch.no_grad():
    states, mask = pipe.get_text_hidden_states(PROMPT)
    ref["states"] = states[0][mask[0]]
    ids = tok(PREFIX + PROMPT).input_ids + tok(SUFFIX).input_ids
    ref["ids"] = torch.tensor(ids, dtype=torch.int64)
    assert states.shape[1] == 512 and ref["states"].shape[0] == len(ids) - 34
    # One transformer call, at a non-square 4 x 3 grid.
    x = torch.randn(1, 12, 64, generator=torch.Generator().manual_seed(5))
    pos = pipe.prepare_position_ids(512, 4, 3, "cpu")
    ref["dit.x"] = x
    for name, t in (("dit.out", 0.7), ("dit.out0", 0.0)):
        ref[name] = pipe.transformer(hidden_states=x, encoder_hidden_states=states, encoder_attention_mask=mask,
                                     timestep=torch.tensor([t]), position_ids=pos).sample


def run(name, p, steps, g, neg=None):
    last = {}

    def cb(_, i, t, kw):
        last["x"] = kw["latents"].clone()
        return {}

    im = p(prompt=PROMPT, negative_prompt=neg, height=H, width=W, num_inference_steps=steps, guidance_scale=g,
           latents=pipe._pack_latents(latents, 1, 16, H // 8, W // 8), output_type="pt", callback_on_step_end=cb).images
    ref[name + ".x"], ref[name + ".image"] = last["x"].float(), im.float()
    print(f"{name}: latents max {last['x'].abs().max():.3f}, image {im.min():.3f} .. {im.max():.3f}, std {im.std():.3f}")


run("turbo", pipe, 4, 0.0)
ref["turbo.sigmas"] = pipe.scheduler.sigmas.clone().float()
run("turbo_cfg", pipe, 4, 2.0, NEG)
raw = mk(load_tr(), False)
run("raw", raw, 3, 4.5)
ref["raw.sigmas"] = raw.scheduler.sigmas.clone().float()

# ---- 16-bit storage: every linear weight rounded to BF16 but the projector's ----
def round16(m, blocks=True):
    with torch.no_grad():
        for n, p in m.named_parameters():
            if n.endswith(".weight") and "norm" not in n and "projector" not in n and (blocks or not in_block(n)):
                p.copy_(p.to(torch.bfloat16).float())
    return m


run("bf16", mk(round16(load_tr())), 4, 0.0)
run("bf16_cfg", mk(round16(load_tr())), 4, 2.0, NEG)

# ---- FP8 ----
t8 = load_tr()
n8 = 0
with torch.no_grad():
    for n, p in t8.named_parameters():
        if in_block(n):
            s = max(p.abs().max().item(), 1e-12) / 448.0
            s = torch.tensor(s, dtype=torch.float32)
            p.copy_((p / s).to(torch.float8_e4m3fn).float() * s)
            n8 += 1
run("fp8", mk(t8), 4, 0.0)
run("fp8_bf16", mk(round16(t8, False)), 4, 0.0)

# ---- LoRAs ----
S = 0.7
names = [n for n, m in load_tr().named_modules() if isinstance(m, torch.nn.Linear)]
t = load_tr()
pat = "|".join(n.replace(".", r"\.") for n in names)
t.add_adapter(LoraConfig(r=2, lora_alpha=3, alpha_pattern={"to_gate": 5}, target_modules=f"^({pat})$"))
g = torch.Generator().manual_seed(6)
with torch.no_grad():
    for n, p in t.named_parameters():
        if "lora_" in n:
            p.copy_(0.12 * torch.randn(p.shape, generator=g))
Krea2LoraLoaderMixin.save_lora_weights(out, transformer_lora_layers=get_peft_model_state_dict(t), weight_name="lora.peft.safetensors",
                                       transformer_lora_adapter_metadata=t.peft_config["default"].to_dict())

ATT = {"to_q": "wq", "to_k": "wk", "to_v": "wv", "to_out.0": "wo", "to_gate": "gate"}
TOP = {"img_in": "first", "final_layer.linear": "last.linear", "time_embed.linear_1": "tmlp.0", "time_embed.linear_2": "tmlp.2",
       "time_mod_proj": "tproj.1", "txt_in.linear_1": "txtmlp.1", "txt_in.linear_2": "txtmlp.3", "text_fusion.projector": "txtfusion.projector"}


def original(n):
    if n in TOP:
        return TOP[n]
    n = n.replace("transformer_blocks.", "blocks.").replace("text_fusion.", "txtfusion.").replace(".ff.", ".mlp.")
    for a, b in ATT.items():
        if n.endswith(".attn." + a):
            n = n[: -len(a)] + b
    return n


mods = dict(load_tr().named_modules())
sd = {}
for i, n in enumerate(names):
    m = mods[n]
    k = "diffusion_model." + original(n)
    sd[k + ".lora_A.weight"] = 0.15 * torch.randn(3, m.in_features, generator=g)
    sd[k + ".lora_B.weight"] = 0.15 * torch.randn(m.out_features, 3, generator=g)
save_file(sd, os.path.join(out, "lora.orig.safetensors"))
for case in ("peft", "orig"):
    p = mk(load_tr())
    p.load_lora_weights(out, weight_name=f"lora.{case}.safetensors", adapter_name="a")
    p.set_adapters(["a"], [S])
    n = sum(1 for m in p.transformer.modules() if hasattr(m, "lora_A") and len(m.lora_A))
    assert n == len(names), (case, n, len(names))
    run("lora." + case, p, 4, 0.0)

json.dump({"prompt": PROMPT, "negative": NEG, "height": H, "width": W, "fp8_weights": n8, "lora_modules": len(names),
           "lora_scale": S}, open(os.path.join(out, "ref.json"), "w"), indent=1)
save_file({k: v.contiguous().clone() for k, v in ref.items()}, os.path.join(out, "ref.safetensors"))
total = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(out) for f in fs)
print("fixture bytes", total)
