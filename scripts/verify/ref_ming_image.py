#!/usr/bin/env python3
"""Ming-Image-0.2-Design references (inclusionAI/Ming-Image's own code, CPU)
for diffusion/ming_image_test.go and models/ming_test.go.

    python -I scripts/verify/ref_ming_image.py diffusion/testdata/ming-image-tiny CLONE TOKENIZER [PACKAGES]

CLONE is a checkout of github.com/inclusionAI/Ming-Image, TOKENIZER the
folder with the release's mllm/tokenizer*.json, PACKAGES a folder with
transformers 4.57.1 and diffusers 0.36.0 (the versions the code asks for).

Builds a seeded tiny checkpoint in <out>/repo with the release's layout (no
model_index.json): mllm (BF16, 4 layers, 3 of them with 16 experts, two
vision tensors and an LM head that are not read), connector and mlp (F32),
transformer and vae (BF16, 4-channel), scheduler. The tokenizer is the
release's cut to the bytes, special tokens and merges used here. Writes to
<out>/ref.safetensors:

  ids               the prompt's tokens, system prompt included
  states            the selected hidden states of the prompt, (tokens, 96)
  query             the last hidden state of the learnable tokens
  cond1 / cond2     the connector's condition and the projected prompt states
  dit.*             one transformer call with both
  base / cfg        4 steps at guidance 1 and 2.5: final latents and images
  bf16*             conditions and latents with the connector and the projections rounded
                    to BF16, as 16-bit storage does, computed at F32
  fp8               the transformer's linear weights as `light convert` casts
  fp8_te*           the same of the language model
  buckets           (width, height, internal width, internal height)
  resize.*          an RGBA image through the pipeline's final resizes

and how far the reference itself moves at BF16 (printed and in ref.json).
"""
import json, os, random, shutil, sys

out, clone, tokdir = [os.path.abspath(p) for p in sys.argv[1:4]]
if len(sys.argv) > 4:
    sys.path.insert(0, os.path.abspath(sys.argv[4]))
sys.path.insert(0, clone)
import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from transformers import Qwen2Config, Qwen2ForCausalLM
from diffusers import FlowMatchEulerDiscreteScheduler

import infer
from bailingmm_utils import process_ratio
from configuration_bailingmm2 import BailingMM2Config
from diffusion.autoencoder_kl_qwenimage import AutoencoderKLQwenImage
from diffusion.transformer import DiffusionTransformer
from inference_profile import load_checkpoint_capabilities
from modeling_bailingmm2 import BailingMM2NativeForConditionalGeneration
from processing_bailingmm2 import load_bailingmm2_processor

repo = os.path.join(out, "repo")
if os.path.exists(out):
    shutil.rmtree(out)
os.makedirs(repo)
PROMPT = 'A poster: "Focus 25", red cube.\n{"size": [64, 48]}'
SYSTEM = "<role>SYSTEM</role>你是一个友好的AI助手。\n\ndetailed thinking off<|role_end|><role>HUMAN</role>"
TEXT = SYSTEM + PROMPT + "<|role_end|><role>ASSISTANT</role>"


# ---- tokenizer ----
def cut_tokenizer(src, text, dst):
    tj = json.load(open(os.path.join(src, "tokenizer.json"), encoding="utf-8"))
    cfg = json.load(open(os.path.join(src, "tokenizer_config.json"), encoding="utf-8"))
    full = Tokenizer.from_file(os.path.join(src, "tokenizer.json"))
    vocab, merges = tj["model"]["vocab"], [m.split(" ") if isinstance(m, str) else m for m in tj["model"]["merges"]]
    rank = {tuple(m): i for i, m in enumerate(merges)}
    special = {int(i): t for i, t in cfg["added_tokens_decoder"].items()}
    used = set()
    for s in special.values():
        text = text.replace(s["content"], "\0")
    for part in text.split("\0"):
        for word, _ in full.pre_tokenizer.pre_tokenize_str(full.normalizer.normalize_str(part) if part else part):
            p = list(word)
            while len(p) > 1:
                best = min(((rank.get((a, b), 1 << 40), i) for i, (a, b) in enumerate(zip(p, p[1:]))))
                if best[0] == 1 << 40:
                    break
                used.add(best[0])
                p[best[1]:best[1] + 2] = [p[best[1]] + p[best[1] + 1]]
    words = [w for w, i in sorted(vocab.items(), key=lambda kv: kv[1]) if len(w) == 1]
    keep = [merges[i] for i in sorted(used)]
    words += [w for w in dict.fromkeys(a + b for a, b in keep) if w not in words]
    tj["model"]["vocab"] = {w: i for i, w in enumerate(words)}
    tj["model"]["merges"] = keep
    added = [t for _, t in sorted(special.items()) if t["content"] in ("<|startoftext|>", "<|endoftext|>", "[CLS]", "[gMASK]", "<|role_end|>", "<role>", "</role>")]
    if tj.get("added_tokens"):
        tj["added_tokens"] = [dict(t, id=len(words) + i) for i, t in enumerate(added)]
    cfg["added_tokens_decoder"] = {str(len(words) + i): t for i, t in enumerate(added)}
    cfg["additional_special_tokens"] = ["<role>", "</role>"]
    cfg.pop("chat_template", None)
    os.makedirs(dst, exist_ok=True)
    json.dump(tj, open(os.path.join(dst, "tokenizer.json"), "w", encoding="utf-8"), ensure_ascii=False)
    json.dump(cfg, open(os.path.join(dst, "tokenizer_config.json"), "w", encoding="utf-8"), ensure_ascii=False)
    sm = json.load(open(os.path.join(src, "special_tokens_map.json"), encoding="utf-8"))
    sm["additional_special_tokens"] = ["<role>", "</role>"]
    json.dump(sm, open(os.path.join(dst, "special_tokens_map.json"), "w", encoding="utf-8"))
    shutil.copy(os.path.join(src, "preprocessor_config.json"), dst)
    return len(words) + len(added)


mllm = os.path.join(repo, "mllm")
V = cut_tokenizer(tokdir, TEXT, mllm)
print("vocabulary", V)
processor = load_bailingmm2_processor(mllm)
full = load_bailingmm2_processor(tokdir)
messages = infer._build_messages("text-to-image", PROMPT, None)
text = processor.apply_chat_template(messages, add_generation_prompt=True)
assert text == TEXT, (text, TEXT)
cut_ids, full_ids = processor.tokenizer(text).input_ids, full.tokenizer(text).input_ids
assert processor.tokenizer.convert_ids_to_tokens(cut_ids) == full.tokenizer.convert_ids_to_tokens(full_ids)
print(len(cut_ids), "prompt tokens")


def fill(m, seed, std):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for n, p in m.named_parameters():
            base = 1.0 if p.dim() == 1 and "norm" in n and "bias" not in n else 0.0
            p.copy_(std(n, p) * torch.randn(p.shape, generator=g) + base)


def to_dtype(path, dt):
    save_file({k: v.to(dt).contiguous() for k, v in load_file(path).items()}, path, metadata={"format": "pt"})


# ---- language model ----
H = 32
llm = dict(vocab_size=V + 8, hidden_size=H, intermediate_size=48, num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=1,
           head_dim=128, rms_norm_eps=1e-6, rope_theta=600000, partial_rotary_factor=0.5, rope_scaling={"type": "video_rope", "factor": None},
           use_qkv_bias=False, use_bias=False, first_k_dense_replace=1, moe_intermediate_size=16, num_experts=16, num_experts_per_tok=3, n_group=4,
           topk_group=2, num_shared_experts=1, routed_scaling_factor=2.5, router_type="MultiRouter", hidden_act="silu", norm_topk_prob=True,
           max_position_embeddings=4096, tie_word_embeddings=False, pad_token_id=0, eos_token_id=V - 3, image_patch_token=V, image_start_token=V + 1,
           image_end_token=V + 2, video_patch_token=V + 3, video_start_token=V + 4, video_end_token=V + 5, spatial_merge_size=2, tokens_per_second=2,
           output_router_logits=False, embedding_dropout=0.0, attention_dropout=0.0, output_dropout=0.0, use_cache=True, use_sliding_window=False,
           sliding_window=4096, max_window_layers=28, norm_head=False, norm_softmax=False, model_type="bailing_moe_v2",
           architectures=["BailingMoeV2ForCausalLM"])
vision = dict(depth=1, hidden_size=16, intermediate_size=16, num_heads=2, out_hidden_size=8, patch_size=14, spatial_merge_size=2,
              spatial_patch_size=14, temporal_patch_size=2, window_size=112, fullatt_block_indexes=[0], in_chans=3)
cfg = BailingMM2Config(mlp_depth=2, llm_config=llm, vision_config=vision)
cfg._attn_implementation = "eager"
model = BailingMM2NativeForConditionalGeneration(cfg).eval()
fill(model, 1, lambda n, p: 0.2 if "norm" in n else 0.1 if "expert_bias" in n else 0.5 if "gate.weight" in n or "word_emb" in n else 0.14)
model.save_pretrained(mllm)
raw = json.load(open(os.path.join(mllm, "config.json")))
raw.update(architectures=["BailingMM2NativeForConditionalGeneration"], model_type="bailingmm_moe_v2_lite")
json.dump(raw, open(os.path.join(mllm, "config.json"), "w"), indent=1)
weights = os.path.join(mllm, "model.safetensors")
sd = load_file(weights)
vit = {k: v for k, v in sd.items() if k.startswith(("vision.", "linear_proj."))}
keep = {k: v.to(torch.bfloat16).contiguous() for k, v in sd.items() if k not in vit}
keep["vision.blocks.0.attn.proj.weight"] = vit["vision.blocks.0.attn.proj.weight"].to(torch.bfloat16)
keep["linear_proj.0.bias"] = vit["linear_proj.0.bias"].to(torch.bfloat16)
save_file(keep, weights, metadata={"format": "pt"})

# ---- connector and projections ----
D, C, SCALE = 32, 40, 4
conn = Qwen2ForCausalLM(Qwen2Config(vocab_size=16, hidden_size=C, intermediate_size=56, num_hidden_layers=2, num_attention_heads=4,
                                    num_key_value_heads=2, rms_norm_eps=1e-6, rope_theta=1000000.0, tie_word_embeddings=True)).eval()
fill(conn, 2, lambda n, p: 0.2 if "norm" in n else 0.15)
conn.save_pretrained(os.path.join(repo, "connector"))
g = torch.Generator().manual_seed(3)
rnd = lambda std, *s: std * torch.randn(*s, generator=g)
CAP = 24
mlp = {"proj_in.weight": rnd(0.2, C, H), "proj_in.bias": rnd(0.1, C), "proj_out.weight": rnd(0.15, CAP, C), "proj_out.bias": rnd(0.1, CAP),
       "proj_directvlm.0.weight": 1 + rnd(0.2, 3 * H), "proj_directvlm.1.weight": rnd(0.1, D, 3 * H), "proj_directvlm.1.bias": rnd(0.1, D),
       f"query_tokens_dict.{SCALE}x{SCALE}": rnd(0.5, SCALE * SCALE, H)}
os.makedirs(os.path.join(repo, "mlp"))
save_file(mlp, os.path.join(repo, "mlp", "model.safetensors"), metadata={"format": "pt"})
json.dump(dict(use_identity_mlp=True, use_vlm_directvlm_condition=True, use_learnable_token_condition=True, diffusion_c_input_dim=CAP,
               text_encoder_norm=False, connector_norm=False, img_gen_scales=[SCALE], selected_hidden_states_layers=[1, 2, 4],
               diffusion_inner_dim=D), open(os.path.join(repo, "mlp", "config.json"), "w"), indent=1)

# ---- transformer, VAE, scheduler ----
tr = DiffusionTransformer(all_patch_size=(2,), all_f_patch_size=(1,), in_channels=16, dim=D, n_layers=2, n_refiner_layers=1, n_heads=2,
                          n_kv_heads=2, norm_eps=1e-5, qk_norm=True, cap_feat_dim=CAP, rope_theta=256.0, t_scale=1000.0, axes_dims=[4, 6, 6],
                          axes_lens=[512, 64, 64], alignment_padding_mode="zero_masked", multi_frame_output=False).eval()
fill(tr, 4, lambda n, p: 0.2 if "norm" in n else 0.22 if not n.startswith("t_embedder") else 0.03)
tdir = os.path.join(repo, "transformer")
tr.save_pretrained(tdir)
tf = os.path.join(tdir, "diffusion_pytorch_model.safetensors")
to_dtype(tf, torch.bfloat16)
vae = AutoencoderKLQwenImage(base_dim=4, z_dim=16, num_res_blocks=1, input_channels=4, latents_mean=None, latents_std=None).eval()
fill(vae, 5, lambda n, p: 0.1 if "norm" in n or p.dim() < 2 else (4.0 if n == "decoder.conv_in.weight" else 1.0) / (p[0].numel() ** 0.5))
vae.save_pretrained(os.path.join(repo, "vae"))
vf = os.path.join(repo, "vae", "diffusion_pytorch_model.safetensors")
to_dtype(vf, torch.bfloat16)
vae_full = load_file(vf)
vc = json.load(open(os.path.join(repo, "vae", "config.json")))
vc.update(scaling_factor=8.0064, shift_factor=0.0)
json.dump(vc, open(os.path.join(repo, "vae", "config.json"), "w"), indent=1)
FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, use_dynamic_shifting=False, shift=6.0).save_pretrained(os.path.join(repo, "scheduler"))


# ---- runs ----
def load(dt=torch.float32):
    m = BailingMM2NativeForConditionalGeneration.from_pretrained(repo, torch_dtype=dt, attn_implementation="eager", load_image_gen=True,
                                                                 image_gen_device="cpu")
    m = m.to(dtype=dt).eval()
    m.diffusion_loss.pipelines.set_progress_bar_config(disable=True)
    return m


LH, LW = 8, 6
latents = torch.randn(1, 16, LH, LW, generator=torch.Generator().manual_seed(7))
ref = {"latents": latents, "ids": torch.tensor(cut_ids, dtype=torch.int64)}
inputs = processor(text=[text], images=None, videos=None, return_tensors="pt", image_gen_highres=1024, image_gen_aspect_ratio=None,
                   image_gen_ref_images=None, image_gen_input_channels=4)
assert inputs["input_ids"][0].tolist() == cut_ids


def condition(m, keep=None):
    got, fwd = {}, m.model.forward

    def forward(**k):  # called as a method, so a hook does not see it
        o = fwd(**k)
        got["hs"] = o.hidden_states
        return o
    m.model.forward = forward
    with torch.no_grad():
        c1, _, c2, _ = m.generate(**{k: v for k, v in inputs.items() if k in ("input_ids", "attention_mask")}, image_gen=True,
                                  image_gen_task="text-to-image", image_gen_only_extract_hidden_states=True)
    del m.model.forward
    if keep is not None:
        n, hs = len(cut_ids), got["hs"]
        keep["states"] = torch.cat([hs[i][0, :n] for i in (1, 2, 4)], -1).float()
        keep["query"] = hs[-1][0, n + 1:n + 1 + SCALE * SCALE].float()
    return c1, c2


def run(name, m, cfg_scale, steps=4, cond=None):
    c1, c2 = cond or condition(m)
    dl = m.diffusion_loss
    got = {}
    prep, dec = dl.pipelines.prepare_latents, dl.vae.decode
    dl.pipelines.prepare_latents = lambda *a, **k: latents.clone()

    def decode(z, **k):
        got["z"] = z.detach().float()
        r = dec(z, **k)
        got["x"] = (r[0] if isinstance(r, tuple) else r.sample).detach().float()
        return r
    dl.vae.decode = decode
    try:
        with torch.no_grad():
            dl.sample(encoder_hidden_states=c1, directvlm_hidden_states=c2, steps=steps, cfg=cfg_scale, height=8 * LH, width=8 * LW)
    finally:
        dl.pipelines.prepare_latents = prep
        del dl.vae.decode
    x = (got["z"] * 8.0064)
    x = x[:, :, 0] if x.dim() == 5 else x
    im = got["x"]
    im = (im[:, :, 0] if im.dim() == 5 else im) / 2 + 0.5
    im = im.clamp(0, 1)
    print(f"{name}: latents max {x.abs().max():.3f}, image {im.min():.3f} .. {im.max():.3f}, std {im.std():.3f}, {tuple(im.shape)}", flush=True)
    return x, im, dl.noise_scheduler.sigmas.clone().float()


def record(name, *a, image=False, **k):
    x, im, s = run(name, *a, **k)
    ref[name + ".x"] = x
    if image:
        ref[name + ".image"] = im
    return s


m = load()
c1, c2 = condition(m, ref)
ref["cond1"], ref["cond2"] = c1[0], c2[0]
ref["sigmas"] = record("base", m, 1.0, image=True)
record("cfg", m, 2.5, image=True)
print("guidance moves the latents by", (ref["cfg.x"] - ref["base.x"]).abs().max().item())
with torch.no_grad():
    x = torch.randn(16, 1, LH, LW, generator=torch.Generator().manual_seed(8))
    ref["dit.x"] = x[:, 0]
    ref["dit.out"] = m.diffusion_loss.train_model.transformer(x=[x], t=torch.tensor([0.3]), cap_feats=[c1[0]], cap_feats_2=[c2[0]],
                                                              return_dict=False)[0][0][:, 0]
for k in (0, 1):  # both of them are no guidance
    a = run("guidance %d" % k, m, float(k))[0]
    assert torch.equal(a, ref["base.x"]), k

with torch.no_grad():
    for mod in (m.connector, m.proj_in, m.proj_out, m.proj_directvlm):
        for n, p in mod.named_parameters():
            if p.dim() == 2:
                p.copy_(p.to(torch.bfloat16).float())
c = condition(m)
ref["bf16.cond1"], ref["bf16.cond2"] = c[0][0], c[1][0]
record("bf16", m, 1.0)
record("bf16_cfg", m, 2.5)


def cast8(mod, want):
    n = 0
    with torch.no_grad():
        for k, p in mod.named_parameters():
            if p.dim() == 2 and k.endswith(".weight") and want(k):
                s = torch.tensor(max(p.abs().max().item(), 1e-12) / 448.0, dtype=torch.float32)
                p.copy_((p / s).to(torch.float8_e4m3fn).float() * s)
                n += 1
    return n


f8 = load()
n_tr = cast8(f8.diffusion_loss.train_model.transformer, lambda k: True)
record("fp8", f8, 1.0)
f8 = load()
n_te = cast8(f8.model, lambda k: "word_embeddings" not in k and "gate.weight" not in k and "lm_head" not in k)
c = condition(f8)
ref["fp8_te.cond1"], ref["fp8_te.cond2"] = c[0][0], c[1][0]
record("fp8_te", f8, 1.0, cond=c)

# The reference at BF16, as it runs: how far it moves from F32.
b = load(torch.bfloat16)
got = {}
bc = condition(b, got)
got["cond1"], got["cond2"] = bc[0][0].float(), bc[1][0].float()
drift = {k: (v - ref[k]).abs().max().item() for k, v in got.items()}
for name, gs in (("base", 1.0), ("cfg", 2.5)):
    x, im, _ = run(name + " at bf16", b, gs)
    drift[name + ".x"], drift[name + ".image"] = (x - ref[name + ".x"]).abs().max().item(), (im - ref[name + ".image"]).abs().max().item()
print("reference at bf16 against f32:", drift)

# ---- sizes ----
random.seed(9)
sizes = [(2048, 2048), (1024, 1024), (2560, 1440), (2432, 1824), (1664, 2496), (1920, 1080), (1536, 1536), (1520, 1536), (512, 512), (4096, 1024),
         (1024, 4096), (768, 1344), (3000, 1000), (832, 1248), (1600, 1200)]
while len(sizes) < 400:
    w, h = random.randrange(256, 3200), random.randrange(256, 3200)
    if 0.25 <= w / h <= 4:
        sizes.append((w, h))
rows = []
for w, h in sizes:
    ow, oh, res = infer.resolve_t2i_size("text-to-image", None, w, h)
    assert (ow, oh) == (w, h)
    ar = w / h if w != h else None
    inp = processor(text=[text], images=None, videos=None, return_tensors="pt", image_gen_highres=res, image_gen_aspect_ratio=ar,
                    image_gen_ref_images=None, image_gen_input_channels=4)
    gh, gw = int(inp["image_gen_height"][0]), int(inp["image_gen_width"][0])
    (ih, iw), (rh, rw) = process_ratio(ori_h=gh, ori_w=gw, highres=res)
    rows.append([w, h, iw, ih, rw, rh])
ref["buckets"] = torch.tensor(rows, dtype=torch.int64)
print("first buckets", rows[:8])

# ---- the final resize (Pillow, RGBA) ----
# Smaller both ways: Pillow 13 resizes the height first when only that shrinks,
# the release pins 10.4, which always starts with the width.
src = np.random.default_rng(10).integers(0, 256, (24, 32, 4), dtype=np.uint8)
src[4:12, 3:20, 3] = 0
ref["resize.in"] = torch.from_numpy(src.copy())
ref["resize.out"] = torch.from_numpy(np.array(Image.fromarray(src, "RGBA").resize((27, 19), Image.Resampling.LANCZOS)))

# The encoder half of the VAE is not used (text to image).
save_file({k: v for k, v in vae_full.items() if not k.startswith(("encoder.", "quant_conv."))}, vf, metadata={"format": "pt"})
json.dump({"prompt": PROMPT, "height": 8 * LH, "width": 8 * LW, "steps": 4, "fp8_transformer": n_tr, "fp8_encoder": n_te,
           "bf16_drift": drift}, open(os.path.join(out, "ref.json"), "w"), indent=1)
save_file({k: v.contiguous().clone() for k, v in ref.items()}, os.path.join(out, "ref.safetensors"))
for d, _, fs in os.walk(out):
    for f in fs:
        print(os.path.getsize(os.path.join(d, f)), os.path.relpath(os.path.join(d, f), out))
print("fixture bytes", sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(out) for f in fs))
