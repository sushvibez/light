#!/usr/bin/env python3
"""GLM-Image references (diffusers 0.42.1 + transformers 5.21, CPU, F32) for
diffusion/glm_image_test.go and models/glm_image_test.go.

    python -I scripts/verify/ref_glm_image.py diffusion/testdata/glm-image-tiny [processor folder]

Builds a seeded tiny GlmImagePipeline in <out>/pipe with zai-org/GLM-Image's
layout: a GlmImageForConditionalGeneration (BF16: decoder, vision tower and
VQ codebook of 64 codes), a T5 glyph encoder over ByT5's 384 bytes (F32), a
GlmImageTransformer2DModel (BF16), an AutoencoderKL without attention (BF16)
and a cut-down tokenizer: the codes, the 256 bytes, the special tokens and
the merges the texts here use. The release's tokenizer.json comes from the
Hub (24 MB), or from the given folder. Writes to <out>/ref.safetensors:

  t2i.ids / pos     the prompt's tokens, and the positions (3, tokens) of
                    the prompt and of the image tokens after it
  t2i.tokens        the greedy image tokens (preview, then image)
  t2i.logits        the logits each of them came from
  edit.*            the same with two source images (img0 / img1, H W 3 bytes),
                    their patches, vision features and VQ codes
  glyph<i>          glyph encoder states of prompts with 0, 1 and 2 quoted texts
  sched.*           sigmas and timesteps, 4 steps at 64 x 96 and 50 at 1024 x 1024
  dit.*             transformer calls: conditional, with the prior dropped, and
                    both after two source images wrote their keys and values
  vae.mean          the encoder on img1
  latents, t2i.x / t2i.image, nocfg.*, fp8.*, edit.x / edit.image
                    whole pipelines from one noise: guidance 1.5, 1, the block
                    weights cast to scaled float8_e4m3fn, and the edit

The image tokens are drawn greedily among the codes (the pipeline samples).
The installed pair of libraries cannot edit: GlmImagePipeline passes the
concatenated features to get_image_tokens, which now takes a list of grids;
compat() below puts the two back together.
"""
import json, os, shutil, sys
import numpy as np
import torch
from PIL import Image
from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler, GlmImagePipeline, GlmImageTransformer2DModel
from diffusers.models.transformers.transformer_glm_image import GlmImageKVCache
from diffusers.pipelines.glm_image.pipeline_glm_image import calculate_shift
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from transformers import ByT5Tokenizer, GlmImageConfig, GlmImageForConditionalGeneration, GlmImageProcessor, T5Config, T5EncoderModel

out = sys.argv[1]
pipe_dir = os.path.join(out, "pipe")
if os.path.exists(out):
    shutil.rmtree(out)
os.makedirs(pipe_dir)
C = 64  # codes
VV = C + 8  # vision vocabulary
H, W = 64, 96
PROMPT = 'a sign that says "OK 7" on a wall'
EDIT = "make the first image look like the second"
GLYPHS = ["a red cube", PROMPT, "a poster with 'GLM' and \u201c\u56fe\u50cf\u201d"]
GRIDS = ["2 3", "13 19", "16 16", "32 32", "36 24"]
DIT = "<|dit_token_%d|>"


# ---- tokenizer ----
def cut_tokenizer(src, texts, dst):
    full = Tokenizer.from_file(os.path.join(src, "tokenizer.json"))
    tj = json.load(open(os.path.join(src, "tokenizer.json"), encoding="utf-8"))
    vocab = tj["model"]["vocab"]
    merges = [m.split(" ") if isinstance(m, str) else m for m in tj["model"]["merges"]]
    rank = {tuple(m): i for i, m in enumerate(merges)}
    used = set()
    for text in texts:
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
    # The codes first, then the two markers the release calls 16384 and 16385.
    codes = [DIT % i for i in range(C)] + [DIT % (16384 + i) for i in range(VV - C)]
    words = codes + words
    tj["model"]["vocab"] = {w: i for i, w in enumerate(words)}
    tj["model"]["merges"] = keep
    proto = tj["added_tokens"][0]
    added = [dict(proto, id=i, content=c) for i, c in enumerate(codes)]
    added += [dict(proto, id=len(words) + i, content=c) for i, c in enumerate(["<|endoftext|>", "<sop>", "<eop>"])]
    tj["added_tokens"] = added
    image = len(words) + 3
    os.makedirs(dst)
    json.dump(tj, open(os.path.join(dst, "tokenizer.json"), "w", encoding="utf-8"), ensure_ascii=False)
    # As the release, <|image|> is in tokenizer_config.json only.
    json.dump({"tokenizer_class": "PreTrainedTokenizer", "eos_token": DIT % 16385, "bos_token": DIT % 16384, "pad_token": DIT % 16385,
               "image_token": "<|image|>", "grid_bos_token": "<sop>", "grid_eos_token": "<eop>", "padding_side": "left",
               "clean_up_tokenization_spaces": False, "model_max_length": 65536, "processor_class": "GlmImageProcessor",
               "added_tokens_decoder": {str(image): {"content": "<|image|>", "lstrip": False, "normalized": False, "rstrip": False,
                                                     "single_word": False, "special": True}}},
              open(os.path.join(dst, "tokenizer_config.json"), "w"))
    cut = Tokenizer.from_file(os.path.join(dst, "tokenizer.json"))
    for text in texts:
        a, b = cut.encode(text).tokens, full.encode(text).tokens
        assert a == b, (a, b)
    return image


if len(sys.argv) > 2:
    src = sys.argv[2]
else:
    from huggingface_hub import hf_hub_download
    for f in ("chat_template.jinja", "preprocessor_config.json", "tokenizer.json"):
        src = os.path.dirname(hf_hub_download("zai-org/GLM-Image", "processor/" + f))
proc_dir = os.path.join(pipe_dir, "processor")
IMAGE = cut_tokenizer(src, [PROMPT, EDIT, "a red cube"] + GRIDS, proc_dir)
shutil.copy(os.path.join(src, "chat_template.jinja"), proc_dir)
pp = json.load(open(os.path.join(src, "preprocessor_config.json")))
pp.update(min_pixels=64 * 64, max_pixels=512 * 512)  # short side >= 64, long side <= 512
json.dump(pp, open(os.path.join(proc_dir, "preprocessor_config.json"), "w"), indent=1)
processor = GlmImageProcessor.from_pretrained(proc_dir)
print("vocabulary", IMAGE + 1, "image processor", type(processor.image_processor).__name__)


# ---- weights ----
def fill(m, seed, gain=1.0):
    """Random weights that keep a layer's output about its input's size."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for n, p in m.named_parameters():
            r = torch.randn(p.shape, generator=g)
            if p.dim() < 2:
                p.copy_(0.1 * r + (1.0 if "norm" in n and n.endswith("weight") else 0.0))
            elif "embed" in n and "proj" not in n and "time" not in n:
                p.copy_(r)
            else:
                p.copy_(gain * r / p[0].numel() ** 0.5)


def bf16_file(path):
    save_file({k: v.to(torch.bfloat16).contiguous() for k, v in load_file(path).items()}, path, metadata={"format": "pt"})


cfg = GlmImageConfig(
    text_config=dict(vocab_size=IMAGE + 1, vision_vocab_size=VV, hidden_size=64, intermediate_size=96, num_hidden_layers=2,
                     num_attention_heads=4, num_key_value_heads=2, rms_norm_eps=1e-5, max_position_embeddings=4096, eos_token_id=C + 1,
                     pad_token_id=IMAGE, rope_parameters=dict(rope_type="default", rope_theta=10000, mrope_section=[1, 1, 2],
                                                              partial_rotary_factor=0.5)),
    vision_config=dict(depth=2, hidden_size=32, num_heads=4, intermediate_size=48, image_size=64, patch_size=16),
    vq_config=dict(embed_dim=24, num_embeddings=C, latent_channels=32),
    image_token_id=IMAGE, image_start_token_id=C, image_end_token_id=C + 1)
ar = GlmImageForConditionalGeneration(cfg).eval()
fill(ar, 1)
ar.generation_config.update(do_sample=True, temperature=0.9, top_p=0.75, top_k=VV, eos_token_id=C + 1, pad_token_id=IMAGE)
ar_dir = os.path.join(pipe_dir, "vision_language_encoder")
ar.save_pretrained(ar_dir)
bf16_file(os.path.join(ar_dir, "model.safetensors"))
print("AR keys", [k for k in load_file(os.path.join(ar_dir, "model.safetensors")) if ".1." not in k and "blocks.0" not in k and "layers.0" not in k])

te = T5EncoderModel(T5Config(vocab_size=384, d_model=48, d_kv=8, d_ff=64, num_layers=2, num_heads=6, feed_forward_proj="gated-gelu",
                             dense_act_fn="gelu_new", tie_word_embeddings=False, is_encoder_decoder=False, use_cache=False,
                             layer_norm_epsilon=1e-6)).eval()
fill(te, 2)
te.save_pretrained(os.path.join(pipe_dir, "text_encoder"))

tr = GlmImageTransformer2DModel(patch_size=2, in_channels=16, out_channels=16, num_layers=2, attention_head_dim=16, num_attention_heads=4,
                                text_embed_dim=48, time_embed_dim=32, condition_dim=16, prior_vq_quantizer_codebook_size=C).eval()
fill(tr, 3)
tdir = os.path.join(pipe_dir, "transformer")
tr.save_pretrained(tdir)
bf16_file(os.path.join(tdir, "diffusion_pytorch_model.safetensors"))

release = [[-0.2080078125, 1.875, -0.470703125, -1.265625, -1.421875, 0.77734375, -0.3671875, -0.9453125, 0.318359375, 0.7734375,
            -0.1884765625, -0.022216796875, -0.220703125, -1.59375, -0.81640625, -0.255859375],
           [3.0625, 2.203125, 2.265625, 4.84375, 2.5, 3.9375, 2.203125, 3.03125, 2.1875, 2.046875, 2.71875, 2.390625, 2.390625, 2.453125,
            2.25, 2.15625]]
vae = AutoencoderKL(in_channels=3, out_channels=3, down_block_types=["DownEncoderBlock2D"] * 4, up_block_types=["UpDecoderBlock2D"] * 4,
                    block_out_channels=[32, 32, 64, 64], layers_per_block=1, latent_channels=16, norm_num_groups=32, sample_size=1024,
                    mid_block_add_attention=False, use_quant_conv=False, use_post_quant_conv=False, latents_mean=release[0],
                    latents_std=release[1]).eval()
fill(vae, 4, 0.7)
vae.save_pretrained(os.path.join(pipe_dir, "vae"))
bf16_file(os.path.join(pipe_dir, "vae", "diffusion_pytorch_model.safetensors"))

FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True, time_shift_type="linear", base_shift=0.25, max_shift=0.75,
                                base_image_seq_len=256, max_image_seq_len=4096).save_pretrained(os.path.join(pipe_dir, "scheduler"))
json.dump({"_class_name": "GlmImagePipeline", "text_encoder": ["transformers", "T5EncoderModel"],
           "vision_language_encoder": ["transformers", "GlmImageForConditionalGeneration"],
           "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"], "tokenizer": ["transformers", "ByT5Tokenizer"],
           "processor": ["transformers", "GlmImageProcessor"], "transformer": ["diffusers", "GlmImageTransformer2DModel"],
           "vae": ["diffusers", "AutoencoderKL"]}, open(os.path.join(pipe_dir, "model_index.json"), "w"), indent=2)

# ---- reload everything from the files, at F32 ----
ar = GlmImageForConditionalGeneration.from_pretrained(ar_dir, dtype=torch.float32).eval()
te = T5EncoderModel.from_pretrained(os.path.join(pipe_dir, "text_encoder"), dtype=torch.float32).eval()
vae = AutoencoderKL.from_pretrained(os.path.join(pipe_dir, "vae"), torch_dtype=torch.float32).eval()
load_tr = lambda: GlmImageTransformer2DModel.from_pretrained(tdir, torch_dtype=torch.float32).eval()

gen0 = ar.generate
last = {}


def greedy(**kw):
    kw.update(do_sample=False, temperature=None, top_p=None, top_k=None, suppress_tokens=list(range(C, VV)),
              return_dict_in_generate=True, output_logits=True)
    r = gen0(**kw)
    T = kw["input_ids"].shape[1]
    last.update(ids=kw["input_ids"][0].clone(), tokens=r.sequences[0, T:].clone(), logits=torch.cat(r.logits).float(),
                pixels=kw.get("pixel_values"), grids=kw["image_grid_thw"].clone())
    pos, _ = ar.model.get_rope_index(kw["input_ids"], image_grid_thw=kw["image_grid_thw"], images_per_sample=kw["images_per_sample"],
                                     attention_mask=kw["attention_mask"])
    last["pos"] = torch.cat([pos[:, 0], ar.model._cached_decode_position_ids[0]], dim=1)
    return r.sequences


def compat(ar):
    """What the pipeline expects of get_image_features / get_image_tokens."""
    feats = ar.model.get_image_features

    def get_image_features(pixel_values, grids=None, **k):
        if grids is None:
            return feats(pixel_values, **k)  # generate()'s own call
        r = feats(pixel_values, grids)
        r.pooler_output = [p.flatten(1).T for p in r.pooler_output]  # (patches, width) each
        last["features"] = torch.cat(r.pooler_output)
        return r

    def get_image_tokens(x, grids):
        parts = torch.split(x, grids.prod(-1).tolist())
        ids = ar.model.get_image_tokens([p.T.reshape(-1, int(g[1]), int(g[2])) for p, g in zip(parts, grids)])
        last["codes"] = ids.reshape(-1)
        return last["codes"]

    ar.get_image_features, ar.get_image_tokens = get_image_features, get_image_tokens


ar.generate = greedy
compat(ar)


def mk(t):
    p = GlmImagePipeline(tokenizer=ByT5Tokenizer(), processor=processor, text_encoder=te, vision_language_encoder=ar, vae=vae,
                         transformer=t, scheduler=FlowMatchEulerDiscreteScheduler.from_pretrained(os.path.join(pipe_dir, "scheduler")))
    p.set_progress_bar_config(disable=True)
    return p


pipe = mk(load_tr())
ref = {}
rng = np.random.default_rng(5)
ims = []
for i, (h, w) in enumerate(((64, 64), (96, 64))):  # smooth pictures with some noise
    y, x = np.mgrid[0:h, 0:w]
    a = np.stack([127 + 100 * np.sin(x / (9 + 4 * i) + c) * np.cos(y / (13 - 3 * i) + i) for c in range(3)], -1) + rng.normal(0, 12, (h, w, 3))
    a = a.clip(0, 255).astype(np.uint8)
    ims.append(Image.fromarray(a))
    ref[f"img{i}"] = torch.from_numpy(a.copy())

latents = torch.randn(1, 16, H // 8, W // 8, generator=torch.Generator().manual_seed(6))
ref["latents"] = latents


def run(name, p, g, prompt=PROMPT, image=None):
    x = {}

    def cb(_, i, t, kw):
        x["x"] = kw["latents"].clone()
        return {}

    with torch.no_grad():
        im = p(prompt=prompt, image=image, height=H, width=W, num_inference_steps=4, guidance_scale=g, latents=latents.clone(),
               output_type="pt", callback_on_step_end=cb).images
    ref[name + ".x"], ref[name + ".image"] = x["x"].float(), im.float()
    print(f"{name}: latents max {x['x'].abs().max():.3f}, image {im.min():.3f} .. {im.max():.3f}, std {im.std():.3f}, "
          f"{len(set(last['tokens'].tolist()))} different image tokens of {len(last['tokens'])}")


def ar_refs(name):
    # The last token is the end marker's slot: the pipeline drops it.
    n = last["tokens"].shape[0] - 1
    ref[name + ".ids"], ref[name + ".tokens"], ref[name + ".logits"] = last["ids"], last["tokens"][:n], last["logits"][:n]
    ref[name + ".pos"] = last["pos"]


run("t2i", pipe, 1.5)
ar_refs("t2i")
ref["sched.sigmas"], ref["sched.timesteps"] = pipe.scheduler.sigmas.clone().float(), pipe.scheduler.timesteps.clone().float()
run("nocfg", pipe, 1.0)

t8 = load_tr()
n8 = 0
with torch.no_grad():
    for n, p in t8.named_parameters():
        if n.startswith("transformer_blocks.") and n.endswith(".weight"):
            s = torch.tensor(max(p.abs().max().item(), 1e-12) / 448.0, dtype=torch.float32)
            p.copy_((p / s).to(torch.float8_e4m3fn).float() * s)
            n8 += 1
run("fp8", mk(t8), 1.5)

run("edit", pipe, 1.5, EDIT, ims)
ar_refs("edit")
ref["edit.pixels"], ref["edit.grids"], ref["edit.features"], ref["edit.codes"] = last["pixels"], last["grids"], last["features"], last["codes"]

with torch.no_grad():
    for i, p in enumerate(GLYPHS):
        ref[f"glyph{i}"] = pipe._get_glyph_embeds(p)[0]
    ref["glyph_none"] = pipe._get_glyph_embeds("")[0]
    x1 = torch.from_numpy(np.asarray(ims[1]).copy()).permute(2, 0, 1)[None].float() / 127.5 - 1
    ref["vae.mean"] = vae.encode(x1).latent_dist.mode()

    # Transformer calls on a 2 x 3 (12 x 8 latent) grid.
    t = pipe.transformer
    g = torch.Generator().manual_seed(7)
    x = torch.randn(1, 16, 8, 12, generator=g)
    prior = torch.randint(0, C, (1, 24), generator=g)
    ref["dit.x"], ref["dit.prior"] = x, prior
    size = lambda h, w: dict(target_size=torch.tensor([[h, w]], dtype=torch.float32), crop_coords=torch.zeros(1, 2))
    call = lambda emb, drop, ts, kv=None: t(hidden_states=x, encoder_hidden_states=emb, prior_token_id=prior,
                                            prior_token_drop=torch.full_like(prior, drop, dtype=torch.bool), timestep=torch.tensor([ts]),
                                            kv_caches=kv, return_dict=False, **size(64, 96))[0]
    pos_e, neg_e = ref["glyph1"][None], ref["glyph_none"][None]
    ref["dit.cond"], ref["dit.uncond"] = call(pos_e, False, 749.0), call(neg_e, True, 749.0)
    ref["dit.cond0"] = call(pos_e, False, 0.0)
    kv = GlmImageKVCache(num_layers=2)
    kv.set_mode("write")
    for i, (h, w) in enumerate(((8, 8), (12, 8))):
        ref[f"dit.src{i}"] = torch.randn(1, 16, h, w, generator=g)
        ref[f"dit.src{i}.prior"] = torch.randint(0, C, (1, h * w // 4), generator=g)
        t(hidden_states=ref[f"dit.src{i}"], encoder_hidden_states=pos_e[:, :0], prior_token_id=ref[f"dit.src{i}.prior"],
          prior_token_drop=torch.zeros(1, h * w // 4, dtype=torch.bool), timestep=torch.zeros(1), kv_caches=kv, **size(8 * h, 8 * w))
    kv.next_sample()
    kv.set_mode("read")
    ref["dit.read"] = call(pos_e, False, 749.0, kv)

s = FlowMatchEulerDiscreteScheduler.from_pretrained(os.path.join(pipe_dir, "scheduler"))
ts = np.linspace(1000, 1.0, 51)[:-1].astype(np.int64).astype(np.float32)
s.set_timesteps(50, timesteps=ts, sigmas=ts / 1000, mu=calculate_shift(4096, 256, 0.25, 0.75))
ref["sched50.sigmas"], ref["sched50.timesteps"] = s.sigmas.float(), s.timesteps.float()

json.dump({"prompt": PROMPT, "edit_prompt": EDIT, "glyph_prompts": GLYPHS, "height": H, "width": W, "codes": C, "fp8_weights": n8},
          open(os.path.join(out, "ref.json"), "w"), indent=1)
save_file({k: v.contiguous().clone() for k, v in ref.items()}, os.path.join(out, "ref.safetensors"))
print("fixture bytes", sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(out) for f in fs))
