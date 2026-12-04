#!/usr/bin/env python3
"""MiniMax-H3-Image references (diffusers main + transformers, CPU, F32) for
diffusion/minimax_h3_image_test.go.

    python -I scripts/verify/ref_minimax_h3_image.py diffusion/testdata/minimax-h3-image-tiny [<diffusers>/src]

The model is not in a diffusers release yet (0.42.1): pass the src folder of a
checkout (written with eeac7c817dc16f5b65ab3bcbedd05f3c98a3055b).

Builds a seeded tiny MiniMax-H3-Image in <out>/pipe with the layout of
MiniMaxAI/MiniMax-H3-Image's diffusers folders: transformer_diffusers (blocks
BF16, the rest as the release has it; six output heads), vae_diffusers (F32),
text_encoder (Qwen3-VL, BF16, read at layer 2 of 3 where the release reads 50
of 64), and MiniMax-H3's tokenizer cut down to the texts here. Writes to
<out>/ref.safetensors:

  dit.*      one transformer call over a packed edit sequence, every head
  vae.*      decode and encode, whole and in tiles
  t2i        text to image, 64 x 96 pixels
  canvas     the same for 40 x 60 pixels, made on a 64 x 96 canvas
  edit       two reference images, one resized for the VAE, one cropped
  *.bf16     the same runs with the transformer at BF16 (diffusers' own drift)
  *.fp8      the block weights cast to per-tensor-scaled float8_e4m3fn, as
             `light convert` does, at F32
"""
import json, os, shutil, sys

if len(sys.argv) > 2:
    sys.path.insert(0, sys.argv[2])
import numpy as np
import torch
from PIL import Image
from diffusers import AutoencoderKLMiniMaxH3Image, MiniMaxH3ImageTransformer2DModel, MiniMaxH3Scheduler
from diffusers.modular_pipelines import MiniMaxH3ImageBlocks, MiniMaxH3ImageModularPipeline
from diffusers.modular_pipelines.minimax_h3_image.before_denoise import build_image_packed_sequence
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from transformers import AutoProcessor, AutoTokenizer, Qwen3VLConfig, Qwen3VLForConditionalGeneration, Qwen3VLProcessor

out = sys.argv[1]
pipe_dir = os.path.join(out, "pipe")
if os.path.exists(out):
    shutil.rmtree(out)
os.makedirs(pipe_dir)
PROMPT, EDIT = "a red cube on a blue table, studio light", "put the cube of <Picture 1> on the table of <Picture 2>"
REPO, LAYER = "MiniMaxAI/MiniMax-H3", 2
SPECIAL = ("<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>")


def cut_tokenizer(src, texts, dst):
    """The 256 bytes, the special tokens and the merges the texts use."""
    full = Tokenizer.from_file(src)
    tj = json.load(open(src, encoding="utf-8"))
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
    tj["model"]["vocab"] = {w: i for i, w in enumerate(words)}
    tj["model"]["merges"] = keep
    added = [t for t in tj["added_tokens"] if t["content"] in SPECIAL]
    assert len(added) == len(SPECIAL)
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
    return len(words) + len(added), {t["content"]: t["id"] for t in added}


V, SP = cut_tokenizer(hf_hub_download(REPO, "tokenizer/tokenizer.json"), [PROMPT, EDIT, "Picture 1: ", "Picture 2: "],
                      os.path.join(pipe_dir, "tokenizer"))
tok = AutoTokenizer.from_pretrained(os.path.join(pipe_dir, "tokenizer"))
full_proc = AutoProcessor.from_pretrained(REPO, subfolder="processor")
for k, v in (("image_token", "<|image_pad|>"), ("video_token", "<|video_pad|>"), ("vision_start_token", "<|vision_start|>"),
             ("vision_end_token", "<|vision_end|>")):
    if not hasattr(tok, k):
        setattr(tok, k, v)
proc = Qwen3VLProcessor(image_processor=full_proc.image_processor, tokenizer=tok, video_processor=full_proc.video_processor)
assert proc.image_token_id == SP["<|image_pad|>"], (proc.image_token_id, SP)
print("vocabulary", V)


def randomize(m, seed, std):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for n, p in m.named_parameters():
            norm = "norm" in n and n.endswith("weight") and p.ndim == 1
            p.copy_((1 + 0.2 * torch.randn(p.shape, generator=g)) if norm else std * torch.randn(p.shape, generator=g))


def restore(path, want16):
    sd = load_file(path)
    save_file({k: (v.to(torch.bfloat16) if want16(k) else v.float()).contiguous() for k, v in sd.items()}, path, metadata={"format": "pt"})


# ---- components ----
D = 16
F32 = ("proj_in.", "time_embedder.", "pdd_proj_out.")  # the release keeps these at F32
tr = MiniMaxH3ImageTransformer2DModel(num_attention_heads=2, attention_head_dim=16, hidden_size=24, num_layers=2, num_refiner_layers=1,
                                      ffn_dim=40, in_channels=4, patch_size=(1, 2, 2), text_dim=D, freq_dim=32, time_embed_hidden_dim=20,
                                      time_embed_dim=12, rope_freq_dim=2, rope_theta=10000.0, num_pdd_heads=6).eval()
randomize(tr, 1, 0.15)
tdir = os.path.join(pipe_dir, "transformer_diffusers")
tr.save_pretrained(tdir)
restore(os.path.join(tdir, "diffusion_pytorch_model.safetensors"), lambda k: not k.startswith(F32))

g = torch.Generator().manual_seed(2)
vae = AutoencoderKLMiniMaxH3Image(latent_channels=4, block_out_channels=(8, 8, 8, 16, 16, 16), layers_per_block=1, norm_num_groups=4,
                                  decoder_num_layers=2, decoder_num_attention_heads=2, decoder_attention_head_dim=16,
                                  decoder_num_register_tokens=4, decoder_ffn_mult=2,
                                  latents_mean=(0.1 * torch.randn(4, generator=g)).tolist(),
                                  latents_std=(1 + 0.2 * torch.rand(4, generator=g)).tolist()).eval()
randomize(vae, 3, 0.12)
vae.save_pretrained(os.path.join(pipe_dir, "vae_diffusers"))

te = Qwen3VLForConditionalGeneration(Qwen3VLConfig(
    text_config=dict(vocab_size=V, hidden_size=D, intermediate_size=32, num_hidden_layers=3, num_attention_heads=2,
                     num_key_value_heads=1, head_dim=8, rms_norm_eps=1e-6, max_position_embeddings=4096, rope_theta=5000000.0,
                     rope_scaling={"rope_type": "default", "mrope_section": [2, 1, 1], "mrope_interleaved": True}),
    vision_config=dict(depth=1, hidden_size=16, intermediate_size=32, num_heads=2, out_hidden_size=D, num_position_embeddings=64,
                       deepstack_visual_indexes=[0]),
    image_token_id=SP["<|image_pad|>"], video_token_id=SP["<|video_pad|>"], vision_start_token_id=SP["<|vision_start|>"],
    vision_end_token_id=SP["<|vision_end|>"], tie_word_embeddings=True)).eval()
randomize(te, 4, 0.1)
edir = os.path.join(pipe_dir, "text_encoder")
te.save_pretrained(edir)
restore(os.path.join(edir, "model.safetensors"), lambda k: True)
proc.image_processor.save_pretrained(edir)
sched = MiniMaxH3Scheduler(shift_provided_sigmas=False, euler_update_form="velocity")
sched.save_pretrained(os.path.join(pipe_dir, "scheduler"))

te = Qwen3VLForConditionalGeneration.from_pretrained(edir, dtype=torch.float32).eval()
vae = AutoencoderKLMiniMaxH3Image.from_pretrained(os.path.join(pipe_dir, "vae_diffusers"), torch_dtype=torch.float32).eval()


def load_tr(dt=torch.float32):
    return MiniMaxH3ImageTransformer2DModel.from_pretrained(tdir, torch_dtype=dt).eval()


CFG = dict(reference_min_short_edge=32, reference_max_short_edge=64, vision_min_short_edge=256, vision_max_short_edge=256)
MiniMaxH3ImageModularPipeline.text_encoder_layer = property(lambda self: LAYER)


def mk(transformer):
    p = MiniMaxH3ImageBlocks().init_pipeline()
    p.update_components(text_encoder=te, tokenizer=tok, processor=proc, scheduler=MiniMaxH3Scheduler.from_config(sched.config), vae=vae,
                        transformer=transformer, **CFG)
    p.set_progress_bar_config(disable=True)
    return p


pipe = mk(load_tr())
SIGMAS = pipe.config.sample_sigmas
json.dump({"_class_name": "MiniMaxH3ImagePipeline", "light_text_encoder_layer": LAYER, "transformer": ["diffusers", "x"],
           "vae": ["diffusers", "x"], "text_encoder": ["transformers", "x"], "tokenizer": ["transformers", "x"],
           "scheduler": [None, None]}, open(os.path.join(pipe_dir, "model_index.json"), "w"), indent=1)
json.dump({"_class_name": "MiniMaxH3ImageModularPipeline", "_blocks_class_name": "MiniMaxH3ImageBlocks", "sample_sigmas": SIGMAS, **CFG},
          open(os.path.join(pipe_dir, "modular_model_index.json"), "w"), indent=1)

ref = {}
put = lambda n, t: ref.__setitem__(n, t.detach().to(torch.float32).contiguous().clone())
rnd = lambda seed, *s: torch.randn(*s, generator=torch.Generator().manual_seed(seed))

# ---- one transformer call per head: 4 vision rows in the text, two references, an image of 4 x 6 latents ----
tags = torch.tensor([1, 1, 0, 0, 0, 0, 1, 1, 1])
pos, ttags, iidx, tidx, nref = build_image_packed_sequence(tags, [(4, 2), (2, 6)], 4, 6, (1, 2, 2), 0)
x, txt = rnd(10, 1, iidx.numel(), 16), rnd(11, 1, tags.numel(), D)
ts = torch.tensor([0.25, 0.999])
row = torch.zeros(pos.shape[0], dtype=torch.long)
row[iidx[:nref]] = 1
put("dit.x", x), put("dit.text", txt), put("dit.timesteps", ts)
ref["dit.tags"] = tags
ref["dit.pos"] = pos.double().clone()
with torch.no_grad():
    for i in range(6):
        put(f"dit.out{i}", pipe.transformer(hidden_states=x, encoder_hidden_states=txt, timestep=ts, timestep_indices=row, token_tags=ttags,
                                            position_ids=pos, image_indices=iidx, text_indices=tidx, pdd_step_index=i, return_dict=False)[0])


# ---- VAE: pixels are a formula, so the Go test makes them itself ----
def pattern(h, w):
    c, y, xx = torch.meshgrid(torch.arange(3), torch.arange(h), torch.arange(w), indexing="ij")
    return (((77 * c + 3 * y + 5 * xx + (y * xx) % 11) % 256).float() / 127.5 - 1)[None]


with torch.no_grad():
    z = rnd(20, 1, 4, 3, 5)
    put("vae.z", z), put("vae.image", vae.decode(z, return_dict=False)[0])
    z = rnd(21, 1, 4, 18, 33)  # 288 x 528 pixels: 2 x 3 tiles
    put("vae.ztile", z), put("vae.imagetile", vae.decode(z, return_dict=False)[0][:, :, ::5, ::7])
    for n, h, w in (("vae.enc", 48, 32), ("vae.enctile", 272, 304)):
        m = vae.encode(pattern(h, w), return_dict=False)[0]
        put(n + ".mean", m.mean), put(n + ".logvar", m.logvar)

# ---- pipelines ----
# 320 x 256: its VAE copy has a short edge of 64 (80 x 64, rounded to 64 x 64); 96 x 40 is inside the bounds, cropped to 96 x 32.
# Their vision copies, 320 x 256 and 608 x 256, are sizes the processor keeps.
yy, xx = np.mgrid[0:256, 0:320]
im1 = np.stack([(xx * 255) // 319, (yy * 255) // 255, ((xx // 16 + yy // 16) % 2) * 200], -1).astype(np.uint8)
yy, xx = np.mgrid[0:40, 0:96]
im2 = np.stack([(yy * 6) % 256, ((xx // 8) % 2) * 180 + 30, (xx * 2 + yy) % 256], -1).astype(np.uint8)
images = [Image.fromarray(im1), Image.fromarray(im2)]
for i, im in enumerate(images):
    im.save(os.path.join(out, f"image{i + 1}.png"))
lat = rnd(30, 1, 4, 4, 6)
put("latents", lat)
SEED = 31
grids = [(4, 4), (2, 6)]
gen = torch.Generator().manual_seed(SEED)
for i, (h, w) in enumerate(grids):
    put(f"edit.post{i}", torch.randn(1, 4, h, w, generator=gen))  # the posterior's draws, the generator's first
    put(f"edit.noise{i}", rnd(40 + i, 1, 4, h, w))


def run(name, p, keep=False, **kw):
    if name.startswith("edit"):
        kw.update(image=images, prompt=EDIT, reference_noise=[ref["edit.noise0"], ref["edit.noise1"]])
    s = p(generator=torch.Generator().manual_seed(SEED), latents=lat.clone(), output_type="pt", **{"prompt": PROMPT, **kw})
    L, I = s.get("latents").float(), s.get("images").float()
    put(name + ".x", L), put(name + ".image", I)
    if keep:
        put(name + ".embeds", s.get("prompt_embeds"))
        if name == "edit":
            assert [r.size for r in s.get("reference_images")] == [(64, 64), (96, 40)], [r.size for r in s.get("reference_images")]
            assert [r.size for r in s.get("vision_images")] == [(320, 256), (608, 256)], [r.size for r in s.get("vision_images")]
            for i, r in enumerate(s.get("reference_latents")):
                assert tuple(r.shape[-2:]) == grids[i], r.shape
                put(f"edit.lat{i}", r)
            ref["edit.tags"] = s.get("text_token_tags").to(torch.int64)
            ref["edit.pos"] = s.get("position_ids").double().contiguous().clone()
            put("edit.timesteps", torch.stack([t for t, _ in s.get("row_timestep_plan")]))
    print(f"{name}: latents max {L.abs().max():.3f}, image {I.min():.3f} .. {I.max():.3f}, std {I.std():.3f}")
    return L, I


def fp8(t):
    with torch.no_grad():
        for n, p in t.named_parameters():
            if n.startswith("transformer_blocks.") and n.endswith(".weight") and p.ndim == 2 and ".adaln_proj." not in n:
                s = torch.tensor(max(p.abs().max().item(), 1e-12) / 448.0, dtype=torch.float32)
                p.copy_((p / s).to(torch.float8_e4m3fn).float() * s)
    return t


RUNS = {"t2i": dict(height=64, width=96, min_generation_area=1024), "canvas": dict(height=40, width=60, min_generation_area=7000),
        "edit": dict(height=64, width=96, min_generation_area=1024)}
base = {n: run(n, pipe, True, **kw) for n, kw in RUNS.items()}
bf, f8 = mk(load_tr(torch.bfloat16)), mk(fp8(load_tr()))
drift = {}
for n in ("t2i", "edit"):
    b = run(n + ".bf16", bf, **RUNS[n])
    drift[n] = [(b[i] - base[n][i]).abs().max().item() for i in range(2)]
    run(n + ".fp8", f8, **RUNS[n])
    del ref[n + ".bf16.x"], ref[n + ".bf16.image"]
print("BF16 drift (latents, image):", drift)
ref["sigmas"] = pipe.scheduler.sigmas.clone().float()
json.dump({"prompt": PROMPT, "edit": EDIT, "bf16_drift": drift}, open(os.path.join(out, "ref.json"), "w"), indent=1)
save_file({k: v.contiguous().clone() for k, v in ref.items()}, os.path.join(out, "ref.safetensors"))
for d, _, fs in os.walk(out):
    for f in fs:
        print(os.path.getsize(os.path.join(d, f)), os.path.relpath(os.path.join(d, f), out))
