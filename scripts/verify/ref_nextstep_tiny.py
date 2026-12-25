#!/usr/bin/env python3
"""NextStep tiny references (torch, CPU, F32) for diffusion/nextstep_test.go.

    python -I scripts/verify/ref_nextstep_tiny.py <NextStep-1.1> <NextStep-1-Large-Edit> diffusion/testdata/nextstep-tiny

<NextStep-1.1> and <NextStep-1-Large-Edit> are the code files of the Hub
repos stepfun-ai/NextStep-1.1 and stepfun-ai/NextStep-1-Large-Edit
(models/, utils/, vae/nextstep_ae.py; no weights), imported as they are.
They target transformers 4.55; with 5.x three shims are needed: the
"default" RoPE init, a DynamicCache in place of the 4.55 StaticCache
constructor, and config.rope_theta. loguru, omegaconf and tabulate are
stubbed (logging, an attribute dict, a table printer).

Writes a seeded tiny release folder with NextStep-1.1's layout: the Qwen2
decoder with the image projectors and the flow-matching head
(model.safetensors, config.json, BF16 as released), the VAE
(vae/checkpoint.pt, vae/config.json; 2 levels, so 4x per side with the 2 x 2
token patch) and a cut-down byte-level BPE tokenizer with the release's
special tokens. The reference casts the weights to F32 and runs each
release's own NextStepPipeline.generate_image on them. Then ref.safetensors:

  ae.z / ae.image        a latent (1, 4, 4, 6) and the VAE decoder's image
  ae.px / ae.mean        an image (1, 3, 8, 12) and the encoder's normed mean
                         (the Edit release's VAE: 1.1's encode fails here)
  head.x/t/c/out         one call of the head's network
  head.sample2 / 3       FlowMatchingHead.sample with text CFG (2 rows) and
                         text + image CFG (3 rows), torch seed 7
  crop.in / crop.out     a 50 x 30 image and center_crop_arr_with_buckets(
                         buckets=[32]) of it (H, W, 3)
  <run>.ids<g>           row g's prompt ids (unpadded) after the prefix
  <run>.cond<i>          the head's condition rows at step i
  <run>.tok<i>           the sampled token at step i
  <run>.latent           the latent the VAE decodes
  <run>.image            the decoded image in [-1, 1]
  <run>.ref              (editing) the reference image's latent

Runs t2i / t2i_norm use NextStep-1.1's pipeline (square: its unpatchify
takes the token grid as square), edit / edit_txt
NextStep-1-Large-Edit's (seeded after the reference is encoded; decodes the
tokens before the norm). The settings are in ref.json.
"""
import importlib.machinery, json, os, shutil, sys, types

import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file

src11, srcedit, out = sys.argv[1], sys.argv[2], sys.argv[3]

# --- stubs for the release's small dependencies ---
class _Log:
    def __getattr__(self, name):
        return lambda *a, **k: None


def stub(name):
    m = types.ModuleType(name)
    m.__spec__ = importlib.machinery.ModuleSpec(name, None)
    sys.modules[name] = m
    return m


lg = stub("loguru")
lg.logger = _Log()


class _Cfg(dict):
    __getattr__ = dict.get

    def __setattr__(self, k, v):
        self[k] = v


oc = stub("omegaconf")
oc.OmegaConf = types.SimpleNamespace(create=lambda d: _Cfg(d))
tb = stub("tabulate")
tb.tabulate = lambda *a, **k: ""

import transformers  # noqa: E402
from transformers import ROPE_INIT_FUNCTIONS  # noqa: E402
from transformers.cache_utils import DynamicCache  # noqa: E402


def default_rope(config, device=None, **k):
    base = getattr(config, "rope_theta", None) or config.rope_parameters["rope_theta"]
    dim = config.head_dim
    inv = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / dim))
    return inv, 1.0


ROPE_INIT_FUNCTIONS["default"] = default_rope
from tokenizers import Tokenizer, models as tkm, pre_tokenizers, decoders, trainers, normalizers, Regex  # noqa: E402
from transformers import PreTrainedTokenizerFast  # noqa: E402

if os.path.exists(out):
    shutil.rmtree(out)
os.makedirs(os.path.join(out, "vae"))
torch.manual_seed(0)
D = 64  # LLM width
Z = 4  # latent channels; a token is Z * 2 * 2 = 16 values
H, W = 8, 12  # images; latents 4 x 6, tokens 2 x 3

# --- tokenizer: Qwen's pre-tokenizer, bytes + a few merges, the specials ---
QWEN_SPLIT = r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""
tok = Tokenizer(tkm.BPE())
tok.normalizer = normalizers.NFC()
tok.pre_tokenizer = pre_tokenizers.Sequence([
    pre_tokenizers.Split(Regex(QWEN_SPLIT), behavior="isolated", invert=False),
    pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
])
tok.decoder = decoders.ByteLevel()
corpus = ["a red fox in the snow", "a photo of a cat on a sofa", "add a hat to the dog", "low quality, blurry", "copy original image."] * 20
tok.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=300, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False))
specials = ["<|endoftext|>", "[PAD]", "<|image_area|>", "<|begin_of_image|>", "<|end_of_image|>", "<|image_placeholder|>"]
tok.add_special_tokens(specials)
tok.save(os.path.join(out, "tokenizer.json"))
json.dump({"tokenizer_class": "PreTrainedTokenizerFast", "bos_token": None, "eos_token": "<|endoftext|>", "pad_token": "[PAD]",
           "add_bos_token": False, "additional_special_tokens": specials[2:]},
          open(os.path.join(out, "tokenizer_config.json"), "w"), indent=1)
V = tok.get_vocab_size()
ids = {s: tok.token_to_id(s) for s in specials}

# --- config (NextStep-1.1's keys) and VAE config ---
cfg = {
    "architectures": ["LlamaForCausalLM"], "model_type": "nextstep", "attention_bias": True, "o_attention_bias": False,
    "boi": ids["<|begin_of_image|>"], "eoi": ids["<|end_of_image|>"], "image_placeholder_id": ids["<|image_placeholder|>"],
    "pad_token_id_added": ids["[PAD]"], "bos_token_id": ids["<|endoftext|>"], "eos_token_id": ids["<|endoftext|>"],
    "head_dim": 16, "hidden_act": "silu", "hidden_size": D, "intermediate_size": 96, "num_attention_heads": 4,
    "num_key_value_heads": 2, "num_hidden_layers": 2, "max_position_embeddings": 512, "rms_norm_eps": 1e-5,
    "rope_theta": 1000000.0, "rope_scaling": None, "tie_word_embeddings": False, "vocab_size": V, "mlp_bias": False,
    "latent_channels": Z, "latent_patch_size": 2, "fm_head_dim": 32, "fm_head_layers": 2, "use_gen_pos_embed": False,
    "use_sliding_window": False, "torch_dtype": "bfloat16", "vae_name_or_path": "vae/",
}
json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=1)
vae_cfg = {"resolution": 256, "in_channels": 3, "ch": 32, "out_ch": 3, "ch_mult": [1, 1], "num_res_blocks": 1,
           "z_channels": Z, "shift_factor": 0, "scaling_factor": 1, "deterministic": True, "encoder_norm": True, "psz": 1}
json.dump(vae_cfg, open(os.path.join(out, "vae", "config.json"), "w"), indent=4)


def randomize(m, scale):
    with torch.no_grad():
        for n, p in m.named_parameters():
            if n.endswith("norm.weight") or "norm1.weight" in n or "norm2.weight" in n or "in_ln.weight" in n or "norm_out.weight" in n:
                p.copy_(1 + 0.1 * torch.randn_like(p))
            else:
                p.copy_(scale * torch.randn_like(p))


def bf16(m):
    return {k: v.detach().to(torch.bfloat16).contiguous() for k, v in m.state_dict().items()}


def release(src):
    """Imports a release's code fresh (both releases name their packages
    models, utils and vae)."""
    for k in list(sys.modules):
        if k.split(".")[0] in ("models", "utils", "vae"):
            del sys.modules[k]
    sys.path[:] = [p for p in sys.path if p not in (src11, srcedit)]
    sys.path.insert(0, src)
    from models.config import NextStepConfig
    from models.nextstep_model import NextStep
    from vae.nextstep_ae import AutoencoderKL
    import models.gen_pipeline as gp
    gp.StaticCache = lambda **k: DynamicCache()  # transformers 5.x: the 4.55 constructor is gone
    return NextStepConfig, NextStep, AutoencoderKL, gp


def build(src, fresh=False, **vae_kwargs):
    NextStepConfig, NextStep, AutoencoderKL, gp = release(src)
    c = NextStepConfig(**cfg)
    c.rope_theta = cfg["rope_theta"]
    c._attn_implementation = "sdpa"
    model = NextStep(c)
    if fresh:
        from vae.nextstep_ae import AutoEncoderParams
        return model, AutoencoderKL(AutoEncoderParams(**vae_cfg)), gp
    vae = AutoencoderKL.from_pretrained(os.path.join(out, "vae"), **vae_kwargs)
    return model, vae, gp


# --- weights, from NextStep-1.1's classes ---
model, vae, gp = build(src11, fresh=True)
randomize(model, 0.08)
randomize(vae, 0.06)
save_file(bf16(model), os.path.join(out, "model.safetensors"))
torch.save(bf16(vae), os.path.join(out, "vae", "checkpoint.pt"))
tokenizer = PreTrainedTokenizerFast(tokenizer_file=os.path.join(out, "tokenizer.json"), eos_token="<|endoftext|>", pad_token="[PAD]",
                                    additional_special_tokens=specials[2:])


def load(src, **vae_kwargs):
    model, vae, gp = build(src, **vae_kwargs)
    from safetensors.torch import load_file
    model.load_state_dict({k: v.float() for k, v in load_file(os.path.join(out, "model.safetensors")).items()})
    model.float().eval()
    vae.float().eval()
    pipe = gp.NextStepPipeline(tokenizer=tokenizer, model=model, vae=vae)
    pipe.to("cpu", torch.float32)
    return pipe


ref = {}
pipe = load(src11)
g = torch.Generator().manual_seed(3)
with torch.no_grad():
    z = torch.randn(1, Z, H // 2, W // 2, generator=g)
    ref["ae.z"], ref["ae.image"] = z, pipe.vae.decode(z).sample
    px = torch.rand(1, 3, H, W, generator=g) * 2 - 1  # encoded below with the Edit release's VAE
    head = pipe.model.image_head
    hx = torch.randn(3, 4 * Z, generator=g)
    ht = torch.tensor([0.0, 0.37, 0.9])
    hc = torch.randn(3, D, generator=g)
    ref["head.x"], ref["head.t"], ref["head.c"] = hx, ht, hc
    ref["head.out"] = head.net(hx, ht, hc)
    torch.manual_seed(7)
    ref["head.sample2"] = head.sample(hc[:2], cfg=3.0, num_sampling_steps=3, timesteps_shift=2.0)
    torch.manual_seed(7)
    ref["head.sample3"] = head.sample(hc, cfg=3.0, cfg_img=2.0, num_sampling_steps=3, timesteps_shift=2.0)

ref_img = Image.fromarray((np.random.default_rng(5).random((H, W, 3)) * 255).astype(np.uint8))
ref_img.save(os.path.join(out, "ref.png"))
runs = {
    "t2i": dict(release="1.1", prompt="a red fox in the snow", negative="low quality, blurry", cfg=3.0, cfg_img=1.0,
                schedule="constant", norm=False, steps=3, shift=1.0, seed=11, hw=[8, 8]),
    "t2i_norm": dict(release="1.1", prompt="a cat on a sofa", negative="", cfg=1.0, cfg_img=1.0,
                     schedule="constant", norm=True, steps=2, shift=2.0, seed=5, hw=[8, 8]),
    "edit": dict(release="edit", prompt="<image>add a hat to the dog", negative="copy original image.", cfg=3.0, cfg_img=2.0,
                 schedule="constant", norm=True, steps=3, shift=3.2, seed=42, hw=[H, W]),
    "edit_txt": dict(release="edit", prompt="<image>add a red hat", negative="copy original image.", cfg=3.0, cfg_img=1.0,
                     schedule="linear", norm=False, steps=2, shift=1.0, seed=8, hw=[H, W]),
}
for name, r in runs.items():
    if r["release"] == "edit" and "edit" not in getattr(pipe, "_which", ""):
        pipe = load(srcedit, norm_fn="layer_norm", norm_level="channel")  # the Edit release's vae/config.json keys
        pipe._which = "edit"
    head = pipe.model.image_head
    orig_sample, orig_prefix, orig_decode, orig_encode = head.sample, pipe._add_prefix_ids, pipe.vae.decode, pipe.vae.encode
    rec, rows, lat, enc = [], [], [], []

    def sample(c, **k):
        y = orig_sample(c=c, **k)
        rec.append((c.clone(), y.clone()))
        return y

    def prefix(hw, input_ids, attention_mask):
        i2, m2 = orig_prefix(hw, input_ids, attention_mask)
        rows.extend(i2[b][m2[b].bool()].clone() for b in range(i2.shape[0]))
        return i2, m2

    def decode(z, **k):
        lat.append(z.clone())
        return orig_decode(z, **k)

    def encode(x, **k):
        o = orig_encode(x, **k)
        enc.append(o.latent_dist.mode().clone())
        return o

    head.sample, pipe._add_prefix_ids, pipe.vae.decode, pipe.vae.encode = sample, prefix, decode, encode
    images = [ref_img] if r["release"] == "edit" else None
    with torch.no_grad():
        img = pipe.generate_image(r["prompt"], images=images, hw=tuple(r["hw"]), positive_prompt=None if r["release"] == "edit" else "",
                                  negative_prompt=r["negative"], cfg=r["cfg"], cfg_img=r["cfg_img"], cfg_schedule=r["schedule"],
                                  use_norm=r["norm"], num_sampling_steps=r["steps"], timesteps_shift=r["shift"], seed=r["seed"],
                                  progress=False)[0]
    del head.sample, pipe._add_prefix_ids
    pipe.vae.decode, pipe.vae.encode = orig_decode, orig_encode
    for b, x in enumerate(rows):
        ref[f"{name}.ids{b}"] = x.to(torch.int64)
    for i, (c, y) in enumerate(rec):
        ref[f"{name}.cond{i}"], ref[f"{name}.tok{i}"] = c.squeeze(1) if c.dim() == 3 else c, y
    ref[name + ".latent"] = lat[0]
    ref[name + ".image"] = pipe.vae.decode(lat[0]).sample
    if enc:
        ref[name + ".ref"] = enc[0]
    ref[name + ".png"] = torch.from_numpy(np.array(img)).to(torch.int64)

# The Edit card's reference preparation (Pillow LANCZOS, then a center crop).
from utils.aspect_ratio import center_crop_arr_with_buckets  # noqa: E402
crop_in = Image.fromarray((np.random.default_rng(6).random((30, 50, 3)) * 255).astype(np.uint8))
ref["crop.in"] = torch.from_numpy(np.array(crop_in)).to(torch.int64)
ref["crop.out"] = torch.from_numpy(np.array(center_crop_arr_with_buckets(crop_in, buckets=[32]))).to(torch.int64)

# NextStep-1.1's encode normalizes over the last axis of the (B, H, W, C)
# permute with normalized_shape W (mean.size()[-1:] taken before the
# permute): it fails unless W == C. The Edit release's channel norm is used.
with torch.no_grad():
    ref["ae.px"], ref["ae.mean"] = px, pipe.vae.encode(px).latent_dist.mode()
save_file({k: v.contiguous() for k, v in ref.items()}, os.path.join(out, "ref.safetensors"))
json.dump({"height": H, "width": W, "runs": runs}, open(os.path.join(out, "ref.json"), "w"), indent=1)
print({k: tuple(v.shape) for k, v in ref.items()})
for name in runs:
    print(name, [ref[f"{name}.ids{b}"].tolist() for b in range(3) if f"{name}.ids{b}" in ref])
