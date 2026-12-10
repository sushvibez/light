#!/usr/bin/env python3
"""Ideogram 4 references (diffusers 0.42.1 + transformers 5, CPU, F32) for
diffusion/ideogram4_test.go.

    python -I scripts/verify/ref_ideogram4.py diffusion/testdata/ideogram4-tiny

Builds a seeded tiny Ideogram4Pipeline in <out>/pipe with the release's
layout: a 36-layer Qwen3VLModel text encoder (width 32, so the pipeline's
own 13 tapped layers 0, 3, ..., 33, 35 give 416 features per token; BF16),
two Ideogram4Transformer2DModel (transformer and unconditional_transformer:
2 layers, 2 heads of 32, mrope_section (4, 2, 2), theta 5e6; BF16), an
AutoencoderKLFlux2 (4 latent channels, two blocks; its decoder and
batch-norm statistics, BF16) and a cut-down Qwen3-VL tokenizer with
Qwen3-VL's chat template (the 256 bytes, the special tokens and the merges
the prompts here use). Writes <out>/ref.safetensors from recorded noise:

  ids / features     the chat-formatted prompt's tokens and text features
                     (real tokens; the pipeline left-pads to
                     max_sequence_length and masks the pads)
  dit.t / dit.cond / dit.uncond
                     the first step's model time and the two transformers'
                     outputs (the image tokens)
  a.*                32 x 24 pixels, 4 steps, guidance schedule (5, 5, 4, 2):
                     a.noise, a.sigmas, a.step<i> (the latents after step i),
                     a.image
  b.*                32 x 32 pixels, 3 steps, constant guidance 2.5
  fp8.*              run a with both transformers in ComfyUI's layout
                     (attention.qkv fused, attention.o, per-tensor scaled
                     float8_e4m3fn with weight_scale and comfy_quant), from
                     <out>/comfy-cond and <out>/comfy-uncond (the file and the
                     tiny config.json); the reference runs on the
                     dequantized weights

and ref.json (prompts, sizes, steps, guidance).
"""
import json, os, shutil, sys
import torch
from diffusers import AutoencoderKLFlux2, FlowMatchEulerDiscreteScheduler, Ideogram4Pipeline, Ideogram4Transformer2DModel
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from transformers import AutoTokenizer, Qwen3VLConfig, Qwen3VLModel

out = sys.argv[1]
pipe_dir = os.path.join(out, "pipe")
if os.path.exists(out):
    shutil.rmtree(out)
os.makedirs(pipe_dir)
PROMPT = "a red cube on a blue table, studio light"
MAXLEN = 32


# ---- tokenizer (as ref_krea2.py) ----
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


REPO = "Qwen/Qwen3-VL-4B-Instruct"  # Qwen3-VL-8B's tokenizer and template are the same
src = hf_hub_download(REPO, "tokenizer.json")
template = json.load(open(hf_hub_download(REPO, "chat_template.json"), encoding="utf-8"))["chat_template"]
chat = "<|im_start|>user\n" + PROMPT + "<|im_end|>\n<|im_start|>assistant\n"
V = cut_tokenizer(src, [chat], os.path.join(pipe_dir, "tokenizer"))
open(os.path.join(pipe_dir, "tokenizer", "chat_template.jinja"), "w", encoding="utf-8", newline="").write(template)
tok = AutoTokenizer.from_pretrained(os.path.join(pipe_dir, "tokenizer"))
msgs = [{"role": "user", "content": [{"type": "text", "text": PROMPT}]}]
assert tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False) == chat
print("vocabulary", V)


def fill(m, seed, std, one=lambda n: "norm" in n):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for n, p in m.named_parameters():
            p.copy_(std(n, p) * torch.randn(p.shape, generator=g) + (1.0 if one(n) else 0.0))


def bf16_file(path):
    sd = load_file(path)
    save_file({k: v.to(torch.bfloat16).contiguous() for k, v in sd.items()}, path, metadata={"format": "pt"})


# ---- text encoder: 36 layers, the pipeline taps 13 ----
te = Qwen3VLModel(Qwen3VLConfig(
    text_config=dict(vocab_size=V, hidden_size=32, intermediate_size=48, num_hidden_layers=36, num_attention_heads=4,
                     num_key_value_heads=2, head_dim=8, rms_norm_eps=1e-6, max_position_embeddings=1024, rope_theta=5000000.0,
                     rope_scaling={"rope_type": "default", "mrope_section": [2, 1, 1], "mrope_interleaved": True}),
    vision_config=dict(depth=1, hidden_size=8, intermediate_size=8, num_heads=1, out_hidden_size=32, patch_size=4,
                       num_position_embeddings=16, deepstack_visual_indexes=[0]),
    tie_word_embeddings=True)).eval()
fill(te, 1, lambda n, p: 0.2 if "norm" in n else 0.15)
te.save_pretrained(os.path.join(pipe_dir, "text_encoder"))
bf16_file(os.path.join(pipe_dir, "text_encoder", "model.safetensors"))

# ---- the two transformers ----
TCFG = dict(in_channels=16, num_layers=2, attention_head_dim=32, num_attention_heads=2, intermediate_size=96, adaln_dim=24,
            llm_features_dim=13 * 32, rope_theta=5_000_000, mrope_section=(4, 2, 2), norm_eps=1e-5)
for name, seed in (("transformer", 2), ("unconditional_transformer", 3)):
    tr = Ideogram4Transformer2DModel(**TCFG).eval()
    fill(tr, seed, lambda n, p: 0.2 if "norm" in n else 0.3 if "embed_image_indicator" in n or "bias" in n else 0.12)
    tr.save_pretrained(os.path.join(pipe_dir, name))
    bf16_file(os.path.join(pipe_dir, name, "diffusion_pytorch_model.safetensors"))

# ---- VAE (as ref_flux2_pipe.py) ----
vae = AutoencoderKLFlux2(block_out_channels=(32, 32), down_block_types=("DownEncoderBlock2D",) * 2,
                         up_block_types=("UpDecoderBlock2D",) * 2, layers_per_block=1, latent_channels=4,
                         norm_num_groups=32).eval()
with torch.no_grad():
    g = torch.Generator().manual_seed(4)
    for p in vae.parameters():
        p.add_(0.05 * torch.randn(p.shape, generator=g))
    vae.bn.running_mean.copy_(0.1 * torch.randn(vae.bn.running_mean.shape, generator=g))
    vae.bn.running_var.copy_(0.5 + torch.rand(vae.bn.running_var.shape, generator=g))
vae.save_pretrained(os.path.join(pipe_dir, "vae"))
vf = os.path.join(pipe_dir, "vae", "diffusion_pytorch_model.safetensors")
# Text to image: the encoder half is not used.
sd = load_file(vf)
save_file({k: (v.to(torch.bfloat16) if v.is_floating_point() and "running" not in k else v).contiguous()
           for k, v in sd.items() if not k.startswith(("encoder.", "quant_conv."))}, vf, metadata={"format": "pt"})

sched = FlowMatchEulerDiscreteScheduler()
sched.save_pretrained(os.path.join(pipe_dir, "scheduler"))

# Reload everything from the files, at F32.
te = Qwen3VLModel.from_pretrained(os.path.join(pipe_dir, "text_encoder"), dtype=torch.float32).eval()
vae = AutoencoderKLFlux2.from_pretrained(os.path.join(pipe_dir, "vae"), torch_dtype=torch.float32).eval()
load_tr = lambda name: Ideogram4Transformer2DModel.from_pretrained(os.path.join(pipe_dir, name), torch_dtype=torch.float32).eval()


def mk(cond, uncond):
    p = Ideogram4Pipeline(scheduler=FlowMatchEulerDiscreteScheduler.from_config(sched.config), vae=vae, text_encoder=te,
                          tokenizer=tok, transformer=cond, unconditional_transformer=uncond)
    p.set_progress_bar_config(disable=True)
    return p


pipe = mk(load_tr("transformer"), load_tr("unconditional_transformer"))
json.dump({"_class_name": "Ideogram4Pipeline", **{k: v for k, v in pipe.config.items() if k != "_name_or_path"}},
          open(os.path.join(pipe_dir, "model_index.json"), "w"), indent=2)

ref = {}
ids = tok(chat, add_special_tokens=False).input_ids
ref["ids"] = torch.tensor(ids, dtype=torch.int64)
with torch.no_grad():
    pe, _, _, ind = pipe.encode_prompt(PROMPT, 8, 6, MAXLEN, "cpu")
n = len(ids)
assert int((ind[0, :MAXLEN] == 3).sum()) == n
feats = pe[0, MAXLEN - n:MAXLEN]
assert torch.isfinite(pe).all() and pe[0, :MAXLEN - n].abs().max() == 0
ref["features"] = feats


def run(name, p, H, W, steps, **kw):
    gh, gw = H // 4, W // 4
    noise = torch.randn(1, gh * gw, 16, generator=torch.Generator().manual_seed(len(name) + steps))
    xs, calls = [], {}

    def cb(_, i, t, k):
        xs.append(k["latents"].clone())
        return {}

    hooks = []
    if name == "a":
        def grab(key):
            def f(mod, args, kwargs, output):
                if key not in calls:
                    calls[key] = (output[0] if isinstance(output, tuple) else output.sample).detach().clone()
                    calls[key + ".t"] = kwargs["timestep"].detach().clone()
            return f
        hooks = [p.transformer.register_forward_hook(grab("cond"), with_kwargs=True),
                 p.unconditional_transformer.register_forward_hook(grab("uncond"), with_kwargs=True)]
    with torch.no_grad():
        im = p(prompt=PROMPT, height=H, width=W, num_inference_steps=steps, latents=noise, max_sequence_length=MAXLEN,
               output_type="pt", callback_on_step_end=cb, **kw).images
    for h in hooks:
        h.remove()
    ref[name + ".noise"] = noise
    ref[name + ".sigmas"] = p.scheduler.sigmas.clone().float()
    for i, x in enumerate(xs):
        ref[f"{name}.step{i}"] = x.float()
    ref[name + ".image"] = im.float()
    if calls:
        ref["dit.t"] = calls["cond.t"].float()
        ref["dit.cond"] = calls["cond"][:, MAXLEN:].float()
        ref["dit.uncond"] = calls["uncond"].float()
    assert torch.isfinite(im).all()
    print(f"{name}: latents max {xs[-1].abs().max():.3f}, image {im.min():.3f} .. {im.max():.3f}, std {im.std():.3f}")


SCHED = [5.0, 5.0, 4.0, 2.0]
run("a", pipe, 32, 24, 4, guidance_schedule=SCHED)
run("b", pipe, 32, 32, 3, guidance_scale=2.5, guidance_schedule=None)


# ---- ComfyUI's scaled FP8 layout ----
def comfy(name):
    t = load_tr(name)
    sd = {k: v.float() for k, v in t.state_dict().items()}
    outsd, deq = {}, dict(sd)
    for i in range(TCFG["num_layers"]):
        p = f"layers.{i}.attention."
        qkv = torch.cat([sd.pop(p + "to_q.weight"), sd.pop(p + "to_k.weight"), sd.pop(p + "to_v.weight")])
        sd[p + "qkv.weight"] = qkv
        sd[p + "o.weight"] = sd.pop(p + "to_out.0.weight")
    q = json.dumps({"format": "float8_e4m3fn"}).encode()
    for k, v in sd.items():
        if k.endswith(".weight") and v.dim() == 2 and "embed_image_indicator" not in k:
            s = torch.tensor(max(v.abs().max().item(), 1e-12) / 448.0, dtype=torch.float32)
            c = (v / s).to(torch.float8_e4m3fn)
            outsd["diffusion_model." + k] = c
            outsd["diffusion_model." + k[:-len(".weight")] + ".weight_scale"] = s
            outsd["diffusion_model." + k[:-len(".weight")] + ".comfy_quant"] = torch.tensor(list(q), dtype=torch.uint8)
            w = c.float() * s
            if k.endswith(".qkv.weight"):
                base = k[:-len("qkv.weight")]
                for part, nm in zip(w.chunk(3), ("to_q", "to_k", "to_v")):
                    deq[base + nm + ".weight"] = part
            elif k.endswith(".attention.o.weight"):
                deq[k[:-len("o.weight")] + "to_out.0.weight"] = w
            else:
                deq[k] = w
        else:
            outsd["diffusion_model." + k] = v.to(torch.bfloat16)
    d = os.path.join(out, "comfy-" + ("cond" if name == "transformer" else "uncond"))
    os.makedirs(d)
    shutil.copy(os.path.join(pipe_dir, name, "config.json"), d)
    save_file({k: v.contiguous() for k, v in outsd.items()}, os.path.join(d, "diffusion_pytorch_model.safetensors"),
              metadata={"model_type": "ideogram4_cond" if name == "transformer" else "ideogram4_uncond"})
    t.load_state_dict(deq)
    return t


run("fp8", mk(comfy("transformer"), comfy("unconditional_transformer")), 32, 24, 4, guidance_schedule=SCHED)

json.dump({"prompt": PROMPT, "max_sequence_length": MAXLEN,
           "a": {"height": 32, "width": 24, "steps": 4, "guidance_schedule": SCHED},
           "b": {"height": 32, "width": 32, "steps": 3, "guidance": 2.5}},
          open(os.path.join(out, "ref.json"), "w"), indent=1)
save_file({k: v.contiguous().clone() for k, v in ref.items()}, os.path.join(out, "ref.safetensors"))
total = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(out) for f in fs)
print("fixture bytes", total)
