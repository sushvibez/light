# Tiny Phonon fixture: the real checkpoint's layout (flow_lm.* and mimi.*
# names, BF16) at toy size with random weights, run by transformers'
# GradiumPhononTTSForConditionalGeneration and its PocketTTS codec.
#
# usage: python -I ref_phonon_tiny.py OUT_DIR
#
# The codec of the real release is a separate repo in transformers' layout
# (gradium/phonon-mimi) holding the same values as the runtime checkpoint's
# mimi.* tensors; the name map between the two is read off the real weights
# by value, so the tiny codec gets exactly the tiny mimi.* tensors.
# Writes OUT_DIR/{config.json, generation_config.json, processor_config.json,
# tokenizer.5.0.0.json, tokenizer_config.json, model.safetensors,
# default-voice.safetensors, ref.safetensors, ref.json}; the codec in
# transformers' layout goes to OUT_DIR/../phonon-tiny-codec (not needed by
# the Go test).
import json
import math
import os
import re
import shutil
import sys

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file, save_file
from transformers import AutoProcessor, GradiumPhononTTSForConditionalGeneration, PocketTTSAudioTokenizerModel

REPO = "gradium/phonon-31m-en"
out = sys.argv[1]
codec_dir = os.path.join(os.path.dirname(os.path.abspath(out)), "phonon-tiny-codec")
os.makedirs(out, exist_ok=True)
os.makedirs(codec_dir, exist_ok=True)
torch.manual_seed(0)
g = torch.Generator().manual_seed(0)

real = load_file(hf_hub_download(REPO, "model.safetensors"))
pm = load_file(hf_hub_download("gradium/phonon-mimi", "model.safetensors"))


def rope_perm(w, heads):
    """moshi interleaved pairs -> rotate-half rows, per head."""
    hd = w.shape[0] // heads
    idx = []
    for h in range(heads):
        for r in range(hd):
            idx.append(h * hd + (2 * r if r < hd // 2 else 2 * (r - hd // 2) + 1))
    return w[idx]


# --- name map runtime mimi.* -> transformers codec, read off the real values
keep_mimi = re.compile(r"^mimi\.(decoder|decoder_transformer|upsample|quantizer\.output_proj)\.")
cmap, qkv = {}, {}
by_shape = {}
for k2, v2 in pm.items():
    by_shape.setdefault(tuple(v2.shape), []).append(k2)
for k, v in real.items():
    if not keep_mimi.match(k):
        continue
    if k.endswith("in_proj_weight") or k.endswith("in_proj.weight"):
        q, kk, vv = v.float().chunk(3)
        hit = [k2 for k2 in by_shape.get(tuple(vv.shape), []) if "v_proj" in k2 and torch.equal(pm[k2].float(), vv)]
        assert len(hit) == 1, (k, hit)
        names = [hit[0].replace("v_proj", "q_proj"), hit[0].replace("v_proj", "k_proj"), hit[0]]
        assert torch.equal(rope_perm(q, 8), pm[names[0]].float()) and torch.equal(rope_perm(kk, 8), pm[names[1]].float()), k
        qkv[k] = names
        continue
    hit = [k2 for k2 in by_shape.get(tuple(v.shape), []) if torch.equal(pm[k2].float(), v.float())]
    hit = [h for h in hit if h not in cmap.values()] or hit
    assert hit, k
    if len(hit) > 1:  # equal values (e.g. layer scales, norms): pick by layer index and role
        nums = re.findall(r"\d+", k)
        hit = sorted(hit, key=lambda h: (re.findall(r"\d+", h) != nums, h))
    cmap[k] = hit[0]
print("codec map:", len(cmap), "plain +", len(qkv), "fused qkv")

# --- tiny shapes
keep_flow = re.compile(r"^flow_lm\.")
layer_re = re.compile(r"\.(layers|res_blocks)\.(\d+)\.")
dims = {512: 32, 2048: 64, 1536: 96, 1024: 64, 256: 16, 128: 8, 64: 4}


def tiny_shape(k, shape):
    out_shape = []
    for i, d in enumerate(shape):
        if k.startswith("mimi.decoder.") and d == 32:
            d = 2  # the 64-channel stage's residual hidden width
        elif k.startswith("mimi.") and i == len(shape) - 1 and len(shape) == 3:
            pass  # conv kernel sizes stay
        else:
            d = dims.get(d, d)
        out_shape.append(d)
    return out_shape


tiny = {}
for k, v in real.items():
    if not (keep_flow.match(k) or keep_mimi.match(k)):
        continue
    m = layer_re.search(k)
    if m and int(m.group(2)) >= 2:
        continue
    shape = tiny_shape(k, list(v.shape))
    if k.endswith("freqs"):
        half = shape[0]
        t = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32) / half)
    elif k.endswith("emb_std"):
        t = 0.5 + torch.rand(shape, generator=g)
    elif len(shape) == 1 and (re.search(r"(norm|ln)[^.]*\.weight$|alpha$|scale$", k)):
        t = 1 + 0.1 * torch.randn(shape, generator=g)
    elif len(shape) == 1:
        t = 0.1 * torch.randn(shape, generator=g)
    else:
        fan = max(1, math.prod(shape[1:]))
        t = torch.randn(shape, generator=g) / math.sqrt(fan)
        if "embed" in k:
            t = torch.randn(shape, generator=g)
    tiny[k] = t.to(torch.bfloat16).contiguous()
save_file(tiny, os.path.join(out, "model.safetensors"))
print("tiny tensors:", len(tiny), "bytes", sum(t.numel() * 2 for t in tiny.values()))

# --- configs
cfg = json.load(open(hf_hub_download(REPO, "config.json")))
fl = cfg["flow_lm"]
fl.update(d_model=32, dim_feedforward=64, num_layers=2, lut_dim=32, flow_dim=32, flow_depth=2)
mi = cfg["mimi"]
mi.update(dimension=32, quantizer_output_dimension=32, n_filters=4, transformer_d_model=32,
          transformer_context=8, transformer_dim_feedforward=64)
for c in cfg["conditioners"]:
    if c["name"] == "duration_delta":
        c["continuous"]["dim"] = 8
cfg.update(audio_prompt_dim=32, duration_delta_embedding_dim=8, head_dim=4, hidden_size=32,
           intermediate_size=64, num_hidden_layers=2, dtype="float32")
cfg["flow_head_config"].update(condition_dim=32, frequency_embedding_size=16, hidden_size=32, num_hidden_layers=2)
json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=1)
for f in ("generation_config.json", "tokenizer.5.0.0.json", "tokenizer_config.json", "chat_template.jinja"):
    shutil.copy(hf_hub_download(REPO, f), os.path.join(out, f))
pc = json.load(open(hf_hub_download(REPO, "processor_config.json")))
pc["audio_tokenizer"]["audio_tokenizer_name_or_path"] = codec_dir
json.dump(pc, open(os.path.join(out, "processor_config.json"), "w"), indent=1)

ccfg = json.load(open(hf_hub_download("gradium/phonon-mimi", "config.json")))
ccfg.update(hidden_size=32, head_dim=4, intermediate_size=64, num_filters=4, sliding_window=9, upsample_groups=32)
json.dump(ccfg, open(os.path.join(codec_dir, "config.json"), "w"), indent=1)
codec = PocketTTSAudioTokenizerModel(PocketTTSAudioTokenizerModel.config_class.from_dict(ccfg)).float().eval()
sd = codec.state_dict()
new = {}
for k, h in cmap.items():
    if k in tiny:
        new[h] = tiny[k].float()
for k, names in qkv.items():
    if k in tiny:
        q, kk, vv = tiny[k].float().chunk(3)
        new[names[0]], new[names[1]], new[names[2]] = rope_perm(q, 8), rope_perm(kk, 8), vv
missing = [k for k in sd if k not in new]
print("codec keys without a tiny value:", missing)
assert all(not k.startswith("decoder") and "latent_proj" not in k for k in missing), missing
for k, v in new.items():
    assert tuple(sd[k].shape) == tuple(v.shape), (k, sd[k].shape, v.shape)
sd.update(new)
codec.load_state_dict(sd)
codec.save_pretrained(codec_dir)

voice = torch.randn(1, 32, 6, generator=g)  # (1, dim, frames) as the release stores it
save_file({"speaker_wavs": voice.contiguous()}, os.path.join(out, "default-voice.safetensors"))

# --- reference runs
processor = AutoProcessor.from_pretrained(out)
model, info = GradiumPhononTTSForConditionalGeneration.from_pretrained(out, dtype=torch.float32, output_loading_info=True)
print("loading info:", {k: v for k, v in info.items() if v})
assert not info["missing_keys"], info["missing_keys"]
model.eval()
codec = processor.audio_tokenizer.float().eval()
rec = {}
orig_sample = model.sample_latent


def sample_latent(condition, noise, num_flow_steps):
    lat = orig_sample(condition, noise, num_flow_steps)
    for k, v in (("cond", condition), ("noise", noise), ("latents", lat)):
        rec.setdefault(k, []).append(v[0].detach().float().clone())
    return lat


model.sample_latent = sample_latent
ref, meta = {}, {}
for name, text, sample, seed in (("s", "Hello world, how are you?", True, 7), ("g", "Hi there.", False, 0)):
    rec.clear()
    conv = [{"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": text}]}]
    inputs = processor.apply_chat_template(conv, tokenize=True, return_dict=True, add_generation_prompt=True,
                                           processor_kwargs={"audio_prompt_latents": [voice[0].T]})
    torch.manual_seed(seed)
    with torch.no_grad():
        o = model.generate(**inputs, do_sample=sample, output_scores=True, max_new_tokens=10)
        wav = processor.decode(o.audio_latents, o.audio_latents_mask)[0]
    n = int(o.audio_latents_mask[0].sum())
    ref[name + ".input_ids"] = inputs["input_ids"][0].to(torch.int64)
    for k in ("cond", "noise", "latents"):
        ref[name + "." + k] = torch.stack(rec[k])
    ref[name + ".eos"] = torch.stack(o.scores)[:, 0].float().reshape(-1)
    ref[name + ".audio_latents"] = o.audio_latents[0, :n].float()
    ref[name + ".audio"] = wav.float().reshape(-1)
    meta[name] = {"text": text, "sample": sample, "frames": n, "frames_after_eos": int(inputs["frames_after_eos"][0]),
                  "max_new_tokens": 10}
    print(name, meta[name], "audio", wav.shape, flush=True)
save_file({k: v.contiguous() for k, v in ref.items()}, os.path.join(out, "ref.safetensors"))
json.dump(meta, open(os.path.join(out, "ref.json"), "w"), indent=1)
print("TINY DONE")
