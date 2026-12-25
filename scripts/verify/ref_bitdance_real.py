#!/usr/bin/env python3
"""BitDance real-weight references (CUDA, BF16 as the release runs) for
diffusion/bitdance_real_test.go.

    python -I scripts/verify/ref_bitdance_real.py <BitDance checkout> <release folder> <out>

<BitDance checkout> is github.com/shallowdream204/BitDance (59f56e6);
<release folder> holds shallowdream204/BitDance-14B-64x (or -16x). Runs
BitDanceT2IPipeline.generate (1024 x 1024, 50 head steps, guidance 7.5,
seed 42, the release's example prompt) and records, for a teacher-forced
comparison (its draws come from the CUDA generator):

  ref.safetensors
    ids.cond / ids.uncond   the prompts' tokens
    noise                   (steps, (S+1)·P·Z) every torch.randn the head's
                            sampler drew, in order
    cond                    (steps, 2, P, D) the head's condition (LM state
                            plus 2-D position), conditional half first
    pred                    (steps, P, Z) the head's output before the sign
    tokens                  (1, h·w, Z) the bits, patch-major
    image                   (1, 3, H, W) the decoded image in [-1, 1]
  ref32.safetensors (the F32 yardstick: the same weights, F32 compute)
    cond                    (steps, 2, P, D) the decoder's states for the
                            release's bits (every Linear's BF16 weight
                            upcast at the call)
    pred.<i>                the head at F32 on the BF16 run's cond<i> with
                            the same draws, for a few steps i
    image                   the autoencoder at F32 on the bits
  ref.json                  settings, timings and memory

The head's flash_attn call (64 tokens > 32) is replaced by PyTorch's SDPA
(the same attention, no flash_attn build; the module is loaded with it in
place of its import). transformers 5.x needs the two
shims of ref_bitdance_tiny.py (cache indexing, the 4-D mask cut to the key
length as 4.57 did).
"""
import json, os, sys, time, types

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

src, model_dir, out = sys.argv[1], sys.argv[2], sys.argv[3]
PROMPT = ("A close-up portrait in a cinematic photography style, capturing a girl-next-door look on a sunny daytime "
          "urban street. She wears a khaki sweater, with long, flowing hair gently draped over her shoulders. Her head "
          "is turned slightly, revealing soft facial features illuminated by realistic, delicate sunlight coming from "
          "the left. The sunlight subtly highlights individual strands of her hair. The image has a Canon film-like "
          "color tone, evoking a warm nostalgic atmosphere.")
H = W = 1024
STEPS, CFG, SEED = 50, 7.5, 42
YARD_STEPS = [0, 1, 21, 42, 63]
os.makedirs(out, exist_ok=True)
sys.path.insert(0, src)

from transformers.cache_utils import DynamicCache  # noqa: E402

if not hasattr(DynamicCache, "__getitem__"):
    DynamicCache.__getitem__ = lambda self, i: (self.layers[i].keys, self.layers[i].values)


def flash_attn_func(q, k, v, causal=False):
    return F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                          is_causal=causal).transpose(1, 2)


# The head's module imports flash_attn at the top; load it with SDPA in its
# place (a stub module in sys.modules would confuse transformers' probe).
import modeling.vision_head  # noqa: E402,F401

_name = "modeling.vision_head.flow_head_parallel_x"
_path = os.path.join(src, "modeling", "vision_head", "flow_head_parallel_x.py")
_code = open(_path, encoding="utf-8").read()
assert "from flash_attn import flash_attn_func" in _code
_mod = types.ModuleType(_name)
_mod.__file__, _mod.__package__ = _path, "modeling.vision_head"
_mod.flash_attn_func = flash_attn_func
sys.modules[_name] = _mod
exec(compile(_code.replace("from flash_attn import flash_attn_func", ""), _path, "exec"), _mod.__dict__)

from modeling.t2i_pipeline import BitDanceT2IPipeline  # noqa: E402
import modeling.vision_head.sampling_x as sx  # noqa: E402

torch.set_grad_enabled(False)
t0 = time.time()
pipe = BitDanceT2IPipeline(model_path=model_dir, device="cuda")
load_s = time.time() - t0
base = pipe.llm_model.model
fwd = base.forward


def cut_mask(*a, attention_mask=None, past_key_values=None, inputs_embeds=None, **k):
    if attention_mask is not None and attention_mask.dim() == 4:
        kv = past_key_values.get_seq_length() + inputs_embeds.shape[1]
        assert bool(attention_mask.all())
        attention_mask = attention_mask[..., :kv]
    return fwd(*a, attention_mask=attention_mask, past_key_values=past_key_values, inputs_embeds=inputs_embeds, **k)


base.forward = cut_mask

# --- the release's run, recording the head's draws, inputs and outputs ---
rec = {"noise": [], "cond": [], "pred": []}
draws = []
orig_randn, orig_randn_like = torch.randn, torch.randn_like


def randn(*a, **k):
    x = orig_randn(*a, **k)
    draws.append(x.float().flatten().cpu())
    return x


def randn_like(*a, **k):
    x = orig_randn_like(*a, **k)
    draws.append(x.float().flatten().cpu())
    return x


orig_sample = pipe.vision_head.sample


def sample(z, cfg, num_sampling_steps):
    draws.clear()
    sx.torch.randn, sx.torch.randn_like = randn, randn_like
    try:
        y = orig_sample(z, cfg=cfg, num_sampling_steps=num_sampling_steps)
    finally:
        sx.torch.randn, sx.torch.randn_like = orig_randn, orig_randn_like
    rec["noise"].append(torch.cat(draws))
    rec["cond"].append(z.float().cpu())
    rec["pred"].append(y[: y.shape[0] // 2 if cfg > 1 else y.shape[0]].float().cpu()[0])
    return y


pipe.vision_head.sample = sample
caught = {}
orig_decode = pipe.decode_image


def decode(lat, image_size=None, ps=1):
    caught["tokens"] = lat.float().cpu()
    img = orig_decode(lat, image_size, ps)
    caught["image"] = img.float().cpu()
    return img


pipe.decode_image = decode
torch.cuda.reset_peak_memory_stats()
torch.cuda.synchronize()
t0 = time.time()
pil = pipe.generate(prompt=PROMPT, height=H, width=W, num_sampling_steps=STEPS, guidance_scale=CFG, num_images=1, seed=SEED)[0]
torch.cuda.synchronize()
gen_s = time.time() - t0
peak = torch.cuda.max_memory_allocated() / 2**30
pil.save(os.path.join(out, "release.png"))
pipe.vision_head.sample = orig_sample
pipe.decode_image = orig_decode
cond_txt = f"<|im_start|>user\n{PROMPT}<|im_end|>\n<|im_start|>assistant\n"
ids_c = torch.tensor(pipe.tokenizer.encode(cond_txt), dtype=torch.int64)
ids_u = torch.tensor(pipe.tokenizer.encode("<|im_start|>assistant\n"), dtype=torch.int64)
ref = {"ids.cond": ids_c, "ids.uncond": ids_u, "noise": torch.stack(rec["noise"]), "cond": torch.stack(rec["cond"]),
       "pred": torch.stack(rec["pred"]), "tokens": caught["tokens"], "image": caught["image"]}
save_file({k: v.contiguous() for k, v in ref.items()}, os.path.join(out, "ref.safetensors"))
n_steps = len(rec["cond"])
print(f"release: loaded {load_s:.0f} s, generated in {gen_s:.1f} s, {n_steps} steps, peak {peak:.1f} GiB", flush=True)

# --- F32 yardstick ---
ref32 = {}
with torch.autocast("cuda", enabled=False):
    # the autoencoder on the bits
    pipe.ae.float()
    h, w = H // pipe.vae_patch_size, W // pipe.vae_patch_size
    ref32["image"] = pipe.decode_image(caught["tokens"].cuda(), [h, w], ps=pipe.ps).float().cpu()
    pipe.ae.to(torch.bfloat16)
    # the head on the BF16 run's conditions, replaying its draws
    pipe.vision_head.float()
    for i in YARD_STEPS:
        if i >= n_steps:
            continue
        q = list(torch.split(rec["noise"][i], rec["pred"][i].numel()))

        def replay(*a, **k):
            return q.pop(0).view(rec["pred"][i].shape).unsqueeze(0).cuda()

        sx.torch.randn, sx.torch.randn_like = replay, replay
        try:
            y = orig_sample(rec["cond"][i].cuda(), cfg=CFG, num_sampling_steps=STEPS)
        finally:
            sx.torch.randn, sx.torch.randn_like = orig_randn, orig_randn_like
        ref32[f"pred.{i}"] = y[0].float().cpu()
    del pipe.vision_head, orig_sample
    torch.cuda.empty_cache()

    # the decoder at F32 compute on the release's bits (teacher forced)
    lin = torch.nn.Linear.forward

    def lin32(self, x):
        return F.linear(x, self.weight.to(x.dtype), None if self.bias is None else self.bias.to(x.dtype))

    torch.nn.Linear.forward = lin32
    try:
        tok = pipe.tokenizer
        P = pipe.parallel_num
        emb = lambda ids: base.embed_tokens(torch.tensor(ids, device="cuda")).float()  # noqa: E731
        head_ids = [tok.convert_tokens_to_ids("<|vision_start|>"), tok.convert_tokens_to_ids(f"<|res_{h}|>"),
                    tok.convert_tokens_to_ids(f"<|res_{w}|>")] + [tok.convert_tokens_to_ids(f"<|query_{i}|>") for i in range(1, P)]
        pos = pipe.get_2d_embed(h, w, ps=pipe.ps).unsqueeze(0).float()
        mlp = pipe.embed_vision_mlp.float()
        bits = caught["tokens"].cuda()
        states = []
        for ids in (ids_c.tolist(), ids_u.tolist()):
            x = emb(ids + head_ids).unsqueeze(0)
            o = base(inputs_embeds=x[:, :-P], use_cache=True)
            pkv = o.past_key_values
            m = torch.ones((1, 1, P, P + pkv.get_seq_length()), dtype=torch.bool, device="cuda")
            o = base(inputs_embeds=x[:, -P:], past_key_values=pkv, use_cache=True, attention_mask=m)
            pkv, hid = o.past_key_values, o.last_hidden_state[:, -P:]
            st = []
            for i in range(n_steps):
                st.append((hid + pos[:, i * P:(i + 1) * P]).float().cpu()[0])
                if i + 1 == n_steps:
                    break
                inp = mlp(bits[:, i * P:(i + 1) * P]) + pos[:, i * P:(i + 1) * P]
                m = torch.ones((1, 1, P, P + pkv.get_seq_length()), dtype=torch.bool, device="cuda")
                o = base(inputs_embeds=inp, past_key_values=pkv, use_cache=True, attention_mask=m)
                pkv, hid = o.past_key_values, o.last_hidden_state[:, -P:]
            states.append(torch.stack(st))
            del pkv
            torch.cuda.empty_cache()
        ref32["cond"] = torch.stack(states, dim=1)  # (steps, 2, P, D)
    finally:
        torch.nn.Linear.forward = lin

save_file({k: v.contiguous() for k, v in ref32.items()}, os.path.join(out, "ref32.safetensors"))


def rel(a, b):
    return float((a - b).norm() / b.norm())


print("yardstick: release BF16 vs F32 cond rel", [round(rel(ref["cond"][i], ref32["cond"][i]), 5) for i in YARD_STEPS if i < n_steps])
for i in YARD_STEPS:
    if f"pred.{i}" in ref32:
        a, b = ref["pred"][i], ref32[f"pred.{i}"]
        print(f"yardstick: head step {i} BF16 vs F32 rel {rel(a, b):.4f}, signs equal {(a.sign() == b.sign()).float().mean():.4f}")
print(f"yardstick: AE BF16 vs F32 max {float((ref['image'] - ref32['image']).abs().max()):.4f}")
json.dump({"prompt": PROMPT, "height": H, "width": W, "steps": STEPS, "guidance": CFG, "seed": SEED, "yard_steps": YARD_STEPS,
           "load_s": load_s, "gen_s": gen_s, "peak_gib": peak, "decode_steps": n_steps},
          open(os.path.join(out, "ref.json"), "w"), indent=1)
print("wrote", out)
