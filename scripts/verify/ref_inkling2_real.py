#!/usr/bin/env python3
"""Real-weight Inkling-2-Mini reference for models/inkling2_real_test.go and
engine/inkling2_real_test.go.

    python -I scripts/verify/ref_inkling2_real.py <snapshot dir> <image.png> <out_dir>

Runs transformers' own Inkling2LoopForConditionalGeneration (transformers
5.27.1) on thinkingmachines/Inkling-2-Mini in float32 on the CPU, with the
checkpoint's tokenizer, chat template and Inkling2Processor.

Memory: transformers dequantizes the NVFP4 / MXFP8 routed experts on load
to the model's dtype, 24.5 B values (98 GB in float32). Here the experts
are instead dequantized when a token is routed to them, by transformers' own
Inkling2LoopDequantizeExperts and Interleave ops on that expert's slice of
the stored tensors, and kept in a bounded cache (INKLING2_EXPERT_CACHE_GB,
default 12); the experts' forward is transformers' eager one. Every other
tensor is loaded by from_pretrained (its conversion mapping: renames, vocab
unpadding, message-query merge) from a copy of the checkpoint without the
expert tensors, in float32. The result is the float32 model exactly (the
dequantized NVFP4 / MXFP8 values are exact in float32).

Two cases, each a user message through the chat template (the default
thinking effort): a text question, and the image (Inkling2Processor: no
resize, one token per 40 x 40 tile) followed by a question. Recorded per
case in <out_dir>: the prompt ids, the prefill's logits at every position
(<case>_prefill.f32, N x V little-endian float32), then INKLING2_STEPS
(32) greedy tokens decoded one at a time with the cache and the logits of
each decode step (<case>_steps.f32, (STEPS-1) x V: the step after feeding
greedy token j); for the image also the processor's pixel values and the
vision tower's features. ref.json holds the ids, tokens, texts and shapes.
"""
import collections, glob, json, os, re, shutil, sys, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoProcessor, Inkling2LoopForConditionalGeneration
from transformers.core_model_loading import Inkling2LoopDequantizeExperts, Interleave
from transformers.models.inkling2_loop import modeling_inkling2_loop as mil

snap, img_path, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
torch.set_grad_enabled(False)
torch.set_num_threads(int(os.environ.get("INKLING2_THREADS") or len(os.sched_getaffinity(0))))
STEPS = int(os.environ.get("INKLING2_STEPS", "32"))
BUDGET = float(os.environ.get("INKLING2_EXPERT_CACHE_GB", "12")) * 1e9
weights = [p for p in glob.glob(os.path.join(snap, "*.safetensors")) if not os.path.basename(p).startswith("mtp")]
assert len(weights) == 1, weights
t0 = time.time()


def log(*a):
    print("[%6.1fs]" % (time.time() - t0), *a, flush=True)


class ExpertStore:
    """Routed experts dequantized on use (transformers' ops), LRU-cached."""

    def __init__(self, path):
        self.f = safe_open(path, "pt")
        self.keys = set(self.f.keys())
        self.cache, self.bytes, self.misses = collections.OrderedDict(), 0, 0
        self.op = Inkling2LoopDequantizeExperts()

    class _F32:
        @staticmethod
        def get_parameter(name):
            return torch.empty(0, dtype=torch.float32)

    def _deq(self, name, e):
        pats = [name, name + "_scale", name + "_amax", name + "_outer_scale_denominator"]
        d = {}
        for p in pats:
            if p in self.keys:
                d[p] = self.f.get_tensor(p) if p.endswith("_outer_scale_denominator") else self.f.get_slice(p)[e:e + 1]
        w = self.op.convert(d, pats, ["w"], model=self._F32, full_layer_name="w")["w"]
        return w.float()

    def get(self, layer, e):
        key = (layer, e)
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        self.misses += 1
        if self.misses % 500 == 0:
            log("expert misses", self.misses, "cached %.1f GB" % (self.bytes / 1e9))
        p = "model.llm.layers.%d.mlp.experts." % layer
        gu = Interleave(dim=1).convert({"w": self._deq(p + "w13_weight", e)}, None, ["w"])["w"][0].contiguous()
        dn = self._deq(p + "w2_weight", e)[0].contiguous()
        self.cache[key] = (gu, dn)
        self.bytes += 4 * (gu.numel() + dn.numel())
        while self.bytes > BUDGET:
            _, (a, b) = self.cache.popitem(last=False)
            self.bytes -= 4 * (a.numel() + b.numel())
        return gu, dn


STORE = ExpertStore(weights[0])


def experts_init(self, config):
    nn.Module.__init__(self)
    self.config = config
    self.num_experts = config.n_routed_experts
    self.hidden_dim = config.hidden_size
    self.intermediate_dim = config.moe_intermediate_size
    # Placeholders: the weights come from STORE.
    self.gate_up_proj = nn.Parameter(torch.zeros(self.num_experts, 2, 1))
    self.down_proj = nn.Parameter(torch.zeros(self.num_experts, 1, 1))
    self.act_fn = mil.Inkling2LoopSoftcappedSwiGLU(config)
    self.layer = None


def experts_forward(self, hidden_states, top_k_index, top_k_weights):
    # transformers' Inkling2LoopExperts.forward (eager), weights from STORE.
    final_hidden_states = torch.zeros_like(hidden_states, dtype=torch.float32)
    expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
    expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
    for expert_idx in expert_hit:
        expert_idx = expert_idx[0]
        if expert_idx == self.num_experts:
            continue
        gate_up, down = STORE.get(self.layer, int(expert_idx))
        top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
        current_state = hidden_states[token_idx]
        current_hidden_states = self._apply_gate(F.linear(current_state, gate_up))
        current_hidden_states = F.linear(current_hidden_states, down)
        current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
        final_hidden_states.index_add_(0, token_idx, current_hidden_states.to(final_hidden_states.dtype))
    return final_hidden_states.to(hidden_states.dtype)


mil.Inkling2LoopExperts.__init__ = experts_init
mil.Inkling2LoopExperts.forward = experts_forward

# The checkpoint without its routed experts.
ck = os.path.join(out, "_ckpt")
os.makedirs(ck, exist_ok=True)
for f in os.listdir(snap):
    if f.endswith(".json") and f != "model.safetensors.index.json":
        shutil.copy(os.path.join(snap, f), ck)
if not os.path.exists(os.path.join(ck, "model.safetensors")):
    with safe_open(weights[0], "pt") as f:
        sd = {k: f.get_tensor(k) for k in f.keys() if ".mlp.experts." not in k}
    save_file(sd, os.path.join(ck, "model.safetensors"), metadata={"format": "pt"})
    del sd
log("checkpoint without experts written")

model, info = Inkling2LoopForConditionalGeneration.from_pretrained(ck, dtype=torch.float32, output_loading_info=True)
model.eval()
missing = [k for k in info.get("missing_keys", []) if not re.search(r"\.mlp\.experts\.(gate_up|down)_proj$", k)]
bad = {k: v for k, v in info.items() if v and k != "missing_keys"}
assert not missing and not bad, (missing, bad)
n = 0
for name, mod in model.named_modules():
    if isinstance(mod, mil.Inkling2LoopExperts):
        mod.layer = int(re.search(r"layers\.(\d+)\.", name).group(1))
        n += 1
tc = model.config.text_config
assert n == tc.num_hidden_layers, n
assert all(p.dtype == torch.float32 for p in model.parameters())
log("model loaded:", n, "expert layers;", len(info.get("missing_keys", [])), "expert placeholders")

proc = AutoProcessor.from_pretrained(snap)
tok = proc.tokenizer


def run(name, ids, **mm):
    """Prefill + greedy decode with the cache; writes the logits."""
    t = time.time()
    o = model(input_ids=ids, use_cache=True, **mm)
    pre = o.logits[0].float().numpy()
    pre.tofile(os.path.join(out, name + "_prefill.f32"))
    log(name, "prefill", tuple(pre.shape), "%.1fs" % (time.time() - t))
    cache, greedy, steps, margins = o.cache, [], [], []
    last = o.logits[0, -1]
    for j in range(STEPS):
        top = torch.topk(last, 2)
        nxt = int(top.indices[0])
        greedy.append(nxt)
        margins.append(float(top.values[0] - top.values[1]))
        if j == STEPS - 1:
            break
        o = model(input_ids=torch.tensor([[nxt]]), cache=cache, use_cache=True)
        cache, last = o.cache, o.logits[0, -1]
        steps.append(last.float().numpy())
    np.stack(steps).astype(np.float32).tofile(os.path.join(out, name + "_steps.f32"))
    text = tok.decode(greedy)
    log(name, "greedy", greedy, repr(text), "%.1fs" % (time.time() - t), "expert misses", STORE.misses)
    return {"ids": ids[0].tolist(), "greedy": greedy, "greedy_text": text, "margins": margins,
            "prefill_shape": list(pre.shape)}


ref = {"steps": STEPS, "vocab": tc.unpadded_vocab_size if hasattr(tc, "unpadded_vocab_size") else tc.vocab_size}

# Text.
TQ = "Explain in two sentences why the sky is blue."
text_prompt = tok.apply_chat_template([{"role": "user", "content": TQ}], add_generation_prompt=True, tokenize=False)
tids = torch.tensor([tok.encode(text_prompt, add_special_tokens=False)])
ref["text"] = {"question": TQ, "prompt": text_prompt} | run("text", tids)

# Image, then the question.
IQ = "Describe this image in one sentence."
img = Image.open(img_path).convert("RGB")
shutil.copy(img_path, os.path.join(out, "image.png"))
msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": IQ}]}]
inp = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")
pv, grid = inp["pixel_values"].float(), inp["image_grid_thw"]
pv.numpy().tofile(os.path.join(out, "image_pixels.f32"))
feats = torch.cat(list(model.model.get_image_features(pv, grid).pooler_output)).float()
feats.numpy().tofile(os.path.join(out, "image_features.f32"))
log("image grid", grid.tolist(), "pixels", tuple(pv.shape), "features", tuple(feats.shape))
ref["image"] = {"question": IQ, "width": img.width, "height": img.height, "grid": grid[0, 1:].tolist(),
                "pixels_shape": list(pv.shape), "features_shape": list(feats.shape),
                "image_token": model.config.image_token_id} | run("image", inp["input_ids"], pixel_values=pv, image_grid_thw=grid)
json.dump(ref, open(os.path.join(out, "ref.json"), "w"), indent=1)
shutil.rmtree(ck)
log("done")
