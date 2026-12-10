"""Reference for Light's Qwen4-35B-A3B NVFP4 (models/qwen4_nvfp4_real_test.go).

    python scripts/verify/ref_qwen4_nvfp4.py <checkpoint dir> <out ref.json> [new tokens]

The checkpoint is a Model Optimizer NVFP4 one (RadixArk/Qwen4-35B-A3B-NVFP4):
routed experts NVFP4, the n-gram table FP8, the rest BF16. transformers
(>= 5.26, qwen4_moe) runs the text model in BF16 on one GPU with:
- the routed experts kept packed on the GPU and widened per hit expert to
  e2m1 * weight_scale * weight_scale_2 rounded to BF16 (what a BF16
  dequantized checkpoint holds), the expert math as transformers' own;
- the n-gram table (20 GB FP8) on the host, each looked-up row fp8 * scale
  rounded to BF16.
Writes the prompt's ids, the last position's logits, its top-10 and the
greedy continuation (full recompute per token, no cache).
Needs about 26 GB of GPU memory and 22 GB of host memory.
"""

import glob
import json
import os
import sys
import time

import torch
from safetensors import safe_open
from torch import nn

PROMPT = "The three primary colours of light are"


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


E2M1 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=torch.float32)


def widen(codes, scales, glob_):
    """codes (R, K/2) uint8, scales (R, K/16) fp8, glob_ (R,) f32 -> (R, K) bf16."""
    lut = E2M1.to(codes.device)
    lo, hi = lut[(codes & 15).long()], lut[(codes >> 4).long()]
    v = torch.stack([lo, hi], dim=-1).flatten(-2)  # even column in the low nibble
    s = scales.float().repeat_interleave(16, dim=-1)
    return (v * s * glob_[:, None]).to(torch.bfloat16)


class NVFP4Experts(nn.Module):
    """Qwen4MoeTextExperts with gate_up (E, 2I, H) and down (E, H, I) packed."""

    def __init__(self, base, gu, dn):
        super().__init__()
        self.num_experts, self.act_fn = base.num_experts, base.act_fn
        self.gu, self.dn = gu, dn  # (codes, scales, global) tuples on the GPU

    def w(self, p, e):
        return widen(p[0][e], p[1][e], p[2][e])

    def forward(self, hidden_states, top_k_index, top_k_weights):
        final = torch.zeros_like(hidden_states)
        with torch.no_grad():
            mask = torch.nn.functional.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
        for e in hit:
            e = int(e[0])
            if e == self.num_experts:
                continue
            pos, tok = torch.where(mask[e])
            cur = hidden_states[tok]
            gate, up = nn.functional.linear(cur, self.w(self.gu, e)).chunk(2, dim=-1)
            h = nn.functional.linear(self.act_fn(gate) * up, self.w(self.dn, e))
            h = h * top_k_weights[tok, pos, None]
            final.index_add_(0, tok, h.to(final.dtype))
        return final


class HostFP8Embedding(nn.Module):
    """The n-gram nn.Embedding from FP8 row shards kept on the host."""

    def __init__(self, shards, scale):
        super().__init__()
        self.shards, self.scale = shards, scale
        self.rows = shards[0].shape[0]
        self.register_buffer("weight", torch.zeros(1, dtype=torch.bfloat16), persistent=False)

    def forward(self, ids):
        flat = ids.reshape(-1).cpu()
        out = torch.empty(flat.numel(), self.shards[0].shape[1], dtype=torch.bfloat16)
        sh, local = flat // self.rows, flat % self.rows
        for s in sh.unique().tolist():
            m = sh == s
            rows = self.shards[s].view(torch.uint8).index_select(0, local[m]).view(torch.float8_e4m3fn)
            out[m] = (rows.float() * self.scale).to(torch.bfloat16)
        return out.reshape(*ids.shape, -1).to(ids.device)


def main():
    ckpt, out_path = sys.argv[1], sys.argv[2]
    n_new = int(sys.argv[3]) if len(sys.argv) > 3 else 24
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoTokenizer
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM

    dev = torch.device("cuda")
    cfg = AutoConfig.from_pretrained(ckpt)
    tc = cfg.text_config
    tc.torch_dtype = torch.bfloat16
    with init_empty_weights(include_buffers=False):
        model = Qwen4MoeForCausalLM(tc)
    model.eval()
    L, E = tc.num_hidden_layers, tc.num_experts

    log("reading shards")
    dense, experts, ngram, ngram_scale = {}, {}, {}, None
    for f in sorted(glob.glob(os.path.join(ckpt, "*.safetensors"))):
        with safe_open(f, framework="pt", device="cpu") as st:
            for k in st.keys():
                if k.startswith(("mtp.", "model.visual.")) or k.endswith(".input_scale"):
                    continue
                name = k.replace("model.language_model.", "model.", 1)
                if ".mlp.experts." in name:
                    experts[name] = st.get_tensor(k)
                elif ".ngram_embedding.shard_" in name:
                    ngram[int(name.split("shard_")[1].split(".")[0])] = st.get_tensor(k)
                elif name.endswith("ngram_embedding.weight_scale"):
                    ngram_scale = float(st.get_tensor(k).float().reshape(-1)[0])
                else:
                    dense[name] = st.get_tensor(k).to(dev)
    log(f"{len(dense)} dense, {len(experts)} expert, {len(ngram)} n-gram tensors")

    missing, unexpected = model.load_state_dict(dense, strict=False, assign=True)
    missing = [m for m in missing if ".mlp.experts." not in m and "ngram_embedding" not in m]
    if missing or unexpected:
        sys.exit(f"missing {missing[:8]}, unexpected {unexpected[:8]}")
    del dense

    log("packing experts")
    for i, layer in enumerate(model.model.layers):
        p = f"model.layers.{i}.mlp.experts."

        def stack(projs):
            codes = torch.stack([torch.cat([experts[p + f"{e}.{q}.weight"] for q in projs]) for e in range(E)])
            scales = torch.stack([torch.cat([experts[p + f"{e}.{q}.weight_scale"] for q in projs]) for e in range(E)])
            g = torch.stack([torch.cat([experts[p + f"{e}.{q}.weight_scale_2"].float().reshape(1).expand(
                experts[p + f"{e}.{q}.weight"].shape[0]) for q in projs]) for e in range(E)])
            return codes.to(dev), scales.to(dev), g.to(dev)

        layer.mlp.experts = NVFP4Experts(layer.mlp.experts, stack(["gate_proj", "up_proj"]), stack(["down_proj"]))
        for k in [k for k in experts if k.startswith(p)]:
            del experts[k]
    if ngram:
        shards = [ngram[i] for i in range(len(ngram))]
        for layer in model.model.layers:
            ple = getattr(layer, "ple", None)
            if ple is not None:
                ple.ple_embedding.ngram_embedding = HostFP8Embedding(shards, ngram_scale if ngram_scale else 1.0)
    model.to(dev)
    left = [n for n, p in model.named_parameters() if p.device.type == "meta"]
    left += [n for n, b in model.named_buffers() if b.device.type == "meta"]
    if left:
        sys.exit(f"not loaded: {left[:8]}")
    log(f"loaded; GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")

    tok = AutoTokenizer.from_pretrained(ckpt)
    ids = tok(PROMPT, return_tensors="pt").input_ids.to(dev)
    seq = ids
    greedy, last = [], None
    with torch.no_grad():
        for step in range(n_new):
            logits = model(input_ids=seq, use_cache=False).logits[0, -1].float()
            if step == 0:
                last = logits.cpu()
            nxt = int(logits.argmax())
            greedy.append(nxt)
            seq = torch.cat([seq, torch.tensor([[nxt]], device=dev)], dim=1)
    top10 = torch.topk(last, 10).indices.tolist()
    log(f"top10 {top10}; greedy {tok.decode(greedy)!r}")
    with open(out_path, "w") as f:
        json.dump({"prompt": PROMPT, "ids": ids[0].tolist(), "last_logits": last.tolist(), "top10": top10,
                   "greedy": greedy, "greedy_text": tok.decode(greedy)}, f)
    log(f"wrote {out_path}")


if __name__ == "__main__":
    main()
