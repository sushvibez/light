"""Tiny-weight reference for LocateAnything-3B (NVlabs/Eagle, Embodied/).

Usage: python -I ref_locateanything.py <light testdata dir> <Eagle checkout>/Embodied/eaglevl/utils/lam [site dir]

The release pins transformers 4.57.1; with a newer one installed, give a
folder holding transformers 4.57.1, tokenizers 0.22 and huggingface_hub
0.36 (pip install --no-deps --target <dir> ...) as the third argument.

Builds LocateAnythingForConditionalGeneration from the release's own
modules (modeling_locateanything, modeling_vit = MoonViT, modeling_qwen2,
generate_utils, image_processing_locateanything; the same files as the
Hugging Face repo nvidia/LocateAnything-3B) with small random weights (F32,
CPU, SDPA attention) and saves to <testdata>/locateanything-tiny/:

  model.safetensors + config.json   the tiny checkpoint in the release layout
  vision.safetensors                processor input / output (PIL bicubic
                                    resizes, patchify), MoonViT tokens after
                                    the patch merger and the mlp1 projector,
                                    for a grid that interpolates the position
                                    table and one that does not
  gen_<mode>.safetensors / .json    model.generate in fast, slow and hybrid
                                    mode (greedy, repetition penalty, top-p):
                                    the logits of every forward and the tokens
  decode.safetensors / .json        generate_utils.sample_tokens and
                                    handle_pattern on crafted 6-row logits
                                    (boxes, points, empty boxes, abnormal
                                    coordinates, <ref> text, fallbacks)

The tiny language model is steered toward box syntax: its blocks' output
projections are scaled down so each position mostly predicts from its own
input token (a bigram table written into the embeddings and the LM head),
which drives generation through Parallel Box Decoding, the NTP fallback and
back.
"""
import importlib
import json
import os
import sys
import types

if len(sys.argv) > 3:
    sys.path.insert(0, sys.argv[3])

import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file

# Tiny vocabulary: the release's special ids are config fields.
V = 160
IDS = dict(box_start=10, box_end=11, ref_start=12, ref_end=13, none=14, image=15, mask=16, null=17,
           im_end=18, switch=19, coord_start=40, coord_end=140)


def load_lam(root):
    pkg = types.ModuleType("lam")
    pkg.__path__ = [root]
    sys.modules["lam"] = pkg
    mods = {}
    for n in ("configuration_locateanything", "modeling_vit", "modeling_qwen2", "generate_utils",
              "modeling_locateanything", "image_processing_locateanything"):
        mods[n] = importlib.import_module("lam." + n)
    return mods


def tiny_config(mods):
    vision = dict(model_type="moonvit", patch_size=4, init_pos_emb_height=8, init_pos_emb_width=8,
                  num_attention_heads=2, num_hidden_layers=2, hidden_size=32, intermediate_size=48,
                  merge_kernel_size=[2, 2])
    text = dict(architectures=["Qwen2ForCausalLM"], model_type="qwen2", hidden_size=64, intermediate_size=96,
                num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, vocab_size=V,
                rms_norm_eps=1e-6, rope_theta=1000000.0, max_position_embeddings=512, sliding_window=512,
                use_sliding_window=False, tie_word_embeddings=False, hidden_act="silu", block_size=6,
                causal_attn=False, text_mask_token_id=IDS["mask"], null_token_id=IDS["null"],
                switch_token_id=IDS["switch"], eos_token_id=IDS["im_end"], bos_token_id=0)
    top = dict(vision_config=vision, text_config=text, image_token_index=IDS["image"],
               box_start_token_id=IDS["box_start"], box_end_token_id=IDS["box_end"],
               coord_start_token_id=IDS["coord_start"], coord_end_token_id=IDS["coord_end"],
               ref_start_token_id=IDS["ref_start"], ref_end_token_id=IDS["ref_end"], none_token_id=IDS["none"])
    cfg = mods["configuration_locateanything"].LocateAnythingConfig(**top)
    cfg.text_config._attn_implementation = "sdpa"
    cfg.vision_config._attn_implementation = "sdpa"
    cfg._attn_implementation = "sdpa"
    return cfg, top


def bigram():
    """next[t] = the token the steered model favours after t (with runner-ups)."""
    nxt = {}
    nxt[IDS["mask"]] = [(70, 3.0), (IDS["box_end"], 2.8), (135, 2.9)]
    nxt[IDS["box_end"]] = [(IDS["box_start"], 3.0), (IDS["im_end"], 2.0)]
    nxt[IDS["box_start"]] = [(60, 3.0), (135, 2.5)]
    nxt[7] = [(IDS["box_start"], 3.0)]  # the prompt's last token
    for c in range(IDS["coord_start"], IDS["coord_end"] + 1):
        nxt[c] = [(c + 3 if c + 3 <= IDS["coord_end"] else IDS["box_end"], 2.5)]
    return nxt


def build(mods, cfg, seed):
    torch.manual_seed(seed)
    m = mods["modeling_locateanything"].LocateAnythingForConditionalGeneration(cfg).float().eval()
    with torch.no_grad():
        for name, p in m.named_parameters():
            if name.endswith("bias"):
                p.copy_(0.05 * torch.randn_like(p))
            elif "norm" in name and name.endswith("weight"):
                p.copy_(1 + 0.2 * torch.randn_like(p))
            elif "pos_emb" in name:
                p.copy_(0.5 * torch.randn_like(p))
            else:
                p.copy_(torch.randn_like(p) * (0.4 / max(1, p.shape[-1]) ** 0.5 if p.dim() > 1 else 0.1))
        lm = m.language_model
        # Steering: weak blocks, embeddings as near one-hot keys, the LM head
        # as the bigram table.
        for layer in lm.model.layers:
            layer.self_attn.o_proj.weight.mul_(0.15)
            layer.mlp.down_proj.weight.mul_(0.15)
        D = cfg.text_config.hidden_size
        E = torch.randn(V, D)
        E = E / E.norm(dim=-1, keepdim=True) * D ** 0.5
        lm.model.embed_tokens.weight.copy_(E)
        lm.model.norm.weight.fill_(1.0)
        H = 0.3 * torch.randn(V, D) / D ** 0.5
        for t, outs in bigram().items():
            for o, s in outs:
                H[o] += 2.5 * s * E[t] / D
        lm.lm_head.weight.copy_(H)
    return m


class FakeTok:
    model_max_length = 4096

    def batch_decode(self, ids, skip_special_tokens=False):
        return [" ".join(str(int(i)) for i in row) for row in ids]

    def decode(self, ids, skip_special_tokens=False):
        return " ".join(str(int(i)) for i in ids)


def preprocess(mods, img, limit):
    ip = mods["image_processing_locateanything"].LocateAnythingImageProcessor(patch_size=4, in_token_limit=limit,
                                                                              merge_kernel_size=[2, 2])
    out = ip.preprocess([img], return_tensors="pt")
    return out["pixel_values"].float(), torch.as_tensor(np.asarray(out["image_grid_hws"]), dtype=torch.int64)


def decode_cases(mods):
    """Crafted (6, V) logits through sample_tokens + handle_pattern."""
    gu = mods["generate_utils"]
    tok = {"box_start_token_id": IDS["box_start"], "box_end_token_id": IDS["box_end"],
           "coord_start_token_id": IDS["coord_start"], "coord_end_token_id": IDS["coord_end"],
           "ref_start_token_id": IDS["ref_start"], "ref_end_token_id": IDS["ref_end"], "none_token_id": IDS["none"],
           "null_token_id": IDS["null"], "im_end_token_id": IDS["im_end"], "switch_token_id": IDS["switch"],
           "default_mask_token_id": IDS["mask"]}
    g = torch.Generator().manual_seed(3)
    cases = []

    def peaked(rows):
        """rows: per position a list of (token, logit) over a noisy floor."""
        lg = torch.randn(len(rows), V, generator=g) * 0.5
        for i, r in enumerate(rows):
            for t, v in r:
                lg[i, t] = v
        return lg

    cs, ce = IDS["coord_start"], IDS["coord_end"]
    bs, be, nul, ie = IDS["box_start"], IDS["box_end"], IDS["null"], IDS["im_end"]
    specs = [
        ("box", [[(bs, 9)], [(50, 9)], [(60, 9)], [(90, 9)], [(100, 9)], [(be, 9)]]),
        ("box_soft_end", [[(bs, 6)], [(50, 6), (52, 5)], [(60, 6)], [(90, 6)], [(100, 6)], [(be, 3), (nul, 3), (5, 4)]]),
        ("point", [[(bs, 9)], [(50, 9)], [(60, 9)], [(be, 9)], [(nul, 9)], [(nul, 9)]]),
        ("point_coordtail", [[(bs, 9)], [(50, 9)], [(60, 9)], [(be, 7), (70, 6)], [(nul, 7), (71, 6)], [(nul, 9)]]),
        ("empty", [[(bs, 9)], [(IDS["none"], 8)], [(be, 8)], [(nul, 7)], [(nul, 7)], [(nul, 7)]]),
        ("abnormal", [[(bs, 9)], [(50, 5), (130, 4.8)], [(60, 9)], [(90, 9)], [(100, 9)], [(be, 9)]]),
        ("abnormal_close", [[(bs, 9)], [(50, 5), (70, 4.8)], [(60, 9)], [(90, 9)], [(100, 9)], [(be, 9)]]),
        ("no_end", [[(bs, 9)], [(50, 9)], [(60, 9)], [(90, 9)], [(100, 9)], [(5, 9)]]),
        ("coord_missing", [[(bs, 9)], [(50, 9)], [(3, 12)], [(90, 9)], [(100, 9)], [(be, 9)]]),
        ("ref", [[(IDS["ref_start"], 9)], [(20, 9)], [(21, 9)], [(IDS["ref_end"], 9)], [(IDS["ref_end"], 9)], [(nul, 9)]]),
        ("ref_coord_top", [[(IDS["ref_start"], 9)], [(60, 9), (20, 8)], [(21, 9)], [(22, 9)], [(nul, 9)], [(nul, 9)]]),
        ("text", [[(20, 9)], [(21, 9)], [(nul, 9)], [(nul, 9)], [(nul, 9)], [(nul, 9)]]),
        ("null_first", [[(nul, 9)], [(21, 9)], [(nul, 9)], [(nul, 9)], [(nul, 9)], [(nul, 9)]]),
        ("im_end_first", [[(ie, 9)], [(nul, 9)], [(nul, 9)], [(nul, 9)], [(nul, 9)], [(nul, 9)]]),
        ("noise", [[], [], [], [], [], []]),
    ]
    gen = torch.tensor([[1, 2, 3, 50, 60, bs, be, 20]])
    tens = {}
    for name, rows in specs:
        lg = peaked(rows)
        tens[name] = lg.contiguous()
        for mode in ("hybrid", "fast"):
            for rp, tp in ((1.0, None), (1.1, 0.9)):
                kw = dict(generation_mode=mode, repetition_penalty=rp, temperature=0, keep_k=5)
                if tp is not None:
                    kw["top_p"] = tp
                _, _, x0, box = gu.sample_tokens(lg[None].clone(), gen, tok, **kw)
                new = x0[0] if (box[0] == 0).all() else box[0]
                pat = gu.handle_pattern(new, tok, mode)
                cases.append({"name": name, "mode": mode, "rep": rp, "top_p": tp or 0.0,
                              "type": pat["type"], "tokens": [int(t) for t in pat["tokens"]]})
        # NTP: one row.
        _, _, x0, _ = gu.sample_tokens(lg[None, :1].clone(), gen, tok, repetition_penalty=1.1, top_p=0.9, temperature=0)
        cases.append({"name": name, "mode": "ar", "rep": 1.1, "top_p": 0.9, "type": "ar", "tokens": [int(x0[0, 0])]})
    return {"generated": gen[0].tolist(), "cases": cases}, tens


def main():
    out_dir = os.path.join(sys.argv[1], "locateanything-tiny")
    os.makedirs(out_dir, exist_ok=True)
    mods = load_lam(sys.argv[2])
    cfg, top = tiny_config(mods)
    m = build(mods, cfg, 11)
    state = {k: v.contiguous() for k, v in m.state_dict().items()}
    save_file(state, os.path.join(out_dir, "model.safetensors"))
    top["text_config"]["_attn_implementation"] = "sdpa"
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(top, f, indent=1)

    # Vision: a 37 x 23 image over the token limit (downscale, then up to the
    # 8-pixel grid) and a 32 x 32 one at the table's own 8 x 8 grid.
    rng = np.random.default_rng(5)
    vis = {}
    for name, (w, h, limit) in {"a": (37, 23, 20), "b": (32, 32, 4096)}.items():
        img = Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8), "RGB")
        pv, grid = preprocess(mods, img, limit)
        with torch.no_grad():
            toks = m.vision_model(pixel_values=pv, grid_hws=grid)
            merged = torch.cat(toks, 0)
            proj = m.mlp1(merged)
        vis[name + ".rgb"] = torch.from_numpy(np.asarray(img).copy())
        vis[name + ".pixel_values"] = pv.contiguous()
        vis[name + ".grid"] = grid.contiguous()
        vis[name + ".merged"] = merged.contiguous()
        vis[name + ".proj"] = proj.contiguous()
        print("vision", name, tuple(pv.shape), grid.tolist(), tuple(proj.shape))
    save_file(vis, os.path.join(out_dir, "vision.safetensors"))

    # Generation on image a.
    pv, grid = vis["a.pixel_values"], vis["a.grid"]
    n_img = int(grid[0, 0] * grid[0, 1]) // 4
    prompt = [1, 2, 3, 4] + [IDS["image"]] * n_img + [5, 6, 30, 135, 7]
    input_ids = torch.tensor([prompt])
    lm = m.language_model
    orig = lm.forward
    for mode in ("fast", "slow", "hybrid"):
        rec = []

        def fwd(*a, **kw):
            o = orig(*a, **kw)
            rec.append((kw["input_ids"].clone(), kw["position_ids"].clone(), o.logits[0].detach().clone()))
            return o

        lm.forward = fwd
        res = m.generate(pixel_values=pv, input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                         image_grid_hws=grid, tokenizer=FakeTok(), max_new_tokens=48, use_cache=True,
                         generation_mode=mode, temperature=0, do_sample=False, top_p=0.9, top_k=None,
                         repetition_penalty=1.1, verbose=True)
        lm.forward = orig
        text, hist, _ = res
        tokens = [int(t) for t in text.split()]
        tens = {}
        steps = []
        for i, (ids, pos, lg) in enumerate(rec):
            tens[f"step{i}.logits"] = lg.contiguous()
            steps.append({"input_ids": ids[0].tolist(), "positions": pos[0].tolist()})
        save_file(tens, os.path.join(out_dir, f"gen_{mode}.safetensors"))
        with open(os.path.join(out_dir, f"gen_{mode}.json"), "w", encoding="utf-8") as f:
            json.dump({"prompt": prompt, "tokens": tokens, "history": [h[0] for h in hist], "steps": steps}, f)
        print(mode, len(rec), "forwards;", [h[0] for h in hist])
        print("  ", tokens)

    meta, tens = decode_cases(mods)
    save_file(tens, os.path.join(out_dir, "decode.safetensors"))
    with open(os.path.join(out_dir, "decode.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=0)


if __name__ == "__main__":
    main()
