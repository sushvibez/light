#!/usr/bin/env python3
"""Tiny Moondream 2 reference for models/moondream_test.go.

    python -I scripts/verify/ref_moondream.py <moondream-code-dir>

<moondream-code-dir> holds the Python files of vikhyatk/moondream2 at
revision 5d6c926f44e26b07957b0dd315bbedcb4c17a5fe (config.py, moondream.py,
vision.py, text.py, region.py, layers.py, rope.py, image_crops.py, lora.py,
utils.py; no weights). The script imports them as a package and builds
MoondreamModel at reduced widths in F32 with random weights. Shapes the code
hardcodes stay real: 378-pixel crops of 14-pixel patches (729 tokens, the
730-token bidirectional prefix), 27 vision layers (the code pools the
reconstructed crops to enc_n_layers x enc_n_layers), a 64-dim text head
(rotary on 32 dims), 1024 coordinate bins, 2 x 1024 size bins, a 2048-token
context. max_crops is 4 so the test image tiles 2 x 2. Pillow resizes the
crops (pyvips must be absent, as in Light).

Writes into models/testdata/moondream-tiny/:

  config.json        the checkpoint's config format ({"config": {...}})
  model.safetensors  the state dict under the checkpoint's names (model.*)
  image.png          the test image (400 x 450, RGB)
  ref.safetensors    crop row sums, image embeddings, logits
  ref.json           tilings, prompts, greedy tokens, detect / point results

Every argmax the reference takes (tokens, coordinate and size bins) is
checked for a clear top-2 margin so F32 rounding cannot flip it.
"""
import importlib, json, os, sys

import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file

SRC = os.path.abspath(sys.argv[1])
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "models", "testdata", "moondream-tiny")

sys.path.insert(0, os.path.dirname(SRC))
pkg = os.path.basename(SRC)
md = importlib.import_module(pkg + ".moondream")
cfgmod = importlib.import_module(pkg + ".config")
crops_mod = importlib.import_module(pkg + ".image_crops")
assert not crops_mod.HAS_VIPS, "uninstall pyvips: Light resizes as Pillow does"


class _NoTokenizer:
    @staticmethod
    def from_pretrained(name):
        return None


md.Tokenizer = _NoTokenizer


def prepare_crops_f32(image, config, device):
    """vision.prepare_crops with F32 pixels instead of BF16."""
    np_image = np.array(image.convert("RGB"))
    oc = crops_mod.overlap_crop_image(np_image, max_crops=config.max_crops, overlap_margin=config.overlap_margin)
    all_crops = torch.from_numpy(np.transpose(oc["crops"], (0, 3, 1, 2))).to(dtype=torch.float32)
    return all_crops.div_(255.0).sub_(0.5).div_(0.5), oc["tiling"]


md.prepare_crops = prepare_crops_f32

CONFIG = {
    "text": {"dim": 128, "ff_dim": 160, "n_layers": 2, "vocab_size": 64, "max_context": 2048, "n_heads": 2, "n_kv_heads": 2},
    "vision": {"enc_dim": 32, "enc_patch_size": 14, "enc_n_layers": 27, "enc_ff_dim": 48, "enc_n_heads": 2,
               "proj_out_dim": 128, "crop_size": 378, "max_crops": 4, "overlap_margin": 4, "proj_inner_dim": 96},
    "region": {"dim": 128, "coord_feat_dim": 16, "coord_out_dim": 1024, "size_feat_dim": 32, "size_out_dim": 2048, "inner_dim": 64},
}

MIN_GAP = [float("inf")]
_argmax = torch.argmax


def checked_argmax(x, dim=None, keepdim=False):
    v = x.float().reshape(-1, x.shape[-1]) if dim in (-1, x.dim() - 1) else x.float().reshape(1, -1)
    top = torch.topk(v, 2, dim=-1).values
    MIN_GAP[0] = min(MIN_GAP[0], float((top[:, 0] - top[:, 1]).min()))
    return _argmax(x, dim=dim, keepdim=keepdim)


torch.argmax = checked_argmax


def build(seed):
    torch.manual_seed(seed)
    cfg = cfgmod.MoondreamConfig.from_dict(CONFIG)
    m = md.MoondreamModel(cfg, dtype=torch.float32)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if name.endswith("ln1.weight") or name.endswith("ln2.weight") or name.endswith("ln.weight") or name.endswith("post_ln.weight"):
                p.copy_(1 + 0.2 * torch.randn_like(p))
            elif name.endswith(".bias"):
                p.copy_(0.2 * torch.randn_like(p))
            elif name in ("vision.pos_emb", "text.wte"):
                p.copy_(torch.randn_like(p))
            elif name.endswith("coord_features") or name.endswith("size_features"):
                p.copy_(2 * torch.randn_like(p))
            elif p.dim() == 2:
                p.copy_(torch.randn_like(p) * 1.5 / p.shape[1] ** 0.5)
    m.eval()
    return m, cfg


def test_image():
    h, w = 400, 450
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    r = 128 + 100 * np.sin(x / 23.0) * np.cos(y / 31.0)
    g = 255 * x / w
    b = 255 * ((x - 220) ** 2 + (y - 180) ** 2 < 90 ** 2) * 0.8 + 30 * np.cos((x + y) / 17.0) + 30
    img = np.stack([r, g, b], -1).clip(0, 255).astype(np.uint8)
    return Image.fromarray(img)


def greedy_answer(m, cfg, prompt, pos, n):
    """_generate_answer at temperature 0: token ids until eos or n tokens."""
    logits, _, next_token, pos = m._prefill_prompt(torch.tensor([prompt]), pos, 0, 0)
    first = logits[0].clone()
    toks = []
    mask = torch.zeros(1, 1, 2048, dtype=torch.bool)
    mask[:, :, :pos] = 1
    pos_ids = torch.tensor([pos], dtype=torch.long)
    while next_token.item() != cfg.tokenizer.eos_id and len(toks) < n:
        toks.append(next_token.item())
        emb = md.text_encoder(next_token, m.text)
        mask[:, :, pos], pos_ids[0] = 1, pos
        logits, _ = m._decode_one_tok(emb, mask, pos_ids, None)
        logits[:, cfg.tokenizer.answer_id] = float("-inf")
        pos += 1
        next_token = torch.argmax(logits, dim=-1).unsqueeze(1)
    return first, toks


def main(seed):
    MIN_GAP[0] = float("inf")
    m, cfg = build(seed)
    img = test_image()
    with torch.inference_mode():
        crops, tiling = md.prepare_crops(img, cfg.vision, device="cpu")
        u8 = torch.round((crops.float() * 0.5 + 0.5) * 255)
        row_sums = u8.sum(dim=-1)  # (N, 3, 378)
        img_emb = m._run_vision_encoder(img)
        enc = m.encode_image(img)

        caption = [1, 20, 2, 21, 3]
        m.load_encoded_image(enc)
        cap_logits, cap_toks = greedy_answer(m, cfg, caption, enc.pos, 8)

        query = [1, 22, 2, 30, 31, 32, 33, 3]
        m.load_encoded_image(enc)
        q_logits, q_toks = greedy_answer(m, cfg, query, enc.pos, 8)

        results = {}
        for kind, prompt, size in (("detect", [1, 23, 24, 2, 40, 41, 3], True), ("point", [1, 25, 2, 42, 3], False)):
            m.load_encoded_image(enc)
            logits, hidden, next_token, pos = m._prefill_prompt(torch.tensor([prompt]), enc.pos, 0, 0)
            first_tok = next_token.item()
            coord0 = md.decode_coordinate(hidden[:, -1:, :], m.region)[0, 0]
            objs = m._generate_points(hidden[:, -1:, :], next_token, pos, include_size=size, max_objects=3)
            results[kind] = {"prompt": prompt, "first_token": first_tok, "objects": objs, "coord0": coord0}
    return m, img, tiling, row_sums, img_emb, (caption, cap_logits, cap_toks), (query, q_logits, q_toks), results


def save(m, img, tiling, row_sums, img_emb, cap, qry, res):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "config.json"), "w") as f:
        json.dump({"architectures": ["HfMoondream"], "model_type": "moondream1", "config": CONFIG}, f, indent=1)
    sd = {"model." + k: v.detach().contiguous().clone() for k, v in m.state_dict().items()
          if "kv_cache" not in k and k not in ("attn_mask", "text.freqs_cis")}
    save_file(sd, os.path.join(OUT, "model.safetensors"))
    img.save(os.path.join(OUT, "image.png"))
    tensors = {
        "crop_row_sums": row_sums.float().contiguous(),
        "image_embeds": img_emb.float().contiguous(),
        "caption_logits": cap[1].float().contiguous(),
        "query_logits": qry[1].float().contiguous(),
        "detect_coord0": res["detect"]["coord0"].float().contiguous(),
        "point_coord0": res["point"]["coord0"].float().contiguous(),
    }
    save_file(tensors, os.path.join(OUT, "ref.safetensors"))
    meta = {
        "tiling": list(tiling),
        "caption": {"prompt": cap[0], "tokens": cap[2]},
        "query": {"prompt": qry[0], "tokens": qry[2]},
    }
    for k in ("detect", "point"):
        meta[k] = {"prompt": res[k]["prompt"], "first_token": res[k]["first_token"], "objects": res[k]["objects"]}
    with open(os.path.join(OUT, "ref.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps(meta))


if __name__ == "__main__":
    for seed in range(0, 50):
        out = main(seed)
        res = out[-1]
        ok = (MIN_GAP[0] > 1e-3 and all(res[k]["first_token"] != 0 and len(res[k]["objects"]) >= 2 for k in res)
              and len(out[5][2]) >= 3 and len(out[6][2]) >= 3)
        print("seed", seed, "min gap", MIN_GAP[0], "ok", ok, [len(res[k]["objects"]) for k in res], len(out[5][2]), len(out[6][2]))
        if ok:
            save(*out)
            break
    else:
        sys.exit("no seed with clear margins")
