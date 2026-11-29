#!/usr/bin/env python3
"""Generate small PyTorch fixtures for Jeveration's head, pixel decoder and backbone mask.

Pass a checkout of Carol-lyh/Jeveration (or its jeveration/ source directory).
No pretrained downloads; CPU torch, safetensors, einops (the vendored TA-TiTok
blocks import it) and transformers (backbone fixture) suffice.

    python -I scripts/verify/ref_jeveration.py UPSTREAM_DIR

Head: upstream heads.ImageHead. Decoder: upstream's vendored
third_party/tatitok TATiTokDecoder.forward and ResidualAttentionBlock at tiny
sizes (TiTok's size table has no tiny entry, so the module tree is built at
fixture sizes and checked against an upstream-constructed decoder's keys).
"""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import types
import torch
from torch import nn
from safetensors.torch import save_file


class Cfg(dict):
    """the attribute + .get access TiTok reads from its OmegaConf config"""
    def __getattr__(self, k):
        v = self[k]
        return Cfg(v) if isinstance(v, dict) else v


def tiny_decoder(blocks, cfg, width, layers, heads):
    """TATiTokDecoder with TiTokDecoder.__init__'s modules, in its order, at a width/depth/heads outside its size table"""
    d = blocks.TATiTokDecoder.__new__(blocks.TATiTokDecoder)
    nn.Module.__init__(d)
    vq = cfg.model.vq_model
    d.config = cfg
    d.image_size = cfg.dataset.preprocessing.crop_size
    d.patch_size = vq.vit_dec_patch_size
    d.grid_size = d.image_size // d.patch_size
    d.model_size = "tiny"
    d.num_latent_tokens = vq.num_latent_tokens
    d.token_size = vq.token_size
    d.is_legacy = vq.get("is_legacy", True)
    assert not d.is_legacy
    d.width, d.num_layers, d.num_heads = width, layers, heads
    d.decoder_embed = nn.Linear(d.token_size, width, bias=True)
    scale = width ** -0.5
    d.class_embedding = nn.Parameter(scale * torch.randn(1, width))
    d.positional_embedding = nn.Parameter(scale * torch.randn(d.grid_size ** 2 + 1, width))
    d.mask_token = nn.Parameter(scale * torch.randn(1, 1, width))
    d.latent_token_positional_embedding = nn.Parameter(scale * torch.randn(d.num_latent_tokens, width))
    d.ln_pre = nn.LayerNorm(width)
    d.transformer = nn.ModuleList([blocks.ResidualAttentionBlock(width, heads, mlp_ratio=4.0) for _ in range(layers)])
    d.ln_post = nn.LayerNorm(width)
    d.ffn = nn.Sequential(nn.Conv2d(width, d.patch_size * d.patch_size * 3, 1, padding=0, bias=True),
                          blocks.Rearrange('b (p1 p2 c) h w -> b c (h p1) (w p2)', p1=d.patch_size, p2=d.patch_size))
    d.conv_out = nn.Conv2d(3, 3, 3, padding=1, bias=True)
    d.text_context_length = vq.get("text_context_length", 77)
    d.text_embed_dim = vq.get("text_embed_dim", 768)
    d.text_guidance_proj = nn.Linear(d.text_embed_dim, width)
    d.text_guidance_positional_embedding = nn.Parameter(scale * torch.randn(d.text_context_length, width))
    # The same parameter names as the real constructor (built on the meta device at "small").
    with torch.device("meta"):
        small = Cfg(json.loads(json.dumps(cfg)))
        small["model"]["vq_model"]["vit_dec_model_size"] = "small"
        ref = blocks.TATiTokDecoder(small)
    strip = lambda keys: {k for k in keys if not k.startswith("transformer.") or k.startswith("transformer.0.")}
    assert strip(ref.state_dict()) == strip(d.state_dict()), "tiny decoder differs from upstream's module tree"
    return d.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("upstream", type=Path)
    ap.add_argument("--out", type=Path, default=Path("models/testdata/jeveration"))
    args = ap.parse_args()
    src = args.upstream
    if (src / "jeveration").is_dir():
        src = src / "jeveration"
    pkg = types.ModuleType("jeveration")
    pkg.__path__ = [str(src)]
    sys.modules["jeveration"] = pkg
    spec = importlib.util.spec_from_file_location("jeveration.heads", src / "heads.py")
    heads = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = heads
    spec.loader.exec_module(heads)
    torch.manual_seed(42)
    head = heads.ImageHead(8, code_dim=4, n_tok=5, width=12, depth=2, heads=3, cdim=6).eval()
    ch, wide = nn.Linear(4, 7), nn.Linear(12, 7)
    h, z, c = torch.randn(1, 5, 8), torch.randn(1, 5, 4), torch.randn(1, 6)
    with torch.no_grad():
        proj, u = head(h, z, c)
        logits = ch(proj) + wide(u)
    weights = {"head." + k: v for k, v in head.state_dict().items()}
    weights.update({"code_head." + k: v for k, v in ch.state_dict().items()})
    weights.update({"code_wide." + k: v for k, v in wide.state_dict().items()})
    weights.update(h=h, state=z, cond=c, expected=logits)
    args.out.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in weights.items()}, args.out / "head.safetensors")
    torch.save({"ema": {k: v for k, v in weights.items() if k.startswith(("head.", "code_head.", "code_wide."))},
                "lat_mean": torch.zeros(4), "lat_std": torch.ones(4)}, args.out / "head.pt")

    # Non-legacy TA-TiTok decoder from the vendored upstream blocks: width 8, 2 layers, 2 heads, 2x2 grid of 2 px patches.
    tdir = src / "third_party" / "tatitok"
    sys.path.insert(0, str(tdir))
    from modeling.modules import blocks
    cfg = Cfg({"model": {"vq_model": {"vit_dec_patch_size": 2, "num_latent_tokens": 5, "token_size": 4, "is_legacy": False,
                                      "text_context_length": 3, "text_embed_dim": 6, "vit_dec_model_size": "tiny"}},
               "dataset": {"preprocessing": {"crop_size": 4}}})
    dec = tiny_decoder(blocks, cfg, width=8, layers=2, heads=2)
    with torch.no_grad():   # non-zero biases / small embeddings so every term is exercised
        for name, p in dec.named_parameters():
            if name.endswith("bias") or name.startswith("ln") or ".ln_" in name:
                p.normal_(0, .1).add_(1 if name.endswith("weight") else 0)
    z, text = torch.randn(1, 5, 4), torch.randn(1, 3, 6)
    with torch.no_grad():
        pixels = dec(z.permute(0, 2, 1).unsqueeze(2), text)    # upstream layout [B, C, 1, N]
    w = dict(dec.state_dict())
    w.update(z=z, text=text, expected=pixels)
    save_file({k: v.contiguous() for k, v in w.items()}, args.out / "decoder.safetensors")
    torch.save(dict(dec.state_dict()), args.out / "decoder.pt")    # bare state dict (upstream also accepts ema_plain)
    (args.out / "provenance.json").write_text(json.dumps({
        "torch": torch.__version__, "seed": 42,
        "upstream": "Carol-lyh/Jeveration (pass its checkout to scripts/verify/ref_jeveration.py)",
        "head": "upstream jeveration/heads.py ImageHead (width 12, depth 2, heads 3); unmodified forward",
        "decoder": "upstream jeveration/third_party/tatitok/modeling/modules/blocks.py TATiTokDecoder.forward + "
                   "ResidualAttentionBlock (width 8, 2 layers, 2 heads, grid 2, patch 2)",
        "backbone": "upstream jeveration/backbone.py backbone_forward on models/testdata/qwen35/tiny",
        "pretrained": False}, indent=2) + "\n")

    # Exercise the exact upstream block mask/rotary/DeltaNet interaction on
    # the framework's existing tiny Qwen3.5 fixture (no pretrained download).
    from transformers import AutoModelForCausalLM
    spec = importlib.util.spec_from_file_location("jeveration.backbone", src / "backbone.py")
    backbone = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(backbone)
    model = AutoModelForCausalLM.from_pretrained("models/testdata/qwen35/tiny", dtype=torch.float32,
                                                attn_implementation="eager").eval()
    lm = model.model
    if not hasattr(lm, "_update_linear_attn_mask"):
        # Newer transformers removed this helper. For this unpadded,
        # uncached fixture upstream's helper returns None.
        lm._update_linear_attn_mask = lambda mask, cache: None
    with torch.no_grad():
        ids = torch.tensor([[1, 2, 3, 4]])
        x = lm.embed_tokens(ids)
        out = backbone.backbone_forward(lm, x, torch.ones_like(ids), 2)
    save_file({"input": x.contiguous(), "expected": out.contiguous()}, args.out / "backbone.safetensors")


if __name__ == "__main__":
    main()
