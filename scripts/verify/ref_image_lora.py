#!/usr/bin/env python3
"""Z-Image / FLUX 3 / Qwen-Image 2.1 LoRA references for models/image_lora_test.go.

    python -I scripts/verify/ref_image_lora.py diffusion/testdata diffusion/testdata/image-lora

On each tiny transformer of the pipeline fixtures (zimage-tiny-pipe,
flux3-tiny-pipe, qwenimage21-tiny-pipe) writes random LoRAs in the layouts
those models' LoRAs ship in on the Hub, loads each into diffusers as its
pipeline does (<Pipeline>LoraLoaderMixin.lora_state_dict, i.e. the same
conversion load_lora_weights runs, then load_lora_adapter + fuse_lora at
strength 0.7), and records every linear's output on two probe rows:
<model>.<case>.safetensors holds "<linear>.x" (2, in) and "<linear>.y" (2,
out) for the fused model. Layouts diffusers does not convert are
hand-merged (W += s · alpha / r · B A, split as the original checkpoint
conversion splits the fused weight):

  zimage  peft    diffusers / PEFT names, every linear, lora_alpha 3 +
                  alpha_pattern in the lora_adapter_metadata header
          kohya   lora_unet_layers_0_attention_to_q ... + alpha (bdsqlsz)
          comfy   diffusion_model.*.attention.out / fused attention.qkv,
                  lora_down / lora_up + alpha (original module names)
  flux3   peft    SimpleTuner / diffusers names, every linear, alpha 3
          bfl     ai-toolkit / ComfyUI: content_mode_blocks.image.0.q_proj,
                  single_blocks.N.mlp_in, ... (diffusers' converter) plus
                  the top-level BFL names it does not convert (emb_in,
                  txt_in, time_in, *_stream_modulations.*.lin,
                  final_layer.image.*: hand-merged, the final modulation's
                  B halves swapped as convert_flux3_transformer_checkpoint
                  swaps the weight)
  qwen    peft    diffusers / PEFT names, every linear, alpha 3
          kohya   lora_unet_transformer_blocks_0_attn_to_q ... + alpha
          comfy   diffusion_model.transformer_blocks.N.img_mlp.gate_up (the
                  ComfyUI fused SwiGLU input, gate rows first; hand-merged
                  onto gate_layer / proj) + attention, no alpha
"""
import json, os, sys
import torch
from diffusers import ZImageTransformer2DModel, Flux3Transformer2DModel, QwenImage21Transformer2DModel
from diffusers.loaders import ZImageLoraLoaderMixin, Flux3LoraLoaderMixin, QwenImageLoraLoaderMixin
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict
from safetensors.torch import save_file

src, out_dir = sys.argv[1:3]
os.makedirs(out_dir, exist_ok=True)
S = 0.7


def linears(tr):
    return {n: m for n, m in tr.named_modules() if isinstance(m, torch.nn.Linear)}


def probes(tr, names, seed):
    g = torch.Generator().manual_seed(seed)
    out = {}
    with torch.no_grad():
        for n in names:
            m = tr.get_submodule(n)
            x = torch.randn(2, m.in_features, generator=g)
            out[n + ".x"], out[n + ".y"] = x, m(x)
    return out


def fused_diffusers(cls, mixin, path, names):
    tr = cls.from_pretrained(tdir).eval()
    sd, meta = mixin.lora_state_dict(path, return_lora_metadata=True)
    tr.load_lora_adapter(sd, prefix="transformer", metadata=meta)
    tr.fuse_lora(lora_scale=S)
    return probes(tr, names, 7)


def fused_hand(cls, base_fn, merges, names):
    """base_fn: a diffusers-loadable file or None; merges: [(target, A, B·scale)]."""
    if base_fn is not None:
        tr = cls.from_pretrained(tdir).eval()
        sd, meta = base_fn
        tr.load_lora_adapter(sd, prefix="transformer", metadata=meta)
        tr.fuse_lora(lora_scale=S)
        tr.unload_lora()
    else:
        tr = cls.from_pretrained(tdir).eval()
    with torch.no_grad():
        for tgt, a, b in merges:
            tr.get_submodule(tgt).weight.add_(S * (b @ a))
    return probes(tr, names, 7)


def peft_file(cls, mixin_cls, fname, seed):
    tr = cls.from_pretrained(tdir).eval()
    names = list(linears(tr))
    pat = "|".join(n.replace(".", r"\.") for n in names)
    first = names[-1].split(".")[-1]
    torch.manual_seed(seed)
    tr.add_adapter(LoraConfig(r=2, lora_alpha=3, alpha_pattern={first: 5}, init_lora_weights=True, target_modules=f"^({pat})$"))
    with torch.no_grad():
        for n, p in tr.named_parameters():
            if "lora_" in n:
                p.copy_(0.3 * torch.randn_like(p))
    sd = get_peft_model_state_dict(tr)
    mixin_cls.save_lora_weights(out_dir, transformer_lora_layers=sd, weight_name=fname,
                                transformer_lora_adapter_metadata=tr.peft_config["default"].to_dict())
    return names


def rnd(rk, din, dout, g):
    return 0.3 * torch.randn(rk, din, generator=g), 0.3 * torch.randn(dout, rk, generator=g)


def save(model, case, d):
    save_file({k: v.contiguous() for k, v in d.items()}, os.path.join(out_dir, f"{model}.{case}.ref.safetensors"))


summary = {}

# ---------------- Z-Image ----------------
tdir = os.path.join(src, "zimage-tiny-pipe", "transformer")
names = peft_file(ZImageTransformer2DModel, ZImageLoraLoaderMixin, "zimage.peft.safetensors", 31)
p = os.path.join(out_dir, "zimage.peft.safetensors")
save("zimage", "peft", fused_diffusers(ZImageTransformer2DModel, ZImageLoraLoaderMixin, p, names))
summary["zimage.peft"] = len(names)

tr = ZImageTransformer2DModel.from_pretrained(tdir)
lin = linears(tr)
g = torch.Generator().manual_seed(32)
ko = {}
for n, m in lin.items():
    if not (n.startswith("layers.") or "refiner" in n):
        continue
    a, b = rnd(4, m.in_features, m.out_features, g)
    k = "lora_unet_" + n.replace(".", "_")
    ko[k + ".lora_down.weight"], ko[k + ".lora_up.weight"], ko[k + ".alpha"] = a, b, torch.tensor(2.0)
save_file(ko, os.path.join(out_dir, "zimage.kohya.safetensors"))
save("zimage", "kohya", fused_diffusers(ZImageTransformer2DModel, ZImageLoraLoaderMixin, os.path.join(out_dir, "zimage.kohya.safetensors"), names))

# ComfyUI / original names: attention.out, a fused attention.qkv (dotted lora.down / lora.up, which
# diffusers' converter splits), feed_forward, adaLN_modulation; alpha 6 at rank 3.
g = torch.Generator().manual_seed(33)
co = {}
D = tr.config.dim
for blk in ["layers.0", "layers.1", "noise_refiner.0", "context_refiner.0"]:
    pfx = "diffusion_model." + blk
    a, b = rnd(3, D, 3 * D, g)
    co[pfx + ".attention.qkv.lora.down.weight"], co[pfx + ".attention.qkv.lora.up.weight"], co[pfx + ".attention.qkv.alpha"] = a, b, torch.tensor(6.0)
    a, b = rnd(3, D, D, g)
    co[pfx + ".attention.out.lora.down.weight"], co[pfx + ".attention.out.lora.up.weight"], co[pfx + ".attention.out.alpha"] = a, b, torch.tensor(6.0)
    m = lin[blk + ".feed_forward.w1"]
    a, b = rnd(3, m.in_features, m.out_features, g)
    co[pfx + ".feed_forward.w1.lora.down.weight"], co[pfx + ".feed_forward.w1.lora.up.weight"], co[pfx + ".feed_forward.w1.alpha"] = a, b, torch.tensor(6.0)
save_file(co, os.path.join(out_dir, "zimage.comfy.safetensors"))
save("zimage", "comfy", fused_diffusers(ZImageTransformer2DModel, ZImageLoraLoaderMixin, os.path.join(out_dir, "zimage.comfy.safetensors"), names))

# ---------------- FLUX 3 ----------------
tdir = os.path.join(src, "flux3-tiny-pipe", "transformer")
names = peft_file(Flux3Transformer2DModel, Flux3LoraLoaderMixin, "flux3.peft.safetensors", 41)
save("flux3", "peft", fused_diffusers(Flux3Transformer2DModel, Flux3LoraLoaderMixin, os.path.join(out_dir, "flux3.peft.safetensors"), names))
summary["flux3.peft"] = len(names)

tr = Flux3Transformer2DModel.from_pretrained(tdir)
lin = linears(tr)
g = torch.Generator().manual_seed(42)
inv = {"attn.to_q": "q_proj", "attn.to_k": "k_proj", "attn.to_v": "v_proj", "attn.to_out.0": "attn_out",
       "ff.linear_in": "mlp_in", "ff.linear_out": "mlp_out"}
blocks, top, merges = {}, {}, []
for n, m in lin.items():
    for d, o in inv.items():
        if n.endswith("." + d):
            pfx = n[: -len(d) - 1].replace("mode_blocks.", "content_mode_blocks.").replace("single_transformer_blocks.", "single_blocks.")
            if pfx.startswith("txt_content_mode_blocks."):
                pfx = pfx.replace("txt_content_mode_blocks.", "txt_mode_blocks.")
            a, b = rnd(3, m.in_features, m.out_features, g)
            blocks[f"diffusion_model.{pfx}.{o}.lora_A.weight"], blocks[f"diffusion_model.{pfx}.{o}.lora_B.weight"] = a, b
bfl_top = {"emb_in.image": "x_embedders.image", "emb_in.image_cond": "x_embedders.image_cond", "txt_in": "context_embedder",
           "time_in.in_layer": "timestep_embedder.linear_1", "time_in.out_layer": "timestep_embedder.linear_2",
           "ref_time_in.in_layer": "target_timestep_embedder.linear_1", "ref_time_in.out_layer": "target_timestep_embedder.linear_2",
           "early_stream_modulations.txt.lin": "early_stream_modulations.txt.linear",
           "single_stream_modulations.image.lin": "single_stream_modulations.image.linear",
           "final_layer.image.linear": "proj_out", "final_layer.image.adaLN_modulation.1": "norm_out.linear"}
for o, d in bfl_top.items():
    m = lin[d]
    a, b = rnd(3, m.in_features, m.out_features, g)
    top[f"diffusion_model.{o}.lora_A.weight"], top[f"diffusion_model.{o}.lora_B.weight"] = a, b
    if o.endswith("adaLN_modulation.1"):
        h = b.shape[0] // 2
        b = torch.cat([b[h:], b[:h]])  # [shift, scale] → [scale, shift]
    merges.append((d, a, b))  # no alpha: scale = strength
save_file({**blocks, **top}, os.path.join(out_dir, "flux3.bfl.safetensors"), metadata={"format": "pt"})
blk_path = os.path.join(out_dir, "flux3.bfl-blocks.safetensors")
save_file(blocks, blk_path, metadata={"format": "pt"})
sd = Flux3LoraLoaderMixin.lora_state_dict(blk_path)
os.remove(blk_path)
save("flux3", "bfl", fused_hand(Flux3Transformer2DModel, (sd, None), merges, names))

# ---------------- Qwen-Image 2.1 ----------------
tdir = os.path.join(src, "qwenimage21-tiny-pipe", "transformer")
names = peft_file(QwenImage21Transformer2DModel, QwenImageLoraLoaderMixin, "qwen.peft.safetensors", 51)
save("qwen", "peft", fused_diffusers(QwenImage21Transformer2DModel, QwenImageLoraLoaderMixin, os.path.join(out_dir, "qwen.peft.safetensors"), names))
summary["qwen.peft"] = len(names)

tr = QwenImage21Transformer2DModel.from_pretrained(tdir)
lin = linears(tr)
g = torch.Generator().manual_seed(52)
ko = {}
qtop = {"img_in", "proj_out", "norm_out.linear", "time_text_embed.timestep_embedder.linear_1",
        "time_text_embed.timestep_embedder.linear_2"}  # the top-level names diffusers' kohya converter knows
for n, m in lin.items():
    # gate_layer: diffusers' kohya converter splits it into "gate.layer" (2026-12-01), so Light is checked on the rest
    if not (n.startswith("transformer_blocks.") or n in qtop) or n.endswith("gate_layer"):
        continue
    a, b = rnd(4, m.in_features, m.out_features, g)
    k = "lora_unet_" + n.replace(".", "_")
    ko[k + ".lora_down.weight"], ko[k + ".lora_up.weight"], ko[k + ".alpha"] = a, b, torch.tensor(2.0)
save_file(ko, os.path.join(out_dir, "qwen.kohya.safetensors"))
save("qwen", "kohya", fused_diffusers(QwenImage21Transformer2DModel, QwenImageLoraLoaderMixin, os.path.join(out_dir, "qwen.kohya.safetensors"), names))

g = torch.Generator().manual_seed(53)
co, merges = {}, []
for i in range(tr.config.num_layers):
    p = f"transformer_blocks.{i}"
    gate, proj = lin[p + ".img_mlp.gate_layer"], lin[p + ".img_mlp.proj"]
    a, b = rnd(3, gate.in_features, 2 * gate.out_features, g)
    co[f"diffusion_model.{p}.img_mlp.gate_up.lora_A.weight"], co[f"diffusion_model.{p}.img_mlp.gate_up.lora_B.weight"] = a, b
    h = gate.out_features
    merges += [(p + ".img_mlp.gate_layer", a, b[:h]), (p + ".img_mlp.proj", a, b[h:])]
    for d in ("attn.to_q", "attn.to_out.0", "img_mlp.out"):
        m = lin[p + "." + d]
        a, b = rnd(3, m.in_features, m.out_features, g)
        co[f"diffusion_model.{p}.{d}.lora_A.weight"], co[f"diffusion_model.{p}.{d}.lora_B.weight"] = a, b
        merges.append((p + "." + d, a, b))
save_file(co, os.path.join(out_dir, "qwen.comfy.safetensors"), metadata={"format": "pt"})
save("qwen", "comfy", fused_hand(QwenImage21Transformer2DModel, None, merges, names))

json.dump({"strength": S, **summary}, open(os.path.join(out_dir, "summary.json"), "w"))
print("wrote", out_dir, summary)
