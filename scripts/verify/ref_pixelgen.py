"""Tiny-weight reference for PixelGen (Zehong-Ma/PixelGen): pixel-space
JiT diffusion, class to image (PixelGen-XL/16) and text to image
(PixelGen-XXL/16-T2I with a Qwen3 text encoder).

Usage: python -I ref_pixelgen.py <light diffusion/testdata dir> <PixelGen checkout>

Builds PixelGen's own JiT and JiT_T2I with small random weights (F32, CPU),
a tiny random Qwen3Model as the text encoder, and runs PixelGen's own
samplers (HeunSamplerJiT, EulerSamplerJiT, AdamLMSamplerJiT). Writes
diffusers-layout pipeline folders (as BiliSakura/PixelGen-diffusers ships
them) to <testdata>/pixelgen-tiny/{c2i,c2i-b,t2i}, and the inputs and
outputs to <testdata>/pixelgen-tiny/ref.safetensors with cases.json.
c2i-b keeps PixelGen's own checkpoint names (ema_denoiser.*) and the
bottleneck patch embedding.
"""
import json
import os
import sys

os.environ["TORCHDYNAMO_DISABLE"] = "1"  # JiTBlock.forward is @torch.compile

import torch
from safetensors.torch import save_file

torch.Tensor.cuda = lambda self, *a, **k: self  # VisionRotaryEmbeddingFast calls .cuda()


def load_pixelgen(root):
    sys.path.insert(0, root)
    from src.models.transformer.JiT import JiT
    from src.models.transformer.JiT_T2I import JiT_T2I
    from src.diffusion.flow_matching.sampling import HeunSamplerJiT, EulerSamplerJiT, ode_step_fn
    from src.diffusion.flow_matching.adam_sampling import AdamLMSamplerJiT
    from src.diffusion.flow_matching.scheduling import LinearScheduler
    from src.diffusion.base.guidance import simple_guidance_fn
    return dict(JiT=JiT, JiT_T2I=JiT_T2I, Heun=HeunSamplerJiT, Euler=EulerSamplerJiT, ode=ode_step_fn,
                AdamLM=AdamLMSamplerJiT, Linear=LinearScheduler, guide=simple_guidance_fn)


def randomize(m, seed):
    torch.manual_seed(seed)
    with torch.no_grad():
        for n, p in m.named_parameters():
            if n == "pos_embed":
                continue
            if "norm" in n and n.endswith("weight"):
                p.copy_(1 + 0.2 * torch.randn_like(p))
            elif n.endswith("bias"):
                p.copy_(0.05 * torch.randn_like(p))
            elif "adaLN" in n or "final_layer" in n:
                p.copy_(0.1 * torch.randn_like(p))
            elif "posemb" in n or "pos_embedding" in n:
                p.copy_(0.5 * torch.randn_like(p))
    return m.eval()


def diffusers_keys(sd, c2i):
    out = {}
    for k, v in sd.items():
        k = k.replace(".adaLN_modulation.1.", ".adaLN_modulation.").replace(".adaLN_modulation.0.", ".adaLN_modulation.")
        if c2i and k.startswith("final_layer."):
            k = k.replace("final_layer.norm_final", "norm_final").replace("final_layer.linear", "linear_final")
            k = k.replace("final_layer.adaLN_modulation", "adaLN_modulation_final")
        out[k] = v.contiguous()
    return out


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)


def save_pipeline(d, cls, transformer_cfg, sd, scheduler_cfg, extra_index=None):
    idx = {"_class_name": ["pipeline", cls], "scheduler": ["scheduling_pixelgen", "PixelGenScheduler"],
           "transformer": ["transformer_jit", transformer_cfg["_class_name"]]}
    idx.update(extra_index or {})
    write_json(os.path.join(d, "model_index.json"), idx)
    write_json(os.path.join(d, "transformer", "config.json"), transformer_cfg)
    save_file(sd, os.path.join(d, "transformer", "diffusion_pytorch_model.safetensors"))
    write_json(os.path.join(d, "scheduler", "scheduler_config.json"), dict(_class_name="PixelGenScheduler", **scheduler_cfg))


def main():
    out = os.path.join(sys.argv[1], "pixelgen-tiny")
    P = load_pixelgen(sys.argv[2])
    ref = {}
    cases = {}

    # Class to image: A as PixelGen-XL (no bottleneck), B with the
    # bottleneck patch embedding and PixelGen's own key names.
    size, patch, ncls = 32, 8, 10
    c2i = {}
    for name, bott, ckpt_names in (("c2i", False, False), ("c2i-b", True, True)):
        torch.manual_seed(1 if not bott else 2)
        m = P["JiT"](input_size=size, patch_size=patch, in_channels=3, hidden_size=64, depth=4, num_heads=4,
                     mlp_ratio=4.0, num_classes=ncls, bottleneck_dim=16, use_bottleneck=bott,
                     in_context_len=4, in_context_start=1 if not bott else 2)
        randomize(m, 10 + bott)
        c2i[name] = m
        cfg = {"_class_name": "JiTTransformer2DModel", "sample_size": size, "patch_size": patch, "in_channels": 3,
               "hidden_size": 64, "num_layers": 4, "num_attention_heads": 4, "mlp_ratio": 4.0, "num_classes": ncls,
               "bottleneck_dim": 16, "use_bottleneck": bott, "in_context_len": 4,
               "in_context_start": m.in_context_start, "norm_eps": 1e-6, "model_type": None}
        sd = {k: v.contiguous() for k, v in m.state_dict().items()}
        sd = {"ema_denoiser." + k: v for k, v in sd.items()} if ckpt_names else diffusers_keys(sd, True)
        sched = {"solver": "heun" if not bott else "euler", "timeshift": 2.0, "t_eps": 0.05, "adam_lm_order": 2,
                 "last_step": None, "num_train_timesteps": 1000}
        save_pipeline(os.path.join(out, name), "PixelGenC2IPipeline", cfg, sd, sched)

        torch.manual_seed(20 + bott)
        x = torch.randn(2, 3, size, size)
        t = torch.tensor([0.3, 0.85])
        y = torch.tensor([3, ncls])
        with torch.no_grad():
            ref[name + ".fwd.x"], ref[name + ".fwd.t"] = x, t
            ref[name + ".fwd.y"] = y.float()
            ref[name + ".fwd.out"] = m(x, t, y).contiguous()
            noise = torch.randn(1, 3, size, size)
            steps, guidance, gmin, gmax = 3, 2.25, 0.1, 0.9
            if not bott:
                s = P["Heun"](scheduler=P["Linear"](), w_scheduler=P["Linear"](), exact_henu=True, num_steps=steps,
                              guidance=guidance, timeshift=2.0, guidance_interval_min=gmin, guidance_interval_max=gmax,
                              guidance_fn=P["guide"], step_fn=P["ode"])
            else:
                s = P["Euler"](scheduler=P["Linear"](), w_scheduler=P["Linear"](), num_steps=steps, guidance=guidance,
                               timeshift=2.0, guidance_interval_min=gmin, guidance_interval_max=gmax,
                               guidance_fn=P["guide"], step_fn=P["ode"])
            label = 7
            sample = s(m, noise, torch.tensor([label]), torch.tensor([ncls]))
        ref[name + ".noise"], ref[name + ".sample"] = noise, sample.contiguous()
        cases[name] = {"steps": steps, "guidance": guidance, "interval": [gmin, gmax], "label": label,
                       "solver": sched["solver"], "timeshift": 2.0}
        print(name, tuple(sample.shape), float(sample.abs().mean()))

    # Text to image with a tiny Qwen3 text encoder.
    from transformers import Qwen3Config, Qwen3Model
    torch.manual_seed(30)
    tcfg = Qwen3Config(vocab_size=256, hidden_size=48, intermediate_size=96, num_hidden_layers=2, num_attention_heads=4,
                       num_key_value_heads=2, head_dim=12, max_position_embeddings=128, rope_theta=1e6,
                       rms_norm_eps=1e-6, tie_word_embeddings=True)
    enc = Qwen3Model(tcfg).eval()
    with torch.no_grad():
        for n, p in enc.named_parameters():
            if "norm" in n:
                p.copy_(1 + 0.2 * torch.randn_like(p))
            else:
                p.normal_(0, 0.08)
    d = os.path.join(out, "t2i")
    enc.save_pretrained(os.path.join(d, "text_encoder"), safe_serialization=True)
    L, pad = 12, 1
    ids = torch.tensor([[17, 42, 99, 5, 230]])
    full = torch.full((1, L), pad)
    full[0, : ids.shape[1]] = ids
    mask = torch.zeros(1, L, dtype=torch.long)
    mask[0, : ids.shape[1]] = 1
    with torch.no_grad():
        cond = enc(input_ids=full, attention_mask=mask)[0]
        uncond = enc(input_ids=torch.full((1, L), pad), attention_mask=torch.zeros(1, L, dtype=torch.long))[0]
    ref["t2i.ids"] = full.float()
    ref["t2i.cond"], ref["t2i.uncond"] = cond.contiguous(), uncond.contiguous()

    torch.manual_seed(31)
    m = P["JiT_T2I"](input_size=size, in_channels=3, num_groups=4, hidden_size=64, num_blocks=3, num_text_blocks=2,
                     patch_size=patch, txt_embed_dim=48, txt_max_length=L, bottleneck_dim=16)
    randomize(m, 32)
    cfg = {"_class_name": "JiTTransformer2DT2IModel", "sample_size": size, "patch_size": patch, "in_channels": 3,
           "hidden_size": 64, "num_layers": 3, "num_text_layers": 2, "num_attention_heads": 4, "mlp_ratio": 4.0,
           "text_embed_dim": 48, "text_max_length": L, "bottleneck_dim": 16, "model_type": None}
    sched = {"solver": "adam_lm", "timeshift": 3.0, "t_eps": 0.05, "adam_lm_order": 2, "last_step": None,
             "num_train_timesteps": 1000}
    save_pipeline(d, "PixelGenT2IPipeline", cfg, diffusers_keys(m.state_dict(), False), sched,
                  {"text_encoder": ["transformers", "Qwen3Model"], "tokenizer": ["transformers", "Qwen2Tokenizer"]})
    torch.manual_seed(33)
    x = torch.randn(2, 3, size, size)
    t = torch.tensor([0.0, 0.6])
    yy = torch.cat([cond, uncond], 0)
    with torch.no_grad():
        ref["t2i.fwd.x"], ref["t2i.fwd.t"] = x, t
        ref["t2i.fwd.out"] = m(x, t, yy).contiguous()
        noise = torch.randn(1, 3, size, size)
        steps, guidance = 4, 4.0
        s = P["AdamLM"](scheduler=P["Linear"](), order=2, num_steps=steps, guidance=guidance, timeshift=3.0,
                        guidance_interval_min=0.0, guidance_interval_max=1.0, guidance_fn=P["guide"])
        sample = s(m, noise, cond, uncond)
    ref["t2i.noise"], ref["t2i.sample"] = noise, sample.contiguous()
    cases["t2i"] = {"steps": steps, "guidance": guidance, "interval": [0.0, 1.0], "solver": "adam_lm", "order": 2,
                    "timeshift": 3.0, "pad": pad, "valid": int(ids.shape[1])}
    print("t2i", tuple(sample.shape), float(sample.abs().mean()))

    save_file({k: v.contiguous().float() for k, v in ref.items()}, os.path.join(out, "ref.safetensors"))
    write_json(os.path.join(out, "cases.json"), cases)


if __name__ == "__main__":
    main()
