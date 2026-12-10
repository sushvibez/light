#!/usr/bin/env python3
"""Real-weight reference for PixelGen against PixelGen's own code, for
diffusion/pixelgen_real_test.go (TestPixelGenRealMatchesReference).

    python -I scripts/verify/ref_pixelgen_real.py <out dir> <PixelGen checkout> xl [xxl]

xl:  BiliSakura/PixelGen-diffusers PixelGen-XL-16-256 (class to image) in
     PixelGen's JiT (configs_c2i/PixelGen_XL.yaml), its HeunSamplerJiT
     (exact Heun, guidance 2.25 in [0.1, 0.9], timeshift 2), PIXELGEN_STEPS
     steps (default 10; the config's 50 only cost time).
xxl: PixelGen-XXL-16-512-t2i in JiT_T2I (configs_t2i/sft_res512.yaml) with
     its Qwen3-1.7B text encoder as Qwen3TextEncoder runs it (Qwen2Tokenizer,
     padded right to 128, the mask), AdamLMSamplerJiT (order 2, guidance 4,
     timeshift 3). The release casts the encoder to BF16; here it runs in
     F32, as Light does.

Everything runs in F32 (TF32 off) on CUDA. The transformer weights are read
from the diffusers layout by mapping each JiT parameter name to the
converted one (the inverse of ref_pixelgen.py's diffusers_keys). Writes
<out>/ref.safetensors (<case>.fwd.x / .t / .y / .out, .noise, .sample;
xxl.ids, xxl.cond, xxl.uncond) and <out>/cases.json (with each case's
model folder).
"""
import json, os, sys, time

os.environ["TORCHDYNAMO_DISABLE"] = "1"  # JiTBlock.forward is @torch.compile

import torch
from safetensors.torch import load_file, save_file

out, root = sys.argv[1], sys.argv[2]
want = sys.argv[3:] or ["xl"]
steps = int(os.environ.get("PIXELGEN_STEPS", "10"))
os.makedirs(out, exist_ok=True)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
dev = "cuda"
sys.path.insert(0, root)
from src.models.transformer.JiT import JiT
from src.models.transformer.JiT_T2I import JiT_T2I
from src.diffusion.flow_matching.sampling import HeunSamplerJiT, ode_step_fn
from src.diffusion.flow_matching.adam_sampling import AdamLMSamplerJiT
from src.diffusion.flow_matching.scheduling import LinearScheduler
from src.diffusion.base.guidance import simple_guidance_fn
from huggingface_hub import snapshot_download

REPO = "BiliSakura/PixelGen-diffusers"
sub = {"xl": "PixelGen-XL-16-256", "xxl": "PixelGen-XXL-16-512-t2i"}
snap = snapshot_download(REPO, allow_patterns=[sub[w] + "/*" for w in want] + ["*.json"])


def diffusers_name(k, c2i):
    k = k.replace(".adaLN_modulation.1.", ".adaLN_modulation.").replace(".adaLN_modulation.0.", ".adaLN_modulation.")
    if c2i and k.startswith("final_layer."):
        k = k.replace("final_layer.norm_final", "norm_final").replace("final_layer.linear", "linear_final")
        k = k.replace("final_layer.adaLN_modulation", "adaLN_modulation_final")
    return k


def load_weights(m, path, c2i):
    sd = load_file(path)
    own = m.state_dict()
    new, missing = {}, []
    for k in own:
        for cand in (diffusers_name(k, c2i), k, "ema_denoiser." + k):
            if cand in sd:
                new[k] = sd[cand].float()
                break
        else:
            missing.append(k)
    used = len(new)
    print(f"{path}: {used} of {len(own)} parameters read, {len(sd) - used} file tensors unused, missing {missing[:8]}")
    if missing:
        raise SystemExit("weights do not cover the model: " + ", ".join(missing[:8]))
    m.load_state_dict(new, strict=True)
    return m


ref, cases = {}, {}
if "xl" in want:
    d = os.path.join(snap, sub["xl"])
    cfg = json.load(open(os.path.join(d, "transformer", "config.json")))
    sch = json.load(open(os.path.join(d, "scheduler", "scheduler_config.json")))
    with torch.device(dev):
        m = JiT(input_size=cfg["sample_size"], patch_size=cfg["patch_size"], in_channels=3, hidden_size=cfg["hidden_size"],
                depth=cfg["num_layers"], num_heads=cfg["num_attention_heads"], mlp_ratio=cfg["mlp_ratio"],
                num_classes=cfg["num_classes"], bottleneck_dim=cfg["bottleneck_dim"], use_bottleneck=cfg["use_bottleneck"],
                in_context_len=cfg["in_context_len"], in_context_start=cfg["in_context_start"])
    m = load_weights(m, os.path.join(d, "transformer", "diffusion_pytorch_model.safetensors"), True).to(dev).eval()
    S, ncls = cfg["sample_size"], cfg["num_classes"]
    torch.manual_seed(20)
    x = torch.randn(2, 3, S, S)
    t = torch.tensor([0.3, 0.85])
    y = torch.tensor([207, ncls])
    noise = torch.randn(1, 3, S, S)
    label, guidance, gmin, gmax = 207, 2.25, 0.1, 0.9
    with torch.no_grad():
        t0 = time.time()
        fwd = m(x.to(dev), t.to(dev), y.to(dev)).float().cpu()
        s = HeunSamplerJiT(scheduler=LinearScheduler(), w_scheduler=LinearScheduler(), exact_henu=True, num_steps=steps,
                           guidance=guidance, timeshift=sch["timeshift"], guidance_interval_min=gmin,
                           guidance_interval_max=gmax, guidance_fn=simple_guidance_fn, step_fn=ode_step_fn)
        t1 = time.time()
        sample = s(m, noise.to(dev), torch.tensor([label], device=dev), torch.tensor([ncls], device=dev)).float().cpu()
        torch.cuda.synchronize()
        t_sample = time.time() - t1
    ref.update({"xl.fwd.x": x, "xl.fwd.t": t, "xl.fwd.y": y.float(), "xl.fwd.out": fwd, "xl.noise": noise, "xl.sample": sample})
    cases["xl"] = {"dir": d, "kind": "c2i", "steps": steps, "guidance": guidance, "interval": [gmin, gmax], "label": label,
                   "solver": sch["solver"], "timeshift": sch["timeshift"], "seconds": round(t_sample, 2)}
    print("xl forward", tuple(fwd.shape), "sample", tuple(sample.shape), float(sample.abs().mean()), round(t_sample, 2), "s")
    del m
    torch.cuda.empty_cache()

if "xxl" in want:
    from transformers import Qwen2Tokenizer, Qwen3Model
    d = os.path.join(snap, sub["xxl"])
    cfg = json.load(open(os.path.join(d, "transformer", "config.json")))
    sch = json.load(open(os.path.join(d, "scheduler", "scheduler_config.json")))
    L = cfg["text_max_length"]
    tok = Qwen2Tokenizer.from_pretrained(os.path.join(d, "tokenizer"), max_length=L, padding_side="right")
    enc = Qwen3Model.from_pretrained(os.path.join(d, "text_encoder"), dtype=torch.float32).to(dev).eval()
    prompt = "a red fox sitting in the snow, photograph"
    with torch.no_grad():
        tk = tok([prompt], truncation=True, max_length=L, padding="max_length", return_tensors="pt")
        cond = enc(input_ids=tk.input_ids.to(dev), attention_mask=tk.attention_mask.to(dev))[0].float()
        tu = tok([""], truncation=True, max_length=L, padding="max_length", return_tensors="pt")
        uncond = enc(input_ids=tu.input_ids.to(dev), attention_mask=tu.attention_mask.to(dev))[0].float()
    E = cfg["text_embed_dim"]
    cond, uncond = cond[..., :E], uncond[..., :E]
    del enc
    torch.cuda.empty_cache()
    with torch.device(dev):
        m = JiT_T2I(input_size=cfg["sample_size"], in_channels=3, num_groups=cfg["num_attention_heads"],
                    hidden_size=cfg["hidden_size"], num_blocks=cfg["num_layers"], num_text_blocks=cfg["num_text_layers"],
                    patch_size=cfg["patch_size"], txt_embed_dim=E, txt_max_length=L, bottleneck_dim=cfg["bottleneck_dim"])
    m = load_weights(m, os.path.join(d, "transformer", "diffusion_pytorch_model.safetensors"), False).to(dev).eval()
    S = cfg["sample_size"]
    torch.manual_seed(33)
    x = torch.randn(2, 3, S, S)
    t = torch.tensor([0.0, 0.6])
    noise = torch.randn(1, 3, S, S)
    guidance = 4.0
    with torch.no_grad():
        fwd = m(x.to(dev), t.to(dev), torch.cat([cond, uncond], 0)).float().cpu()
        s = AdamLMSamplerJiT(scheduler=LinearScheduler(), order=2, num_steps=steps, guidance=guidance,
                             timeshift=sch["timeshift"], guidance_interval_min=0.0, guidance_interval_max=1.0,
                             guidance_fn=simple_guidance_fn)
        t1 = time.time()
        sample = s(m, noise.to(dev), cond, uncond).float().cpu()
        torch.cuda.synchronize()
        t_sample = time.time() - t1
    valid = int(tk.attention_mask.sum())
    ref.update({"xxl.ids": tk.input_ids.float(), "xxl.cond": cond.cpu(), "xxl.uncond": uncond.cpu(), "xxl.fwd.x": x,
                "xxl.fwd.t": t, "xxl.fwd.out": fwd, "xxl.noise": noise, "xxl.sample": sample})
    cases["xxl"] = {"dir": d, "kind": "t2i", "prompt": prompt, "steps": steps, "guidance": guidance, "interval": [0.0, 1.0],
                    "solver": sch["solver"], "timeshift": sch["timeshift"], "pad": int(tok.pad_token_id), "valid": valid,
                    "seconds": round(t_sample, 2)}
    print("xxl forward", tuple(fwd.shape), "sample", tuple(sample.shape), float(sample.abs().mean()), round(t_sample, 2), "s")

save_file({k: v.contiguous().float() for k, v in ref.items()}, os.path.join(out, "ref.safetensors"))
json.dump(cases, open(os.path.join(out, "cases.json"), "w"), indent=1)
print("wrote", out)
