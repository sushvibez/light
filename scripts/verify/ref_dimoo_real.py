#!/usr/bin/env python3
"""Lumina-DiMOO real-weight references (CUDA, BF16 as the release runs) for
models/dimoo_real_test.go.

    python -I scripts/verify/ref_dimoo_real.py <Lumina-DiMOO checkout> <release folder> <image> <out>

<Lumina-DiMOO checkout> is github.com/Alpha-VLLM/Lumina-DiMOO; <release
folder> holds Alpha-VLLM/Lumina-DiMOO (the LM and vqvae/). <image> is
centre-cropped to 1024 x 1024 first (written as <out>/input.png), so the
release's random crop offset is 0 and Light sees the same pixels.

Records, with the release's own code (its draws come from the CUDA
generator, so the image check is teacher forced):

  vq        encode_img_with_breaks of input.png (the release's TF32 convs and
            strict F32), the encoder latents, and the decode of its codes
  t2i       generate_image at 512 x 512 (64 steps, CFG 4, temperature 1):
            every step's canvas, every torch.rand the Gumbel noise drew
            (t2i_step<i>.safetensors), the sampled codes, and the image-code
            logits (cond, uncond) at a few steps; the F32 yardstick redoes
            those logits with the model at F32
  mmu       generate_text_understanding (the release's defaults: 128 steps,
            1024 tokens, blocks of 256, greedy) of a question about
            input.png: every step's canvas, and whether the release's early
            stop (which reads the undefined input_p_len) is reached; the F32
            yardstick redoes each step from the release's canvas
            (mmu32.safetensors). With a fifth argument --mmu32, only that,
            from an earlier run's <out>.
"""
import json, math, os, sys, time

import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file

code, model_dir, image_path, out = sys.argv[1:5]
os.makedirs(out, exist_ok=True)
sys.path.insert(0, code)
from transformers import AutoTokenizer  # noqa: E402
from diffusers import VQModel  # noqa: E402

from model import LLaDAForMultiModalGeneration  # noqa: E402
import utils.generation_utils as gu  # noqa: E402
import generators.image_generation_generator as igen  # noqa: E402
from generators.text_understanding_generator import generate_text_understanding  # noqa: E402
from utils.generation_utils import setup_seed  # noqa: E402
from utils.image_utils import add_break_line, encode_img_with_breaks, calculate_vq_params  # noqa: E402
from utils.prompt_utils import generate_text_to_image_prompt, generate_multimodal_understanding_prompt, create_prompt_templates  # noqa: E402
from config import SPECIAL_TOKENS  # noqa: E402

torch.set_grad_enabled(False)
MASK, NL = SPECIAL_TOKENS["mask_token"], SPECIAL_TOKENS["newline_token"]
BOA, EOA, BOI, EOI = SPECIAL_TOKENS["answer_start"], SPECIAL_TOKENS["answer_end"], SPECIAL_TOKENS["boi"], SPECIAL_TOKENS["eoi"]
OFF, CB = SPECIAL_TOKENS["image_token_offset"], 8192
T2I = dict(prompt="A red fox standing in fresh snow at sunrise, detailed fur, soft golden light", height=512, width=512,
           steps=64, cfg=4.0, temperature=1.0, seed=42, logit_steps=[0, 1, 16, 32, 63])
MMU = dict(question="Describe this image.", steps=128, gen_length=1024, block_length=256)
meta = {"t2i": T2I, "mmu": MMU}


def mmu32(model, out):
    """generate_text_understanding's step at F32 from each of the release's
    canvases (teacher forced): the canvas F32 compute would leave."""
    m = json.load(open(os.path.join(out, "ref.json")))["mmu"]
    from safetensors.torch import load_file as lf
    cv = lf(os.path.join(out, "mmu.safetensors"))["canvases"]
    seq, cs, G, BL = m["seq"], m["code_start"], MMU["gen_length"], MMU["block_length"]
    spb = MMU["steps"] // (G // BL)
    res = []
    # Only the current block's rows can be chosen (later blocks get -inf,
    # the rest hold no masks), so the LM head runs on those rows only (the
    # whole sequence's logits at F32 do not fit beside the F32 model).
    rows = {}
    head = model.model.transformer.ff_out
    hk = head.register_forward_pre_hook(lambda mod, a: (a[0][:, rows["r"]],))
    with torch.autocast("cuda", enabled=False):
        for k in range(m["n_steps"]):
            b, i = divmod(k, spb)
            x = torch.tensor(seq, device="cuda").unsqueeze(0)
            x[0, cs:cs + G] = cv[k].cuda()
            start = cv[b * spb][b * BL:(b + 1) * BL]
            ntt = gu.get_num_transfer_tokens((start == MASK).unsqueeze(0), spb)[0, i].item()
            r0 = cs + b * BL
            rows["r"] = slice(r0, r0 + BL)
            logits = model(x, infer=True).logits  # (1, BL, V)
            x0 = torch.argmax(logits, dim=-1)
            p = torch.softmax(logits.to(torch.float64), dim=-1)
            x0_p = torch.gather(p, -1, x0.unsqueeze(-1)).squeeze(-1)
            xb = x[:, r0:r0 + BL]
            mask = xb == MASK
            x0 = torch.where(mask, x0, xb)
            conf = torch.where(mask, x0_p, torch.tensor(-np.inf, device="cuda", dtype=x0_p.dtype))
            _, sel = torch.topk(conf[0], k=ntt)
            xb[0, sel] = x0[0, sel]
            res.append(x[0, cs:cs + G].cpu())
    hk.remove()
    save_file({"canvases32": torch.stack(res).contiguous()}, os.path.join(out, "mmu32.safetensors"))
    nxt = cv[1:len(res) + 1]
    d = int((torch.stack(res) != nxt).sum())
    print(f"mmu F32 yardstick: {len(res)} steps from the release's canvases, {d} positions differ from its BF16 steps", flush=True)


if len(sys.argv) > 5 and sys.argv[5] == "--mmu32":
    # only the understanding yardstick, from an earlier run's <out>
    from model.configuration_llada import LLaDAConfig
    from safetensors.torch import load_file
    cfg = LLaDAConfig.from_pretrained(model_dir)
    cfg.init_device = "meta"
    mdl = LLaDAForMultiModalGeneration(cfg)
    sd = {}
    for f in sorted(os.listdir(model_dir)):
        if f.endswith(".safetensors"):
            sd.update(load_file(os.path.join(model_dir, f)))
    assert not mdl.load_state_dict(sd, strict=False, assign=True).missing_keys
    del sd
    mmu32(mdl.to(device="cuda", dtype=torch.float32).eval(), out)
    sys.exit(0)

t0 = time.time()
tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
# The release loads with from_pretrained under transformers 4.46; 5.x wants
# attributes its post_init sets, which the release's class never calls. So
# the same weights go in by hand (the checkpoint's names are the class's).
from model.configuration_llada import LLaDAConfig  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

cfg = LLaDAConfig.from_pretrained(model_dir)
cfg.init_device = "meta"
model = LLaDAForMultiModalGeneration(cfg)
sd = {}
for f in sorted(os.listdir(model_dir)):
    if f.endswith(".safetensors"):
        sd.update(load_file(os.path.join(model_dir, f)))
res = model.load_state_dict(sd, strict=False, assign=True)
print("missing", res.missing_keys, "unexpected", res.unexpected_keys, flush=True)
assert not res.missing_keys, res.missing_keys
del sd
model = model.to(device="cuda", dtype=torch.bfloat16).eval()
vq = VQModel.from_pretrained(model_dir, subfolder="vqvae").to("cuda")
meta["load_s"] = time.time() - t0

# --- input image: a centred square crop, resized to 1024 x 1024 ---
im = Image.open(image_path).convert("RGB")
s = min(im.size)
l, t = (im.size[0] - s) // 2, (im.size[1] - s) // 2
im = im.crop((l, t, l + s, t + s)).resize((1024, 1024), Image.BICUBIC)
im.save(os.path.join(out, "input.png"))
im = Image.open(os.path.join(out, "input.png"))

# --- VQ ---
from diffusers.image_processor import VaeImageProcessor  # noqa: E402

x = VaeImageProcessor(vae_scale_factor=16, do_normalize=False).preprocess(im.convert("RGB")).to("cuda")
vqt = {}
for name, tf32 in (("tf32", True), ("f32", False)):
    torch.backends.cudnn.allow_tf32 = tf32
    torch.backends.cuda.matmul.allow_tf32 = tf32
    toks = encode_img_with_breaks(im, vq)
    lat = vq.encode(x).latents
    codes = torch.tensor([t - OFF for t in toks if OFF <= t < OFF + CB], device="cuda")
    gh = gw = 1024 // 16
    rec = vq.decode(codes.view(1, gh, gw), force_not_quantize=True, shape=(1, gh, gw, vq.config.latent_channels)).sample.clip(0, 1)
    vqt[f"latents.{name}"], vqt[f"recon.{name}"] = lat.float().cpu(), rec.float().cpu()
    meta[f"vq_tokens_{name}"] = toks
torch.backends.cudnn.allow_tf32 = True  # torch's default for convolutions
torch.backends.cuda.matmul.allow_tf32 = False  # and for matmuls
# decode the release's (TF32) codes in strict F32 too, for the decode check on equal codes
torch.backends.cudnn.allow_tf32 = False
codes = torch.tensor([t - OFF for t in meta["vq_tokens_tf32"] if OFF <= t < OFF + CB], device="cuda")
vqt["recon.f32_of_tf32codes"] = vq.decode(codes.view(1, 64, 64), force_not_quantize=True, shape=(1, 64, 64, vq.config.latent_channels)).sample.clip(0, 1).float().cpu()
torch.backends.cudnn.allow_tf32 = True
save_file({k: v.contiguous() for k, v in vqt.items()}, os.path.join(out, "vq.safetensors"))
print("vq: codes equal tf32 vs f32", sum(a == b for a, b in zip(meta["vq_tokens_tf32"], meta["vq_tokens_f32"])), "of", len(meta["vq_tokens_f32"]), flush=True)

# --- text to image, recording the canvas, draws and logits ---
templates = create_prompt_templates()
c_txt, u_txt = generate_text_to_image_prompt(T2I["prompt"], templates)
con = tok(c_txt)["input_ids"]
unc = tok(u_txt)["input_ids"]
seq_len, nl_every, gh, gw = calculate_vq_params(T2I["height"], T2I["width"])
canvas = add_break_line([MASK] * seq_len, gh, gw, new_number=NL)
seq = con + [BOA, BOI] + canvas + [EOI, EOA]
code_start = len(con) + 2
meta["t2i"].update(cond_ids=con, uncond_ids=unc, seq=seq, code_start=code_start, grid=[gh, gw])
state = {"step": -1, "u": [], "cond_logits": {}, "uncond_logits": {}, "canvases": [], "sampled": [], "agree32": []}
orig_fwd = LLaDAForMultiModalGeneration.forward


def fwd(self, input_ids=None, *a, **k):
    o = orig_fwd(self, input_ids, *a, **k)
    cat = k.get("cat", "")
    if cat in ("cond", "uncond"):
        if cat == "cond":
            state["step"] += 1
            state["canvases"].append(input_ids[0].cpu())
        st = state["step"]
        if st in T2I["logit_steps"]:
            m = input_ids[0] == MASK
            state[cat + "_logits"][st] = o.logits[0, m, OFF:OFF + CB].cpu()
    return o


draws = []


def gumbel_noise(t, *, generator=None):
    u = torch.rand_like(t) if generator is None else torch.rand(t.shape, device=t.device, dtype=t.dtype, generator=generator)
    draws.append(u)
    return -torch.log(-torch.log(u + 1e-20) + 1e-20)


orig_gms = igen.gumbel_max_sample


def gms(logits, tau=1.0, *, generator=None):
    s = orig_gms(logits, tau, generator=generator)
    u = draws[-1]
    g32 = -torch.log(-torch.log(u.float() + 1e-20) + 1e-20)
    s32 = (logits.float() / tau + g32).argmax(-1)
    state["agree32"].append(float((s32 == s).float().mean()))
    state["sampled"].append(s[0].cpu())
    return s


orig_gn = gu.gumbel_noise
LLaDAForMultiModalGeneration.forward = fwd
gu.gumbel_noise = gumbel_noise
igen.gumbel_max_sample = gms
setup_seed(T2I["seed"])
torch.cuda.reset_peak_memory_stats()
torch.cuda.synchronize()
t0 = time.time()
prompt_ids = torch.tensor(seq, device="cuda").unsqueeze(0)
vq_ids = igen.generate_image(model, prompt_ids, seq_len=seq_len, newline_every=nl_every, timesteps=T2I["steps"],
                             temperature=T2I["temperature"], cfg_scale=T2I["cfg"], uncon_ids=torch.tensor(unc, device="cuda").unsqueeze(0),
                             code_start=code_start)
torch.cuda.synchronize()
meta["t2i"]["gen_s"] = time.time() - t0
meta["t2i"]["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
LLaDAForMultiModalGeneration.forward = orig_fwd
gu.gumbel_noise = orig_gn
igen.gumbel_max_sample = orig_gms
# draws: two per step (sampling (1, L, CB), then remasking (1, L))
n = len(state["canvases"])
assert len(draws) == 2 * n, (len(draws), n)
for i in range(n):
    save_file({"canvas": state["canvases"][i], "sampled": state["sampled"][i],
               "u_sample": draws[2 * i].reshape(-1).float().cpu().contiguous(), "u_mask": draws[2 * i + 1].reshape(-1).float().cpu().contiguous()},
              os.path.join(out, f"t2i_step{i}.safetensors"))
draws.clear()
meta["t2i"]["codes"] = vq_ids[0].tolist()
meta["t2i"]["n_steps"] = n
meta["t2i"]["agree32"] = state["agree32"]
codes = (vq_ids[0] - OFF).long()
img = vq.decode(codes.view(1, gh, gw), force_not_quantize=True, shape=(1, gh, gw, vq.config.latent_channels)).sample.clip(0, 1)
Image.fromarray((img[0].permute(1, 2, 0).float().cpu().numpy() * 255).round().astype(np.uint8)).save(os.path.join(out, "t2i_release.png"))
print(f"t2i: {n} steps in {meta['t2i']['gen_s']:.1f} s, peak {meta['t2i']['peak_gib']:.1f} GiB; "
      f"F32 Gumbel-max on the release's BF16 logits picks its code for {min(state['agree32']):.4f} .. {np.mean(state['agree32']):.4f} (min, mean)", flush=True)

# --- understanding ---
q_txt = generate_multimodal_understanding_prompt(MMU["question"])
q_ids = tok(q_txt)["input_ids"]
img_tok = add_break_line(meta["vq_tokens_tf32"], 64, 64, new_number=NL)
inp = q_ids[:-1] + img_tok + q_ids[-1:]
cs = len(inp) + 1
inp = inp + [BOA] + [MASK] * MMU["gen_length"] + [EOA]
meta["mmu"].update(question_ids=q_ids, seq=inp, code_start=cs)
canv = []


def fwd2(self, input_ids=None, *a, **k):
    canv.append(input_ids[0].cpu())
    return orig_fwd(self, input_ids, *a, **k)


LLaDAForMultiModalGeneration.forward = fwd2
xin = torch.tensor(inp, device="cuda").unsqueeze(0)
t0 = time.time()
try:
    y = generate_text_understanding(model, xin, steps=MMU["steps"], gen_length=MMU["gen_length"], block_length=MMU["block_length"],
                                    temperature=0.0, cfg_scale=0.0, remasking="low_confidence", code_start=cs)
    meta["mmu"]["early_stop"] = None
except NameError as e:
    meta["mmu"]["early_stop"] = str(e)
    y = xin  # generate_text_understanding fills its input in place
torch.cuda.synchronize()
meta["mmu"]["gen_s"] = time.time() - t0
LLaDAForMultiModalGeneration.forward = orig_fwd
canv.append(y[0].cpu())  # the canvas after the last step
meta["mmu"]["n_steps"] = len(canv) - 1
save_file({"canvases": torch.stack(canv)[:, cs:cs + MMU["gen_length"]].contiguous()}, os.path.join(out, "mmu.safetensors"))
gen = y[0, cs:-1].tolist()
meta["mmu"]["tokens"] = gen
meta["mmu"]["text"] = tok.batch_decode([gen], skip_special_tokens=True)[0]
meta["mmu"]["eos_in_prompt"] = int((torch.tensor(inp[:cs]) == 126081).sum())
print(f"mmu: {meta['mmu']['n_steps']} steps in {meta['mmu']['gen_s']:.1f} s, early stop: {meta['mmu']['early_stop']}", flush=True)
print("mmu text:", meta["mmu"]["text"], flush=True)

# --- F32 yardstick for the t2i logits ---
model.float()
y32 = {}
with torch.autocast("cuda", enabled=False):
    for st in T2I["logit_steps"]:
        if st >= n:
            continue
        xc = state["canvases"][st].cuda().unsqueeze(0)
        m = xc[0] == MASK
        y32[f"cond.{st}"] = model(xc, infer=True).logits[0, m, OFF:OFF + CB].float().cpu()
        xu = torch.cat([torch.tensor(unc, device="cuda"), xc[0, code_start - 2:]]).unsqueeze(0)
        mu = xu[0] == MASK
        y32[f"uncond.{st}"] = model(xu, infer=True).logits[0, mu, OFF:OFF + CB].float().cpu()
lg = {}
for st in T2I["logit_steps"]:
    if st in state["cond_logits"]:
        lg[f"cond.{st}"] = state["cond_logits"][st].float()
        lg[f"uncond.{st}"] = state["uncond_logits"][st].float()
save_file({k: v.contiguous() for k, v in lg.items()}, os.path.join(out, "t2i_logits.safetensors"))
save_file({k: v.contiguous() for k, v in y32.items()}, os.path.join(out, "t2i_logits32.safetensors"))
for k in y32:
    a, b = lg[k], y32[k]
    print(f"yardstick {k}: BF16 vs F32 rel {float((a - b).norm() / b.norm()):.4f}, argmax equal {float((a.argmax(-1) == b.argmax(-1)).float().mean()):.4f}")
json.dump(meta, open(os.path.join(out, "ref.json"), "w"))
mmu32(model, out)
print("wrote", out)
