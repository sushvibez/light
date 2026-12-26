#!/usr/bin/env python3
"""NextStep real-weight references (CUDA) for diffusion/nextstep_real_test.go.

    python -I scripts/verify/ref_nextstep_real.py <release folder> <out> [<reference image>]

<release folder> is a full download of stepfun-ai/NextStep-1.1 or
stepfun-ai/NextStep-1-Large-Edit (code, F32 weights, vae/checkpoint.pt);
its own code (models/, vae/, utils/) is imported as it is, under the
transformers 4.55 / diffusers 0.34 its requirements.txt names. A third
argument (editing, the Edit release) is the image to edit: it is prepared
as the Edit card does (center_crop_arr_with_buckets, buckets [512]).

1. The release's generate_image at its card's settings (512 x 512; 1.1:
   CFG 7.5, 28 steps, shift 1, its negative prompt, seed 3407; Edit: CFG
   7.5, image CFG 2, 50 steps, shift 3.2, use_norm, "Copy original
   image.", seed 42), in BF16 as the 1.1 card runs it (the Edit card runs
   F32, 58 GB; in BF16 its F32 tokens meet the BF16 in-projector, so one
   shim casts the projector's input to its weight type). Recorded: each
   condition row's ids, every head call's conditions, output and noise
   (the CUDA generator's draws), the tokens fed back, the reference's
   latent (editing), the latent decoded and the image. Timed, with the
   peak CUDA memory.
2. The F32 yardstick, teacher-forced on the release's tokens: the decoder
   over each whole row (prompt and the fed-back tokens) in one causal pass
   with the F32 weights from disk, one layer at a time on the GPU (cond32;
   cond32r repeats it with the BF16-rounded RoPE frequencies the BF16 run
   uses: Module.to casts the inv_freq buffer); the head from the release's
   conditions with the same noise (tok32); the VAE (image32, and editing
   the reference's latent ref32).

Writes <out>/ref.safetensors, ref.json, release.png (and editing
refimg.png, the prepared reference).
"""
import copy, json, os, sys, time

import numpy as np
import torch
from PIL import Image
from safetensors import safe_open
from safetensors.torch import save_file

repo, out = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
edit_src = os.path.abspath(sys.argv[3]) if len(sys.argv) > 3 else None
os.makedirs(out, exist_ok=True)
sys.path.insert(0, repo)
os.chdir(repo)  # the pipeline loads its VAE from config.vae_name_or_path, "vae/"

import transformers  # noqa: E402

if int(transformers.__version__.split(".")[0]) >= 5:  # the 4.55 API the release targets (a smoke test on tiny weights)
    from transformers import ROPE_INIT_FUNCTIONS
    from transformers.cache_utils import DynamicCache

    def default_rope(config, device=None, **k):
        base = getattr(config, "rope_theta", None) or config.rope_parameters["rope_theta"]
        dim = config.head_dim
        inv = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / dim))
        return inv, 1.0

    ROPE_INIT_FUNCTIONS["default"] = default_rope
    import models.gen_pipeline as _gp
    _gp.StaticCache = lambda **k: DynamicCache()
from transformers import AutoTokenizer  # noqa: E402
from models.nextstep_model import NextStep  # noqa: E402
from models.gen_pipeline import NextStepPipeline  # noqa: E402
import models.heads as heads  # noqa: E402
from vae.nextstep_ae import AutoencoderKL  # noqa: E402

if int(transformers.__version__.split(".")[0]) >= 5 and not hasattr(NextStep, "_post_init_shim"):
    _init = NextStep.__init__

    def _init_post(self, config):  # the Edit release skips post_init, which 5.x's loader needs
        _init(self, config)
        if not hasattr(self, "all_tied_weights_keys"):
            self.post_init()

    NextStep.__init__, NextStep._post_init_shim = _init_post, True

dev = os.environ.get("NEXTSTEP_DEVICE", "cuda")
cuda = dev == "cuda"
if edit_src is None:
    S = dict(release="1.1", prompt='A REALISTIC PHOTOGRAPH OF A WALL WITH "TOWARD AUTOREGRESSIVE IMAGE GENERATION WITH CONTINUOUS TOKENS AT SCALE" PROMINENTLY DISPLAYED',
             positive="", negative="lowres, bad anatomy, bad hands, text, error, missing fingers, extra digit, fewer digits, cropped, worst quality, low quality, normal quality, jpeg artifacts, signature, watermark, username, blurry.",
             cfg=7.5, cfg_img=1.0, schedule="constant", norm=False, steps=28, shift=1.0, seed=3407, hw=[512, 512])
else:
    S = dict(release="edit", prompt="<image>Change the wall to red bricks and add a small potted plant in front of it.",
             positive=None, negative="Copy original image.", cfg=7.5, cfg_img=2.0, schedule="constant", norm=True, steps=50,
             shift=3.2, seed=42, hw=[512, 512])

tok = AutoTokenizer.from_pretrained(repo, local_files_only=True, trust_remote_code=True)
t0 = time.time()
from models.config import NextStepConfig  # noqa: E402

config = NextStepConfig.from_pretrained(repo, local_files_only=True)
if not hasattr(config, "rope_theta"):  # transformers 5.x moved it
    config.rope_theta = json.load(open(os.path.join(repo, "config.json")))["rope_theta"]
model = NextStep.from_pretrained(repo, config=config, local_files_only=True, torch_dtype=torch.bfloat16)
pipe = NextStepPipeline(tokenizer=tok, model=model).to(device=dev, dtype=torch.bfloat16)
if cuda:
    torch.cuda.synchronize()
load_s = time.time() - t0
print(f"loaded in {load_s:.1f} s; inv_freq {model.rotary_emb.inv_freq.dtype}", flush=True)

ref_img = None
if edit_src is not None:
    from utils.aspect_ratio import center_crop_arr_with_buckets
    ref_img = center_crop_arr_with_buckets(Image.open(edit_src).convert("RGB"), buckets=[512])
    ref_img.save(os.path.join(out, "refimg.png"))
    S["hw"] = [ref_img.size[1], ref_img.size[0]]
if os.environ.get("NEXTSTEP_HW"):  # smoke tests on tiny weights
    S["hw"] = [int(os.environ["NEXTSTEP_HW"])] * 2

# --- recording hooks ---
rec = dict(cond=[], tok=[], noise=[], feed=[], cfgs=[], rows=[], latent=[], image=[], reflat=[])
recording = [True]
orig_randn = heads.randn_tensor


def randn_rec(*a, **k):
    x = orig_randn(*a, **k)
    if recording[0]:
        rec["noise"].append(x.float().cpu())
    return x


heads.randn_tensor = randn_rec
head = model.image_head
orig_sample = head.sample


def sample(c, **k):
    y = orig_sample(c=c, **k)
    rec["cond"].append(c.float().cpu())
    rec["tok"].append(y.float().cpu())
    rec["cfgs"].append([k.get("cfg", 1.0), k.get("cfg_img", 1.0)])
    return y


head.sample = sample
inp = model.image_in_projector
orig_in = inp.forward


def in_fwd(x):
    if recording[0] and x.dim() == 3 and x.shape[1] == 1:
        rec["feed"].append(x[0, 0].float().cpu())
    return orig_in(x.to(inp.weight.dtype))  # the Edit release's F32 tokens (a no-op for 1.1's BF16 ones)


inp.forward = in_fwd
orig_prefix = pipe._add_prefix_ids


def prefix(hw, input_ids, attention_mask):
    i2, m2 = orig_prefix(hw, input_ids, attention_mask)
    rec["rows"] = [i2[b][m2[b].bool()].cpu().clone() for b in range(i2.shape[0])]
    return i2, m2


pipe._add_prefix_ids = prefix
orig_pie = model.prepare_inputs_embeds


def pie(input_ids=None, latents=None):
    if latents is not None and recording[0]:
        rec["reflat"].append(latents[:1].float().cpu())
    return orig_pie(input_ids, latents)


model.prepare_inputs_embeds = pie
orig_decode = pipe.vae.decode


def decode(z, **k):
    o = orig_decode(z, **k)
    rec["latent"].append(z.float().cpu())
    rec["image"].append(o.sample.float().cpu())
    return o


pipe.vae.decode = decode

# --- 1. the release's run (BF16) ---
if cuda:
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
t0 = time.time()
with torch.no_grad():
    img = pipe.generate_image(S["prompt"], images=[ref_img] if ref_img is not None else None, hw=tuple(S["hw"]),
                              num_images_per_caption=1, positive_prompt=S["positive"], negative_prompt=S["negative"],
                              cfg=S["cfg"], cfg_img=S["cfg_img"], cfg_schedule=S["schedule"], use_norm=S["norm"],
                              num_sampling_steps=S["steps"], timesteps_shift=S["shift"], seed=S["seed"], progress=False)[0]
if cuda:
    torch.cuda.synchronize()
gen_s = time.time() - t0
peak = torch.cuda.max_memory_allocated() / 2**30 if cuda else 0.0
img.save(os.path.join(out, "release.png"))
n, G = len(rec["tok"]), len(rec["rows"])
print(f"generated {n} tokens, {G} rows in {gen_s:.1f} s ({gen_s / n * 1000:.0f} ms/token), peak {peak:.1f} GiB", flush=True)
recording[0] = False
del head.sample, model.prepare_inputs_embeds
if cuda:
    torch.cuda.empty_cache()

ref = {}
for g, r in enumerate(rec["rows"]):
    ref[f"ids{g}"] = r.to(torch.int64)
ref["cond"] = torch.stack([c.reshape(G, -1) for c in rec["cond"]])  # (n, G, D)
ref["tok"] = torch.stack([t.reshape(-1) for t in rec["tok"]])  # (n, Z)
steps1 = len(rec["noise"]) // n
ref["noise"] = torch.stack([x.reshape(-1) for x in rec["noise"]]).reshape(n, steps1, -1)
ref["feed"] = torch.stack(rec["feed"])  # (n, Z): what went into the in-projector
ref["cfgs"] = torch.tensor(rec["cfgs"], dtype=torch.float32)
ref["latent"], ref["image"] = rec["latent"][0], rec["image"][0]
ref["png"] = torch.from_numpy(np.array(img)).to(torch.int64)
if rec["reflat"]:
    ref["reflat"] = rec["reflat"][0]

# --- 2. F32 yardstick, teacher-forced ---
if os.path.exists(os.path.join(repo, "model.safetensors.index.json")):
    idx = json.load(open(os.path.join(repo, "model.safetensors.index.json")))["weight_map"]
else:
    with safe_open(os.path.join(repo, "model.safetensors"), "pt") as f:
        idx = {k: "model.safetensors" for k in f.keys()}
fh = {}


def w32(name):
    f = idx[name]
    if f not in fh:
        fh[f] = safe_open(os.path.join(repo, f), "pt", device="cpu")
    return fh[f].get_tensor(name).to(dev, torch.float32)


def to32(mod, p):
    for name, prm in mod.named_parameters():
        prm.data = w32(p + name)


def pre(i):
    return lambda m, a: to32(m, f"layers.{i}.")


def post(m, a, o):
    for prm in m.parameters():
        prm.data = prm.data.to(torch.bfloat16)  # the same rounding as the BF16 load


for name in ("embed_tokens", "norm", "image_in_projector", "image_out_projector"):
    to32(getattr(model, name), name + ".")
for i, L in enumerate(model.layers):
    L.register_forward_pre_hook(pre(i))
    L.register_forward_hook(post)
rope_bf16 = model.rotary_emb.inv_freq.clone()
rope32, _ = model.rotary_emb.rope_init_fn(model.config, dev)
latref = ref["reflat"].to(dev) if "reflat" in ref else None
feed = ref["feed"][: n - 1].to(dev)


def teacher(inv_freq):
    model.rotary_emb.inv_freq = inv_freq.to(dev)
    conds = []
    with torch.no_grad():
        for g in range(G):
            ids = ref[f"ids{g}"][None].to(dev)
            has = bool((ids == model.config.image_placeholder_id).any())
            e = model.prepare_inputs_embeds(ids, latref if has else None)
            x = torch.cat([e, model.image_in_projector(feed[None])], 1)
            h = model.forward_model(inputs_embeds=x, attention_mask=None, use_cache=False).last_hidden_state
            conds.append(model.image_out_projector(h[0, ids.shape[1] - 1 :]).float().cpu())
    return torch.stack(conds, 1)  # (n, G, D)


t0 = time.time()
ref["cond32"] = teacher(rope32.float())
print(f"F32 decoder pass {time.time() - t0:.1f} s", flush=True)
ref["cond32r"] = teacher(rope_bf16.float())

for prm in model.layers.parameters():
    prm.data = prm.data.new_empty(0)  # free the decoder before the head and VAE
if cuda:
    torch.cuda.empty_cache()
head32 = copy.deepcopy(model.image_head)
to32(head32, "image_head.")
queue = []
heads.randn_tensor = lambda shape, noise_repeat, device, dtype=torch.float32: queue.pop(0).to(device, dtype)
toks = []
with torch.no_grad():
    for i in range(n):
        queue[:] = [x.reshape(1, -1) for x in ref["noise"][i]]
        cfg, cfg_img = ref["cfgs"][i].tolist()
        y = head32.sample(c=ref["cond"][i].to(dev), cfg=cfg, cfg_img=cfg_img, timesteps_shift=S["shift"], num_sampling_steps=S["steps"])
        toks.append(y.float().reshape(-1).cpu())
ref["tok32"] = torch.stack(toks)

vae32 = AutoencoderKL.from_pretrained(model.config.vae_name_or_path).to(dev, torch.float32).eval()
with torch.no_grad():
    ref["image32"] = vae32.decode(ref["latent"].to(dev)).sample.float().cpu()
    if ref_img is not None:
        px = pipe.pil2tensor(ref_img)[None].to(dev)
        ref["pixels"] = px.cpu()
        ref["ref32"] = vae32.encode(px).latent_dist.mode().float().cpu()


def rel(a, b):
    return float((a - b).norm() / b.norm())


summary = {k: tuple(v.shape) for k, v in ref.items()}
print(summary)
print("release BF16 vs F32: cond", rel(ref["cond"], ref["cond32"]), "cond (BF16 RoPE yardstick)", rel(ref["cond"], ref["cond32r"]),
      "tok", rel(ref["tok"], ref["tok32"]), "image", rel(ref["image"], ref["image32"]), flush=True)
save_file({k: v.contiguous() for k, v in ref.items()}, os.path.join(out, "ref.safetensors"))
S.update(tokens=n, rows=G, load_s=load_s, gen_s=gen_s, peak_gib=peak, rope_dtype=str(rope_bf16.dtype))
json.dump(S, open(os.path.join(out, "ref.json"), "w"), indent=1)
