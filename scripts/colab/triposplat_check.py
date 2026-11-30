#!/usr/bin/env python3
"""Real-weight TripoSplat reference (VAST-AI-Research/TripoSplat on CUDA) for
models.TestTripoSplatRealMatchesUpstream and
diffusion.TestTripoSplatConditionRealMatchesUpstream.

    python scripts/colab/triposplat_check.py <TripoSplat checkout> <weights dir> <image.png> <out_dir>

<weights dir> holds VAST-AI/TripoSplat's files (diffusion_models/, vae/,
clip_vision/, background_removal/). Runs upstream's own networks with fixed
inputs and saves them with the outputs to <out_dir>/ref.safetensors:

  pixels               <image.png> through preprocess_image (3, 1024, 1024);
                       prepared_rgb (an RGB copy of it on white, whose
                       background BiRefNet removes) and its prepared pixels
  eps                  the VAE posterior noise (1, 32, 128, 128)
  feature1, feature2   encode_image's tokens for pixels with that noise
  latent0, camera0     seeded flow noise
  fwd_*                one flow-model forward at t = 700 (F32 tokens)
  sample_*             20 Euler steps, guidance 3, shift 3 (F32 tokens)
  cells, octree_*      octree logits for seeded cells at resolution 64
  anchors_half         OctreeProbabilityFixedlenDecoder.sample's 8192
                       anchors from sample_latent_f32 with torch.rand /
                       rand_like fixed at 0.5 (deterministic)
  anchors, gs_*        the Gaussian decoder's outputs for seeded anchors
                       given sample_latent_f32; ply_rows (F32) are
                       Gaussian.to_ply_bytes' rows for them

each network output in two precisions: *_f16 is upstream as shipped
(TripoSplatPipeline's dtypes: BF16 DINOv3 / VAE, FP16 flow model and
decoders) and *_f32 the same weights in F32 with TF32 off, the closest thing
to the exact result. Also times upstream's whole pipeline (as shipped, warm)
and writes its PLY to <out_dir>/upstream.ply.
"""
import os, sys, time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

src, wdir, image, out_dir = sys.argv[1:5]
sys.path.insert(0, src)
import model as M  # noqa: E402
import triposplat as T  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

dev = torch.device("cuda")
torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
W = lambda f: os.path.join(wdir, f)
os.makedirs(out_dir, exist_ok=True)
out = {}

rmbg = T.load_rmbg(W("background_removal/birefnet.safetensors"), device=dev, dtype=torch.float16)
img = Image.open(image)
img.save(os.path.join(out_dir, "input.png"))
prepared = T.preprocess_image(img, rmbg)
out["pixels"] = T.transforms.ToTensor()(prepared)
rgba = img.convert("RGBA")
white = Image.new("RGB", rgba.size, (255, 255, 255))
white.paste(rgba, mask=rgba.split()[3])
white.save(os.path.join(out_dir, "rgb.png"))
out["prepared_rgb"] = T.transforms.ToTensor()(T.preprocess_image(white, rmbg))
del rmbg
torch.cuda.empty_cache()


def encode(dino, vae, eps):
    """encode_image with the VAE noise given."""
    x = T.transforms.ToTensor()(prepared).unsqueeze(0).to(dev)
    dt, vt = next(dino.parameters()).dtype, next(vae.parameters()).dtype
    f1 = dino(pixel_values=T._DINOV3_NORMALIZE(x).to(dt))
    f1 = F.layer_norm(f1.float(), f1.shape[-1:])
    moments = vae.quant_conv(vae.encoder(x.to(vt) * 2 - 1))
    mean, logvar = moments.chunk(2, dim=1)
    lat = mean + torch.exp(0.5 * logvar) * eps.to(dev, vt)
    B, C, H, Wd = lat.shape
    lat = lat.view(B, C, H // 2, 2, Wd // 2, 2).permute(0, 1, 3, 5, 2, 4).reshape(B, C * 4, H // 2, Wd // 2)
    bm = vae.bn.running_mean.view(1, -1, 1, 1).to(lat.device, lat.dtype)
    bs = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.bn.eps).to(lat.device, lat.dtype)
    f2 = ((lat - bm) / bs).to(torch.float32).flatten(2).transpose(1, 2)
    f2 = torch.cat([torch.zeros(B, 5, f2.shape[2], device=dev), f2], dim=1)
    return f1.float(), f2.float()


g = torch.Generator().manual_seed(1)
eps = torch.randn(1, 32, 128, 128, generator=g)
out["eps"] = eps
for tag, dt in [("f16", torch.bfloat16), ("f32", torch.float32)]:
    dino = T.load_dinov3(W("clip_vision/dino_v3_vit_h.safetensors"), device=dev, dtype=dt)
    vae = T.load_vae_encoder(W("vae/flux2-vae.safetensors"), device=dev, dtype=dt)
    with torch.no_grad():
        out[f"feature1_{tag}"], out[f"feature2_{tag}"] = (t.cpu() for t in encode(dino, vae, eps))
    del dino, vae
    torch.cuda.empty_cache()
    print("encode", tag, flush=True)
cond = {"feature1": out["feature1_f32"].to(dev), "feature2": out["feature2_f32"].to(dev)}
neg = {k: torch.zeros_like(v) for k, v in cond.items()}

a = T.FLOW_MODEL_ARGS
out["latent0"] = torch.randn(1, a["q_token_length"], a["in_channels"], generator=g)
out["camera0"] = torch.randn(1, 1, a["cam_channels"], generator=g)
out["cells"] = torch.rand(1, 2048, 3, generator=g)
out["anchors"] = torch.rand(1, 8192, 3, generator=g)
noise = lambda: {"latent": out["latent0"].to(dev), "camera": out["camera0"].to(dev)}
c32 = {k: v.float() for k, v in cond.items()}
for tag, dt in [("f16", torch.float16), ("f32", torch.float32)]:
    flow = T.load_flow_model(W("diffusion_models/triposplat_fp16.safetensors"), device=dev, dtype=dt)
    with torch.no_grad():
        v = flow(noise(), torch.tensor([700.0], device=dev), {k: x.clone() for k, x in c32.items()})
        out[f"fwd_latent_{tag}"], out[f"fwd_camera_{tag}"] = v["latent"].float().cpu(), v["camera"].float().cpu()
        torch.cuda.synchronize()
        t0 = time.time()
        s = T.FlowEulerCfgSampler().sample(flow, noise(), cond={k: x.clone() for k, x in c32.items()}, neg_cond=dict(neg),
                                           steps=20, shift=3.0, guidance_scale=3.0)
        torch.cuda.synchronize()
        print(f"sample {tag}: 20 steps in {time.time() - t0:.1f} s", flush=True)
        out[f"sample_latent_{tag}"], out[f"sample_camera_{tag}"] = s["latent"].float().cpu(), s["camera"].float().cpu()
    del flow
    torch.cuda.empty_cache()

lat32 = out["sample_latent_f32"].to(dev)
for tag, dt in [("f16", torch.float16), ("f32", torch.float32)]:
    dec = T.load_decoder(W("vae/triposplat_vae_decoder_fp16.safetensors"), device=dev, dtype=dt)
    with torch.no_grad():
        out[f"octree_{tag}"] = dec.octree(out["cells"].to(dev), torch.tensor([64], device=dev), lat32)["logits"].float().cpu()
        pred = dec.gs(x={"points": out["anchors"].to(dev)}, cond=lat32)
        out[f"gs_{tag}"] = pred["features"].float().cpu()
        if tag == "f32":
            gg = T._build_gaussians(dec.gs, {"points": out["anchors"].to(dev)}, pred)[0]
            ply = gg.to_ply_bytes()
            body = ply[ply.index(b"end_header\n") + len(b"end_header\n"):]
            out["ply_rows"] = torch.from_numpy(np.frombuffer(body, dtype="<f4").copy()).view(-1, 17)
            real_rand, real_rand_like = torch.rand, torch.rand_like
            torch.rand = lambda *s, **k: torch.full(s if s and not isinstance(s[0], (tuple, list)) else s[0], 0.5,
                                                    device=k.get("device"))
            torch.rand_like = lambda x, **k: torch.full_like(x, 0.5, dtype=k.get("dtype", x.dtype))
            out["anchors_half"] = M.OctreeProbabilityFixedlenDecoder.sample(
                dec.octree, lat32, num_points=8192, level=8)["points"].float().cpu()
            torch.rand, torch.rand_like = real_rand, real_rand_like
    del dec
    torch.cuda.empty_cache()
    print("decoders", tag, flush=True)

for k in ["feature1", "feature2", "fwd_latent", "fwd_camera", "sample_latent", "sample_camera", "octree", "gs"]:
    a16, a32 = out[f"{k}_f16"].double(), out[f"{k}_f32"].double()
    rel = ((a16 - a32).pow(2).mean() / a32.pow(2).mean()).sqrt()
    print(f"upstream f16 vs f32 {k}: rms rel {rel:.3g}, max {(a16 - a32).abs().max():.3g}")
save_file({k: v.contiguous() for k, v in out.items()}, os.path.join(out_dir, "ref.safetensors"))
print("wrote", os.path.join(out_dir, "ref.safetensors"), flush=True)

# Upstream's whole pipeline as shipped (README defaults), warm.
pipe = T.TripoSplatPipeline(W("diffusion_models/triposplat_fp16.safetensors"),
                            W("vae/triposplat_vae_decoder_fp16.safetensors"),
                            W("clip_vision/dino_v3_vit_h.safetensors"), W("vae/flux2-vae.safetensors"),
                            W("background_removal/birefnet.safetensors"), device="cuda")
torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True  # torch's defaults
for i in range(2):
    torch.cuda.synchronize()
    t0 = time.time()
    gauss, _ = pipe.run(image, num_gaussians=262144)
    torch.cuda.synchronize()
    print(f"upstream pipeline run {i}: {time.time() - t0:.1f} s (262,144 Gaussians, 20 steps)", flush=True)
gauss.save_ply(os.path.join(out_dir, "upstream.ply"))
