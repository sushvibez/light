#!/usr/bin/env python3
"""Real-weight Vidu S3 Editing Mini reference for diffusion/vidu_s3_real_test.go:
Vidu's own engine (github.com/shengshu-ai/Vidu-S3 at COMMIT below) on
GensPI/Vidu-S3, one edit on one CUDA card, following
engine/apps/validate_transformers.py's Editing flow stage by stage (it is
written for four torchrun ranks; here one rank, no context parallelism):

  prompt    T5GemmaTextEncoder (google/t5gemma-9b-9b-prefixlm-it, BF16, its
            encoder only) on the official example's caption
  encode    WVAEProcessor (Wan2.2 VAE encoder, BF16): the source clip
            (load_editing_video: ffmpeg at 24 fps, antialiased bilinear to
            the backbone size) and the references (load_editing_reference)
  backbone  ViduS3DenseBackbone (Mini, editing): one latent frame a chunk,
            prefill then decode with the rolling KV cache (2 Euler steps
            each, timesteps 0 / 0.75 / 1)
  refiner   ViduS3DenseRefiner (W8A8) one LR frame at a time, each decoded
            by LightVAE (streaming) and its last frame re-encoded as the
            next HR reference

Licence: the Vidu S3 Community License does not cover use in the EU, the UK,
the US or South Korea; the script refuses to run unless VIDU_LICENCE_OK=1.

    VIDU_LICENCE_OK=1 python -I scripts/verify/ref_vidu_s3_real.py <out_dir> [repo or folder]

Run it in the Python environment of Vidu's requirements.txt (CPython 3.14,
torch 2.11 cu130, its flash-attn and sageattention wheels, and through -e .
transformers >= 4.57.1, < 5 for T5Gemma, safetensors, huggingface-hub < 1,
av, imageio-ffmpeg, soundfile ...; nothing else is needed, diffusers
included). From the checkout's root (VIDU_S3_CODE):

    uv venv -p 3.14 <env>
    uv pip install -p <env>/bin/python --extra-index-url https://download.pytorch.org/whl/cu130 \
        --index-strategy unsafe-best-match -r requirements.txt
    uv pip install -p <env>/bin/python hf_xet        # optional: faster Hub downloads

GensPI/Vidu-S3 and T5Gemma may be gated: accept their terms on the Hub and
set HF_TOKEN.

Environment:
  VIDU_S3_CODE      a Vidu-S3 checkout (default: cloned at COMMIT into $LIGHT_SRC)
  VIDEO             the source clip (default: the checkout's
                    assets/editing_example_source.mp4)
  REFS              reference images, ':'-separated, <Image1> then <Image2>
                    (default: assets/editing_example_subject.webp and
                    assets/editing_example_background.png; "none" for a
                    text-only edit)
  PROMPT            the edit caption (default: assets/editing_example_prompt.txt
                    through Vidu's parse_prompt_timeline)
  FRAMES            source frames at 24 fps (default 33: 9 latent chunks, so
                    the KV cache's window of 6 after the sink evicts)
  RESOLUTION        backbone area preset (default 512; the output is twice)
  SEED              default 42 (validate_transformers.py's)
  VIDU_BACKBONE     bf16 (default, what Light loads by default) or int8 (the
                    W8A8 export, Vidu's default for Mini)
  VIDU_ATTENTION    sdpa (default): flash_attn_func and Sage attention are
                    replaced by PyTorch's exact BF16 scaled_dot_product_attention
                    (Light computes exact attention; Sage quantises Q, K to
                    int8 and P, V to FP8); native: Vidu's kernels as released
  VIDU_GRAPH        0 (default): the chunks after the cache fills run the
                    eager editing_denoise Vidu's CUDA graph is captured from,
                    so each chunk's mid<i> is recorded; 1: the graph
  T5GEMMA           the text encoder's repo or folder (default
                    google/t5gemma-9b-9b-prefixlm-it; only its encoder shards
                    are fetched, into a filtered folder under <out_dir>)

Writes <out_dir>/ref.safetensors and ref.json:
  pixels            the source clip (1, 3, F, H, W) in [-1, 1] (F padded to
                    1 + 4k, at least 9, with the last frame) and ref0 / ref1
                    the references (1, 3, 1, h, w) in [-1, 1]: Light runs on
                    these, so its own video decode and resize are not in
                    the comparison
  ids               T5Gemma's token ids of the caption (the tokenizer's
                    specials included)
  prompt_embeds     the encoder's last hidden state (1, L, 3584)
  source_latent     the normalised source latents (1, 48, T, H/16, W/16)
  bnoise<i>, rnoise<i>  the backbone's (1, 48, 1, h, w) and the refiner's
                    (1, 48, 1, 2h, 2w) noise of chunk i (the refiner draws on
                    the CUDA generator, which Light does not reproduce)
  low<i> = step<i>  the backbone's output of chunk i
  mid<i>            chunk i's state at the last Euler step (t = 0.75), whose
                    K/V the cache keeps, and ref_latent<i> the references'
                    latents: Light's teacher-forced pass starts each chunk
                    from these (VIDU_GRAPH below)
  refined<i>, feedback<i>  the refiner's output and the re-encoded last frame
  video             the decoded edit (1, 3, F, 2H, 2W) in [0, 1]
and in ref.json the caption, sizes, seconds per backbone chunk, per stage,
and the peak CUDA memory of each stage.
"""
import hashlib, json, os, socket, sys, time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import port_real_common as c  # noqa: E402

c.licence("VIDU_LICENCE_OK", "Vidu S3's Community License does not cover the EU, the UK, the US or South Korea")

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
import torch.nn.functional as F  # noqa: E402

COMMIT = "8bbc0e7fa769264212d85b4ab2eb1d3572b6bf85"
T5GEMMA = os.environ.get("T5GEMMA", "google/t5gemma-9b-9b-prefixlm-it")
WAN_REPO, WAN_FILE = "Wan-AI/Wan2.2-TI2V-5B", "Wan2.2_VAE.pth"

out_dir = sys.argv[1]
repo = sys.argv[2] if len(sys.argv) > 2 else "GensPI/Vidu-S3"
FRAMES = int(os.environ.get("FRAMES", "33"))
RES = os.environ.get("RESOLUTION", "512")
BACKBONE = os.environ.get("VIDU_BACKBONE", "bf16")
ATTENTION = os.environ.get("VIDU_ATTENTION", "sdpa")
assert BACKBONE in ("bf16", "int8"), BACKBONE
assert ATTENTION in ("sdpa", "native"), ATTENTION
os.makedirs(out_dir, exist_ok=True)

code = c.checkout("vidu-s3", "https://github.com/shengshu-ai/Vidu-S3", COMMIT)


# --- exact attention in place of flash_attn / Sage (VIDU_ATTENTION=sdpa) ------
def _sdpa(q, k, v):  # [B, S, H, D]
    o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
    return o.transpose(1, 2)


def flash_attn_func(q, k, v, causal=False, **_):
    assert not causal
    return _sdpa(q, k, v)


def sage(q, k, v, *, tensor_layout="NHD", is_causal=False, **_):
    assert not is_causal
    if tensor_layout == "HND":
        return _sdpa(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)
    return _sdpa(q, k, v)


# transformers probes flash_attn with importlib.util.find_spec when its
# attention integrations are imported (T5Gemma's modeling does), and
# find_spec raises "ValueError: flash_attn.__spec__ is None" for a module in
# sys.modules without a spec. So no stub goes into sys.modules up front:
# transformers is imported first, against the env's real packages; the
# engine then imports Vidu's own flash-attn and sageattention wheels, and the
# names it bound from them are replaced afterwards (sdpa_patch). Only a
# wheel that does not import (a card or driver it was not built for) is
# stood in for by a stub module, which then carries a spec.
def _stub(name, **attrs):
    import importlib.machinery
    import types
    m = types.ModuleType(name)
    m.__spec__ = importlib.machinery.ModuleSpec(name, None)
    m.__dict__.update(attrs)
    return m


if ATTENTION == "sdpa":
    import importlib
    import transformers.models.t5gemma.modeling_t5gemma  # noqa: E402,F401  (its flash_attn probe, before any stub)
    for _name, _attrs in (("flash_attn", dict(flash_attn_func=flash_attn_func)),
                          ("sageattention", dict(sageattn_qk_int8_pv_fp8_cuda=sage,
                                                 sageattn_qk_int8_pv_fp8_cuda_sm90=sage))):
        try:
            importlib.import_module(_name)
        except Exception as e:  # noqa: BLE001  (an ImportError, or a CUDA / ABI error from the extension)
            print(f"{_name} does not import ({type(e).__name__}: {e}); a stub stands in for it", flush=True)
            sys.modules[_name] = _stub(_name, **_attrs)

sys.path.insert(0, code)
from engine.apps.media import load_editing_reference  # noqa: E402
from engine.apps.validate_transformers import load_editing_video  # noqa: E402
from engine.text_encoder import T5GemmaTextEncoder  # noqa: E402
from engine.timeline import parse_prompt_timeline  # noqa: E402
from engine.transformer import (ViduS3EditingBackboneRequest, ViduS3EditingRefinerRequest,  # noqa: E402
                                build_vidu_s3_model)
from engine.video_vae.wvae.wvae_processor import WVAEProcessor  # noqa: E402


def sdpa_patch():
    """Exact attention in Vidu's attention call sites: flash_attn_func in
    dense.py, moe.py and attention.py, and the two Sage kernels
    attention.sage_attention picks from by compute capability (every
    module resolves these names at call time)."""
    import engine.transformer.modules.attention as attention
    import engine.transformer.modules.dense as dense
    import engine.transformer.modules.moe as moe
    for m in (attention, dense, moe):
        assert hasattr(m, "flash_attn_func"), f"{m.__name__} has no flash_attn_func: not the code at {COMMIT}"
        m.flash_attn_func = flash_attn_func
    for n in ("sageattn_qk_int8_pv_fp8_cuda", "sageattn_qk_int8_pv_fp8_cuda_sm90"):
        assert hasattr(attention, n), f"attention.py has no {n}: not the code at {COMMIT}"
        setattr(attention, n, sage)


if ATTENTION == "sdpa":
    sdpa_patch()

# Each chunk's state at the last Euler step (mid<i>: its K/V are what the
# cache keeps), for Light's teacher-forced pass. Vidu replays a CUDA graph
# once the cache is full (chunks 7 on), whose Python does not run per
# chunk; with VIDU_GRAPH=0 (default) those chunks take the eager
# editing_denoise the graph was captured from, the same calls on the same
# cache, so every chunk has its mid. VIDU_GRAPH=1 keeps the graph (no mid
# for those chunks).
GRAPH = os.environ.get("VIDU_GRAPH", "0") == "1"
MID = []  # (h·w, C) tokens, one per eager chunk, in order


def mid_patch():
    from engine.transformer.models.dense_backbone import ViduS3DenseBackbone as B

    def editing_denoise(self, video, source, pos, cache, *, cache_sink, layers=None):
        current = None
        for step in range(len(self.timesteps) - 1, 0, -1):
            s, t = self.timesteps[step - 1], self.timesteps[step]
            if step == 1 and layers is None:
                MID.append(video.float().cpu())
            velocity, current = self.editing_step(
                video.to(self.dtype), source, step, pos, cache, cache_sink=cache_sink, write=step == 1, layers=layers,
            )
            video = video + velocity * (s - t)
        return video, current

    assert hasattr(B, "editing_denoise") and hasattr(B, "replay_editing_graph"), f"not the code at {COMMIT}"
    B.editing_denoise = editing_denoise
    if not GRAPH:
        B.replay_editing_graph = lambda self, video, source, pos, cache, entry: self.editing_denoise(
            video, source, pos, cache, cache_sink=False)


mid_patch()

# One rank: the engine's VAE wants an initialised process group.
s = socket.socket()
s.bind(("127.0.0.1", 0))
port = s.getsockname()[1]
s.close()
os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK="0", WORLD_SIZE="1", LOCAL_RANK="0")
device = torch.device("cuda", 0)
torch.cuda.set_device(device)
dist.init_process_group("nccl", device_id=device)


def t5gemma_encoder_folder(name):
    """A folder with T5Gemma's config, tokenizer and only the shards that hold
    encoder tensors (with an index of those), so the 9B decoder half is not
    downloaded; Light's viduS3FetchT5Gemma fetches the same shards."""
    if os.path.isdir(name):
        return name
    from huggingface_hub import hf_hub_download
    src = os.path.dirname(hf_hub_download(name, "config.json"))
    for f in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "tokenizer.model",
              "generation_config.json"):
        try:
            hf_hub_download(name, f)
        except Exception:
            pass
    index = json.load(open(hf_hub_download(name, "model.safetensors.index.json")))
    keep = {k: v for k, v in index["weight_map"].items() if k.startswith(("encoder.", "model.encoder."))}
    for f in sorted(set(keep.values())):
        hf_hub_download(name, f)
    dst = os.path.join(out_dir, "_t5gemma_encoder")
    os.makedirs(dst, exist_ok=True)
    for f in os.listdir(src):
        if f == "model.safetensors.index.json" or (f.endswith(".safetensors") and f not in keep.values()):
            continue
        link = os.path.join(dst, f)
        if not os.path.lexists(link):
            os.symlink(os.path.realpath(os.path.join(src, f)), link)
    json.dump({"metadata": index.get("metadata", {}), "weight_map": keep},
              open(os.path.join(dst, "model.safetensors.index.json"), "w"))
    return dst


root = Path(c.fetch(repo, ["model_index.json", "editing-mini/model_index.json", f"editing-mini/backbone/{BACKBONE.replace('int8', 'quantized')}/*",
                           "refiner/editing/quantized/*", "lightvae/*"]))
backbone_dir = root / "editing-mini" / "backbone" / ("quantized" if BACKBONE == "int8" else "bf16")
refiner_dir = root / "refiner" / "editing" / "quantized"
from huggingface_hub import hf_hub_download  # noqa: E402
wan = hf_hub_download(WAN_REPO, WAN_FILE)
text_dir = t5gemma_encoder_folder(T5GEMMA)

assets = Path(code) / "assets"
video_path = Path(os.environ.get("VIDEO") or assets / "editing_example_source.mp4")
refs_env = os.environ.get("REFS")
if refs_env is None:
    ref_paths = [assets / "editing_example_subject.webp", assets / "editing_example_background.png"]
elif refs_env.lower() == "none":
    ref_paths = []
else:
    ref_paths = [Path(p) for p in refs_env.split(":") if p]
assert len(ref_paths) <= 2

report = {"stages": {}}
stage_t0 = {}


def begin(name):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    stage_t0[name] = time.time()


def end(name):
    torch.cuda.synchronize()
    report["stages"][name] = {"seconds": time.time() - stage_t0[name], "peak_gib": c.peak()}
    print(name, report["stages"][name], flush=True)


with torch.inference_mode():
    # --- inputs ------------------------------------------------------------------
    pixels = load_editing_video(video_path, RES, FRAMES)
    expected = pixels.shape[2]
    n = max(9, expected)
    n += (1 - n) % 4
    if n > expected:
        pixels = torch.cat((pixels, pixels[:, :, -1:].expand(-1, -1, n - expected, -1, -1)), dim=2)
    H, W = pixels.shape[-2:]
    references = [load_editing_reference(p, RES) for p in ref_paths]
    duration = expected / 24
    prompt = os.environ.get("PROMPT")
    if prompt:
        timeline = parse_prompt_timeline([{"start": 0, "end": duration, "prompt": prompt}], duration)
    else:
        timeline = parse_prompt_timeline((assets / "editing_example_prompt.txt").read_text(encoding="utf-8"),
                                         duration=duration)
    assert len(timeline) == 1, "Editing uses one static prompt"
    prompt = timeline[0].prompt
    print(f"source {video_path}: {expected} frames -> {n} at {W}x{H}; references {[str(p) for p in ref_paths]}")
    print("prompt:", prompt[:200], "..." if len(prompt) > 200 else "")

    # --- prompt ------------------------------------------------------------------
    begin("text_encoder")
    text = T5GemmaTextEncoder(text_dir, device="cuda", dtype="bf16", pipeline_parallel=False)
    ids = text.tokenizer(prompt, truncation=True, max_length=text.max_length)["input_ids"]
    hidden, mask = text.encode(prompt, return_attention_mask=True)
    tokens = int(mask[0].sum())
    hidden, mask = hidden[:, :tokens].cpu(), mask[:, :tokens].cpu()
    assert tokens == len(ids), (tokens, len(ids))
    text.release()
    del text
    end("text_encoder")

    # --- VAE encode --------------------------------------------------------------
    begin("encode")
    vae = WVAEProcessor(str(wan), encoder_only=True, parallel=False, dtype="bf16")
    vae.initialize()
    source = vae.encode_only(pixels).transpose(1, 2).cpu()
    ref_latents = tuple(vae.encode_single_image(p.to(device)).transpose(1, 2).cpu() for p in references)
    vae.release()
    del vae
    end("encode")
    C, T, h, w = source.shape[1], source.shape[2], source.shape[3], source.shape[4]

    # --- backbone ----------------------------------------------------------------
    begin("backbone")
    model = build_vidu_s3_model({"role": "backbone", "variant": "mini", "path": str(backbone_dir), "device": device,
                                 "dtype": "bf16", "gemm_backend": BACKBONE}, task="editing")
    load_backbone_s = time.time() - stage_t0["backbone"]
    g = torch.Generator(device="cpu").manual_seed(c.SEED)  # the backbone's own draws, replayed
    bnoise, low, stamps, mids = [], [], [], []
    request = ViduS3EditingBackboneRequest(
        source_latent=source, prompt=hidden, prompt_mask=mask, reference_latents=ref_latents or (source[:, :, :1],),
        seed=c.SEED, video_latent_size=(H // 16, W // 16), mode="prefill")
    torch.cuda.synchronize()
    t_chunks = time.time()
    for i in range(T):
        noise = torch.randn((h * w, C), generator=g, dtype=torch.float32)
        bnoise.append(noise.T.reshape(1, C, 1, h, w).contiguous())
        n_mid = len(MID)
        low.append(model.infer(request).video_latent.float().cpu())
        torch.cuda.synchronize()
        stamps.append(time.time())
        mids.append(MID[-1].T.reshape(1, C, 1, h, w).contiguous() if len(MID) > n_mid else None)
        request = replace(request, mode="decode")
    model.release()
    del model
    torch.cuda.empty_cache()
    end("backbone")

    # --- refiner + LightVAE --------------------------------------------------------
    begin("refiner")
    vae = WVAEProcessor(str(wan), parallel=False, use_light_decoder=True,
                        studentPath=str(root / "lightvae" / "decoder.safetensors"), pruning_rate=0.75, use_ema=True,
                        decoder_only=False, dtype="bf16")
    vae.initialize()
    refiner = build_vidu_s3_model({"role": "refiner", "path": str(refiner_dir), "gemm_backend": "int8", "device": device,
                                   "dtype": "bf16"}, task="editing")
    reference, start = None, 0
    rnoise, refined_all, feedback, frames = [], [], [], []
    for i, window in enumerate(low):
        key = f"astra-windowed-refiner-v1:{c.SEED}:{start}".encode("ascii")
        seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "little") % 2**63
        rg = torch.Generator(device=device).manual_seed(seed)
        rnoise.append(torch.randn((C, 2 * h, 2 * w), generator=rg, device=device, dtype=torch.float32)
                      .reshape(1, C, 1, 2 * h, 2 * w).cpu())
        refined = refiner.infer(ViduS3EditingRefinerRequest(window, reference, start, c.SEED)).video_latent
        refined_all.append(refined.float().cpu())
        out = vae.streaming_decode_chunk(refined[0])  # (n, 3, 2H, 2W) in [-1, 1]
        frames.append(out.float().cpu())
        if i + 1 < len(low):
            reference = vae.encode_single_image(out[-1:]).transpose(1, 2)
            feedback.append(reference.float().cpu())
        start += window.shape[2]
    vae.streaming_decode_finish()
    vae.release()
    refiner.release()
    del refiner, vae
    end("refiner")

video = torch.cat(frames).permute(1, 0, 2, 3)[None]  # (1, 3, F, 2H, 2W)
video = ((video + 1) / 2).clamp(0, 1)
tensors = {"pixels": pixels, "ids": torch.tensor(ids), "prompt_embeds": hidden, "source_latent": source,
           "video": video, "noise": bnoise[0]}
for i, r in enumerate(references):
    tensors[f"ref{i}"] = r
for i, z in enumerate(ref_latents):
    tensors[f"ref_latent{i}"] = z.float()
for i, m in enumerate(mids):
    if m is not None:
        tensors[f"mid{i}"] = m
for i in range(T):
    tensors[f"bnoise{i}"], tensors[f"rnoise{i}"] = bnoise[i], rnoise[i]
    tensors[f"low{i}"] = tensors[f"step{i}"] = low[i]
    tensors[f"refined{i}"] = refined_all[i]
for i, f in enumerate(feedback):
    tensors[f"feedback{i}"] = f
step_s = [stamps[0] - t_chunks] + [b - a for a, b in zip(stamps, stamps[1:])]
steady = (stamps[-1] - stamps[0]) / (len(stamps) - 1) if len(stamps) > 1 else step_s[0]
meta = dict(model="vidu_s3", repo=repo, prompt=prompt, width=W, height=H, steps=T, frames=expected,
            inference_frames=n, resolution=RES, seed=c.SEED, backbone=BACKBONE, attention=ATTENTION,
            text_encoder=T5GEMMA, references=len(references), commit=COMMIT, cuda_graph=GRAPH, load_backbone_s=load_backbone_s,
            step_s=step_s, steady_step_s=steady, generate_s=sum(v["seconds"] for v in report["stages"].values()),
            peak_gib=max(v["peak_gib"] for v in report["stages"].values()),
            peak_steps_gib=report["stages"]["backbone"]["peak_gib"], stages=report["stages"])
c.save(out_dir, tensors, meta)
try:
    from PIL import Image
    a = (video[0, :, 0].permute(1, 2, 0) * 255).round().byte().numpy()
    Image.fromarray(a).save(os.path.join(out_dir, "ref.png"))
except Exception as e:  # only to look at
    print("ref.png:", e)
dist.destroy_process_group()
