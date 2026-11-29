#!/usr/bin/env python3
"""Jeveration real-weight reference (Colab, high-mem VM): upstream's JeverationPipeline text-to-image.

    pip install transformers==5.12.1 open_clip_torch==3.3.0 omegaconf einops
    git clone https://github.com/Carol-lyh/Jeveration <upstream>
    python scripts/colab/jeveration_check.py <out_dir> <upstream> [cpu|cuda]

cpu (default): F32 everywhere (upstream turns autocast and TF32 on only for CUDA); without flash-linear-attention the
backbone's linear-attention layers use transformers' torch fallback. Records, for the cottage prompt and a seeded torch
generator, what models/diffusion's TestJeverationRealMatchesUpstream compares: prompt ids, the random state + t, the
code logits, the sampled codes, the CLIP ids and text guidance, the decoded pixels (unclamped), plus upstream.png and
timings, in <out_dir>/jeveration.ref.{safetensors,json}. It also checks that the pipeline's own text_to_image draws the
same codes from the same seed and that a repeated forward gives identical logits. Then on the same VM:

    LIGHT_JEVERATION_REF=<out_dir> [LIGHT_JEVERATION_STORAGE16=1] [LIGHT_JEVERATION_DEVICE=cuda] \\
        go test -tags nocuda -p 1 -run TestJeverationRealMatchesUpstream -v -timeout 2h ./diffusion

cuda: upstream as released on a GPU (BF16 backbone, autocast, TF32): timings only, <out_dir>/upstream_cuda.json.
Weights (~17 GB) come from the Hugging Face cache at the revisions upstream pins.
"""
import json, os, sys, time

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import save_file

PROMPT = "A stone cottage with a thatched roof and a flower garden in the countryside."
SEED = 0
REPO, REV = "linlinlinlinsdada/Jeveration", "48c66dceebe76fbfa588072547d5360f8029ee29"

out, upstream = sys.argv[1], sys.argv[2]
mode = sys.argv[3] if len(sys.argv) > 3 else "cpu"
os.makedirs(out, exist_ok=True)
sys.path.insert(0, upstream)
from jeveration import JeverationPipeline                       # noqa: E402
from jeveration.images import to_uint8                          # noqa: E402
from jeveration.random_state import sample_random_state         # noqa: E402


def sync():
    if mode == "cuda":
        torch.cuda.synchronize()


def linear_attention_kernel(pipe):
    lm = pipe.model.lm
    for i, kind in enumerate(lm.config.layer_types):
        if kind == "linear_attention":
            f = lm.layers[i].linear_attn.chunk_gated_delta_rule
            return f"{getattr(f, '__module__', '?')}.{getattr(f, '__name__', type(f).__name__)}"


weights = hf_hub_download(REPO, "jeveration.pt", revision=REV)
decoder = hf_hub_download(REPO, "decoder512.pt", revision=REV)
t0 = time.time()
pipe = JeverationPipeline(weights, decoder=decoder, device=mode)
sync()
load_s = time.time() - t0
dev = pipe.device
env = {"torch": torch.__version__, "threads": torch.get_num_threads(), "fla_imported": "fla" in sys.modules,
       "linear_attention": linear_attention_kernel(pipe), "device": str(dev),
       "gpu": torch.cuda.get_device_name() if mode == "cuda" else None,
       "backbone_dtype": str(next(pipe.model.lm.parameters()).dtype)}
import transformers                                              # noqa: E402
env["transformers"] = transformers.__version__
print("env", json.dumps(env), f"load {load_s:.1f}s", flush=True)

ids, mask = pipe.ptok([PROMPT])
ids, mask = ids.to(dev), mask.to(dev)
with torch.no_grad():
    if mode == "cuda":
        times = []
        for _ in range(4):                                       # first call warms up (kernels, autotuning)
            sync(); t0 = time.time()
            g = pipe.generator(SEED)
            codes = pipe.model.sample_codes(ids, mask, g, heads_in_autocast=True)
            sync(); t1 = time.time()
            images = to_uint8(pipe.codec.decode(codes, [PROMPT]))
            sync(); times.append((t1 - t0, time.time() - t1))
        from PIL import Image
        Image.fromarray(images[0]).save(os.path.join(out, "upstream_cuda.png"))
        res = {"env": env, "load_s": load_s, "decision_s": [a for a, _ in times], "decode_s": [b for _, b in times],
               "peak_gpu_gib": torch.cuda.max_memory_allocated() / 2**30}
        print(json.dumps(res, indent=1))
        json.dump(res, open(os.path.join(out, "upstream_cuda.json"), "w"), indent=1)
        sys.exit()

    # sample_codes, unrolled so its intermediates can be kept: one generator drives the state draw and the sampling.
    t0 = time.time()
    g = pipe.generator(SEED)
    state, t = sample_random_state(pipe.model.mask_emb, pipe.model.codebook_std, 1, g)
    logits = pipe.model.code_logits(ids, mask, state, t, None, heads_in_autocast=True)
    probs = torch.softmax(logits.float(), -1)
    codes = torch.multinomial(probs.view(-1, probs.shape[-1]), 1, generator=g).view(1, -1)
    decision_s = time.time() - t0
    t0 = time.time()
    clip_ids = pipe.codec.clip_tokenizer([PROMPT])
    tg = pipe.codec.text_guidance([PROMPT]).float()
    pixels = pipe.codec.decode(codes, [PROMPT])
    decode_s = time.time() - t0                                  # CLIP text guidance twice (once inside decode)

    again = pipe.model.code_logits(ids, mask, state, t, None, heads_in_autocast=True)
    _, codes2 = pipe.text_to_image([PROMPT], pipe.generator(SEED), return_codes=True)
    checks = {"repeat_logits_max_abs": (again - logits).abs().max().item(),
              "pipeline_codes_equal": bool(torch.equal(codes2.cpu(), codes.cpu()))}
print("checks", checks, flush=True)

from PIL import Image                                            # noqa: E402
Image.fromarray(to_uint8(pixels)[0]).save(os.path.join(out, "upstream.png"))
save_file({"prompt_ids": ids[0].cpu().contiguous(), "state": state.float().cpu().contiguous(),
           "logits": logits.float().cpu().contiguous(), "codes": codes[0].cpu().contiguous(),
           "clip_ids": clip_ids[0].long().contiguous(), "text_guidance": tg.cpu().contiguous(),
           "pixels": pixels.float().cpu().contiguous()}, os.path.join(out, "jeveration.ref.safetensors"))
meta = {"prompt": PROMPT, "seed": SEED, "t": t.item(), "env": env, "load_s": load_s, "decision_s": decision_s,
        "decode_s": decode_s, "checks": checks, "prompt_len": ids.shape[1],
        "logits_abs_max": logits.abs().max().item()}
json.dump(meta, open(os.path.join(out, "jeveration.ref.json"), "w"), indent=1)
print(json.dumps(meta, indent=1))
