#!/usr/bin/env python3
"""Measures what a weight-only FP8 text encoder
(make_flux2_encoder_fp8_real.py: per-tensor scales, amax -> 448) does to the
FLUX.2 klein text conditioning: the hidden states the pipeline reads (layers
9, 18, 27) of the BF16 encoder vs the same encoder with every decoder linear
replaced by its FP8-dequantized weights, for a few prompts in the pipeline's
Qwen3 chat format. Runs on the CPU in BF16, the layers past the last one read
dropped (klein-4B: ~5.6 GB of host memory).

    python scripts/verify/ref_flux2_encoder_fp8_error.py black-forest-labs/FLUX.2-klein-4B [--per-channel]
"""
import os, sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

LAYERS = [9, 18, 27]
PROMPTS = [
    "a red cube on a blue table",
    "A photorealistic portrait of an elderly fisherman mending a net on a wooden pier at sunrise, warm light, shallow depth of field",
    "a neon sign that reads 'OPEN 24 HOURS' above a rainy city street at night, reflections on the wet asphalt",
]


def pipeline_dir(src):
    if os.path.isdir(src):
        return src
    from huggingface_hub import snapshot_download
    return snapshot_download(src, allow_patterns=["text_encoder/*", "tokenizer/*"])


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    per_channel = "--per-channel" in sys.argv
    d = pipeline_dir(args[0])
    tok = AutoTokenizer.from_pretrained(os.path.join(d, "tokenizer"))
    m = AutoModelForCausalLM.from_pretrained(os.path.join(d, "text_encoder"), dtype=torch.bfloat16)
    keep = max(LAYERS) + 1  # hidden_states[27] is layer 27's output only while a 28th layer follows
    m.model.layers = m.model.layers[:keep]
    m.config.num_hidden_layers = keep
    m.eval()
    texts = ["<|im_start|>user\n" + p + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n" for p in PROMPTS]

    def hidden():
        out = []
        with torch.no_grad():
            for t in texts:
                ids = tok(t, return_tensors="pt").input_ids
                hs = m.model(input_ids=ids, output_hidden_states=True).hidden_states
                out.append([hs[k][0].float() for k in LAYERS])
        return out

    ref = hidden()
    num, den = 0.0, 0.0
    with torch.no_grad():
        for name, mod in m.model.layers.named_modules():
            if isinstance(mod, torch.nn.Linear):
                w = mod.weight.float()
                if per_channel:
                    s = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / 448.0
                else:
                    s = w.abs().max().clamp(min=1e-12) / 448.0
                q = (w / s).to(torch.float8_e4m3fn).float() * s
                num += ((q - w) ** 2).sum().item()
                den += (w * w).sum().item()
                mod.weight.copy_(q.to(mod.weight.dtype))
    print(f"{'per-channel' if per_channel else 'per-tensor'} FP8: relative RMS weight error {(num / den) ** 0.5:.4f}")
    got = hidden()
    tot = [[0.0, 0.0] for _ in LAYERS]
    for pi, (r, g) in enumerate(zip(ref, got)):
        row = []
        for li, (a, b) in enumerate(zip(r, g)):
            e, n = ((b - a) ** 2).sum().item(), (a * a).sum().item()
            tot[li][0] += e
            tot[li][1] += n
            cos = torch.nn.functional.cosine_similarity(a, b, dim=-1).min().item()
            # Token 0 carries Qwen3's huge attention-sink activation: also without it.
            e1, n1 = ((b[1:] - a[1:]) ** 2).sum().item(), (a[1:] ** 2).sum().item()
            row.append(f"L{LAYERS[li]} rel RMS {(e / n) ** 0.5:.4f}, w/o token 0 {(e1 / n1) ** 0.5:.4f}, min token cos {cos:.5f}")
        print(f"prompt {pi} ({r[0].shape[0]} tokens): " + "; ".join(row))
    print("all prompts: " + "; ".join(f"L{k} rel RMS {(e / n) ** 0.5:.4f}" for k, (e, n) in zip(LAYERS, tot)))
    e = sum(x[0] for x in tot)
    n = sum(x[1] for x in tot)
    print(f"concatenated conditioning: rel RMS {(e / n) ** 0.5:.4f}")


if __name__ == "__main__":
    main()
