#!/usr/bin/env python3
"""Real-weight Mistral 5 Nano reference for models/mistral5_real_test.go.

    python -I scripts/verify/ref_mistral5_real.py <checkpoint dir> <out dir> [steps]

<checkpoint dir> holds mistralai/NemoChonk-Nano-95B-A7B-Preview (params.json,
tekken.json, consolidated-*.safetensors). The model runs in the release's
own vLLM fork (github.com/mistral/Mistral5-NemoChonk-Preview, installed in
this Python; CUDA only, Hopper or Blackwell), in process
(VLLM_ENABLE_V1_MULTIPROCESSING=0), eager (no CUDA graphs or torch.compile,
so module hooks fire), without MTP speculation, KV cache at
$M5_KV_DTYPE (default bfloat16).

The prompt is one user message at reasoning effort low, tokenized by
mistral-common's encode_chat_completion (tekken.json).

Hooks on the decoder record the prefill's tensors; written to <out dir>:
- ref.safetensors (F32): embed (T, D); block<i>.streams (T, 3·D), the
  residual streams after block i; block<i>.mixer (T, D), the GDP / sparse
  MQA output; block<i>.ffn (T, D), the dense MLP's or shared expert's
  output and block<i>.routed (T, D) the latent MoE's routed output;
  hidden (T, D), the final normed hidden states; logits (steps, V), the
  logits of the prefill's last token and of each greedy step after it;
- ref.json: prompt ids, greedy tokens and text, timings, versions, the
  KV cache dtype and the weight dtype vLLM serves each kind of projection
  at.
"""
import json
import os
import sys
import time

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

import torch  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

QUESTION = "How many prime numbers are there below 100? Answer in one sentence."


def main():
    ckpt, out = sys.argv[1], sys.argv[2]
    steps = int(sys.argv[3]) if len(sys.argv) > 3 else 24
    os.makedirs(out, exist_ok=True)

    from mistral_common.protocol.instruct.request import ChatCompletionRequest
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

    tok = MistralTokenizer.from_file(os.path.join(ckpt, "tekken.json"))
    ids = tok.encode_chat_completion(
        ChatCompletionRequest(messages=[{"role": "user", "content": QUESTION}], reasoning_effort="low")
    ).tokens
    T = len(ids)
    print("prompt", T, "tokens", flush=True)

    import vllm
    from vllm import LLM, SamplingParams

    kv = os.environ.get("M5_KV_DTYPE", "bfloat16")
    t0 = time.time()
    llm = LLM(
        model=ckpt,
        tokenizer_mode="mistral",
        config_format="mistral",
        load_format="mistral",
        max_model_len=4096,
        max_num_seqs=1,
        enforce_eager=True,
        enable_prefix_caching=False,
        kv_cache_dtype=kv,
        gpu_memory_utilization=float(os.environ.get("M5_GPU_UTIL", "0.92")),
        limit_mm_per_prompt={"image": 0},
        seed=0,
    )
    load_s = time.time() - t0
    print(f"loaded in {load_s:.0f} s", flush=True)

    rec, logits = {}, []

    def install(model):
        trunk = next(mod for _, mod in model.named_modules() if hasattr(mod, "wide_residual_readout") and hasattr(mod, "layers"))
        dtypes = {}
        for name, mod in model.named_modules():
            w = getattr(mod, "weight", None)
            if isinstance(w, torch.Tensor) and (".layers.0." in name or ".layers.3." in name or ".layers.39." in name or name.endswith("lm_head")):
                dtypes[name] = str(w.dtype)

        def keep(key):
            def hook(mod, args, output):
                x = output
                if isinstance(output, tuple):
                    x = output[0]
                if isinstance(x, torch.Tensor) and x.dim() == 2 and x.shape[0] == T and key not in rec:
                    rec[key] = x.detach().float().cpu().clone()
            return hook

        def keep_mlp(i):
            def hook(mod, args, output):
                if isinstance(output, tuple) and len(output) == 2 and output[0].shape[0] == T:
                    rec.setdefault(f"block{i}.routed", output[0].detach().float().cpu().clone())
                    rec.setdefault(f"block{i}.ffn", output[1].detach().float().cpu().clone())
                elif isinstance(output, torch.Tensor) and output.shape[0] == T:
                    rec.setdefault(f"block{i}.ffn", output.detach().float().cpu().clone())
            return hook

        trunk.embed_tokens.register_forward_hook(keep("embed"))
        for i, layer in enumerate(trunk.layers):
            layer.register_forward_hook(keep(f"block{i}.streams"))
            layer.self_attn.register_forward_hook(keep(f"block{i}.mixer"))
            if layer.mlp is not None:
                layer.mlp.register_forward_hook(keep_mlp(i))
        # The trunk's own __call__ is support_torch_compile's (no module
        # hooks): its output as the multimodal wrapper returns it.
        model.register_forward_hook(keep("hidden"))
        lp = next(mod for name, mod in model.named_modules() if name.endswith("logits_processor"))

        def keep_logits(mod, args, output):
            if isinstance(output, torch.Tensor):
                logits.append(output.detach().float().cpu()[-1].clone())

        lp.register_forward_hook(keep_logits)
        return {"blocks": len(trunk.layers), "dtypes": dtypes}

    info = llm.apply_model(install)[0]
    params = SamplingParams(temperature=0.0, max_tokens=steps)
    t0 = time.time()
    res = llm.generate([{"prompt_token_ids": ids}], params, use_tqdm=False)
    gen_s = time.time() - t0
    greedy = list(res[0].outputs[0].token_ids)
    text = res[0].outputs[0].text
    print("greedy", greedy, repr(text), flush=True)
    missing = [f"block{i}.streams" for i in range(info["blocks"]) if f"block{i}.streams" not in rec]
    if missing or not logits:
        raise SystemExit(f"hooks did not fire: missing {missing[:4]}, hidden {'hidden' in rec}, logits {len(logits)}")
    rec["logits"] = torch.stack(logits[: len(greedy)])
    save_file({k: v.contiguous() for k, v in rec.items()}, os.path.join(out, "ref.safetensors"))
    meta = {
        "question": QUESTION,
        "reasoning_effort": "low",
        "ids": ids,
        "greedy": greedy,
        "greedy_text": text,
        "blocks": info["blocks"],
        "dtypes": info["dtypes"],
        "kv_cache_dtype": kv,
        "load_s": load_s,
        "generate_s": gen_s,
        "gpu": torch.cuda.get_device_name(0),
        "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
        "vllm": vllm.__version__,
        "torch": torch.__version__,
    }
    with open(os.path.join(out, "ref.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(meta, f, indent=1, ensure_ascii=False)
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
