# Light — Status

What works today, as of **2026-11-09**. Open work lives in
[`ROADMAP.md`](ROADMAP.md). The evidence behind each status is in the commit
that landed it (`git log`); the work log kept until 2026-11-09 is archived in
[`docs/history/checkpoints-2026.md`](docs/history/checkpoints-2026.md).

This file merges the former `MODELS.md` (model catalogue), `FEATURES.md`
(feature checklist and kernel matrix) and `docs/PARITY-CANDLE.md`
(comparison with Candle).

**Validation bar (since the 2026-10-27 RoPE finding):** a model counts as
verified only when its top-5 next-token logits match the reference
implementation (transformers via `scripts/verify/ref_*.py`, or the upstream
code) on a ≥15-token chat-template prompt with real weights, greedy
continuations agree, and the CPU and CUDA paths agree with each other.
Codecs and encoders are checked on codes, embeddings and decoded signals.
Checkpoints too large for the 16 GB reference card run as gated heavy tests
(`LIGHT_HEAVY_TESTS=1`) on a Colab A100 80 GB / L4.

**Legend.** Model tables: `✅ Verified <date>` = meets the bar above;
`Done — pretrained` = HF / torchvision weights load and outputs match the
reference; `Done — inference + GPU` = random-init forward verified on CUDA,
parameter count matches the reference; `Training` = end-to-end training
example green; `Architecture-ready` = loader path exists, no real-weight
check yet (the check is on the roadmap). Feature lists: `[x]` complete and
tested (CPU + CUDA parity where applicable). Partial or open items are in
ROADMAP.md.

Contents: [1. Models](#1-models) · [2. Features](#2-features) ·
[3. Kernel coverage](#3-kernel-coverage) · [4. Light vs Candle](#4-light-vs-candle) ·
[5. Performance snapshots](#5-performance-snapshots)

---

## 1. Models

Each model lives in `models/` with a one-call loader and a `Forward` method;
LLMs implement `models.CausalLM` and are routed by `model_type` through
`LoadCausalLMFromHF` / `LoadChatModelFromHF` (safetensors) and
`LoadChatModelGGUF` (dispatch on `general.architecture`), and the engine
catalog lists them. Notes are one-line summaries; the numbers behind each
status are in the commits (and, up to 2026-11-09, the
[archived work log](docs/history/checkpoints-2026.md)).

### 1.1 Language models

| Model | File | Status | Notes |
|-------|------|--------|-------|
| **GPT-2 (small / medium)** | `models/gpt2.go` | Done — pretrained | 124M; greedy matches PyTorch; CPU, CUDA and WebGPU identical. `examples/25_gpt2_pretrained` |
| GPT-2 large / xl | `models/gpt2.go` | Architecture-ready | Same loader; not run |
| **Qwen2 / Qwen2.5** | `models/llama.go` | Done — pretrained | Generic Llama-arch decoder. F32 top-5 = transformers; GGUF, GPTQ and AWQ verified; CPU, CUDA and WebGPU agree |
| **Qwen3 (dense)** | `models/llama.go` (`QKNorm`) | Done as a decoder body | Verified inside Qwen3-ASR and SDAR; standalone logits not yet checked |
| **Qwen3-MoE** | `models/llama.go` (`LlamaConfig.NumExperts…`, `llamaBlock.MoE`), `qwen_load.go` (`mapHFMoE`), `nn/moe.go` | ✅ Verified 2026-10-28 (architecture) | Routed FFN, both HF expert layouts, GGUF and 4-bit experts; tiny-random matches transformers on CPU and CUDA |
| **Qwen3.5 / 3.6 / 3.8 text (Gated DeltaNet hybrid)** | `models/qwen3_5.go`, `qwen3_5_load.go`, `qwen3_5_gguf.go`; `ops.GatedDeltaRule`, `kernels/cuda/src/gated_delta.cu` | ✅ Verified 2026-11-08 (0.8B, 9B, 27B BF16 / FP8 / GGUF) | Gated DeltaNet + gated attention. 0.8B / 9B / 27B (BF16, FP8, GGUF) match transformers; runs on CPU, CUDA and WebGPU. Image input (vision tower, MRoPE, Go preprocessing): 0.8B image chat = transformers, 16 / 16 greedy. Qwen3.5-MoE (`qwen3_5_moe`) and MLX 4-bit + LoRA (Edge0-35B-A3B layout, 2026-11-16): tiny model = transformers on the dequantized, adapter-merged weights within 1e-5, streamed experts included; real Edge0-35B-A3B = mlx-lm F32 (base top-8 and LoRA top-4, resident and 16 streamed slots: top-5 \|Δlogit\| ≤ 6e-5, greedy 20 / 20); streamed experts stay 4-bit in their slots, copied once from the mapping, embedding packed (2026-11-29, 16 slots: Go heap 0.4 GB after load, 2.5 GB after decode, 1.6-1.7 tok/s; resident: heap 19.2 GB, load 39 s). Fine-grained FP8 MoE experts stay FP8, resident or streamed, through `ops.MoEF8` (they were cast without their scales); tiny = the widened experts within 1.8e-7 (2026-11-29) |
| **Qwen4-35B-A3B (qwen4_moe), Qwen3.8-Flash-Next (qwen4_exp)** | `models/qwen4*.go` on `qwen3_5*.go`, `engine/qwen4.go` | Tiny-verified 2026-12-04 (CPU); real weights and CUDA not run | Qwen3.5 MoE plus indexer-based sparse attention, 4 gated residual streams, n-gram table read from the mapped checkpoint on the host; BF16 and FP8, streamed experts, images, MTP (1 draft), own chat encoding with `-effort`; no tools, GGUF, MLX or 4-bit, no decode graph |
| **Qwen3-VL (dense, MoE)** | `models/qwen3_vl.go`, `qwen35_vision.go` (deepstack mergers), `engine/vision.go` | ✅ Verified 2026-11-29 | Qwen3.5 tower + deepstack, Qwen3 decoder with interleaved MRoPE and deepstack injection; tiny `qwen3_vl` and `qwen3_vl_moe` (hub expert layout) = transformers F32: features, logits and 8 greedy steps within 4e-6 (CPU; dense also WebGPU). Real Qwen3-VL-2B-Instruct (2026-11-29) = transformers F32 on a 512² photo + text prompt: patches bit-equal, last logits within 4.7e-5 CPU / 2.1e-4 CUDA, 16/16 greedy both prompts; engine and `light run --image` replies equal |
| **Llama-3 / 3.1 / 3.2** | `models/llama3_load.go` | Done — pretrained | llama3 RoPE scaling; Llama-3.2-1B top-5 = transformers; GGUF and GPTQ act-order verified |
| **Mistral 7B** | `models/llama3_load.go` | ✅ Verified 2026-11-09 (BF16) | Mistral-7B-Instruct-v0.3 BF16: top-5 ids = transformers, 16 / 16 greedy |
| **Granite 3.x / Granite 4.0 (attention)** | `models/granite_load.go` | ✅ Verified 2026-11-09 (granite-4.0-micro BF16) | Llama decoder + Granite multipliers; granite-4.0-micro 16 / 16 greedy. Mamba-hybrid layers not supported |
| **Ministral 3 (text)** | `models/ministral_load.go` | ✅ Verified 2026-11-09 (3B, FP8 → BF16) | YaRN + Llama 4 query scaling, FP8 → BF16 at load (kept F8E4M3, weight-only, under 16-bit storage: tiny within 6.3e-4 of the BF16-rounded weights, same greedy; 3B not rerun); Ministral-3-3B 16 / 16 greedy. Image input (Pixtral tower + projector): image chat = transformers, 16 / 16 greedy |
| Mixtral | `models/llama3_load.go` | Architecture-ready (SWA done) | Sliding window verified; HF `mixtral` not routed yet (ROADMAP) |
| **Phi-3 / Phi-3.5** | `models/llama3_load.go` (`LoadPhi3FromHF`) | Done — pretrained | Fused QKV split + LongRoPE; Phi-3.5-mini BF16 top-5 = transformers |
| **Phi-4-mini** | `models/llama.go` (`PartialRotary`), `llama3_load.go` | ✅ Verified 2026-10-29 | Partial rotary + LongRoPE, 200k vocab; BF16 top-5 and 16-token greedy = transformers |
| Phi-4 (14B) | — | Architecture-ready | Same template; needs 4-bit to fit 16 GB |
| **Gemma 3 (text)** | `models/gemma.go`, `gemma_load.go` | ✅ Verified 2026-10-28 | 1B F32 top-5 = transformers to 4 dp; 4B multimodal checkpoint loads text-only |
| **Gemma 2** | `models/gemma.go`, `gemma_load.go` | ✅ Verified 2026-10-29 | Softcaps + alternating local / global; 2B matches transformers to 4 dp |
| **Gemma 4 (text)** | `models/gemma4.go`, `gemma4_load.go` | ✅ Verified 2026-10-29 | Per-layer embeddings, KV sharing, proportional RoPE; E2B matches transformers; runs on CPU, CUDA and WebGPU. Image input: E2B image chat = transformers, 16 / 16 greedy. GPTQ / AWQ 4-bit (2026-11-15): tiny 31B-layout model = dequantized transformers within 6.9e-7; gemma-4-31B-it-AWQ answers correctly on the laptop CPU (0.2 tok/s) |
| **Muse Glimmer 30B (text)** | `models/muse_glimmer_load.go`, `muse_glimmer_gguf.go` (on the `Gemma3` skeleton) | ✅ Verified 2026-11-08 (30B GGUF Q4) | Gemma 3 skeleton + Muse switches (NoPE globals, output gate, q scale); 30B GGUF Q4 top-5 = reference |
| **Mellum 2.1 12B-A2.5B** | `models/llama3_load.go` (`model_type` `mellum`, Qwen3-MoE path) | ✅ Verified 2026-11-07 (12B BF16, A100) | Qwen3-MoE + YaRN + per-layer-type RoPE; 12B BF16 matches transformers (A100) |
| **DeepSeek-V2 / V3** | `models/deepseek_v2.go`, `deepseek_v2_load.go`, `deepseek_route.go` | ✅ Verified 2026-11-08 (V2-Lite-Chat, A100); V3 routing tiny-verified | MLA (latent KV cache) + DeepSeekMoE; V2-Lite-Chat matches transformers (A100); V3 routing tiny-verified |
| **GLM-5.3 / GLM-5.3-Flash (glm5_next)** | `models/glm5.go`, `ops/kda.go` | ✅ Tiny-verified + truncated real weights 2026-11-15 | Kimi delta attention, MLA without RoPE, sigmoid-routed MoE + shared expert, clamped SwiGLU, 4-stream hyper-connections (Sinkhorn), block-scaled FP8; tiny = transformers within 7.2e-6 (CPU / WebGPU); GLM-5.3-Flash's first 4 layers on real FP8 weights: top-10 = transformers, logits within 0.4 %. Decode cache (`GLM5Cache`): prefill + decode = transformers' full-prompt logits within 7.3e-6. DSA indexer (past index_topk) within 7.2e-6, decode 7.9e-6. Engine: `glm5_next` / `deepseek_v41` / `kimi_k31` load as chat models (their decode states ride in `KVCache.State`; checkpoints too large for this laptop). Streamed experts (`LIGHT_EXPERT_SLOTS`) = resident bitwise (2026-11-16) |
| **DeepSeek-V4.1 Flash (deepseek_v41, text)** | `models/deepseek_v41*.go` | ✅ Tiny-verified 2026-11-15 | Hyper-connections, latent single-KV attention with sinks, YaRN RoPE, grouped low-rank output, sliding window + compressed KV, ReLU indexer + candidate blocks, sqrtsoftplus routing, engram n-gram lookups; FP8 32×32 (E8M0) and FP4 experts read as released; tiny = DeepSeek's own model.py (CPU kernels) within 1.9e-6 CPU / 1.7e-6 WebGPU. Decode cache (`DeepseekV41Cache`): prefill + decode = full forward within 1.8e-6. Routed experts stay FP4 in the mmapped checkpoint until picked (per-layer `nn.ExpertCache`, `LIGHT_EXPERT_SLOTS`, prefetch). Real weights (first 4 of 40 layers, Colab CPU) 2026-11-15: last logits within 4.4e-5 of DeepSeek's model.py (F32, dequantized), same top-10, 64 experts resident. Not yet: engram on real weights (101 GB table not fetched), vision, DSpark heads |
| **Kimi K3.1 (kimi_k31, text)** | `models/kimi_k31.go`, `kimi_k31_load.go` | ✅ Tiny-verified 2026-11-15 | KDA (full-rank gate), gated DSA (NoPE MLA + top-k indexer), Attention Residuals, latent MoE (grouped sigmoid routing, shared experts), SiTU-GLU, MXFP4 experts in the released naming; no modeling code anywhere but vLLM, so checked against an F64 port of vLLM's: tiny within 5.7e-5 CPU / 2.4e-5 WebGPU. Decode cache (`KimiK31Cache`): prefill + decode = full forward within 2.3e-5. Real checkpoint (~2 TB) not run. Not yet: packed MXFP4 matmul, vision |
| **Energraft-EBT-Qwen3-1.7B** (energy-based LM) | `models/energraft.go`, `light energraft` | ✅ Tiny-verified + real weights (Colab CPU) 2026-11-15 | Gaussian next-token candidates refined by the energy head's gradient through every Qwen3 layer (Light's autograd, frozen linears); tiny = the release's energraft code within 1.5e-4 of |103| (CPU, WebGPU); real v0.3 weights: candidate states within 2.5e-4 of |25|, identical 12-token greedy continuation |
| **GLM-4 (glm, glm4)** | `models/glm_load.go` | ✅ Verified 2026-11-08 (GLM-4-9B-0414, A100) | Interleaved partial RoPE, post-norms; GLM-4-9B-0414 top-5 ids = transformers |
| **Nemotron** | `models/nemotron_load.go` | ✅ Verified 2026-11-08 (Nemotron-4-Mini 4B, A100) | LayerNorm1P + ReLU² MLP; Nemotron-4-Mini 4B top-5 ids = transformers, 16 / 16 greedy |
| **Nemotron-H (Nemotron 3 Nano 4B, Nemotron Nano 9B v2)** | `models/nemotron_h.go`, `nemotron_h_load.go`, `ops/mamba2.go` | ✅ Tiny-verified 2026-12-04 (CPU, WebGPU); CUDA and real weights to run | Mamba-2 + attention hybrid, dense models only; tiny matches transformers to 1e-5 in one piece, in slices and step by step; both repos' chat templates and tokenizers match |
| **MiMo (Xiaomi MiMo-7B)** | `models/llama3_load.go` (`mimo` → Qwen2 loader), `models/mimo_mtp.go`, `models/spec_decode.go` | ✅ Verified 2026-11-08 (MiMo-7B-RL, A100) | Qwen2 + MTP head; MiMo-7B-RL matches transformers; MTP speculative decoding |
| **MiniMax-Text-01** | `models/minimax.go`, `minimax_load.go` | ✅ Tiny-verified 2026-11-08 | Lightning attention + MoE; tiny-random matches transformers |
| **Spark-X 2.5 / 2.6** | `models/spark_load.go` (Llama: `HeadwiseGate`, `GELUMLP`, `SlidingFullRotary`) | ✅ Verified 2026-11-11 (2.6-4B BF16) | Fused QKV, per-head sigmoid output gate, GELU MLP, sliding + partial-RoPE full layers. Remote code only: checked against an F64 PyTorch port (tiny 1.1e-5 CPU / WebGPU; 4B top-5 logits exact to 1e-4, 8 / 8 greedy). Real weights on WebGPU untested (iGPU memory) |
| **LFM3** | `models/lfm3.go`, `lfm3_load.go` | ✅ Verified 2026-11-11 (1.7B BF16) | Short-conv + full / sliding attention hybrid. No library implements it yet: checked against an F64 PyTorch port of the model code (tiny 1.7e-5; 1.7B top-5 logits 1e-4, 8 / 8 greedy); CPU = WebGPU |
| **Falcon** | `models/falcon.go`, `falcon_load.go` | ✅ Verified 2026-10-29 | Every decoder variant (ALiBi, MQA, new arch); falcon-rw-1b / 7b match transformers |
| **SDAR-1.7B-Chat (block-diffusion LM)** | `models/sdar.go` (`Llama.ForwardDiffusion`, `GenerateDiffusion`, `SDAROpts`), `models/llama.go` (block-bidirectional mask, no-store KV pass), `engine/engine.go` (diffusion branch) | ✅ Verified 2026-10-28 | Block-diffusion decoding on a Qwen3 body; first pass = transformers on CUDA BF16 |
| **LLaDA-8B-Instruct, Dream-v0-Instruct-7B** (masked-diffusion LMs) | `models/masked_diffusion.go` (`LoadLLaDA`, `LLaDAGenerate`, `DreamGenerate`), engine chat | ✅ Tiny-verified + real weights (Colab CPU, F32) 2026-11-15 | Bidirectional Llama / Qwen2 over a mask canvas; LLaDA low-confidence remasking (blocks, CFG, Gumbel), Dream maskgit_plus / topk_margin / entropy / origin with shifted logits; tiny = each release's code within 8.1e-6, identical generations (CPU, WebGPU); real: LLaDA logits within 2.9e-5, Dream 6.1e-5, argmax and 32-token generations identical |
| **MercyLM** | `models/mercy.go` | Done — pretrained | 15.4M GPT-style LM; `examples/38_mercy_chat` |
| **T5 encoder (T5 / v1.1 / Flan / UMT5)** | `models/t5.go` | ✅ Verified 2026-11-09 (t5-v1_1-small); UMT5 tiny-verified 2026-11-29 | Hidden states within 5.3e-6 of transformers on CPU and WebGPU; Flux / SD3 text encoder. UMT5 (Wan's umt5-xxl, a bias per layer): tiny UMT5EncoderModel within 2.2e-5 (values to 4.0) on CPU and WebGPU; its tokenizer.json (Unigram, Replace + Metaspace, no byte fallback) is in the supported subset; real umt5-xxl (Wan2.1, 2026-11-29): ids equal to transformers, states mean 4e-8 |
| **BERT** | `models/bert.go`, `models/bert_load.go` | Done — pretrained | bge-small-en-v1.5 embeddings match PyTorch to 7.8e-7 |
| **EmbeddingGemma 2** | `models/embeddinggemma2.go`, `embeddinggemma2_load.go` | ✅ Verified 2026-10-29 | Bidirectional Gemma 4 blocks; embeddings match transformers |

### 1.2 Speech and audio

| Model | File | Status | Notes |
|-------|------|--------|-------|
| **Whisper (tiny…large-v3)** | `models/whisper.go`, `whisper_load.go`, `audio/` | ✅ Verified 2026-10-28 | Mel, encoder and step-0 logits = transformers (tiny); greedy identical; `/v1/audio/transcriptions` |
| **Qwen3-ASR (1.7B / 0.6B)** | `models/qwen3_asr.go`, `qwen3_asr_load.go` | ✅ Verified 2026-10-28 | Audio encoder + Qwen3 decoder; values and greedy = transformers on 1.7B |
| **Mimi (codec)** | `models/mimi.go`, `mimi_load.go` | ✅ Verified 2026-10-29 | SEANet + transformer + split RVQ; codes and decoded audio match the reference |
| **Moshi (speech-to-speech LM)** | `models/moshi.go`, `moshi_load.go`, `moshi_converse.go`, `tokenizer/spm_model.go` | ✅ Verified 2026-11-06; real time on an L4 2026-11-08 | Temporal transformer + depformer over Mimi codes; Q8 GGUF real time on an L4 (58 ms / 80 ms frame) |
| **Kokoro-82M (TTS)** | `models/kokoro*.go`, `g2p/`, `cli/tts.go` | ✅ Verified 2026-12-01 | StyleTTS 2 / iSTFTNet, 24 kHz. Real weights vs kokoro 0.9.4 (af_heart, same source noise): durations equal, F0 1.7e-6, audio 3.8e-5 on the reference's source spectrogram (28.6 dB end to end); tiny every stage ≤ 5e-6 (CPU, WebGPU). English G2P = misaki 0.9.4 on 22 / 22 test sentences (heuristic tagger for spaCy, letter-to-sound rules for espeak); British English (gb dictionaries and rules; `-lang en-gb`, auto for b* voices, also in `light serve`) = misaki lang "b" on the same 22 / 22 (2026-12-01). CPU real-time factor 0.3-0.6; CUDA (RTX 3090) 0.21-0.24 warm (2026-12-02); WebGPU 0.6-0.7 on an Intel iGPU (was 2.0-2.3 and out of memory on 20 s; 2026-12-01: interleaves as one permuting copy, a one-dispatch im2col gather), real weights within the same tolerances; `light tts` |
| **Indic Parler-TTS** (Parler-TTS + DAC decoder) | `models/parler*.go`, `models/dac.go`, `engine/tts.go`, `cli/tts.go`, `cli/voice.go` | ✅ Verified 2026-12-01 (Colab CPU) | T5 description encoder, prompt embeddings, delayed-codebook decoder (ParlerTTSLogitsProcessor EOS rule), DAC 44.1 kHz. Tiny vs parler_tts ≤ 7.6e-7 (CPU, WebGPU), greedy sequences equal. Real weights (Hindi, Tamil): ids equal, logits 8.4e-7, greedy 400 / 400 steps identical, DAC 80 dB SNR; Colab CPU RTF 6.1 (parler_tts 9.6); CUDA: RTX 3090 RTF 1.5-1.7 before the fused decoder step (`models/parler_fused.go`), RTX 5090 0.5-1.07 -> 0.27 with it (2026-12-02). `light voice` Whisper large-v3 → Qwen3-4B → Parler on the GPU, one Hindi turn: first audio 4.5 s after the transcript (2026-12-02). `light tts -repo`, `light voice` (STT → chat → TTS per sentence), `/v1/audio/speech` |

### 1.3 Diffusion

| Model | File | Status | Notes |
|-------|------|--------|-------|
| **Stable Diffusion 1.5** | `models/sd*.go` | Done — pretrained | CLIP + UNet + VAE + DDIM; text-to-image and img2img match diffusers within 2e-4 (CPU, LIGHT_HEAVY_TESTS). `light image`; BF16 on RTX 5060 Ti. CUDA F32 (L4, TF32 off): 0.223 s / guided DDIM step at 512² vs diffusers 0.234 s (exact-F32 flash attention, fused GroupNorm / residual passes, batched CFG); SDXL 1024² 1.59 s vs 1.68 s |
| **SDXL base** | `models/sdxl.go`, `sdxl_load.go` (UNet / CLIP generalised in `sd_unet.go`, `sd_clip.go`) | ✅ Verified 2026-11-09 | CLIP-L + OpenCLIP bigG (penultimate states, projected pooled), 3-level UNet with 1/2/10 transformer depth, text-time add-embedding, SDXL VAE; both encoders match diffusers to 1e-4, UNet step within 1.1 % (BF16 vs fp16); 1024² in 34 s / 30 DDIM steps on the RTX 5060 Ti (10.3 GB). `LoadSDXLFromHF`; `examples/43_sdxl_txt2img`; `scripts/verify/ref_sdxl.py` |
| **Flux (FLUX.1 schnell / dev)** | `models/flux.go`, `diffusion/flux.go` | ✅ Tiny-verified 2026-11-09; real schnell + dev on CUDA 2026-11-19 | MMDiT + T5 + CLIP pooled + flow-match Euler + 16-ch VAE; diffusers' FluxPipeline within 3.3e-6, FluxImg2ImgPipeline within 6.4e-6 (CPU, WebGPU). FLUX.1-schnell BF16 vs diffusers on the RTX 5060 Ti (512², 4 steps, same noise): mean pixel Δ 0.018, with the 12B transformer streamed block by block from the mapped checkpoint (3.3 min, 25 s/step); weight-only FP8 single file (12 GB, resident) mean Δ 0.024 at 3.1 s/step; city96 Q4_K_S GGUF (6.8 GB) mean Δ 0.033 at 2.6 s/step. FLUX.1-dev BF16 streamed (512², 8 steps, guidance 3.5): mean Δ 0.036, 33 s/step, 4.8 min; FP8 single file resident: mean Δ 0.043, 3.6 s/step, 61 s in all; city96 Q4_K_S GGUF: mean Δ 0.066, 3.2 s/step (4-bit drifts over 8 steps: same lighthouse, rocks redrawn). Single-file BFL / FP8 / GGUF / LoRA loading tiny-verified |
| **SD3 / SD3.5 (Large, Large Turbo, Medium)** | `models/sd3.go`, `diffusion/sd3.go` | ✅ Tiny-verified 2026-12-01; real weights 2026-12-01 (Medium, Large Turbo, t2i + img2img vs diffusers BF16, L4) | StableDiffusion3Pipeline: CLIP-L + CLIP-G penultimate states (zero-padded) ⊕ T5-XXL (or `-no-t5`), pooled projections, MMDiT (qk RMSNorm; SD3.5 Medium's MMDiT-X dual attention), cropped pos table, flow-match Euler (shift 3), CFG with negative prompt, skip-layer guidance; 16-ch VAE. Tiny pipe vs diffusers: embeddings ≤ 1.6e-6, images ≤ 6.4e-6 (CPU, WebGPU) for all three transformer styles, no-guidance and SLG runs. `light image` auto-detects (`-negative`, `-skip-layers`, `-no-t5`). Image-to-image (StableDiffusion3Img2ImgPipeline, `-image -strength`, session `/image` + `/strength`) tiny-verified 2026-12-01: ≤ 3.4e-6 (CPU, WebGPU). Weights under the Stability AI Community License (free below $1M annual revenue) |
| **FLUX.2 [dev]** | `diffusion/flux2.go` (Flux2Pipeline) | ✅ Tiny-verified 2026-11-11; real weights (Colab A100 40 GB) 2026-11-21 | Mistral-Small-3 encoder with BFL's system message, guidance embedding; tiny pipeline within 7.2e-6 (CPU, WebGPU). Real FLUX.2-dev vs diffusers (512², 8 steps, same noise): BF16 transformer streamed block by block with the 24B encoder on the CPU, mean pixel Δ 0.010 in 12.1 min; weight-only FP8 cast (30.7 GB) resident, Δ 0.018 in 6.4 min (`gpu_batch.sh flux2dev`) |
| **FLUX.2 klein** | `models/flux2.go`, `diffusion/flux2.go` | ✅ Tiny-verified 2026-11-09; real klein-4B on CUDA 2026-11-19 | Qwen3 encoder + FLUX.2 DiT; text-to-image within 7.4e-6, multi-reference editing within 8.9e-6 (CPU, WebGPU). klein-4B BF16 vs diffusers on the RTX 5060 Ti (512², 4 steps, same noise): mean pixel Δ 0.025, 57 s with sequential loads; weight-only FP8 transformer folder (3.7 GB) Δ 0.029, 37 s. LoRA (diffusers / PEFT, ai-toolkit / ComfyUI, kohya; klein and dev; `light image -lora`): tiny = diffusers' fused LoRA within 6.9e-6 on F32, BF16 storage, Mixed16, FP8 and streamed transformers (CPU, WebGPU); real klein-4B + scribbly-doodle LoRA edit vs diffusers on the L4: mean Δ 0.0077 (Mixed16 0.012, FP8 0.012; the LoRA itself moves the image 0.055). Weight-only FP8 text encoder (`make_flux2_encoder_fp8_real.py`, `light image -text-encoder`; Qwen3 / Mistral linears stay F8E4M3 under 16-bit storage): tiny = dequantized-at-load bitwise (CPU, WebGPU); klein-4B encoder 7.5 → 4.1 GiB, conditioning layers 9 / 18 / 27 within 1.5 % RMS of BF16 (4.2-4.5 % without the attention-sink token; 2026-11-30, not yet on CUDA). klein-9B (FLUX Non-Commercial License; gated): configs load (Qwen3-8B encoder, 8 + 24 blocks, distilled, layers 9 / 18 / 27); encoder trimmed to its first 27 of 36 layers without LM head (bit-identical), streamed layer by layer or reused for an unchanged prompt in sessions (tiny-verified 2026-11-30; not yet on CUDA). 4-bit / 8-bit GGUF text encoders (2026-12-01; FLUX.2, FLUX 3, Z-Image: `light image -text-encoder file.gguf` or org/repo/file.gguf, `light convert -component text-encoder -gguf q8_0|q4_0`; llama.cpp files of the same weights work: klein-4B / Z-Image = Qwen/Qwen3-4B, klein-9B = Qwen/Qwen3-8B, checked by tensor hashes): linears stay in block format, trimming kept (streaming falls back to resident); tiny Qwen3 (hidden 64) hidden-state error Q8_0 1.2-1.5 %, Q4_0 21-23 % (random weights: pessimistic); F32 GGUF bit-identical; tiny Z-Image image Δ 5.3e-4 at Q8_0. Expected: klein-4B / Z-Image encoder 4.3 GB Q8_0, 2.3-2.5 GB Q4; klein-9B 8.0-8.7 / 4.3-5.0 GB. Not yet: Gemma 3 (LTX-2), Qwen-Image 2.1 -text-encoder, a real-weight error check |
| **Image editing** (img2img, inpainting, ControlNet) | `models/sd_edit.go`, `sd_controlnet.go`, `sd_config.go`, `diffusion/{img2img,flux,flux2,qwenimage21}.go` | ✅ Tiny-verified 2026-11-30; SD 1.5 real (L4) | img2img for SDXL, Qwen-Image 2.1 (VAE encoder, RGBA), FLUX.2 klein / dev; inpainting SD 1.5 / SDXL (9-ch UNets or pasted-back known region) and FLUX.1 Fill; ControlNet SD 1.5 / SDXL / FLUX.1 (InstantX); all within 2.1e-5 of diffusers on tiny pipelines (CPU, WebGPU). Real SD 1.5 vs diffusers F32 (512², 20 DDIM): mean pixel Δ t2i 2.2e-4, ControlNet canny 2.4e-4, inpainting 4.4e-5 (F32; BF16 ≤ 0.009). FLUX.1 Fill [dev] real BF16, blocks streamed, vs diffusers (RTX 3090, 512², 12 steps, guidance 30): mean pixel Δ 0.010, 4.5 s / step (diffusers group offload 3.7 s) (2026-12-02). `light image -image -strength -mask -control -controlnet`. IP-Adapter (plain ImageProjection, h94 layout) for SD 1.5 / SDXL tiny-verified 2026-12-01: tokens ≤ 7.2e-7, images ≤ 3e-6 at scales 0.6 / 1 (CPU, WebGPU); real SDXL base + ip-adapter_sdxl, Light BF16 vs diffusers F32 (RTX 3090, 1024², 20 DDIM): mean pixel Δ 0.011 (scale 0.6), 0.009 (scale 0); 1.2 / 0.93 s per step (diffusers 0.84 s) (2026-12-02); `light image -ip-image -ip-scale [-ip-adapter -ip-encoder]`. FLUX.1 IP-Adapter (XLabs flux-ip-adapter / v2 layout, FluxPipeline.load_ip_adapter) + true CFG tiny-verified 2026-12-01: tokens ≤ 1.2e-6, images ≤ 5.2e-6 (CPU, WebGPU); `-ip-image` on FLUX.1, `-true-cfg -negative`; real XLabs v2 + FLUX.1-dev BF16 streamed, true CFG 4, IP scale 0.8 vs diffusers (RTX 3090, 512², 12 steps): mean pixel Δ 0.015; 768², 20 steps: 0.011, Mixed16 8.3 s / step (F32 compute 11.8 s; diffusers group offload 7.9 s) (2026-12-02). Plus / FaceID not yet |
| **Qwen-Image 2.1** | `models/qwenimage21.go`, `qwenimage_vae.go`, `diffusion/qwenimage21.go`, `qwenimage21_edit.go` | ✅ Tiny-verified 2026-12-04; tiny pipeline passes on CUDA; real weights not run | Block-causal single-stream DiT, Qwen3-VL pre-norm text states, Wan-2.2-style RGBA VAE, exponential shift + terminal stretch; text-to-image within 5.4e-6 (CPU, WebGPU). LoRA (diffusers / PEFT, DiffSynth, ComfyUI fused gate_up, kohya; `-lora`, `/lora`): every linear = diffusers' fused LoRA within 6e-7 rel. (CPU, WebGPU; 2026-12-01). FP8 (`light convert`, ComfyUI's scaled file) within 8.6e-6, few-step schedules (`-no-shift-terminal`, `sample_sigmas`) 1.4e-5, editing with reference images 5.3e-6, cached prefix (CPU, WebGPU; 2026-12-04). `light image`: `-fp8`, `-transformer` (folder or single file), `-text-encoder`, `-stream-encoder`, `-image`, `-output-resolution` |
| **Qwen-Image-Edit 2509 / 2511** (QwenImageEditPlusPipeline) | `models/qwenimage.go`, `qwen25_vision.go`, `diffusion/qwenimage_edit.go` | ✅ Tiny-verified + real weights 2026-12-06 (2511, `light image` with 1 to 3 `-image`) | Qwen-Image MMDiT as FLUX double blocks (renamed weights, Qwen RoPE positions, txt RMSNorm, zero_cond_t), Qwen2.5-VL encoder (windowed vision tower, contiguous MRoPE) with 1 to 3 condition images, VAE latents of the images in the sequence, true CFG with norm rescale. Tiny vs diffusers, 2 images, CFG 4, 3 steps: prompt states 3e-6, guided velocity 4e-6, image 8e-6 (CPU, WebGPU). The reference passes mm_token_type_ids: transformers 5 otherwise gives the image tokens 1-D positions. Real 2511, about 1 MP, 40 steps: RTX 5090 with `-stream` 6.7 s a step (276 s); 96 GB RTX PRO 6000, all on the card, 132 s. Background swaps, garment change, added text and new model shots all came out right; scenes keep the subject's pixel size, so a product can look oversized in a new scene. LoRAs (`-lora`; diffusers, ComfyUI and kohya names mapped onto the FLUX blocks) with a fixed `-shift` and `-no-shift-terminal` for few-step ones (lightx2v's 2511 Lightning: 4 steps, true CFG 1, shift 3): tiny vs diffusers' load_lora_weights on that schedule, velocity 9e-6, image 1.3e-5 (CPU, WebGPU); real run not done |
| **Wan causal 3D VAE** (AutoencoderKLWan) | `models/wan_vae.go`, `ops/conv3d.go` | ✅ Tiny-verified 2026-11-29 | Wan2.1 (16-ch, 4×8×8) and Wan2.2-TI2V (48-ch residual, patch 2) encoder + decoder with diffusers' chunked feature cache (encode 1 + 4·k, decode frame by frame; memory flat in clip length); tiny 9-frame clips within 7e-6 (encode 3e-7) on CPU and WebGPU, chunk sizes agree to 2e-6; Qwen-Image 2.1's VAE now runs on it. Conv3d: CPU im2col F32 + BF16/F16 (F32 accumulate), WebGPU F32, CUDA cuDNN N-d F32 / BF16 / F16 (10x / 60x the old naive kernel on an L4). Real weights (L4, CUDA, vs diffusers with TF32 off): Wan2.1 / Wan2.2 moments 2.9e-5 / 4.0e-5, decode 4.2e-6 / 9.2e-6; `WanVAE.SetConv16` (BF16 convolutions) 2.3x faster at 480x832, video mean 8e-4. CUDA channel RMSNorm kernel (no permutes, 2026-11-29): 480x832x17 decode on the L4 F32 14.5 → 12.4 s (diffusers 13.6), BF16 convolutions 6.2 → 3.3 s (Wan2.2 VAE 6.2 → 3.9 s); the allocator's "eviction time" overlapped GPU work, not the cost |
| **Wan2.1 T2V** (WanTransformer3DModel + WanPipeline) | `models/wan.go`, `diffusion/wan.go` | ✅ Tiny-verified 2026-11-29 | Video DiT (patch matmul, 3-axis RoPE, AdaLN blocks, UMT5 cross-attention): tiny batch-2 forward within 5.3e-6 on CPU and WebGPU; pipeline (UMT5 → DiT + flow UniPC, CFG 5 → Wan VAE → AVI / GIF / MP4) latents 1.6e-5, video 2.9e-5. Wan2.1 I2V (CLIP) and two-stage Wan2.2 A14B not wired. Real 1.3B vs diffusers (L4, F32, 2026-11-29): ids equal, embeds 4e-8, forward 1.7e-6, 20-step 832x480x17 latents mean 2e-4, video 6.8e-5. CUDA (2026-11-29): fused block kernels, an exact-F32 flash attention and batched CFG: 7.4 s / guided step vs diffusers' 7.5 (was 11.5); BF16 DiT 1.5 s vs 1.85, half diffusers BF16's distance from F32 (video mean 0.012 vs 0.023); `light video` (`scratch/examples/wan21/`) |
| **Jeveration** (Qwen3.5-4B + LoRA decision → TA-TiTok) | `models/jeveration*.go`, `diffusion/jeveration.go` | ✅ Verified 2026-11-29 (released weights, Colab CPU) | One-pass 512² text-to-image vs upstream's JeverationPipeline at F32 with its random state injected: logits within 2.8e-4, top-1 codes 128/128 (default 16-bit storage: BF16 backbone as shipped, F32 heads + LoRA, F16 decoder / CLIP: 2.3e-4, 128/128); from its codes, CLIP guidance 1.9e-5, pixels 2.7e-5 (8-bit ≤ 1 level). CPU + WebGPU (`light jeveration`); loads from a one-time converted, memory-mapped snapshot (laptop CPU ~16 s end to end, 0.6 GB private memory; WebGPU load 10–12 s after the mapped-upload fix, was 20–35 s). See `docs/design/jeveration.md` |
| **Wan2.2-TI2V-5B** (T2V + I2V) | `models/wan.go`, `diffusion/wan.go`, `cmd/light/video.go` | ✅ Verified 2026-11-30 | expand_timesteps as per-frame timesteps (fused kernels take per-frame modulation rows), first-frame latent conditioning at t = 0 (Pillow Lanczos resize, exact), 1280x704x121 / 24 fps defaults, `light video -image`. Tiny pipeline vs diffusers: t2v / i2v latents 2.3e-5, video 2.4e-5 (CPU, WebGPU, CUDA ≤ 5.1e-5). Real 5B on the L4 (480x832x17, 20 steps): embeds 3.5e-8, image latent 4e-7, BF16 forward 0.0028 from diffusers F32 (diffusers BF16: 0.0094; frame-0-at-0 forward 0.0035 vs 0.012), BF16 pipelines vs diffusers BF16 video mean 0.033 (t2v) / 0.030 (i2v), F32 VAE on its latents 1.4e-7; 0.89 s a guided step vs diffusers BF16 1.12 s; 1280x704x49 6.4 s a step. F32 DiT (18.6 GiB) does not fit the L4 |
| **FastWan2.2-TI2V-5B** (WanDMDPipeline, 3 steps) | `diffusion/wan.go` | ✅ Tiny-verified 2026-12-05 | FastVideo's DMD sampler: timesteps 1000, 757, 522, no guidance, x0 = x − σ(t)·v then re-noised to the next (σ from the shift-8 training table). Tiny vs `scripts/verify/ref_wan_dmd_pipe.py` (FastVideo's stage written out with diffusers modules): latents 1.2e-5, video 1.1e-5 (CPU, WebGPU). Text-to-video only (no image yet); real weights not run yet |
| **Wan2.2 A14B** (T2V + I2V, two experts) | `models/wan_load.go`, `diffusion/wan.go`, `cli/video.go` | ✅ Tiny-verified 2026-12-01; real-weight slices 2026-12-01; full T2V pipeline vs diffusers BF16 (L4) 2026-12-01; T2V + I2V pipelines vs diffusers and 81-frame renders (T2V, I2V, first + last frame) on an H200 2026-12-02 | `transformer` for t >= boundary_ratio · 1000 (T2V 0.875, I2V 0.9), `transformer_2` after, guidance / guidance_2 (defaults 4 / 3 T2V, 3.5 / 3.5 I2V, 40 steps), experts loaded in turn; I2V: [latents, first-frame mask, VAE latent of image + black frames] (36 ch). First + last frame (WanImageToVideoPipeline's last_image; `light video -image -last-image`, 2026-12-01): tiny vs diffusers condition 1.1e-6, latents 3.3e-6, video 6.9e-6 (CPU, WebGPU). FP8 experts (`make_wan_fp8_real.py`, or ComfyUI's original-layout `*_14B_fp8_scaled.safetensors` via `-transformer` / `-transformer2`) kept at 8 bits; DiT blocks streamed per forward (`-stream auto|N`). Tiny two-expert pipelines vs diffusers (every step incl. the switch): T2V latents 4.9e-7 / video 9e-6 max, I2V 3.6e-6 / 6.1e-6 (CPU, WebGPU); FP8 resident = streamed, 2.3e-6 from diffusers on dequantized weights. Real weights (first 2 of 40 blocks of all four experts, 832x480x5, CPU F32 vs diffusers F32): relative 5.8e-7–1.3e-6; FP8 kept / streamed vs diffusers on its dequantized weights 1.3e-6, vs BF16 weights 0.19–0.45 %; CUDA on a T4 (fused F32 kernels at width 5120, FP8 resident and streamed): 4.6e-7–1.1e-6. Not yet run on an sm_80+ GPU (Colab granted only a T4): BF16 / FP8 tensor-core path at full size, diffusers pipeline comparison, quality renders. Streamed F32 checkpoint blocks (the Diffusers A14B repos) are narrowed to BF16 once into pinned host memory when RAM allows (`light video` plans it; identical outputs, tiny), else a notice recommends BF16 / FP8 expert folders; `LIGHT_TIMINGS` prints per-step block-stream wait / loader time (2026-12-01) |
| **LTX-2** (T2V / I2V + stereo audio; LTX2Pipeline) | `models/ltx2*.go`, `diffusion/ltx2.go`, `cli/video_ltx2.go` | ✅ Tiny-verified 2026-12-01; real weights vs diffusers BF16 (TestLTX2RealMatchesDiffusers, H200) 2026-12-02 | Joint audio-video DiT (split RoPE, a2v / v2a attention, modality isolation), Gemma 3 all-layer states + connectors, video VAE (encoder for I2V), audio VAE + vocoder; CFG / modality guidance / rescale in x0 space, distilled 8-step schedule, streamed blocks, weight-only FP8. Tiny pipeline vs diffusers ≤ 5.3e-6 (t2v, i2v, waveform; CPU, WebGPU). Two-stage recipe (2026-12-01; `GenerateTwoStage`, `light video -upscale`): LTX2LatentUpsamplerModel (x2; x1.5 with the binomial blur) + AdaIN / tone map, half-size pass → upsampled latents → 3-step unshifted refinement re-noised to 0.909 (t2v, i2v) ≤ 5.2e-6 vs diffusers (CPU, WebGPU); the base model's distilled LoRA for the refinement is not wired. Real weights not yet checked (no Colab GPU; CPU reference run stopped mid-pipeline) |
| **MiniMax-H3** (t2va / fl2va: text and first / last keyframe → video + stereo audio) | `models/minimax_h3*.go`, `diffusion/minimax_h3.go`, `cli/video_minimax.go` | ✅ Tiny-verified 2026-12-01; real weights vs diffusers BF16 (TestMiniMaxH3RealMatchesDiffusers, t2va, H200) 2026-12-02 | Omni DiT (packed text / keyframe / audio / video rows, per-row AdaLN), ViT video VAE, BigVGAN audio decoder, Qwen3-VL layer-50 conditioner with keyframe vision blocks; tiny modules ≤ 1.4e-6 and pipeline t2va ≤ 4.8e-7 (CPU, WebGPU; fl2va video 3e-6). Real weights (H200 in Canada, 2026-12-02): t2va 1344x768x124 vs diffusers' modular pipeline, video 0.015 / audio 0.014 mean |diff|; 1344x768 t2va and ref2va renders (`-stream-encoder` for ref2va). ref2va (2026-12-01; `transformer_ref`, `light video -ref img|wav`): image + audio references (DAC audio encoder 2.9e-7, reference layout exact, tiny pipeline video latents 1.7e-5 / audio 4.8e-5 vs diffusers, CPU + WebGPU); video references (Qwen3-VL video blocks) not yet. `light video` muxes the soundtrack. Smaller devices (2026-12-01): FP8 blocks kept at 8 bits, streamed blocks (`-stream N`), AdaLN projections off the device with the schedule's rows precomputed on the CPU (`-host-adaln`); all equal to the resident path (≤ 1.3e-6, tiny DiT and pipeline, CPU + WebGPU). FP8 converter `scripts/verify/make_minimax_h3_fp8_real.py` (block linears FP8 + per-tensor scales, AdaLN BF16 unless `--fp8-adaln`; ~45 / 32 GB instead of 66) round-trips through the loader (tiny: velocities within 0.8% of the original, 8-bit paths = widened); fixed: the split ff.net.0.proj halves now keep their FP8 scale. Fused CUDA blocks (2026-12-02, `models/minimax_h3_fused.go`): 6 real-width random blocks at 1344x768x124 2.76 → 2.31 s per forward (diffusers 2.56, RTX 5090), 672x384 0.43 → 0.36 (0.41). Full depth on real weights (H200, 2026-12-03, with the Hopper flash kernel `flash_attn_hopper.cu`): 9.4 s / step at 1344x768x124 (diffusers 9.1; unfused 13.6), 1.10 at 672x384 (1.27; 1.65). Feed-forward in row slices (2026-12-03, `-ff-rows`): the fused path's buffers at 1344x768x124 7.4 → 3.1 GB (11.8 → 3.1 with FP8 weights), chosen when they would pass 1/8 of the card; real weights on an RTX 5090: denoising peak 31.2 → 27.4 GiB for 1.3 % more time, frames equal up to small edge shifts (38 dB after 3 forwards; bit-identical in the tiny CUDA test). Few-step LoRAs (2026-12-03, `-lora`): larryvrh MiniMax-H3-Turbo-Lora (4 / 6 steps; Apache-2.0), Pika-H3-Flex-Turbo-LoRA (2 / 4 / 8, fl2va and ref2va files) and pi-H3 1.5 / 1.0 VAE adapters (2 / 4) — the last two under the MiniMax H3 Community License — with the publisher's schedule set automatically (`-steps`, `-schedule`, `-video-shift`, `-audio-shift` override); side paths on every path (fused, FP8, streamed, host AdaLN); tiny DiT and trajectories ≤ 1.6e-6 vs diffusers (pi-H3: hand-built reference), CPU + WebGPU; real weights on an RTX 5090 (2026-12-03, FP8 DiT, 1344x768x124): larryvrh 6 / Pika lite 4 / pi-H3 1.5 4 forwards in 158 / 125 / 117 s (base, 49: 860 s), with the spoken line in all; Pika's breaks up fast-moving limbs. `light video` loads the conditioner, DiT and VAEs in turn (2026-12-03): with `-stream 0` it peaks at 13.2 GiB (simulated 14-15 GiB cards with 24.5 GiB of RAM free; not run on a 16 GB card). Not supported: pi-H3 DWD, adapters trained on AdaLN-pruned checkpoints. `-ref-size` (2026-12-03): the short edge of ref2va images (default 2048), with the rows each adds printed. FP8 text encoder (2026-12-04; `light convert -component text-encoder`, `light video -text-encoder` / `-fp8`): the 50 layers the model reads, embedding and vision tower, 66.7 -> 27.1 GB; tiny = the widened weights exactly on the CPU, 2e-6 on WebGPU, streamed and resident; CUDA and real weights not yet |
| **Flow UniPC scheduler** (Wan) | `diffusion/unipc.go` | ✅ Verified 2026-11-29 | diffusers' UniPCMultistepScheduler on the flow path (and the Wan repo's FlowUniPCMultistepScheduler spacing): sigmas and timesteps exact, toy-model trajectories (order 2 at shift 3 / 5 over 10 / 50 steps, order 3) within 3e-7 on CPU and WebGPU |
| **Video writer** | `video/` | ✅ Verified 2026-11-29 | Pure Go: MJPEG AVI (RIFF AVI 1.0, idx1; VLC / ffmpeg / Windows players, not browsers) and animated GIF (median-cut palette, dithered); H.264 MP4 through an ffmpeg pipe when ffmpeg is on PATH (not run locally). PyAV / FFmpeg 9 decodes both: 24 of 24 frames, 16 fps, mean |Δ| 1.3 / 255 (AVI) and 3.4 / 255 (GIF) |
| **FLUX 3 Image Klein** | `models/flux3.go`, `diffusion/flux3.go` | ✅ Tiny-verified 2026-11-11 | Per-mode + joint DiT, flow-map sampler, Qwen3-VL text (stacked layers, padded window), FLUX.2 VAE; transformer within 2.8e-6 (incl. references), text-to-image within 2.6e-6, editing (1 reference padded, several cropped) within 3e-6 (CPU, WebGPU). LoRA (SimpleTuner / PEFT, ai-toolkit / ComfyUI BFL names, kohya; `-lora`, `/lora`): every linear = diffusers' fused LoRA (hand-merged for the top-level BFL names) within 5e-7 rel. (2026-12-01). Real weights not run yet |
| **MiniMax-H3-Image** | `models/minimax_h3*.go`, `diffusion/minimax_h3_image*.go` | Tiny-verified 2026-12-04; tiny pipeline passes on CUDA; real weights not run | The H3 DiT without audio, one output head for each of 6 fixed steps, no guidance, ViT image decoder; text to image and editing with reference images. Tiny pipeline vs diffusers (CPU, WebGPU): latents 5e-7 (F32, BF16 storage, FP8, streamed), VAE 2e-6; names and shapes checked against the release's headers. `light image`: `-image`, `-fp8`, `-stream`, `-min-area`; made at 2048x2048 pixels or more; on CUDA the blocks that do not fit are streamed; shares MiniMax-H3's text encoder. No LoRAs (diffusers has none). MiniMax H3 Community License: not for the EU, UK, South Korea or the US |
| **Krea 2 (Turbo, Raw)** | `models/krea2.go`, `diffusion/krea2.go` | Tiny-verified 2026-12-04; tiny pipeline passes on CUDA; real weights not run | Qwen3-VL-4B states of 12 layers, text fusion, 12.8B single-stream DiT with grouped key / value heads, Qwen-Image VAE; Krea2Pipeline within 2.7e-5 (undistilled, guidance 4.5: 7.2e-5), FP8 2.2e-5, LoRA (PEFT, original names, kohya) 2.6e-5 (CPU, WebGPU); names and shapes checked against Krea-2-Turbo's headers. `light image`: `-fp8`, `-stream`, `-lora`, `-negative` |
| **Ming-Image-0.2-Design** | `models/ming.go`, `zimage.go`, `diffusion/ming_image.go` | Tiny-verified 2026-12-04 (CPU, WebGPU, CUDA); real weights not run | Text to image, RGBA: Bailing MoE V2 prompt states of 3 layers (19 x 256 experts, read from disk as routed unless they fit), 256 learnable tokens through a Qwen2 connector, Z-Image's DiT, 4-channel Qwen-Image VAE, 12 steps. Tiny pipeline vs the release's code: latents within 8e-6 (guidance 2.5: 3e-5), FP8 transformer and FP8 language model 7e-6, all 400 checked sizes equal; names and shapes checked against the release's headers. `light image`: `-fp8`, `-text-encoder`, `-transformer`, `-stream-encoder`, a prompt file (text or JSON). No editing, layers or LoRAs |
| **Z-Image (Turbo)** | `models/zimage.go`, `diffusion/zimage.go` | ✅ Tiny-verified 2026-11-09; real weights (L4) 2026-11-12, RTX 5060 Ti 2026-11-19 (mean pixel Δ 0.026 vs diffusers, 512², 4 steps) | Qwen3 encoder + S3-DiT; ZImagePipeline within 4.6e-5, img2img within 6.9e-5 (CPU, WebGPU). CUDA: 1.95 s per 1024² step on the L4 (§5). LoRA (ai-toolkit, kohya, ComfyUI qkv / out, PEFT; `-lora`, `/lora`): every linear = diffusers' load_lora_weights + fuse within 6e-7 rel. (CPU, WebGPU; 2026-12-01); real tarn59 pixel-art LoRA vs diffusers BF16 (RTX 3090, 1024², 8 steps, same noise): mean pixel Δ 0.018 (0.009 without the LoRA), peak 19.5 GB (2026-12-02) |
| **BiRefNet cut-outs** (`light matte`) | `models/birefnet.go`, `cli/matte.go` | ✅ Network tiny-verified + real weights (inside Idol / TRELLIS / AniGen); command tiny-tested 2026-12-06 | ZhengPeng7/BiRefNet (MIT): transparent PNGs, or `-bg white` / `#rrggbb`, `-crop` margin, `-square`, `-mask`; several images per model load |
| **Idol** (image → 3D Gaussians) | `models/idol*.go`, `models/dinov3.go`, `diffusion/idol*.go`, `splat/` | ✅ Tiny-verified + real weights (L4) 2026-11-15 | speridlabs/idol: RePo-RoPE denoiser, octree + Gaussian decoders, DINOv3 + FLUX.2 VAE conditioning, 3DGS PLY, CPU splat previews; tiny = idol-sdk within 1.4e-5, conditioning within 3.1e-6 (CPU, WebGPU); real 262k-Gaussian objects in `scratch/examples/idol/`. `light idol`. CUDA: fused block kernels (`ops.Idol*`), FP16 GEMMs and FP16 flash attention, batched CFG: ~60 s per object on the L4 (was 153 s; upstream 55 s); real weights vs idol-sdk F32 within its own FP16 error (`TestIdol*RealMatchesSDK`, gpu_batch `idolcheck`). BiRefNet background removal (Swin-L + ASPP-deformable decoder): tiny within 5.4e-7 (CPU, WebGPU), real 1024² map within 5.6e-5 of idol-sdk, so photos work (CPU BiRefNet slow: 23–155 s per 1024² forward) |
| **TripoSplat** (VAST-AI/TripoSplat, image → 3D Gaussians) | `models/triposplat.go`, `diffusion/triposplat.go`, `splat/triposplat.go` | ✅ Tiny-verified + real weights (L4) 2026-11-30 | Idol's networks (same upstream classes, different weights) on TripoSplat's files: FP16 flow model without pos_pe (scrambled Sobol, seed 123, rebuilt exactly), `octree.` / `gs.` decoder file, BF16 DINOv3 ViT-H+, FLUX.2 VAE encoder (BN eps 1e-5), BiRefNet; diffusers-style guidance 3, 20 steps, 32k–262k Gaussians; save_ply / .splat export. Tiny = upstream within 2.6e-6 (sample 1.2e-5, Gaussians 2.5e-7), CPU / WebGPU; real weights vs upstream F32 on the L4 inside upstream's own FP16 error (forward 8.8e-4 vs 2.6e-3, 20-step sample 2.5e-3 vs 5.7e-3, decoder 1.5e-3 vs 2.2e-3; DINOv3 tokens 4.7e-4 vs BF16's 1.2e-2), save_ply rows to 6e-6. `light triposplat` |
| **TRELLIS-image-large** (image → 3D Gaussians / mesh) | `models/trellis*.go`, `models/dinov2.go`, `diffusion/trellis.go`, `light trellis` | ✅ Tiny-verified + real weights (L4) 2026-11-16 | Stage 1: DINOv2-L/14-reg, sparse-structure flow DiT, interval-CFG Euler sampler, Conv3d decoder → occupied 64³ voxels. Stage 2: sparse SLat flow (submanifold 3³ convs as gather-GEMMs, sparse down/upsampling, full attention over voxels), swin-window Gaussian decoder (32 per voxel), 3DGS PLY + CPU turntable. Tiny = TRELLIS's own modules (sparse backends as documented stand-ins) within 1.5e-5, CPU / WebGPU. Real weights vs TRELLIS on the L4: voxels IoU 1.0 from the reference latent (0.997 end to end), SLat within 3.3e-6, Gaussians within 1e-5 (rotation 1.5e-4), PLY within 1.1e-5; example in `scratch/examples/trellis/`. Images without alpha are cut out by BiRefNet (TRELLIS uses rembg's u2net). Mesh decoder (SparseSubdivide to 256³, FlexiCubes on the CPU; `light trellis -mesh out.obj`): tiny mesh identical to TRELLIS; real weights vs TRELLIS with real spconv (RTX 3090, 2026-12-02, after a 1³ skip-conv fix): decoder outputs within 8.6e-6 relative, the same 233,738 vertices / 467,444 faces. Not yet: radiance-field decoder |
| **AniGen** (image → rigged 3D asset) | `models/anigen_*.go`, `models/dsine.go`, `mesh/skin.go`, `diffusion/anigen.go`, `light anigen` | ✅ Tiny-verified + real weights (RTX 3090) 2026-12-02 | VAST-AI/AniGen (MIT; a TRELLIS-image-large finetune; the non-commercial cuBVH is training-only): AniGenSparseStructureFlowModel (TRELLIS SS DiT + skeleton DiT, duet / epic linear adapters or solo cross-attention to the shape stream), its CFG Euler sampler over both latents, the two-branch SS decoder; reads the release's .pt state dicts (keys / dtypes checked by range request). Tiny vs AniGen's modules ≤ 1.7e-5 at values to 7 (CPU, WebGPU). DSINE normal estimator (`models/dsine.go`, tf_efficientnet_b5_ap + ConvGRU refinement) tiny ≤ 1.4e-5 (CPU, WebGPU). Elastic SLat flow (`models/anigen_slat.go`: shape / vertex-skin / skeleton sparse branches, geo→skin adapters, skin↔skeleton cross attention, joint-count conditioning, CFG sampler, de-normalisation) tiny ≤ 2.7e-5 (CPU, WebGPU). SLat decoder (`models/anigen_dec.go`: three swin torsos, FlexiCubes mesh with colour + per-vertex skin features, skeleton votes, mean-shift joint grouping, tree skin-weight transformer) tiny ≤ 5.3e-6, mesh / grouping exact (CPU, WebGPU). Rig post-processing (parent repair, hop filter, mesh smoothing) + skinned GLB (joints, inverseBindMatrices, JOINTS_0 / WEIGHTS_0) identical to AniGen's export; AniGen's preprocess_image (DSINE + crop) within Lanczos rounding; `light anigen` (GLB + input / normal PNGs). Decimation + hole filling (2026-12-01, `mesh.Decimate` / `FillHoles` / `TransferAttributes`, `light anigen -simplify 0.95 -no-fill-holes`): quadric edge collapse with link-condition / flip checks and boundary planes (closed meshes stay watertight at 50-2 % of faces, face counts within 2 of the target, 81 920 → 4 096 faces in 0.27 s, deterministic), small boundary loops ear-clipped, skin weights and colours re-sampled by AniGen's closest-point barycentric transfer (rows still sum to 1; GLB valid). Not ported: the invisible-face min cut (1000 rasterized views), meshfix's refinement, UV unwrap + texture bake (vertex colours kept). Real run (RTX 3090, 2026-12-02; AniGen's camel_rgba.png, defaults): 32-joint skinned GLB, 8531 vertices, generation 131 s, peak 14.4 GB; vs AniGen's code with real spconv on the same noise (after a 1³ skip-conv fix): same 33 joints and parents, mean top skin weight 0.679 both |

### 1.4 Vision (classification and detection)

| Model | File | Status | Notes |
|-------|------|--------|-------|
| **DINOv3 ViT** | `models/dinov3.go` | ✅ Tiny-verified 2026-11-15 | Register tokens, 2-D rotate-half RoPE, LayerScale, gated / plain MLP; within 5.5e-6 of transformers (CPU, WebGPU); Idol's image encoder |
| **CLIP / SigLIP** (vision + text towers, zero-shot classification) | `models/clip_vision.go`, `zero_shot.go`, `vision_image.go` | ✅ Verified 2026-11-30 (clip-vit-base-patch32, siglip-base-patch16-224) | CLIPModel / CLIPVisionModel(WithProjection) / SiglipModel / SiglipVisionModel, interpolated positions, hidden_states (IP-Adapter), HF processors in Go (bit-equal pixels); tiny within 2.7e-6 (CPU, WebGPU); real vs transformers F32: embeds ≤ 7.6e-7 relative, logits ≤ 1.9e-5, pipeline probs ≤ 1.3e-6, token ids equal. `light classify` |
| **SegFormer** (SegformerForSemanticSegmentation; mattmdjaga/segformer_b2_clothes) | `models/segformer.go` | ✅ Tiny-verified 2026-12-06 | MiT encoder (overlapping patch embeddings, reduced-key attention, Mix-FFN) + all-MLP head, eval BatchNorm folded; the Hub checkpoints' tensor names. Tiny (2 stages, sr 4 and 1, 18 labels) vs transformers 5.21: pixels exact, logits 3.3e-7, labels after upsampling identical (CPU, WebGPU). Real weights not run yet. The clothes model's licence (NVIDIA SegFormer) is research only |
| **Virtual try-on** (`light tryon`) | `cli/tryon.go` | ✅ Tiny-verified 2026-12-06 | The person's clothes parsed (SegFormer, or `-mask`), widened and greyed out, then FLUX.2 klein 4B + xocialize/tryon-FLUX.2-klein-4B-lora (Apache 2.0) from [person, top, bottom]; one garment fills both slots, or with `-part top` / `bottom` replaces only that part (the person's other clothes cropped as the other reference); with `-part top`, `-length` hip / thigh / knee (auto: from the product photo's height against its body width) greys the bottoms down that far, so a kurta can reach the knee. Tiny: masking and the hand-off to the klein edit. Real klein 4B on an L4, 1024 px, about 2.5 min each: dresses and a saree keep their print and drape; a single top without `-part` also redrew the trousers, hence `-part` |
| **CatVTON** (`light tryon -model catvton`) | `models/catvton.go`, `cli/tryon.go` | ✅ Tiny-verified 2026-12-06 | zhengchong/CatVTON (CC BY-NC-SA 4.0, research only): SD 1.5 inpainting UNet, person and garment stacked along the height, cross-attention replaced by CatVTON's skip (the block still adds norm2(x)), its attn1 weights (mix / vitonhd / dresscode), CFG on the garment, DDIM eta 1; Light's clothes parser makes the mask. Tiny vs the pipeline's loop (diffusers): first guided eps 1.2e-5, image 2.8e-6 (CPU, WebGPU); real run not done |
| **OmniTry** (`light tryon -model omnitry`) | `models/flux_pair.go`, `diffusion/omnitry.go` | ✅ Tiny-verified 2026-12-06 | Kunbyte/OmniTry on FLUX.1 Fill dev, no mask: person and garment rows each with their own LoRA, the garment's positions shifted beside the person, the person attending to the garment's image tokens; 15 classes (clothes and accessories). Tiny vs OmniTry's own code: velocities 3.5e-6, image 4.6e-6, CPU and WebGPU. Non-commercial (FLUX.1 dev licence). Real run pending |
| **Depth-Anything V2** | `models/depth_anything.go`, `dinov2.go` | ✅ Verified 2026-11-30 (V2-Small) | DINOv2 stages + DPT neck / head, relative and metric; tiny within 1.4e-5 (CPU, WebGPU); real 686x518 depth within 3.4e-5 relative of transformers F32 (pixels bit-equal). `light depth` |
| **SAM** (Segment Anything) | `models/sam.go` | ✅ Verified 2026-11-30 (sam-vit-base) | Windowed + global ViT with decomposed rel-pos, point / box prompts, two-way mask decoder, IoU head, post-processing; tiny within 3.8e-6 (CPU, WebGPU); real: embeddings 3.3e-6 relative, IoU ≤ 6.4e-6, masks identical (2 of 921,600 pixels on one box case). Mask prompts not supported. `light segment` |
| LeNet-5 | `models/lenet.go` | Training | MNIST 98.20% test acc in `examples/22_train_mnist` |
| AlexNet | `models/alexnet.go` | Training | 5.4M params; 100% eval on `examples/21_train_alexnet` |
| VGG (11/13/16/19) | `models/vgg.go` | Done — inference + GPU | 138.36M params (VGG-16) on RTX 5060 Ti, 166ms forward; `examples/28_vgg16` |
| **ResNet (CIFAR variants 20/32/44/56)** | `models/resnet.go` | Training | `examples/23_train_resnet_cifar10` — ResNet-20 → 82.84% on CIFAR-10 (no augmentation) |
| **ResNet9 (DAWNBench / fastai)** | `models/resnet9.go` | Training | 6.57M params; `examples/34_resnet9_cifar10` — ResNet9 + RandomCrop(pad=4) + RandomHorizontalFlip + per-channel normalize + AdamW + CosineLR. Targets 90+% test accuracy in 8 epochs |
| **ResNet (18/34/50/101/152)** | `models/resnet_imagenet.go` | Done — pretrained + train/infer split | torchvision-compatible (BasicBlock + Bottleneck); ResNet-50 = 25.56M params, 150ms; `examples/26_resnet50/{train,infer}` for from-scratch CIFAR-10, `examples/32_resnet_pretrained` for HF `microsoft/resnet-50` weights |
| **MobileNetV2** | `models/mobilenetv2.go` | Done — pretrained + train/infer split | 3.50M params (×1.0); inverted residuals + ReLU6; `examples/27_mobilenetv2/{train,infer}` for from-scratch CIFAR-10, `examples/33_mobilenet_pretrained` for HF `google/mobilenet_v2_1.0_224` weights |
| **ViT-B/16, ViT-L/16, ViT-H/14** | `models/vit.go` | Done — pretrained | ViT-B/16 = 86.57M params, 152ms; patch embed via Conv2d; CLS token + learned position; `examples/29_vit_b16`, `examples/31_vit_pretrained` (HF `google/vit-base-patch16-224`) |
| **YOLOv5 (n/s/m/l/x)** | `models/yolov5.go` | Done — inference + GPU | YOLOv5n = 1.87M params, 141ms forward at 640×640; CSPDarknet + PANet + Detect; `examples/30_yolov5n` |

Not-yet-ported torchvision / detection / segmentation / video architectures
are listed in ROADMAP.md.

---

## 2. Features

### Core types

- [x] `dtype.DType` enum + `Size()` / `IsFloat()` / `IsInt()` / `IsSigned()` / `IsQuantized()` / `BlockElems()` / `BlockBytes()` / `ByteSize()` / `String()` / `Valid()`
- [x] `dtype.Numeric` constraint and `dtype.Of[T]()`
- [x] `dtype.Half` / `dtype.BFloat16` software conversion (round-trip, subnormals, NaN/Inf; CPU BF16 rounds to nearest even, bit-identical to CUDA and torch since 2026-10-29)
- [x] `dtype.F8E4M3` + `dtype.Float8` conversion (fn encoding: RNE, saturate to ±448, NaN 0x7F; every code round-trips) — 2026-10-28
- [x] `shape.Shape` (immutable, negative indexing)
- [x] `shape.Strides` + contiguity check + `Permute` + `ContigWithDim0Broadcast`
- [x] `shape.Broadcast` / `BroadcastN` / `BroadcastStrides`
- [x] `device.Device` interface: `device.CPU()`, `device.CUDA(ordinal)`, `device.WebGPU()` (wgpu-native loaded at run time, no cgo), `device.Auto()` (CUDA → WebGPU → CPU), `IsCPU` / `IsCUDA` / `IsWebGPU`, `MustCUDA`, `CUDAAvailable`, `CUDAMemInfo`
- [x] `storage.Storage` CPU + `runtime.AddCleanup` via `storage.Track[T]`
- [x] `storage.Storage` CUDA (`cudaMalloc`/`cudaFree`, `cudaMemset` zero-init, refcount-driven cleanup, caching allocator)
- [x] `storage.Storage` WebGPU (`storage.NewWebGPU`, wgpu buffers; the adapter's own buffer / binding limits requested at device init; live-byte accounting `wgpudev.AllocatedBytes`)
- [x] `tensor.Tensor` constructors: `Zeros`, `Ones`, `Full[T]`, `New[T]`, `Arange`, `Rand`, `RandN`
- [x] Views: `Reshape` (with -1 infer), `Permute`, `Transpose`, `Contiguous`, `Narrow`, `Slice`, `Expand`, `AsStrided`
- [x] `tensor.To(dev)` across all three device kinds; per-kind `Contiguous` / `Copy` hooks (`tensor.RegisterContig`, `tensor.RegisterCopy`)
- [x] View sharing via atomic refcount (`storage.Track` / `Release`)
- [x] `tensor.ToSlice[T]` / `MustSlice[T]` / `ToHalfSlice` / `ToBF16Slice`
- [x] Autograd fields on `Tensor` (`requiresGrad`, `grad`, `gradFn`, `outputNr`, `version`)

### Linear algebra

- [x] MatMul 2-D (CPU F32/F64/F16/BF16/I32/I64; CUDA cuBLAS Sgemm/Dgemm + `GemmEx` for F16/BF16 with the transposed-weight fast path and plain layout; auto-contiguifies strided operands) — F16/BF16 CUDA 2026-10-28
- [x] CPU F32 matmul: AVX2/FMA Go-assembly `Dot` / `Axpy` and a 4 × 3 register-tiled `simd.MatTB` (112 GFLOP/s on one core), parallel over output columns (`internal/parallel`), pure-Go fallback off amd64 — 2026-11-08
- [x] CPU vector transcendentals: AVX2 polynomial `simd.Exp` / `ExpSum` / `Sigmoid` / `SiLU` / `Erf` / `GELUErf` / `GELUTanh` (1–5 ulp, 13–30× scalar `math` per core) in F32 exp / sigmoid / silu / gelu / gelu_erf / erf, softmax, log-softmax, decode attention and the causal-conv SiLU; float64 fallback off AVX2 — 2026-11-29
- [x] Batched MatMul (CPU F32/F64/F16/BF16, parallel over batches; CUDA `cublasGemmStridedBatched(Ex)` F32/F16/BF16)
- [x] Mixed-precision MatMul (`matmul_mixed`: F32×{BF16,F16}→F32, BF16×BF16→BF16, F16×F16→F16; F32 accumulate via `cublasGemmEx`; CPU reference kernel)
- [x] **MoE grouped GEMM** (`ops.MoEGemm`, Candle `moe_gemm` contract: stacked (E, N, K) expert weights, expert-sorted (token, slot) pairs, optional routing weights, per-token or per-pair input rows; CUDA tiled kernel over all experts in one launch, CPU reference; F32/BF16/F16) + `ops.MoERoute` (top-k, `norm_topk_prob`, expert sort on device) + `ops.MoERouteFromIDs` (explicit selections, custom routers) + `ops.MoECombine` + `nn.SparseMoE` (router → gate/up grouped GEMM → act ⊙ up → down grouped GEMM, routing-weighted sum; optional `Router` hook and `RouterF32`) — 2026-10-28, matches the per-expert index_select/index_add loop to 1e-5
- [x] **Quantized MoE grouped GEMM** (`ops.MoEGemmQ`: F32 activations × GGUF Q4_0/Q5_0/Q8_0/Q4_K/Q5_K/Q6_K expert stacks (E, N, K), fused dequant CUDA kernels in `moe_gguf.cu`, dequant + MoEGemm reference elsewhere; `nn.SparseMoE` runs quantized experts; GGUF `qwen3moe` loader fuses `ffn_gate_exps`/`ffn_up_exps` at the byte level) + `quant.Quantize` encoders for Q4_0/Q5_0/Q8_0 — 2026-10-28
- [x] **4-bit MoE experts** (`ops.MoEInt4`: only the experts the routing uses are dequantized into compact stacks in the shared weight scratch, then the grouped MoEGemm) — 2026-11-08
- [x] **FP8 MatMul** (`ops.MatMulF8`: E4M3 × E4M3 with per-tensor scales → F32/BF16/F16; CUDA via cuBLASLt TN GEMM on tensor cores, K % 16 == 0, skipped with an explanation below compute capability 8.9; CPU reference; `ops.QuantizeF8` amax/448 quantiser; `nn.Linear` runs F8 weights with `WScale`) — 2026-10-28
- [x] **FP8 block-scaled weights** (`ops.DequantizeF8Block`, `ops.MatMulF8Block`; fused CUDA `fp8_block_gemv` for M ≤ 8 and one-pass `fp8_block_dequant` for prefill, decoding E4M3 without FP8 hardware (sm_80); `nn.Linear.WBlockScale`; weights stay 1 byte / param, expansion into a reused scratch buffer) — 2026-11-07
- [x] **FP8 weights widened inside the matmul** (`ops.MatMulF8W` / `MatMulF8PerTensor`: CPU `matmul_w8` (F16C row decode, ≈ BF16 W16 speed, 9-12x the dequantize + GEMM path at M = 1), WebGPU `gemv8` / `matmul8`, CUDA fused GEMV or reused scratch; `nn.Linear` weight-only FP8 no longer casts the whole weight per call; routed FP8 experts via `ops.MoEF8`, DeepSeek-V4.1 engram rows via the same row decoder) — 2026-11-29
- [x] Int8 weight MatMul (`ops.MatMulInt8`, per-column scales; CPU + CUDA F32 activations)
- [x] Einsum (`ops.Einsum`, general CPU; CUDA F32 fully on-device: diagonals via `tensor.AsStrided`, N-ary pairwise contraction, batched matmul; F64 on CUDA falls back to host)

### Shape / layout ops

- [x] Cast (all dtype pairs on CPU; CUDA every dtype ↔ F32 kernel, other pairs hop through F32; WebGPU F32/U32/I32/I64 and F32 ↔ BF16 / F16 with round-to-nearest-even)
- [x] Concat / Stack (all dtypes, all three devices)
- [x] Split / Chunk (`ops/split.go`)
- [x] IndexSelect, Gather, ScatterAdd, Scatter (set), IndexAdd, SliceScatter, SliceAssign (CPU + CUDA; gather/scatter/scatter_add/index_add at F32/F64/I32/I64/BF16/F16, CUDA accumulations atomic) — index ops widened 2026-10-28
- [x] Pad, Flip, Roll (CPU + CUDA F32)
- [x] Cumsum / Cumprod (CPU + CUDA F32)
- [x] Tril / Triu, mask ops, Where (CPU + CUDA)
- [x] Sort / TopK (CPU all; CUDA bitonic kernels F32/F64/I32/I64, bit-identical tie order; TopK = sort + narrow on CUDA)
- [x] Linspace / Meshgrid / Eye (`tensor/constructors.go`)
- [x] Unfold, PixelShuffle / PixelUnshuffle, ReplicationPad2d (device-agnostic compositions)

### Normalization & activations

- [x] Softmax / LogSoftmax (fused, block reduction; CUDA F32/F64 + BF16 softmax; CPU BF16 via F32)
- [x] LayerNorm, RMSNorm (fused; CUDA F32 + BF16; CPU BF16 via F32 with one rounding)
- [x] GroupNorm (CUDA F32 + BF16; CPU F32/F64) — SD 1.5
- [x] InstanceNorm2d (`ops.InstanceNorm`, `nn.InstanceNorm2d`)
- [x] BatchNorm2d train (native CUDA stats + apply + backward) and eval (composed)
- [x] Dropout (train-mode inverted, CPU + CUDA)
- [x] GELU tanh-approx (WebGPU clamps the tanh argument to ±15: Intel's D3D12 `tanh` returns NaN for large inputs) + exact-erf `ops.GeluErf` (BERT, Falcon; CUDA F32/F64/BF16/F16), GeGLU fused (CUDA), ReLU6 (composed), Softplus (torch threshold 20; CUDA F32)
- [x] Candle-parity op batch (2026-10-28, CPU + CUDA kernels with parity tests): `Sign`, `Erf`, `Recip`, `Sqr`, `Mish`, `HardSwish`, `HardSigmoid`, `Clamp`, `ELU`, `LeakyReLU`, `PowScalar`, `Affine`, `RoundTo`, `Maximum`/`Minimum` (broadcast), compare/where on F64/I32/I64/U8/BF16 CUDA, `RoPEInterleaved` (GPT-J), `RoPETHD`, `Unfold`, `PixelShuffle`/`PixelUnshuffle`, `ReplicationPad2d`, `ConvTranspose1d/2d` (stride/padding/output_padding/dilation/groups), `UpsampleBilinear2d`

### Convolution & pooling

- [x] Conv1d (CPU + CUDA F32 forward; no backward), causal depthwise Conv1d with carried state (`ops.CausalConv1dDepthwise`, CPU + CUDA F32)
- [x] Conv2d (cuDNN on CUDA incl. BF16; forward + backward; grouped / depthwise)
- [x] Modulated deformable Conv2d (`ops.DeformConv2d`, torchvision's deform_conv2d; host gather + GEMM; within 2.9e-6) — 2026-11-15
- [x] Conv3d (CPU, WebGPU, CUDA cuDNN forward)
- [x] ConvTranspose1d / 2d (`ops.ConvTranspose2d`, `nn.ConvTranspose2d`; CUDA `conv_transpose.cu`, 2026-10-28; matches `F.conv_transpose2d`)
- [x] MaxPool2d / AvgPool2d (forward + backward, CPU + CUDA F32)
- [x] AdaptiveAvgPool2d (composed on CPU/CUDA; native WebGPU)
- [x] UpsampleNearest (forward; CUDA F32 + BF16), UpsampleBilinear2d (align_corners both ways, up and down)

### Attention & sequence mixers

- [x] RoPE (`ops.RoPE`, rotate-half / HF convention, pinned by `TestRoPEMatchesHFRotateHalf`), interleaved GPT-J pairing (`ops.RoPEInterleaved`), frequency scaling (`ops.RoPEWithInvFreq`, `models.RopeScaling`: `llama3`, `longrope` with attention factor, `yarn` with mscale, linear), partial rotary, per-layer-type RoPE; CUDA F32 + BF16; WebGPU F32
- [x] SDPA (`nn.SDPA`) with causal, sliding-window and ALiBi masks
- [x] FlashAttention (`ops.FlashAttention`; CPU online softmax; CUDA tiled D∈{32,64,128} + generic ≤256). 16× faster than SDPA at S=1024
- [x] SelfAttention / MultiHeadAttention / CrossAttention (autograd-aware, batched)
- [x] GroupedQueryAttention (in `models.Llama`), KVCache (prefill + decode, `Truncate` for speculative decoding, per-layer linear-attention state)
- [x] Sliding-window attention inside `models.Llama` (`LlamaConfig.SlidingWindow` + per-layer `SlidingLayers`, rotating KV cache; matches transformers `use_sliding_window` on Qwen2-0.5B to 5e-3; HF `sliding_window`/`layer_types`/`max_window_layers` and GGUF `attention.sliding_window` parsed); NoPE layers (Muse Glimmer)
- [x] Ring KV cache + split-K single-query decode attention (`ops.KVRingWrite`, `ops.AttnDecode`; CPU + CUDA F32) — 2026-11-08
- [x] Multi-head latent attention (DeepSeek MLA, latent-only KV cache) — 2026-11-08
- [x] Gated delta rule (`ops.GatedDeltaRule`: recurrent + chunked forms, carried state, in-kernel q/k L2 norm; CPU, CUDA recurrent + chunked prefill kernel) — 2026-11-06 / 11-07
- [x] Lightning attention (MiniMax, chunked block algorithm from existing ops) — 2026-11-08
- [x] TransformerBlock (pre-norm)
- [x] BF16 inference path (weights, activations, KV cache, scores, LM head; norms stay F32; BF16 Linear + bias rounds once)
- [x] Speculative decoding (`models.SpecGreedy` with an MTP draft head; output equals greedy) — 2026-11-08
- [x] Qwen3.5 / 3.8 MTP head and speculative decoding (`models.Qwen35.Speculate`; `-spec off|auto|1|2|3` on `run` and `serve`, `/set spec`, `light bench -spec`), off by default; head = reference on tiny checkpoints, F32 output equals plain decoding on Qwen3.5-0.8B (CPU); CUDA not run yet — 2026-12-04
- [x] Block-diffusion decoding (`Llama.ForwardDiffusion`, `GenerateDiffusion`)
- [x] MoE expert streaming (`nn.ExpertStream`, `LIGHT_EXPERT_SLOTS`): only N experts per layer resident, read from the mmapped checkpoint on demand (LRU), token-chunked prefill, next-layer router prediction + background prefetch; Qwen2 / Qwen3-MoE loaders; GLM-5.3, DeepSeek-V4.1, Kimi K3.1 through `nn.ExpertCache` (per-expert weights, same knob; tiny streamed = resident bitwise, 2026-11-16). 4-bit MLX experts stream into packed 4-bit slots (`NewExpertStreamQ4`, ops.MoEInt4), mispredicted prefetches dropped — 2026-11-16. Qwen3-30B-A3B (61 GB BF16) on a 50 GB Colab CPU with 16 of 128 experts per layer resident: coherent greedy text, 90 % of prefetched experts used, 13.3 s/token (disk-bound) — 2026-11-15
- [x] Energy-based decoding (Energraft: candidate refinement through autograd with frozen linears) — 2026-11-15
- [x] BF16 tensor-core flash attention (`ops.FlashAttentionBF16`, CUDA mma.sync, head dim 128, (B, S, H, D) in place; 35 TFLOPS on the L4) — 2026-11-13
- [x] Kimi delta attention (`ops.KimiDeltaRule`, per-channel decay; host) — 2026-11-15
- [x] SDPA query chunking above 256 MB of scores (bit-identical; long-sequence attention on WebGPU / CPU) — 2026-11-15
- [x] `audio`: WAV decoder / 16-bit writer, resampler, `audio.LogMel` (Whisper), `audio.LogMelFrames` (any length) + `audio.MelFilterBank` (slaney, matches transformers' `mel_filter_bank`)
- [x] `models.CausalLM` interface; `Llama.Embed` + `Llama.ForwardEmbeds` for multimodal front ends

### Autograd

- [x] `Function` / `Context` / `FunctionNode` (PyTorch-style dynamic DAG), reverse-mode `Backward`, `GradCheck`
- [x] Functions: Add, Sub, Mul, Div, Neg, MatMul (batched), ReLU, ReLU6, Sigmoid, Tanh, SiLU, GELU, Sum, Mean, AxisSum, AxisMean, Reshape, Transpose, Permute, Contiguous, IndexSelect, LayerNorm, RMSNorm, Softmax, LogSoftmax, CrossEntropyLoss, Conv2d, Conv2dGrouped, MaxPool2d, AvgPool2d, AdaptiveAvgPool2d, BatchNorm2d, Dropout
- [x] Also differentiable: `Exp`, `Log`, `Abs`, `Sqr`, `ELU`, `LeakyReLU`, `Mish`, `HardSwish`, `HardSigmoid`, `Clamp`, `Maximum`, `Minimum` (grad to the winner), `PReLU`, `Narrow`, `Concat`; losses `MSELoss`, `NLLLoss`, `BCEWithLogitsLoss`, `HuberLoss` (all grad-checked)
- [x] `nn.LayerNorm` / `nn.RMSNorm` route through autograd only when a gradient is wanted (fixed 2026-10-27; had silently broken training through norms)

### NN modules

- [x] `nn.Module`, `nn.Sequential`, `nn.Linear` (+ `Tied`, `Uninit`, `WithDType`, placeholders; F32/F64/BF16/F16/F8E4M3 (per-tensor or block-scaled)/GGUF/int4 weights), `nn.Embedding` (incl. quantized tables, `NewEmbeddingFromWeight`)
- [x] `nn.ReLU` / `SiLU` / `Sigmoid` / `Tanh`, ELU, LeakyReLU, Mish, HardSwish, HardSigmoid, GELU, ReLU6, PReLU, SwiGLU modules (all with gradients)
- [x] `nn.LayerNorm`, `nn.RMSNorm`, `nn.GroupNorm`, `nn.InstanceNorm2d`, `nn.BatchNorm2d`, `nn.Dropout`
- [x] `nn.Conv2d` / `GroupedConv2d` / `DepthwiseConv2d` / `ConvTranspose2d` / `MaxPool2d` / `AvgPool2d` / `AdaptiveAvgPool2d` / `Flatten`
- [x] `nn.SelfAttention`, `nn.MultiHeadAttention`, `nn.CrossAttention`, `nn.SDPA`, `nn.TransformerBlock`
- [x] `nn.LSTM` / `nn.GRU` (torch layout, match torch to 1e-5 on CPU + CUDA, trainable)
- [x] `nn.SparseMoE` (dense, GGUF-quantized and 4-bit experts; lazy construction for GGUF loads)
- [x] `nn.VarMap` (Candle VarMap): named tensor set, `Save` to safetensors/npz, `Load` in place from safetensors/npz/pth with shape checks, `Prefixed` views; `nn.ReadCheckpoint` dispatches on extension — 2026-10-29

### Loaders

- [x] safetensors single-file + **sharded** (`model.safetensors.index.json`; reads HF Python cache layout `refs/<rev>` + `snapshots/<sha>/`), read + write, direct-to-device, `F8_E4M3`
- [x] GGUF (read + minimal write; all 12 GGML dtypes); llama / qwen2 / qwen3 / mistral / qwen3moe via `LoadLlamaGGUF`, `qwen35`, `muse-glimmer`, Moshi; `LoadChatModelGGUF` dispatch on `general.architecture`
- [x] NumPy `.npy` / `.npz` read + write (`light/npy`: all NumPy numeric dtypes, Fortran order, stored or deflated members, lazy `Npz.Get`) — 2026-10-29
- [x] PyTorch `.pth` / `.pt` / `.bin` (`light/pth`: pickle VM for protocols 2–5, `_rebuild_tensor_v2` / `_rebuild_parameter` / `_rebuild_from_type_v2`, strided and offset views gathered contiguous, state dicts, checkpoint dicts by key, pickled `nn.Module` trees flattened to dotted names) — 2026-10-29
- [x] GPTQ (gptq / gptq_v2, ordered groups and act-order `desc_act`) and AWQ (GEMM) 4-bit checkpoints, converted once at load to Light's `quant.Int4` layout; all-zero exporter biases dropped — 2026-11-08
- [x] Fine-grained FP8 checkpoints (`quantization_config.quant_method: fp8`, 128 × 128 `weight_scale_inv`) — 2026-11-07
- [x] HF Hub downloader (`hub.Download`, `hub.DownloadModelSafetensors`, `hub.ListFiles`, `DownloadWithProgress` / `DownloadTo`; `.part` resume with Range; local checkpoint directories; `HF_TOKEN` / `HF_ENDPOINT`)
- [x] MNIST, CIFAR-10 (`light/data`) + augmentation (`RandomCropPad`, `RandomHorizontalFlip`, `NormalizeCIFAR10`)

### Tokenizers

- [x] BPE byte-level (GPT-2 / Llama-3 / Qwen), special tokens from `added_tokens` (+ `lstrip` / `rstrip`); `Split` pre-tokenizers with `Removed` + `invert` (GPT-4o / Phi-4)
- [x] BPE SentencePiece-style (Llama-2 / Mistral / Phi-3: Prepend `▁` normalizer, rune-level merges, `<0xNN>` byte fallback) — auto-detected from `tokenizer.json`; ids identical to HF on Phi-3.5
- [x] CLIP tokenizer (SD 1.5)
- [x] WordPiece + BERT normalizer + `[CLS]`/`[SEP]` post-processor (exact match vs HF on bge-small)
- [x] Unigram / SentencePiece (Viterbi, byte fallback); raw SentencePiece `.model` protobuf (`tokenizer.LoadSentencePieceModel`, verified vs the sentencepiece package)
- [x] `tokenizer.Load` / `tokenizer.Parse` dispatch on `tokenizer.json` model type
- [x] **GGUF-metadata tokenizer** (`tokenizer.LoadGGUF` / `FromGGUFMeta`): `llama` (SentencePiece: score-ranked merges, `▁` prefix, byte fallback) and `gpt2` (byte-level BPE with llama.cpp's per-family pre-tokenizer regex chains for `tokenizer.ggml.pre` = default / llama-bpe / qwen2 / qwen35 / llama4 / gpt-2 / deepseek-llm / deepseek-coder / falcon / starcoder-family / chatglm / poro …, `ignore_merges`), control + user-defined tokens as specials, BOS/EOS/EOT/add_bos; identical ids to llama.cpp on all 46 cases of its 10 vocab fixtures — 2026-10-29
- [x] `models.BOSTokenID` from `tokenizer.json` post_processor; `models.EOSTokenIDs` from generation_config / config
- [x] **Chat templates (Jinja2 subset)**: pure-Go Jinja engine (`internal/jinja`: whitespace control incl. trim_blocks/lstrip_blocks, if/for/set/namespace/macro/filter/with, loop.*, break/continue, Python-semantics values, str/dict/list methods, builtin filters/tests, transformers' `tojson`) + `chattemplate` (HF `chat_template.jinja` / `tokenizer_config.json` / GGUF `tokenizer.chat_template`, `raise_exception`, `strftime_now`, special tokens). The engine renders prompts with the model's own template and falls back to the hand-ported family template. Byte-identical to transformers 5.21 `apply_chat_template` on 242 renders of 11 templates (Qwen2.5, Qwen3, Llama-3.2, Phi-3.5, Phi-4-mini, Gemma 2/3, Mistral v0.3, SmolLM2/3, DeepSeek-R1-Distill) and to jinja2 3.1.6 on 98 engine cases (`scripts/verify/ref_chat_templates.py`, `ref_jinja_cases.py`) — 2026-11-06

### Quantization

- [x] Dequant Q4_0 / Q4_1 / Q5_0 / Q5_1 / Q8_0 / Q8_1 / Q2_K–Q8_K (CPU + CUDA parity; WebGPU Q4_0 / Q5_0 / Q8_0 / Q4_K / Q6_K)
- [x] Quantize Q4_0 / Q5_0 / Q8_0 (`quant.Quantize`, ggml reference rounding; round-trip tested) — 2026-10-28
- [x] Int8 per-column weight quant (`quant.QuantizeInt8PerColumn`) + int8 × F32 matmul
- [x] Block-scaled FP8 for any loader using the shared helper (ragged edge blocks and non-FP8 devices widened on the host), FP4 / MXFP4 experts with E8M0 scales widened at load (DeepSeek-V4.1, Kimi K3.1), GPTQ / AWQ for Gemma 4 — 2026-11-15
- [x] **INT8 W8A8 GEMM** (`ops.MatMulW8A8`, 2026-11-09): activations quantised per row to int8 on the device, int8 × int8 → int32 through `cublasGemmEx(CUBLAS_COMPUTE_32I)` (tensor-core IMMA), row × column scale epilogue; Go reference on other devices (bit-exact int32 path); 88–93 TOPS at M ≥ 512 vs 41–44 TFLOPS for BF16 cuBLAS on the RTX 5060 Ti
- [x] **GGUF quantized inference**: `ops.MatMulQ` (fused dequant-matmul CUDA kernels for Q4_0 / Q5_0 / Q8_0 / Q4_K / Q5_K / Q6_K; dequant+matmul fallback for the rest), `nn.Linear` accepts quantized weights, `models.LoadLlamaGGUF` (Q/K un-permute for llama arch, `rope_freqs` factors). Qwen2-0.5B Q8_0 / Q4_K_M and Llama-3.2-1B Q4_K_M match transformers greedy; logits within quant noise
- [x] **Quantized CPU kernels** (2026-11-08): GGUF `matmul_q` for Q4_0 / Q5_0 / Q8_0 / Q4_K / Q6_K and GPTQ / AWQ `int4_gemv` keep weights quantized; AVX2 row decoders (`kernels/cpu/qdecode_amd64.s`, bit-identical to the Go decoders, 5–9× faster per row) feed 48-row tiles into `simd.MatTB`; GGUF tied heads stay quantized (`MatMulQFusedOn`)
- [x] Quantized embedding lookup: `IndexSelect` on every GGUF block format and the narrow fixed-width dtypes (byte-row gather, CPU + CUDA + WebGPU); `nn.Embedding` with a quantized table dequantizes only the gathered rows; `LoadLlamaGGUF` keeps `token_embd` quantized (tied head via `ops.MatMulQFused`) — 2026-10-29
- [x] Tokenizer from GGUF metadata (`tokenizer.LoadGGUF`, 2026-10-29)
- [x] **MLX affine quantization + LoRA** (`quant.FromMLX` keeps 4-bit codes packed as `quant.Int4`, other widths expanded, an untied embedding kept packed (rows expanded on lookup); stacked `switch_mlp` experts packed or streamed; `nn.LoRA` side path from edge0 / PEFT / mlx-lm adapters, `LIGHT_LORA`) — 2026-11-16
- [x] **GPTQ / AWQ 4-bit** (`quant.Int4` canonical layout, `quant.FromGPTQ` incl. act-order `Perm`, `quant.FromAWQ`; `ops.DequantizeInt4`, `ops.MatMulInt4` with fused CUDA `int4_gemv` for ≤ 8 rows and dequant-into-scratch + GEMM above; CPU and WebGPU kernels; 4-bit MoE experts) — 2026-11-08
- [x] FP8 E4M3 tensor-core GEMM (cuBLASLt) + safetensors `F8_E4M3` load/save — 2026-10-28; blockwise (DeepSeek / Qwen `weight_scale_inv`) scales with fused kernels — 2026-11-07

### Backends

- [x] **CUDA**: default build; PTX modules built with NVRTC 13.0 (`scripts/nvrtc_ptx.py`, no nvcc or host compiler needed; loads on CUDA 13.0 drivers) or `scripts/build_ptx.sh` (compute_80), embedded and JIT-compiled by the driver; cuBLAS / cuBLASLt / cuDNN bindings; driver-context binding per thread (`cudart.ensureContext`) and module-load retry; caching allocator; weight-sized temporaries reuse one scratch buffer per device / dtype. `-tags nocuda` opts out; `CGO_ENABLED=0` picks the CPU-only build automatically
- [x] CUDA graph decode (2026-11-12): the engine captures a model's single-token step once (`models.DecodeGraph`; position, KV append slot and attention length read on the device via `ops.KVAppend` / `ops.DecodeAttention`) and replays it per token, one upload and one launch; Llama-family and Qwen3.5 opt in, others decode eagerly; `LIGHT_CUDA_GRAPHS=0` disables
- [x] **CPU**: AVX2/FMA SIMD (CPUID + XGETBV detection), multithreaded matmuls, quantized kernels (see above); BF16 rmsnorm / layernorm / rope / softmax via F32 — 2026-11-08
- [x] **WebGPU** in every build without cgo (`-tags nowebgpu` opts out): `internal/wgpudev` (WGSL shaders in `kernels/webgpu`) over `internal/gpu` / `internal/ffi` (vendored from gfx; run-time library loading via Windows syscall / purego); wgpu-native loaded from `$LIGHT_WGPU_LIB`, next to the executable, `~/.cache/light/wgpu/` (`scripts/fetch-wgpu.sh`) or the system path; cross-builds for Linux / macOS without cgo — 2026-11-08
- [x] WebGPU LLM inference (2026-11-08): `rope` / `rope_i` / `rope_scaled`, `int4_dequant` / `int4_gemv` (GPTQ / AWQ), GGUF `matmul_q` fused GEMV / `dequant` / quantized gather for Q4_0 / Q5_0 / Q8_0 / Q4_K / Q6_K; Llama-family checkpoints in F32, GPTQ / AWQ and GGUF match the CPU (Qwen2.5-0.5B, TinyLlama GPTQ act-order) on Intel integrated graphics over D3D12; `-device webgpu` in the engine and CLI
- [x] **16-bit weight storage under F32 compute (`w16`)** on the CPU and WebGPU: `ops.MatMulW16` (weight widened exactly inside the matmul), weights allocated at 16 bits during load (`nn.WithWeightStorage16`), WebGPU embeddings over the buffer cap kept in host memory; the CLI default on both (lossless for 16-bit checkpoints) — 2026-11-09
- [x] WebGPU dispatch batching: one open encoder / compute pass, submit every 256 dispatches (`$LIGHT_WGPU_BATCH`) or before host-ordered work; per-dispatch uniforms in a 1 MB ring uploaded once per submit — 2026-11-08

### Engine, CLI and API

- [x] Chat engine (`engine/`): catalog of HF-cache + GGUF models (chat, STT, embedding, speech, pytorch kinds), chat templates (the model's own Jinja `chat_template`, else built-in ChatML, Llama-3, Phi-3, Phi-4, Mistral, Gemma), streaming generation, diffusion-LM streaming, MTP speculative decoding for greedy requests
- [x] OpenAI-compatible API: `/v1/models`, `/v1/chat/completions`, `/v1/audio/transcriptions` (Whisper, Qwen3-ASR), `/v1/audio/speech` (Kokoro, Parler-TTS; `light serve -tts`), `/v1/embeddings` (EmbeddingGemma 2), speech-to-speech `/v1/audio/conversations` (Moshi); speech slot releases the chat model; requests load only `-model` / `-tts` and fully cached models (Hub offline after start; `-allow-download` lifts it, 403 otherwise; 2026-12-01)
- [x] **`light` CLI** (package `cli`, `cmd/light` is a three-line main over `cli.Main`; `cli.Describe()` / `light commands -json` list every command with its arguments and typed flags, which Light Studio builds its forms from, 2026-12-01; `light video`'s Wan / LTX-2 / MiniMax-H3 flag sets tagged by variant, 2026-12-01; replaces `cmd/light-serve`; 2026-11-08): interactive shell with `/` commands (`/model`, `/list`, `/pull`, `/info`, `/rm`, `/clear`, `/system`, `/set temp|top-p|top-k|max-tokens|seed|device|dtype`, `/verbose`, `/serve [addr|stop]`, `/unload`, `/bench`, `/perf`, `/help`, `/exit`; unique prefixes, `"""` multi-line, Ctrl-C stops a reply); subcommands `list` (`-json`), `pull <org/repo> [file ...]`, `run <model> [prompt]` (shell or one-shot / stdin), `info`, `rm`, `serve`, `bench`, `perf`. Device defaults to CUDA when built in, else the CPU (F32 for safetensors ≤ 6 GB); GOGC 25
- [x] Image step progress: `ImageOptions.OnStep(step, total)` fires once per denoising step for FLUX.1, FLUX.2, FLUX 3, Qwen-Image 2.1 and Z-Image (the pipelines' `OnStep` callbacks and `DefaultSteps()`) — 2026-11-24
- [x] `light image [flags] <org/repo>` without a prompt: an interactive session — the pipeline loads once (text encoder + transformer kept resident unless `-keep-loaded=false`), each line is a prompt; `/seed /steps /size /guidance /o /help /q`, outputs `image_001.png`, … never overwriting; out-of-memory reported with the FP8 / `-encoder-device cpu` hint — 2026-11-30
- [x] `light image` memory: pinned double-buffered host→device uploads (`tensor.UploadHtoD`); `-host-cache` / `Residency` HostCached swap mode (checkpoints in pinned host RAM, each model uploaded for its phase) for FLUX.1 / FLUX.2 / FLUX 3 / Z-Image / Qwen-Image 2.1; a session falls back to it (else to loading in turn) on out-of-memory with one notice; VAE decode frees intermediates, tiles (`LIGHT_VAE_TILED`) when memory is short and retries after out-of-memory — CUDA parts unverified (no Colab L4) — 2026-11-30
- [x] `light image -rewrite <chat model>` / session `/rewrite on|off|MODEL`: the prompt expanded first by any chat model Light runs with the pipeline's official rewriter instruction (FLUX.2 upsampling T2I / I2I, Qwen-Image's English polisher + suffix, Z-Image's enhancer; FLUX.2's for FLUX 3, a generic one elsewhere), greedy, printed, cached per prompt; the chat model is loaded and freed around each rewrite (`-rewrite-keep` keeps it), so the prompt cache keys on the final text — tiny chat model end to end 2026-12-01
- [x] FLUX.2 text encoder trimmed to the deepest layer used (no LM head), `-stream-encoder` / `Residency` StreamedEncoder (transformer resident, encoder layers uploaded per prompt from pinned host memory), session picks it from free device memory; prompt-embedding cache; `-text-layers` — CUDA unverified — 2026-11-30
- [x] Z-Image and FLUX 3 Image Klein: the same trimmed text encoder (Z-Image: up to its second-to-last layer, 35 of 36; FLUX 3: up to layer 32 of Qwen3-VL's 36, no vision tower), `-stream-encoder` / StreamedEncoder with the session's free-memory pick and degrade chain, prompt-embedding cache; FLUX 3 `-text-layers`; FP8 encoder converter covers both — tiny-verified, CUDA unverified — 2026-12-01; the converter writes only those layers too (no LM head; config keeps the real layer count + `light_kept_layers`, so final-norm handling is unchanged; a too-deep request errors; `--layers N` / `--no-trim`) — 2026-12-01
- [x] `light image` session commands: `/lora FILE[:S]` / `/lora` / `/nolora [NAME]` swap FLUX.1 / FLUX.2 LoRAs on the loaded transformer (resident, streamed or per-image; prompt cache kept), `/image last|FILE` / `/noimage` / `/strength S` (reference or init image), `/show`, `\` and `"""` multi-line prompts, fixed `/seed N` vs `/seed random` (SD seed 0 now deterministic), `-out` = `-o`, "step 1 + warm-up" timing; every session image = its one-shot run (tiny) — 2026-12-01
- [x] **`light convert`** (package `convert`, 2026-12-01): a pipeline's transformer / text encoder cast to weight-only FP8 in Go (float8_e4m3fn linear weights, optional per-tensor scales, 4 GB shards, one tensor in memory, only the component fetched): bit-identical to the PyTorch scripts (`scripts/verify/make_*_fp8_real.py`) on the tiny fixtures and on the real FLUX.2 klein-4B transformer (169 tensors, 7.2 GB → 3.6 GB in 50 s, 1.2 GB of host memory). `light convert -list` and `light image -fp8` / `engine.ImageOptions.FP8` find converted weights under `$LIGHT_CONVERTED_DIRS`, else `<library>/converted`, `<library>/checkpoints` and `~/ck`, matched by the source they record (never by architecture alone when they name another repo). klein-4B at 512² from FP8 transformer + FP8 encoder: the same image sequential, host-cached, with the encoder streamed and with the blocks streamed
- [x] `light idol <image>`: image of an object → 3DGS `.ply` + input crop + turntable preview (`splat.Render`, CPU EWA splatting) — 2026-11-15
- [x] `light triposplat <image>`: VAST-AI/TripoSplat → save_ply-layout `.ply`, optional `.splat`, input crop, turntable — 2026-11-30
- [x] Per-host performance table (`~/.cache/light/perf.json`, `$LIGHT_PERF_FILE`): per host (CPU, RAM, OS, GPU names per device kind) and model × device: dtype, load time, host RAM and GPU memory growth, prompt length, prefill and decode tok/s; filled by every load / reply and by `light bench` — 2026-11-08
- [x] Light Studio (Wails v3 + React desktop app) — moved to its own repository, `light-studio`, on 2026-11-08 (history kept; builds against a sibling checkout of this repo)

### Training

- [x] SGD (momentum + weight decay), AdamW, CosineLR (+ warmup)
- [x] Real recipes: MNIST 98.2%, CIFAR-10 ResNet-20 82.8%, ResNet9 90%+

### Infra

- [x] Op dispatch registry (`internal/registry`), `scripts/opmatrix` coverage dump (§3)
- [x] Reference harness: `scripts/verify/` (numpy, transformers, per-model `ref_*.py`, tiny-random fixture makers, GGUF fixtures); Colab runner (`scripts/colab`) for heavy tests on A100 / L4 (`// colab-download:` limits per-test downloads)
- [x] Tools: `scripts/hfget`, `scripts/gguflist`, `scripts/ggufdump`

### Examples

01–25 (tensor basics → autograd training → GPT-2 pretrained), plus:

- [x] `26_resnet50`, `27_mobilenetv2`, `28_vgg16`, `29_vit_b16`, `30_yolov5n` — random-init forward (+ train/infer splits for 26–29)
- [x] `31_vit_pretrained`, `32_resnet_pretrained`, `33_mobilenet_pretrained` — HF weights
- [x] `34_resnet9_cifar10` — augmented training recipe
- [x] `35_qwen_inference` — generic causal LM (`-repo`, `-gguf`, `-bf16`, `-bos`, `-rope-scaling`, `-logits`); Qwen2, Llama-3.2, Phi-3.5
- [x] `36_qwen_chat` — multi-turn with KV reuse
- [x] `37_sd15_txt2img` — Stable Diffusion 1.5
- [x] `38_mercy_chat` — MercyLM
- [x] `40_bert_embeddings` — sentence embeddings, cosine matrix
- [x] `41_whisper`, `42_qwen3_asr` — speech-to-text
- [x] `25_gpt2_pretrained -device webgpu` — GPT-2 on WebGPU

---

## 3. Kernel coverage

**Generated, not hand-edited:** run `go run ./scripts/opmatrix -md` and paste
the table here after adding kernels.

Current table (113 registered ops): the CPU and WebGPU columns were regenerated on 2026-11-08 (`CGO_ENABLED=0 go run ./scripts/opmatrix -md` on Windows, where the CUDA kernels are not linked); the CUDA column is the last CUDA-build run (2026-10-28) plus the CUDA registrations added since, read from `kernels/cuda/*.go` (`gated_delta_rule`, `causal_conv1d_depthwise`, `softplus`, `int4_*`, `kv_ring_write`, `attn_decode`, `fp8_block_*`, BF16/F16 `gelu_erf`). Rerun the generator on a CUDA build to refresh that column. Rows list the dtypes with a registered kernel per device.

`adaptive_avgpool2d` and `batchnorm_eval` are composed from other ops on
CPU/CUDA and only appear as native kernels on WebGPU.

**CUDA parity:** every op runs on the device. `sort` has bitonic kernels (F32/F64/I32/I64); `topk` lowers to sort + narrow; `einsum` F32 runs fully on CUDA (diagonals via `AsStrided`, N operands pairwise, pairs via batched matmul; F64 einsum still falls back to the host); `lpnorm` lowers to abs/pow/sum. The rows without a CUDA kernel entry are these lowered ops (and the WebGPU-only `dequant`), not gaps. `moe_gemm_q`, `geglu` and the `fp8_block_*` ops are CUDA-only kernels; on other devices `ops` takes dequantize + reference paths. `matmul_q` has CPU (AVX2), CUDA and WebGPU kernels.

**WebGPU:** F32 activations only (no F16/BF16/F64 arithmetic; BF16 / F16 weights are stored and widened inside `matmul_w16`); no `conv1d`, `gather`, `cumsum`, compare, `groupnorm`, `where`, `flash_attention` or MoE kernels. LLM inference works for Llama-family, Gemma 3 / 4, Qwen3.5 (Gated DeltaNet), Phi-4-mini, Granite and Ministral checkpoints with 16-bit or F32 weights, GPTQ / AWQ 4-bit and GGUF (Q4_0 / Q5_0 / Q8_0 / Q4_K / Q6_K).

| Op | CPU | CUDA | WebGPU |
|----|-----|------|--------|
| `abs` | F16 BF16 F32 F64 U8 I64 I8 I32 | F32 F64 | F32 |
| `adaptive_avgpool2d` | — | — | F32 |
| `add` | F16 BF16 F32 F64 U8 I64 I8 I32 | F16 BF16 F32 F64 I64 I32 | F32 |
| `affine` | F16 BF16 F32 F64 | BF16 F32 F64 | — |
| `all` | U8 | U8 | — |
| `any` | U8 | U8 | — |
| `argmax` | F32 F64 I64 I32 | F32 | — |
| `argmin` | F32 F64 I64 I32 | F32 | — |
| `attn_decode` | F32 | F32 | — |
| `avgpool2d` | F32 F64 | F32 | F32 |
| `batchnorm_eval` | — | — | F32 |
| `cast` | F16 BF16 F32 F64 U8 U32 I64 I16 F8E4M3 U64 U16 I8 I32 | F16 BF16 F32 F64 U8 U32 I64 I8 I16 F8E4M3 U64 I32 U16 | F32 U32 I64 I32 |
| `causal_conv1d_depthwise` | F32 | F32 | — |
| `ceil` | F16 BF16 F32 F64 | F32 F64 | F32 |
| `clamp` | F16 BF16 F32 F64 | BF16 F32 F64 | — |
| `concat` | F16 BF16 F32 F64 U8 U32 I64 U16 I32 I8 U64 I16 | F16 BF16 F32 F64 U8 U32 I64 I32 I8 U16 I16 U64 | F32 F64 U32 I64 U64 I32 |
| `conv1d` | F32 F64 | F32 | — |
| `conv2d` | F32 F64 | BF16 F32 | F32 |
| `conv3d` | F32 F64 | F16 BF16 F32 | — |
| `conv_transpose2d` | F32 F64 | BF16 F32 | — |
| `cos` | F16 BF16 F32 F64 | F32 F64 | F32 |
| `cumprod` | F32 F64 I64 I32 | F32 | — |
| `cumsum` | F32 F64 I64 I32 | F32 | — |
| `dequant` | — | — | Q4_0 Q4_K Q5_0 Q6_K Q8_0 |
| `div` | F16 BF16 F32 F64 U8 I64 I8 I32 | F16 BF16 F32 F64 | F32 |
| `dropout` | F32 F64 | F32 | — |
| `einsum` | F32 F64 | — | — |
| `elu` | F16 BF16 F32 F64 | BF16 F32 F64 | — |
| `eq` | F16 BF16 F32 F64 U8 U32 I64 I32 I8 I16 U16 U64 | BF16 F32 F64 U8 I64 I32 | — |
| `erf` | F16 BF16 F32 F64 | BF16 F32 F64 | — |
| `exp` | F16 BF16 F32 F64 | F16 BF16 F32 F64 | F32 |
| `flash_attention` | F32 F64 | F32 | — |
| `flip` | F32 F64 U8 I64 I32 I8 | F32 | — |
| `floor` | F16 BF16 F32 F64 | F32 F64 | F32 |
| `fp8_block_dequant` | — | F32 BF16 | — |
| `fp8_block_gemv` | — | F32 BF16 | — |
| `gated_delta_rule` | F32 | F32 | — |
| `gather` | F16 BF16 F32 F64 I64 I32 | F16 BF16 F32 F64 I64 I32 | — |
| `ge` | F16 BF16 F32 F64 U8 U32 I64 U64 U16 I32 I16 I8 | BF16 F32 F64 U8 I64 I32 | — |
| `geglu` | — | BF16 F32 | — |
| `gelu` | F16 BF16 F32 F64 | BF16 F32 F64 | F32 |
| `gelu_erf` | F16 BF16 F32 F64 | F16 BF16 F32 F64 | — |
| `groupnorm` | F32 F64 | BF16 F32 | — |
| `gt` | F16 BF16 F32 F64 U8 U32 I64 U16 I16 I32 U64 I8 | BF16 F32 F64 U8 I64 I32 | — |
| `hard_sigmoid` | F16 BF16 F32 F64 | BF16 F32 F64 | — |
| `hard_swish` | F16 BF16 F32 F64 | BF16 F32 F64 | — |
| `index_add` | F16 BF16 F32 F64 I64 I32 | F16 BF16 F32 F64 I64 I32 | — |
| `index_select` | F16 BF16 F32 F64 U8 U32 I64 Q8_0 I8 Q3_K I16 F8E4M3 Q6_K Q4_K Q2_K Q8_K U16 Q5_K Q5_1 Q5_0 Q4_1 I32 Q4_0 U64 Q8_1 | F16 BF16 F32 U8 U32 I8 Q5_0 Q8_1 Q4_K Q5_K U64 Q2_K Q5_1 Q4_0 Q6_K Q3_K F8E4M3 I16 Q4_1 U16 Q8_K Q8_0 | F32 F64 U32 I64 Q6_K Q4_0 I32 Q5_0 Q8_0 Q4_K U64 |
| `int4_dequant` | BF16 F32 | F32 BF16 | F32 |
| `int4_gemv` | F32 | F32 BF16 | F32 |
| `kv_ring_write` | F32 | F32 | — |
| `l2norm` | F32 F64 | F32 F64 | — |
| `layernorm` | BF16 F32 F64 | BF16 F32 | F32 |
| `le` | F16 BF16 F32 F64 U8 U32 I64 I8 I16 I32 U16 U64 | BF16 F32 F64 U8 I64 I32 | — |
| `leaky_relu` | F16 BF16 F32 F64 | BF16 F32 F64 | — |
| `log` | F16 BF16 F32 F64 | F16 BF16 F32 F64 | F32 |
| `logical_and` | U8 | U8 | — |
| `logical_not` | U8 | U8 | — |
| `logical_or` | U8 | U8 | — |
| `logsoftmax` | F32 F64 | F32 | F32 |
| `lpnorm` | F32 F64 | — | — |
| `lt` | F16 BF16 F32 F64 U8 U32 I64 I16 I32 U16 U64 I8 | BF16 F32 F64 U8 I64 I32 | — |
| `matmul` | F16 BF16 F32 F64 I64 I32 | F16 BF16 F32 F64 | F32 |
| `matmul_batched` | F16 BF16 F32 F64 | F16 BF16 F32 | F32 |
| `matmul_f8` | F16 BF16 F32 | F16 BF16 F32 | — |
| `matmul_int8` | F32 | F32 | — |
| `matmul_mixed` | F16 BF16 F32 | F16 BF16 F32 | — |
| `matmul_q` | Q6_K Q4_K Q5_0 Q4_0 Q8_0 | Q5_0 Q8_0 Q5_K Q4_0 Q4_K Q6_K | Q5_0 Q4_K Q6_K Q4_0 Q8_0 |
| `max` | F32 F64 I64 I32 | F32 F64 | F32 |
| `maximum` | F16 BF16 F32 F64 U8 I64 I8 I32 | BF16 F32 F64 I64 I32 | — |
| `maxpool2d` | F32 F64 | F32 | F32 |
| `mean` | F32 F64 | F32 F64 | F32 |
| `min` | F32 F64 I64 I32 | F32 F64 | F32 |
| `minimum` | F16 BF16 F32 F64 U8 I64 I32 I8 | BF16 F32 F64 I64 I32 | — |
| `mish` | F16 BF16 F32 F64 | BF16 F32 F64 | — |
| `moe_gemm` | F16 BF16 F32 | F16 BF16 F32 | — |
| `moe_gemm_q` | — | Q6_K Q4_K Q5_0 Q4_0 Q8_0 Q5_K | — |
| `mul` | F16 BF16 F32 F64 U8 I64 I8 I32 | F16 BF16 F32 F64 | F32 |
| `ne` | F16 BF16 F32 F64 U8 U32 I64 I16 U16 U64 I32 I8 | BF16 F32 F64 U8 I64 I32 | — |
| `neg` | F16 BF16 F32 F64 U8 I64 I32 I8 | F16 BF16 F32 F64 | F32 |
| `pad` | F32 F64 U8 I64 I32 I8 | F32 | — |
| `pow` | F16 BF16 F32 F64 U8 I64 I32 I8 | F32 F64 | F32 |
| `powf` | F16 BF16 F32 F64 | BF16 F32 F64 | — |
| `prod` | F32 F64 I64 I32 | F32 F64 | F32 |
| `recip` | F16 BF16 F32 F64 | BF16 F32 F64 | — |
| `relu` | F16 BF16 F32 F64 | F16 BF16 F32 F64 | F32 |
| `rmsnorm` | BF16 F32 F64 | BF16 F32 | F32 |
| `roll` | F32 F64 U8 I64 I8 I32 | F32 | — |
| `rope` | BF16 F32 F64 | BF16 F32 | F32 |
| `rope_i` | BF16 F32 F64 | BF16 F32 F64 | F32 |
| `rope_scaled` | F32 F64 | BF16 F32 | F32 |
| `round` | F16 BF16 F32 F64 | F32 F64 | F32 |
| `scatter` | F16 BF16 F32 F64 I64 I32 | F16 BF16 F32 F64 I64 I32 | — |
| `scatter_add` | F16 BF16 F32 F64 I64 I32 | F16 BF16 F32 F64 I64 I32 | — |
| `sigmoid` | F16 BF16 F32 F64 | F16 BF16 F32 F64 | F32 |
| `sign` | F16 BF16 F32 F64 U8 I64 I32 I8 | BF16 F32 F64 I64 I32 | — |
| `silu` | F16 BF16 F32 F64 | F16 BF16 F32 F64 | F32 |
| `sin` | F16 BF16 F32 F64 | F32 F64 | F32 |
| `softmax` | BF16 F32 F64 | BF16 F32 F64 | F32 |
| `softplus` | F16 BF16 F32 F64 | F32 | — |
| `sort` | F32 F64 I64 I32 | F32 F64 I64 I32 | — |
| `sqr` | F16 BF16 F32 F64 | BF16 F32 F64 | — |
| `sqrt` | F16 BF16 F32 F64 | F16 BF16 F32 F64 | F32 |
| `sub` | F16 BF16 F32 F64 U8 I64 I8 I32 | F16 BF16 F32 F64 | F32 |
| `sum` | F16 BF16 F32 F64 I64 I32 | F32 F64 | F32 |
| `tan` | F16 BF16 F32 F64 | F32 F64 | F32 |
| `tanh` | F16 BF16 F32 F64 | F16 BF16 F32 F64 | F32 |
| `topk` | F32 F64 I64 I32 | — | — |
| `tril` | F32 F64 | F32 | — |
| `triu` | F32 F64 | F32 | — |
| `upsample_bilinear2d` | F32 F64 | BF16 F32 | — |
| `upsample_nearest` | F32 F64 | BF16 F32 | — |
| `where` | F16 BF16 F32 F64 U8 I64 I8 I32 | BF16 F32 F64 U8 I64 I32 | — |

---

## 4. Light vs Candle

Reference: Hugging Face Candle 0.11.0 (crates.io 2026-06-26) plus `main` as of
2026-10-14 (surveyed 2026-10-27/28). Candle is still the HF Rust framework; it
has not been renamed or superseded. Light's side reflects 2026-11-08.

Legend: ✅ have · ⚠️ partial · ❌ missing · — not applicable.

### 4.1 Headline

| Area | Candle 0.11 | Light | Gap |
|------|-------------|-------|-----|
| Backends | CPU, CUDA (cuBLAS, optional cuDNN, NCCL multi-GPU, cuTile JIT), Metal, WASM-CPU. WGPU is an open PR, not merged | CPU (AVX2/FMA, multithreaded), CUDA (cuBLAS, cuBLASLt, cuDNN), WebGPU (merged, no cgo, F32 activations, LLMs incl. GPTQ / AWQ / GGUF) | Metal ❌; WebGPU is ours only. NCCL (multi-GPU collectives) is irrelevant on one GPU. cuTile is a Python/Rust tile DSL with no Go frontend: not applicable; our equivalent is NVRTC/nvcc → PTX |
| DTypes | U8 U32 I16 I32 I64 BF16 F16 F32 F64 F8E4M3 (+ storage-only F6/F4/F8E8M0) | F16 BF16 F32 F64 F8E4M3 U8 I8 I16 U16 U32 I32 U64 I64 (CPU); CUDA compute F32/F64 broad, BF16 + F16 GEMM/elementwise, F8E4M3 cast + GEMM | none: F8E4M3 landed 2026-10-28 with a cuBLASLt FP8 GEMM, which Candle lacks |
| Core ops | ~45 op families, all three backends | 113 registered ops (§3); the few without a CUDA kernel are lowered (einsum F64, lpnorm, topk) | small |
| Fused attention | FA2 + FA3 (CUDA), Metal SDPA, CPU flash-attn, paged | FlashAttention CUDA tiled (D≤256) + CPU; split-K decode attention over ring caches | ⚠️ no paged, no varlen |
| Linear attention / scans | (mamba, rwkv modules) | Gated delta rule (CPU + CUDA chunked), lightning attention | different model families covered |
| **Quantized inference** | GGUF Q4_0…Q8_K matmul on CPU/CUDA/Metal, MMVQ/MMQ fast kernels, quantized MoE, quantized embeddings | GGUF dequant for all 12 types; fused dequant-matmul Q4_0/Q5_0/Q8_0/Q4_K/Q5_K/Q6_K on CUDA (v1 kernels), AVX2 CPU kernels, WebGPU GEMV; quantized MoE and embeddings; GPTQ / AWQ 4-bit; FP8 per-tensor and blockwise; int8 per-column | ⚠️ CUDA kernel speed (MMVQ/MMQ); Light ahead on GPTQ / AWQ / FP8 |
| MoE | fused `moe_gemm` (f16/bf16/GGUF, CUDA) | ✅ `ops.MoEGemm` F32/BF16/F16 + `ops.MoEGemmQ` GGUF + `ops.MoEInt4`, `MoERoute` / `MoERouteFromIDs`, `nn.SparseMoE` with custom routers (DeepSeek V2 / V3) | WMMA tensor-core tiles are a perf item |
| Models | ~110 modules (see §4.4) | see §1 | large, by design |
| Audio | whisper, encodec, mimi, dac, snac, metavoice, parler_tts, csm | Whisper + Qwen3-ASR (STT), Mimi codec (streaming), Moshi speech-to-speech LM (real time on an L4), Kokoro-82M TTS, Parler-TTS + DAC decoder | metavoice / csm TTS, encodec / snac, the DAC encoder |
| Training | tape autograd, SGD (no momentum), AdamW, 5 losses; no schedulers; 2 examples | dynamic DAG autograd, SGD+momentum, AdamW, CosineLR, 10+ training examples, 90% CIFAR recipe | Light ahead (but LLM fine-tune blocked, see §4.6) |
| ONNX | candle-onnx, ~80 ops | ❌ | ecosystem |
| Tokenizers | `tokenizers` crate (everything) + GGUF-metadata tokenizer | BPE byte-level, BPE SentencePiece, WordPiece, Unigram, raw SentencePiece `.model`, CLIP, GGUF-metadata tokenizer (llama.cpp-exact), Jinja chat templates (byte-identical to transformers) | none |
| Product surface | examples | engine + OpenAI API + `light` CLI (separate desktop app `light-studio`) | Light-only |

### 4.2 Core ops, per family

| Family | Candle | Light | Notes |
|--------|--------|-------|-------|
| Unary: exp log sin cos tanh neg sqrt abs floor ceil round relu silu gelu gelu_erf sigmoid | ✅ | ✅ | |
| recip, sqr, sign, erf, elu, powf (scalar), clamp, round_to, affine | ✅ | ✅ (2026-10-28: fused CPU + CUDA kernels F32/F64/BF16; sign also I32/I64; `RoundTo` composed) | plus mish, hard_swish, hard_sigmoid, leaky_relu, softplus |
| Binary add sub mul div + broadcast | ✅ | ✅ | |
| maximum / minimum (elementwise) | ✅ | ✅ (2026-10-28, broadcast; F32/F64/BF16/I32/I64; autograd routes grad to the winner) | |
| Compare eq ne lt le gt ge → U8 | ✅ | ✅ (CUDA F32/F64/I32/I64/U8/BF16; where likewise) | widened 2026-10-28 |
| Reduce sum min max argmin argmax (+ mean var logsumexp norm) | ✅ | ✅ (var, logsumexp composed) | |
| where, index_select, gather, scatter_add | ✅ | ✅ | |
| scatter / scatter_set / index_add / slice_scatter / slice_assign | ✅ | ✅ (2026-10-28; gather/scatter/scatter_add/index_add on CPU + CUDA for F32/F64/I32/I64/BF16/F16) | |
| matmul, batched, mv, dot | ✅ | ✅ F32/F64/F16/BF16 2-D (plain + transposed-weight) and batched on CUDA via cuBLAS GemmEx; `MatMulMixed` F32×{BF16,F16}; `MatMulF8` E4M3 via cuBLASLt (K%16==0); AVX2 tiled CPU | Light ahead on FP8 |
| conv1d, conv2d (groups, dilation), conv_transpose1d/2d | ✅ | ✅ conv1d/2d/3d; conv_transpose1d/2d (stride, padding, output_padding, dilation, groups; CPU F32/F64, CUDA F32/BF16) | matches `F.conv_transpose2d` |
| avg/max pool2d, upsample_nearest 1d/2d, upsample_bilinear2d, interpolate | ✅ | ✅ pools + nearest 2d + bilinear 2d (align_corners both ways, up and down) | |
| cat, narrow, chunk, pad, flip, repeat, unfold, tril/triu/eye, meshgrid | ✅ | ✅ | |
| sort / argsort (last dim) | ✅ all backends | ✅ CPU + CUDA bitonic (F32/F64/I32/I64, stable tie order) | |
| cumsum | matmul trick | ✅ kernel | Light ahead |
| topk | ❌ (sampling only) | ✅ CPU + CUDA (sort + narrow) | Light ahead |
| einsum | ❌ | ✅ CPU; CUDA F32 fully on-device (diagonals, N-ary) | Light ahead |
| rope (rotate-half), rope_i (interleaved), rope_thd | ✅ ×3 | ✅ ×3 (+ scaled tables: llama3, longrope, yarn, linear; partial rotary) | |
| fused rms_norm / layer_norm | ✅ (CPU F16/BF16/F32, CUDA, Metal) | ✅ (CUDA F32/BF16; CPU F32/F64, BF16 via F32) | |
| softmax / log_softmax | ✅ | ✅ | |
| custom op API | CustomOp1/2/3 + inplace | registry key + kernel func | equivalent |

### 4.3 candle-nn

| Module | Candle | Light |
|--------|--------|-------|
| Linear, Conv1d/2d, Embedding, LayerNorm, RmsNorm, GroupNorm, BatchNorm, Dropout, Sequential | ✅ | ✅ |
| ConvTranspose1d/2d | ✅ | ✅ `nn.ConvTranspose2d` (inference) + `ops.ConvTranspose1d/2d` |
| LSTM, GRU | ✅ | ✅ `nn.LSTM` / `nn.GRU` (PyTorch weight layout, differentiable unroll; match torch to 1e-5 on CPU + CUDA) |
| PReLU, activation enum (14 variants) | ✅ | ✅ ReLU/ReLU6/SiLU/Sigmoid/Tanh/GELU/ELU/LeakyReLU/Mish/HardSwish/HardSigmoid/PReLU/SwiGLU modules, all with gradients |
| KV caches: KvCache, RotatingKvCache (sliding window), Scattered (batched fixed ctx), Concat, Interleaved | ✅ | ✅ rotating/sliding window in `models.KVCache` (per-layer window; concat-grown), ring caches for single-frame decode, latent caches (MLA), recurrent state slots; no Scattered/Interleaved |
| rotary_emb, sdpa (Metal), flash_attn (CPU), varlen | ✅ | ✅ RoPE, SDPA masks, FlashAttention (no varlen) |
| moe_gemm | ✅ | ✅ dense (`ops.MoEGemm`), GGUF (`ops.MoEGemmQ`, same six formats as `matmul_q`), 4-bit (`ops.MoEInt4`) |
| VarBuilder (safetensors mmap, sharded, npz, pth, varmap save/load) | ✅ | ✅ safetensors + sharded, `npy` (npy/npz read+write), `pth` (torch.save zip), `nn.VarMap` save/load (2026-10-29) |
| Optimizers: SGD, AdamW | ✅ | ✅ + momentum + CosineLR |
| Losses: nll, cross_entropy, mse, bce_with_logits, huber | ✅ | ✅ all five (autograd, grad-checked) |
| pixel_shuffle/unshuffle, replication_pad2d | ✅ | ✅ (`ops.PixelShuffle/PixelUnshuffle/ReplicationPad2d`) |

### 4.4 Models

Candle's `candle-transformers/src/models` (Oct 2026) by group; details per model in §1.

| Group | Light ✅ | Partial ⚠️ | Missing ❌ |
|-------|---------|------------|-----------|
| LLMs (dense) | llama, mistral, phi3 (+ Phi-4-mini), gemma / 2 / 3 / 4, qwen2, qwen3, deepseek2, falcon, glm4, granite | — | phi-1/2 (mixformer), gemma v1, chatglm, codegeex4, starcoder2, mpt, persimmon, stable_lm, olmo, helium, lfm2, smol, llama2_c |
| LLMs (MoE / recurrent) | qwen3_moe | mixtral, qwen2_moe (loaders not wired), granitemoehybrid (no Mamba layers) | mamba / mamba2, rwkv v5–v7, based, recurrent_gemma |
| GGUF | llama / qwen2 / qwen3 / mistral / qwen3moe, qwen35, muse-glimmer, moshi | — | the other Candle quantized modules |
| Encoders | bert, embedding_gemma2, t5 (encoder) | — | distilbert, jina / nomic / modern bert, deberta, xlm-roberta, stella, nvembed, colpali, marian |
| Vision | resnet, vgg, vit (+ mobilenetv2, yolov5) | — | dinov2, beit, eva2, convnext, efficientnet, mobileone, fastvit, hiera, repvgg, segformer, SAM, depth-anything, trocr |
| Multimodal | — | clip (SD text tower) | siglip, blip, llava, moondream, paligemma, pixtral, qwen3_vl, paddleocr_vl, voxtral |
| Diffusion | flux | stable_diffusion (1.5 only) | SD 2.1 / XL, mmdit (SD3), wuerstchen, z_image |
| Audio | whisper, mimi, moshi, parler_tts, dac (decoder) (+ qwen3_asr) | kokoro (+ misaki G2P) | encodec, snac, metavoice, csm |

Light-only: Qwen3.5, LFM3, Spark-X, Muse Glimmer, Mellum, Nemotron, MiMo (+ MTP), MiniMax-Text-01, SDAR, Qwen3-ASR, EmbeddingGemma 2, Ministral 3.

### 4.5 Quantization and precision

| | Candle | Light |
|--|--------|-------|
| GGUF read / write | ✅ / ✅ | ✅ / minimal |
| GGML dtypes | F32 F16 BF16 Q4_0 Q4_1 Q5_0 Q5_1 Q8_0 Q8_1 Q2K–Q8K (no IQ/TQ) | same set (no IQ/TQ) |
| Quantized matmul CPU | f32 + f16, NEON/AVX-512 repacked kernels | ✅ AVX2 row decoders + tiled SIMD matmul for Q4_0 / Q5_0 / Q8_0 / Q4_K / Q6_K (2026-11-08); dequant + matmul for the rest |
| Quantized matmul CUDA | dequant, MMVQ (gemv), MMQ (gemm) for Q4_0…Q8_0, Q2K–Q6K; bf16/f16/f32 activations | ⚠️ fused dequant-matmul for Q4_0/Q5_0/Q8_0/Q4_K/Q5_K/Q6_K (F32 activations), v1 kernel; others dequant+cuBLAS |
| GGUF model loader | 19 quantized model modules | ✅ `LoadLlamaGGUF` (llama / qwen2 / qwen3 / mistral / qwen3moe), `LoadQwen35GGUF`, `LoadMuseGlimmerGGUF`, `LoadMoshiGGUF` |
| Quantized embedding, quantized MoE | ✅ | ✅ both (GGUF table stays in block format; only gathered rows are dequantized; tied LM head reuses the quantized storage) |
| Tokenizer from GGUF metadata | ✅ | ✅ `tokenizer.LoadGGUF` (matches llama.cpp ids on its vocab fixtures) |
| safetensors int8 / fp8 / GPTQ / AWQ | ❌ | ✅ int8 per-column; `F8_E4M3` per-tensor and 128 × 128 blockwise scales with fused kernels; GPTQ (incl. act-order) and AWQ 4-bit incl. MoE experts (2026-11-08) |
| BF16 LLM path | ✅ | ✅ |
| F8E4M3 | dtype + cast | ✅ dtype + cast (CPU/CUDA, RNE + saturate) + FP8 GEMM (cuBLASLt, F32/BF16/F16 out) + `QuantizeF8` |

### 4.6 Training

Light is ahead on everything except breadth of backward ops. Candle: tape autograd; backward for conv1d/2d, conv_transpose2d, pools, upsample_nearest, index ops, cat/narrow, reductions; no backward for fused norms, rope, sdpa, flash-attn, quantized matmul, MoE; SGD without momentum; no schedulers; two training examples. Light: dynamic DAG, 30+ differentiable functions incl. fused LayerNorm/RMSNorm, BatchNorm2d train mode, AdamW, momentum SGD, CosineLR, ten training examples. The gaps that block LLM fine-tuning are listed in ROADMAP.md §5 (deferred until inference parity, user decision 2026-10-27).

### 4.7 What Light has that Candle lacks

Merged WebGPU backend (no cgo, LLMs incl. quantized) · einsum · cumsum/topk kernels · Conv3d · InstanceNorm · momentum SGD + LR scheduler + real training recipes · BatchNorm train-mode CUDA kernels · FP8 E4M3 GEMM on tensor cores (cuBLASLt) and blockwise FP8 · GPTQ / AWQ 4-bit · int8 per-column safetensors quant · Gated DeltaNet (Qwen3.5) · block-diffusion LM (SDAR) · Jinja chat templates · engine + OpenAI API + CLI · op×device×dtype matrix generator · verification harness vs transformers with a stated bar.

---

## 5. Performance snapshots

### RTX 5060 Ti 16 GB (reference box)

| Model | Variant | Params | Forward | Example |
|-------|---------|--------|---------|---------|
| ResNet-50 | 1×3×224×224 | 25.56 M | 150 ms | `examples/26_resnet50` |
| MobileNetV2 ×1.0 | 1×3×224×224 | 3.50 M | 800 ms | `examples/27_mobilenetv2` |
| VGG-16 | 1×3×224×224 | 138.36 M | 166 ms | `examples/28_vgg16` |
| ViT-B/16 | 1×3×224×224 | 86.57 M | 152 ms | `examples/29_vit_b16` |
| YOLOv5n | 1×3×640×640 | 1.87 M | 141 ms | `examples/30_yolov5n` |
| GPT-2 small | 1×16 (BPE) | 124.44 M | 137 ms | `examples/24_gpt2_forward`, `examples/25_gpt2_pretrained` |
| Qwen2-0.5B-Instruct | 1×26 prompt + decode | 494.03 M | 187 ms prefill + ~100 ms/tok | `examples/35_qwen_inference` (KV cache, chat template) |
| Qwen2.5-3B-Instruct (F32) | 1×31 prompt + decode | 3 085.94 M | 599 ms prefill + 24 ms/tok | `examples/35_qwen_inference -repo Qwen/Qwen2.5-3B-Instruct` (sharded safetensors, 12.7 GB GPU) |
| Qwen2.5-3B-Instruct (BF16) | 1×31 prompt + decode | 3 085.94 M | 707 ms prefill + 16 ms/tok | `examples/35_qwen_inference -repo Qwen/Qwen2.5-3B-Instruct -bf16` (6.9 GB GPU, tensor-core path) |
| Llama-3.2-1B-Instruct (F32) | prompt + decode | 1 235.81 M | ~29 tok/s | `examples/35_qwen_inference -repo meta-llama/Llama-3.2-1B-Instruct` |
| Llama-3.2-1B-Instruct (BF16) | prompt + decode | 1 235.81 M | ~34 tok/s | same with `-bf16` |
| bge-small-en-v1.5 (BERT) | 10 sentences | 33.4 M | — | `examples/40_bert_embeddings`; max abs err 7.8e-7 vs PyTorch |
| Stable Diffusion 1.5 (BF16) | 512×512, DDIM | ~1 B | — | `examples/37_sd15_txt2img` |
| GPT-2 small on WebGPU | 1×16 | 124.44 M | ~2× slower than cuBLAS | `examples/25_gpt2_pretrained -device webgpu` |
| Phi-3.5-mini-instruct (BF16) | 10-token chat + decode | 3 821.08 M | 164 ms prefill + 15 tok/s | `examples/35_qwen_inference -repo microsoft/Phi-3.5-mini-instruct -bf16` (7.6 GB GPU) |
| Qwen2-0.5B-Instruct **GGUF Q8_0 / Q4_K_M** | 15-token chat + decode | 494.03 M | 235 ms prefill + 17 tok/s | `examples/35_qwen_inference -gguf ~/.cache/light/gguf/qwen2-0.5b-instruct-q4_k_m.gguf` (0.4 GB + F32 embedding); logits within 0.05 (Q8_0) / 0.4 (Q4_K_M) of F32 |
| Llama-3.2-1B-Instruct **GGUF Q4_K_M** | 17-token chat + decode | 1 235.81 M | 501 ms prefill + 14 tok/s | `-gguf ~/.cache/light/gguf/llama-3.2-1b-instruct-q4_k_m.gguf -repo meta-llama/Llama-3.2-1B-Instruct`; same top-3 as F32, greedy identical |

### Image generation against diffusers and PyTorch (RTX 5060 Ti, performance pass closed 2026-11-27)

Tables, method and notes are in `docs/image-bench.md`. Where it ended:

| What | Light | Reference |
|------|-------|-----------|
| Single ops at FLUX.1's 1024² geometry (GEMM F32 / BF16, attention F32 / BF16, norms, activations, 3x3 conv F32 / BF16) | at most 7 % behind on any row (BF16 conv 2.56 ms), ahead on most (F32 GEMM 9 to 18 %) | PyTorch 2.11; Candle is behind on every row |
| FLUX.2 klein 4B, 512², F32 compute from BF16 weights | 1.29 s / step, image within 0.0001 mean of diffusers | diffusers 1.20 to 1.24 s / step |
| FLUX.2 klein 4B, 512², Mixed16 (BF16 tensor cores) | 0.44 s / step (0.49 s from the FP8 folder) | |
| Z-Image-Turbo, 512² | 0.50 s / step, Δ 0.026 | |
| FLUX.1 schnell Q4_K_S GGUF, 512², Mixed16 | 1.11 s / step, Δ 0.033 | |

What the pass changed: F32 attention through batched cuBLAS GEMMs (2.5x the flash kernel), BF16 flash attention retiled (6.50 → 5.38 ms), cuDNN convolution plans cached per shape, GGUF and FP8 weights on the Mixed16 path, the widened-weight scratch not zeroed. Open: the 1024² full-generation tables against diffusers and Candle need a Colab rerun (1024² benchmarks take this host down); the remaining F32 gap is the collections the caching pool forces to get activations back.

### Laptop: Core Ultra 7 356H CPU and Intel integrated graphics (2026-11-08)

Qwen2.5-0.5B-Instruct, `light bench` (71-token prompt) unless noted.

| Path | Prefill tok/s | Decode tok/s | Notes |
|------|---------------|--------------|-------|
| CPU F32 | 166 | 22.2 | was 2 / 2.2 before the AVX2 + threading pass; 1922 MB working set |
| CPU Q4_K_M GGUF | 155 | 21.0 | 497 MB |
| CPU GPTQ-Int4 | 163 | 27.4 | 748 MB |
| CPU AWQ | 161 | 29.2 | |
| CPU TinyLlama-1.1B GPTQ act-order | 73 | 14.5 | |
| WebGPU F32 | 128 | 11.7 | decode after dispatch batching (32 tokens); was 9.6 |
| WebGPU Q4_K_M GGUF | 83 | 14.8–15.6 | decode after batching (32 tokens) |
| WebGPU GPTQ-Int4 | 118 | 17.8–19.9 | decode after batching (32 tokens) |

### The ten-model list (2026-11-09)

The user-requested list on all three backends. Laptop: CLI defaults (`w16`), "Why is the sky blue? One sentence.", greedy, decode tok/s on a loaded machine (rough; same reply on CPU and WebGPU for every model). CUDA: the desktop's `light bench` (RTX 5060 Ti 16 GB, BF16, 32 tokens; `CHECKPOINTS-desktop.md` D.3).

| Model | CPU | WebGPU (Intel iGPU) | CUDA BF16 prefill / decode |
|-------|-----|---------------------|----------------------------|
| Qwen3.5-0.8B | 8.9 | 7.6 | 211 / 60 |
| Qwen3.5-2B | 4.4 | 8.5 | 200 / 56 |
| Qwen2.5-Coder-3B-Instruct | 2.0 | 6.4 | 228 / 37 |
| gemma-3-1b-it | 8.6 | 12.9 | 229 / 59 |
| gemma-4-E2B-it | 3.5 | 7.4 (2–7, noisy) | 106 / 39 |
| Llama-3.2-3B-Instruct | 2.7 | 6.1 | 368 / 46 |
| DeepSeek-R1-Distill-Qwen-1.5B | 5.9 | 4.7 | 166 / 50 |
| Phi-4-mini-instruct | 2.2 | 2.8 | 215 / 35 |
| granite-4.0-micro | 2.1 | 4.0 | 258 / 25 |
| Ministral-3-3B-Instruct-2512 | 1.5 | 3.7 | 987 (567-token prompt) / 35 |

CUDA decode after the per-token overhead pass (2026-11-09, `desktop/cuda`: uninitialised op outputs, no repeat_kv, in-place kᵀ, device-side argmax / top-k sampling, allocation-pressure GC): Qwen3.5-0.8B 120, Qwen3.5-2B 86, Coder-3B 54, gemma-3-1b 93, gemma-4-E2B 57, Llama-3.2-3B 60, DeepSeek-R1-1.5B 87, Phi-4-mini 47, granite-4.0-micro 41, Ministral-3-3B 49 tok/s; Llama-3.2-1B 144.

GGUF decode on CUDA (2026-11-09, `desktop/cuda`: lane-cooperative M = 1 kernels for Q4_K / Q5_K / Q6_K, dequant + cuBLAS for prompts of ≥ 8 rows, prefill timed after a device sync): Qwen2-0.5B Q4_K_M 145 tok/s (was 49), Q8_0 153 (61), Llama-3.2-1B Q4_K_M 222 (14; its BF16 runs 147); prefill 1.1–1.8k tok/s.

### Colab L4 / A100

| Workload | Result |
|----------|--------|
| Moshi speech-to-speech (Moshiko Q8 + Mimi, L4) | 58 ms per 80 ms frame through the engine (1.4× real time); model loop 61.9 ms / frame (LM 34.2, depformer 10.7, Mimi 9.8 + 7.2) |
| Z-Image-Turbo 1024², 8 steps (L4) | 1.95 s / step (was 9.5 s): Mixed16 BF16 GEMMs, BF16 tensor-core flash attention (35 TFLOPS), fused silu·mul → BF16, folded norm modulation, best-fit caching pool (no cudaMalloc / cudaFree after the first step); transformer load 8.1 s warm (parallel CPU cast of the F32 checkpoint); PSNR 30.5 dB vs the F32 render |
| Idol, 50 steps, 262,144 Gaussians (L4) | 58–61 s per object + 4.8 s load (153 s before the fused kernels, 428 s in F32; upstream 54.6 s, its sample 53.1 s vs 55–57 s here); step 1.07 s GPU, 60% FP16 flash attention (54 TFLOPS); fox / avocado / robot turntables match their inputs |
| TripoSplat, 20 steps, 262,144 Gaussians (L4) | 25.4–26.1 s per object + 1.3 s load (upstream's pipeline 31.0 s warm); sample 21.7 s vs upstream FP16 28.9 s; four example objects in `scratch/examples/triposplat/` |
| Qwen3.5-9B BF16 heavy test (A100) | 32 s for load + prefill + 16 greedy steps |
| Qwen3.5-27B-FP8, DeepSeek-V2-Lite, GLM-4-9B (A100) | 47–48 s each for load + prefill + 16 decode steps |
| Qwen3.5-27B / Muse Glimmer 30B GGUF Q4 (A100) | 35–42 s each for load + prefill + 16 decode steps |
