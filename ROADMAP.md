# Light — Roadmap

Open work only, in priority order. What already works is in
[`STATUS.md`](STATUS.md); finished items move there (with the evidence in
the commit message) when they meet the validation bar:
top-5 next-token logits vs the reference on a ≥15-token chat prompt with real
weights, greedy agreement, CPU = CUDA.

The inference-first roadmap of 2026-10-27 (items 1–17: SD 1.5, Llama-3,
Phi-3, sliding windows, EmbeddingGemma 2, Gemma 2/3, MoE, Muse Glimmer,
Gated DeltaNet / Qwen3.5, DeepSeek-V2/V3, GLM-4, Nemotron, MiMo, MiniMax,
GPTQ / AWQ) is complete as of 2026-11-08 except for the items below.

---

## 1. Remaining inference roadmap

1. **SDXL base** — done 2026-11-09 (desktop); same primitives as SD 1.5 (CLIP, UNet2DCondition, VAE,
   DDIM), with dual text encoders and a bigger UNet.
2. **Flux on real weights / SD3** — the Flux pipeline (`diffusion.LoadFlux`) is
   verified end to end on a tiny checkpoint; FLUX.1-schnell (12B) still needs
   a real run (Colab, or w16 on a 32 GB host) and a CLI entry point. SD3
   (MMDiT with CLIP-L + CLIP-G + T5) reuses most of it.
3. **INT8 W8A8 GEMM** — done 2026-11-09 (desktop, `ops.MatMulW8A8`); `cublasGemmEx(CUBLAS_COMPUTE_32I)` for
   SmoothQuant-style int8 weights × int8 activations; today int8 is
   per-column weights × F32 activations only (`ops.MatMulInt8`).

## 2. Model coverage gaps

### Vision towers and multimodal input

- **Gemma 3 SigLIP** tower (image input for gemma-3-4b and up; the text path
  skips it today).
- Qwen3.5, Ministral 3 and Gemma 4 images work end to end (2026-11-09);
  next: images in the interactive shell, video frames, ~~Qwen3-VL deepstack~~
  (done 2026-11-29, tiny-verified; next: real Qwen3-VL-2B, WeVisOne-VL). On the
  16 GB-shared Intel iGPU, Ministral 3 and Gemma-4-E2B with an image run
  out of memory (Gemma 4's tower attends over 2520 patches): Q8_0 weights,
  fewer soft tokens or a smaller prompt there.
- Gemma 4 vision / audio towers; Muse Glimmer's 1.8B ViT; EmbeddingGemma 2
  vision / audio towers (text encoders only today).
- CLIP vision tower (SD only has the text tower), SigLIP, DINOv2, Segment
  Anything, Depth Anything v2.

### Large-MoE validation

- **Mixtral** — HF `mixtral` model_type is not routed yet (`block_sparse_moe.*`
  names onto `nn.SparseMoE`); the GGUF MoE metadata path for mixtral
  converters exists but has not been run on a real file.
- **Qwen3.6-35B-A3B** (and Qwen3-30B-A3B: Q4_K_M ≈18 GB is above a 16 GB
  card; run on the A100, or Q3/Q2 / CPU offload).
- Gemma 4 26B-A4B MoE blocks (not implemented).

### Other open model items

- **Pending GPU runs** (code done and CPU-verified; waiting for the Colab
  batch): GPTQ act-order (TinyLlama) on CUDA; DeepSeek V2 group-limited and
  V3 sigmoid routing on CUDA; MiniMax chunked lightning attention on CUDA;
  MiMo MTP speculative decoding speed and acceptance rate
  (`TestGenerateMiMoSpeculativeBF16`); a full engine generation with the
  Muse Glimmer 30B GGUF; 4-bit MoE experts on CUDA; Qwen3.5 speculative
  decoding (`light bench -spec auto,1,2,3 -devices gpu -tokens 256
  Qwen/Qwen3.5-0.8B`, then 2B / 4B), which decides whether `-spec auto`
  becomes the default.
- **Qwen3 dense**: standalone checkpoint (Qwen3-0.6B / 1.7B / 4B) logit check.
- **GLM `glm`** (THUDM/glm-4-9b-chat-hf) on real weights (glm4 is verified,
  `glm` only on the tiny model).
- **Qwen3.8-27B** checkpoint (same architecture as Qwen3.5). Its MTP head
  loads like Qwen3.5's; speculative decoding for image prompts and on WebGPU
  is not done.
- **DeepSeek-V3** MTP layer (not loaded); full-size V2 / V3 are out of reach
  for a real-weight run.
- Muse Glimmer DFlash block-diffusion drafter.
- Phi-4 (14B): needs a 4-bit path (GPTQ / AWQ or a phi3 GGUF loader).
- GPT-2 large / xl: run once on real weights.
- Nemotron-Mini-4B-Instruct / Minitron-4B ship only `pytorch_model.bin`: wire
  `light/pth` into the Nemotron loader.
- Bigger sizes on bigger GPUs: Gemma 3 12B / 27B, Gemma 4 E4B / 12B / 31B
  (quantized path), Whisper beyond tiny.
- LLaDA-8B / Dream-7B (done, F32): a 16-bit or quantized path to fit 16 GB.
- **TTS**: Kokoro-82M done 2026-12-01 (American and British English; other languages need their
  G2P: misaki's ja / zh or an espeak-free phonemizer). Indic Parler-TTS
  done 2026-12-01 (21.8). Next: EnCodec / SNAC codecs, since both emit codec
  tokens. Indic candidates: IndicF5 (AI4Bharat, voice cloning, flow
  matching), Kokoro Hindi voices (needs a Hindi G2P), Veena (Hindi/English,
  Llama + SNAC), MMS-TTS (per-language VITS, CC-BY-NC),
  `bodhan-ai/indic-speak` (Aug 2026, recommended on the Indic Parler card:
  Llama-3.2-3B emitting audio tokens + a Vocos vocoder, 22 Indic languages +
  English with code-mixing; Indic Open Model License, gated; reuses our
  Llama path, needs the token contract and Vocos). Check licences first.
- **Speech-to-speech in one model**: Qwen2.5-Omni / Qwen3-Omni (thinker +
  talker; check Hindi in/out), GLM-4-Voice, Step-Audio (zh/en). Moshi done
  (English).
- Encoders: nomic-bert / modernbert (next on the encoder path), RoBERTa (BERT
  with byte-level BPE + position offset), T5 / Flan-T5 (relative position
  bias), Nemotron-3.5-Embed-1B (after a Ministral-3 backbone).
- Other Candle modules not ported: phi (1 / 1.5 / 2), gemma v1, starcoder2,
  mpt, olmo / olmo2, stable_lm, lfm2, SmolLM3, chatglm / codegeex4,
  mamba / mamba2 / rwkv / recurrent_gemma (SSM scans), distilbert, jina_bert,
  xlm_roberta, marian, blip / llava / moondream / paligemma / pixtral,
  wuerstchen.
- **OpenMythos compatibility** (Phase 11, added 2026-04-20): run
  [OpenMythos](https://github.com/kyegomez/OpenMythos) models on this backend.
- Torchvision catalogue (not started):
  - Classifiers: SqueezeNet (1.0, 1.1), DenseNet (121/161/169/201), GoogLeNet,
    Inception v3 (auxiliary classifiers), ResNeXt (50, 101; grouped conv ready),
    Wide ResNet (50, 101), MnasNet (0.5/1.0/1.3), MobileNet v3 (Small / Large;
    needs SE + h-swish), ShuffleNet v2 (channel shuffle), EfficientNet B0–B7
    and v2 S/M/L (SE, Fused-MBConv), RegNet X/Y, ConvNeXt; Swin Transformer
    (window attention), MaxViT.
  - Detection: YOLOv8, YOLOv11 / v12 (anchor-free, decoupled head), YOLOX
    (SimOTA); Faster R-CNN and Mask R-CNN (need RoI Align), RetinaNet (focal
    loss + FPN), SSD300 / SSDLite320, FCOS, DETR (ViT blocks ready);
    pretrained YOLOv5n weights.
  - Segmentation: FCN (backbone ready), DeepLab v3 (ASPP), LRASPP, SAM / SAM 2.
  - Video: R3D-18 / MC3-18 / R(2+1)D-18 (Conv3d forward exists), MViT v1/v2,
    S3D, Swin3D. Optical flow: RAFT.
  - Quantized torchvision models (GoogLeNet, Inception v3, MobileNet v2/v3,
    ResNet 18/50, ShuffleNet v2): need INT8 tensor ops (§1.4).
  - Missing prerequisites: Squeeze-and-Excitation block, window attention,
    RoI Align / RoI Pool.
  - Llama-2 7B (same loader as Llama-3; needs the checkpoint).

## 3. Next models (2026-11-15, in order)

From Hugging Face downloads / trending per category, weighed by what fits
the laptop (31 GB RAM, Intel iGPU) and the desktop (16 GB GPU) and by what
Light already has. Sizes are BF16 safetensors.

1. **Idol** (image → 3D Gaussians): done (L4, real weights), BiRefNet
   background removal included; ~60 s per object on the L4 vs 55 s upstream
   (attention-bound). Next: BiRefNet speed (25-150 s on CPU vs 15-22 s for
   torch).
2. **Large MoEs** (all tiny-verified 2026-11-15): GLM-5.3 Flash (truncated
   real weights match; decode cache, DSA indexer done) — next engine chat;
   DeepSeek-V4.1 Flash (decode cache, on-demand experts, truncated real-weight
   check done); Kimi K3.1 (decode cache done) — packed MXFP4 (real
   ~2 TB not runnable here). Expert streaming done for all three (tiny);
   next a real streamed run on Colab. Edge0-35B-A3B (Qwen3.5-MoE, MLX 4-bit + LoRA, top-4): real weights = mlx-lm 2026-11-16 (resident and streamed); 4-bit expert slots done (16 slots: heap 4.1 GB after decode); the embedding stays packed and experts are copied once from the mapping (2026-11-29: 16 slots heap 2.5 GB after decode, 1.6-1.7 tok/s; resident load 39 s).
3. **Energraft-EBT-Qwen3-1.7B**: done (real weights match the release's
   code on Colab; `light energraft`).
4. **LLaDA 8B Instruct**, **Dream 7B**: done (real weights match on Colab;
   engine chat).
5. **TRELLIS (image-large, v1)**: done for Gaussians and the mesh (real weights match on
   the L4; `light trellis`). Images without alpha are cut out by BiRefNet (rembg's u2net in TRELLIS). Mesh: FlexiCubes on the CPU, `light trellis -mesh` (OBJ / PLY / vertex-coloured GLB). Next: to_glb (simplify + baked texture).
6. **FLUX.2-klein-4B**: done (real weights on CPU and the L4).
7. **flux-3-image-klein**: text-to-image and editing done (tiny-verified).
   Next: a real-weights run (11 GB DiT + 8.9 GB Qwen3-VL-4B), Lanczos for
   references over 4 MP (one) / 1 MP (several), the prompt upsampler (9B,
   optional).
8. **Image-to-image for every pipeline**: VAE encoder + strength (SDEdit).
   Done for every pipeline (`light image -image -strength`; FLUX.2 also
   takes reference images, FLUX 3 references only) — 2026-11-30.
9. **Z-Image-Turbo**: done (real weights; L4 1.95 s per 1024² step) (most-liked text-to-image; Apache-2.0; 6B single-stream
   DiT, same Qwen3-4B encoder, 8 steps).
10. **LFM3-1.7B**: done 2026-11-11 (CPU, WebGPU). Next: LFM3-VL-2B.
11. **Spark-X2.6-4B**: done 2026-11-11 (CPU; tiny on WebGPU).
12. **Wan2.1-T2V-1.3B**, then **Wan2.2-TI2V-5B** (text / image to video;
   Apache-2.0; UMT5 encoder): the video DiT + 3D VAE path.
   Before it: ~~UMT5~~ (done, tiny-verified), ~~Conv3d at 16-bit / WebGPU
   and a causal 3D VAE with chunked encode / decoding~~ (done, tiny-verified;
   CUDA Conv3d on cuDNN since, real VAE checked on the L4), ~~flow
   UniPC~~ (done), ~~a video writer~~ (done: AVI / GIF, MP4 via ffmpeg), ~~Qwen3-VL deepstack~~ (done, tiny-verified).
   Wan2.1 T2V DiT + pipeline: done, real 1.3B matches diffusers on the L4; step speed
   (F32 7.4 s vs 7.5, BF16 1.5 s vs 1.85) and `light video` done. Wan2.2-TI2V-5B
   (per-frame timesteps, first-frame I2V, `light video -image`): tiny parity done;
   real 5B check on the L4 (`scripts/colab/wan22_check.py`). Wan2.2 A14B (two experts, T2V + I2V, FP8 / streamed blocks): tiny parity and real-weight slices done; next: full-size GPU run vs diffusers and quality renders (needs an A100 / L4).
   Then **MiniMax-H3** (MiniMaxAI, text / frames / reference → video +
   audio; MiniMax H3 Community License, not for EU / UK / KR / US): 33B
   video DiT (66 GB BF16; Comfy-Org repacks 16–21 GB), Qwen3-VL-32B
   encoder (15.7 GB NVFP4), video + audio VAEs. t2va / fl2va tiny-verified
   2026-12-01 (see 21.7).
13. **Qwen-Image-2.1 / Turbo**: text-to-image, editing, FP8 and the few-step
   schedules done (tiny-verified; 7B DiT + Qwen3-VL-8B text, 14 + 17.5 GB
   BF16, about half at FP8). Next: a real run.
14. Quick non-image wins: Kokoro-82M (TTS; done 2026-12-01), Qwen3-Embedding-0.6B,
   Depth-Anything-V2, RMBG-2.0 (background removal; BiRefNet is in, for Idol), Florence-2.
15. **LTX-2.5** (queued): 76 GB DiT + 24 GB encoder; Colab only, after Wan
    proves the video path.
16. **PixelGen** (queued): an SDXL fine-tune; works once SDXL lands
    (desktop).
17. **LocateAnything-3B** (nvidia, NVIDIA License: non-commercial research
    only; not gated; researched 2026-12-01, not started): MoonViT-SO-400M
    (27 x 1152, NaViT-packed, 2D RoPE + bicubic-interpolated learnable
    pos-emb, 2x2 patch merge; images bicubic-resized to <= 25 600 patches)
    -> LayerNorm + 2-layer GELU MLP -> Qwen2.5-3B (36 layers, tied
    embeddings, vocab 152 681 with 1001 coordinate tokens). Parallel Box
    Decoding: each step appends [last token, 5 mask tokens] at shifted
    positions, attends bidirectionally inside that 6-token block, decodes
    a box block by top-k weighted coordinate averages (decode_bbox_avg),
    classifies it (box / point / empty / ref / end: handle_pattern), keeps
    only committed tokens in the KV cache; hybrid mode falls back to AR
    until the next box end. Light has Qwen2 and AR decoding; needed:
    MoonViT, the processor, the block mask in the LM forward, the PBD loop.
    7.5 GB BF16 (fits the laptop on CPU); reference code is the repo's
    custom modeling_*.py (transformers trust_remote_code).
18. **Time-series foundation models** (later, asked 2026-11-23), e.g.
    Google **TimesFM**: a decoder-only patch transformer; needs a
    forecasting API (context window in, horizon and quantiles out) rather
    than chat.
19. **Mirage** (`Cactus-Compute/mirage`, asked 2026-11-24; Apache-2.0, not
    gated): a vision model for image understanding and structured
    extraction (image + text in, text out). The repo ships
    `mirage.safetensors`, a `mirage.cact` file (Cactus's own format) and a
    config; the page gives neither architecture nor size, and its runtime
    is the `cactus-compute` package, so the first step is identifying the
    architecture from the config and the safetensors header, and a
    reference may have to come from that runtime.
20. **Jeveration** (single-pass text-to-image): done 2026-11-29 (released weights match upstream on CPU; `light jeveration`). Next: profile the CPU decision pass (~4x torch), a CUDA run, image-to-image / dense prediction.
21. **Next, in order (2026-11-30)**:
    1. Image editing: done 2026-11-30 (img2img SDXL / Qwen-Image 2.1 /
       FLUX.2, inpainting SD 1.5 / SDXL / FLUX.1 Fill, ControlNet SD 1.5 /
       SDXL / FLUX.1; SD 1.5 inpaint + ControlNet real on the L4). Left:
       FLUX.1 Fill real run (scripted, A100); IP-Adapter: SD 1.5 / SDXL
       tiny-verified 2026-12-01, FLUX.1 (XLabs v1 / v2, + true CFG)
       tiny-verified 2026-12-01; left: real h94 / XLabs runs, Plus (Resampler).
    2. Vision basics: done 2026-11-30 (CLIP / SigLIP zero-shot,
       Depth-Anything-V2, SAM; real weights = transformers on Colab CPU;
       `light classify / depth / segment`). Left: SAM mask prompts, a CUDA
       run, SigLIP 2 / NaFlex.
    3. TripoSplat: done 2026-11-30 (Idol's networks on VAST-AI/TripoSplat's
       files; real weights = upstream on the L4, 26 s per object;
       `light triposplat`). Left: a CPU / WebGPU timing on real weights.
       AniGen (MIT; cuBVH, the non-commercial part, is training-only):
       stage 1 (dual SS flow + sampler + two-branch SS decoder) tiny-verified
       2026-12-01, DSINE normals, elastic SLat flow, SLat mesh /
       skin / skeleton decoders, rig post-processing + skinned GLB, `light
       anigen` 2026-12-01; real weights 2026-12-02; left:
       texture baking. Pixal3D (MIT card; main branch on TRELLIS.2: 1.3B
       DiTs + O-Voxel decoders needing FlexGEMM / CuMesh-style sparse ops,
       paper branch on Direct3D-S2): after TRELLIS.2 itself.
    4. Kokoro-82M TTS: done 2026-12-01 (real weights = kokoro 0.9.4, misaki
       G2P port, `light tts`). Left: a CUDA run, WebGPU speed (RTF 2.3
       here vs CPU 0.3-0.6), British English (gb dictionaries), streaming.
    5. SD3.5, LTX-2 (Colab). LTX-2 partly done 2026-12-01: t2v / i2v + audio
       tiny-verified, `light video`, FP8 converter. Left: the real-weight check
       (scripts/colab/ltx2_check.py + TestLTX2RealMatchesDiffusers), an example,
       CUDA profiling, the latent upsampler (two-stage), LTX-2.3 / 2.5. SD3.5
       tiny-verified 2026-12-01 (Large / Turbo / Medium MMDiT-X, SLG, `light
       image`), img2img 2026-12-01; left: real-weight check (gated repos).
    6. Wan2.2 A14B (two-expert T2V / I2V, FP8 + streamed blocks for 16 GB).
    7. MiniMax-H3: t2va / fl2va tiny-verified 2026-12-01 (DiT, ViT video VAE,
       BigVGAN audio, Qwen3-VL layer 50 + keyframe vision; `light video`
       with a muxed soundtrack). Real run blocked: the licence excludes
       EU / UK / KR / US and Colab VMs are in us-central1 / europe-west4.
       FP8 blocks + streamed blocks + host-precomputed AdaLN rows done
       2026-12-01 (tiny-verified); FP8 converter (make_minimax_h3_fp8_real.py) 2026-12-01. Left: a real run on a host outside
       those (memory / speed numbers), ref2va + the audio encoder.
       2026-12-03: few-step LoRAs, feed-forward slices, -ref-size, staged
       loading, all run on real weights; left: a run on a 16 GB card, why
       slices differ from the whole pass on real weights (rounding?).
    8. Indic Parler-TTS (AI4Bharat, Apache-2.0, ~20 Indian languages) behind
       `light tts -repo`, then a voice-chat loop: streamed STT (Whisper /
       Qwen3-ASR) → chat LLM → TTS sentence by sentence; `/v1/audio/speech`
       and a `light voice` session. Done 2026-12-01 (real weights = parler_tts
       on Colab CPU, greedy 400 / 400 steps equal; RTF 6.1 on 8 vCPU). Left:
       speed (BF16 / CUDA, batched sentences), a real `light voice` run with
       Whisper large-v3 + a chat model, streaming within a sentence.
    9. **MotionBricks** (NVlabs/motionbricks, SIGGRAPH 2026): real-time motion
       in-betweening from 4 context to 1-4 target poses at 30 Hz, for the SOMA
       human (30 joints) or the Unitree G1 robot. ~200M parameters, 0.8 GB a
       skeleton (`nvidia/MotionBricks`, safetensors, ungated): a root module, a
       masked token transformer (16 layers, width 1024) and a VQ-VAE (5 heads x
       16 codes). Code Apache-2.0, weights NVIDIA Open Model Agreement
       (commercial use allowed; the sample clips are evaluation-only). Port the
       three networks from tools/onnx/models, then `light motion` with BVH /
       animated GLB out; small enough for the CPU. The editors and the
       TensorRT / Warp runtime are out of scope. Driving AniGen rigs needs
       retargeting, a follow-up.

## 4. Backends

### CUDA (desktop session)

- `matmul_w16` widens through a pooled F32 scratch + SGEMM (2026-11-11); a
  fused 16-bit GEMM would save the widening pass. Strided inputs for unary ops
  (`neg_f32` refused a narrowed view; Light makes FLUX's halves contiguous).
  PTX targets compute 8.0+: Colab's T4 (7.5) cannot run it, L4 / A100 / H100 can.

### WebGPU

- Opt-in load-time Q8_0 (`-dtype q8_0`) for models whose 16-bit weights
  still do not fit shared memory.
- BF16 / F16 arithmetic (16-bit weights are stored and widened inside the
  matmul since 2026-11-09; activations are F32; no F64 either).
- Memory on the Intel iGPU (open, 2026-11-11): uploads hold ~3 GB of wgpu
  staging per 4 GB written, and FLUX.2-klein's first transformer block adds
  ~8 GB of process commit outside Light's buffer pool (D3D12 and Vulkan
  alike), so klein-4B (7.7 GB on the GPU) runs out of memory; it runs on the
  CPU. Likely also behind Gemma-4-E2B's ~16 GB peak. Next: a per-dispatch
  commit trace to name the op.
- MoE kernels (`moe_gemm`, routing).
- Missing kernels: `conv1d`, `gather`, `cumsum`, compare ops, `clamp`,
  `where`, `flash_attention`.
- Remaining per-token cost after dispatch batching.
- **Perf pass:** the Q8_0 GEMV decodes 35% slower than the 16-bit one on the
  Intel iGPU (granite 2.9 vs 4.4 tok/s) although it reads about half the
  bytes; `q8_0` should beat `w16` once it is vectorised.

### CUDA

- **CUDA graphs / per-token overhead** (desktop) for small models (launch overhead on
  the decode hot path); multi-stream CUDA.
- **Faster GGUF decode kernel** (desktop): `matmul_q` v1 (warp per column, byte loads)
  decodes Qwen2-0.5B at ~17 tok/s vs 31 tok/s F32 cuBLAS — vectorised block
  loads, MMVQ-style int8 dot with Q8 activations, and an MMQ tile path for
  prefill.
- WMMA tensor-core tiles for the MoE grouped GEMM.
- Paged and varlen attention.
- F64 einsum on the device (falls back to the host).

### CPU

- Remaining prefill time is spread over small ops (casts, copies,
  element-wise); Q5_K and the other GGUF formats without a CPU row decoder
  still dequantize per call; Qwen3.5's delta rule on the CPU is unoptimised.

### Other

- IQ / TQ GGUF types (Candle lacks them too).
- `Unique` op.
- Benchmark harness vs Candle / vLLM / llama.cpp, and per-op wall time +
  peak host / GPU memory (requested 2026-10-27; `light bench` covers whole
  models per host).
- Regenerate the CUDA column of the kernel matrix (STATUS.md §3) on a CUDA
  build.
- Metal backend and an ONNX importer (deferred).

## 5. Training / autograd

Deferred until inference parity (user decision 2026-10-27); these block LLM
fine-tuning.

- Autograd for RoPE, GroupNorm, FlashAttention, Conv1d / Conv3d, Cast, and
  the embedding gather on CUDA.
- `no_grad` scope; hooks; in-place safety via the version counter.
- `nn.ModuleList` / `nn.ModuleDict`.
- LoRA modules + a fine-tune-Qwen example.
- Mixed-precision training (BF16 weights, F32 master copy, loss scaling /
  grad scaler).
- DataLoader.
- Gradient clipping, Adafactor, checkpoint save / load helper (AdamW +
  cosine polish).
- Training recipes: ResNet-50 ImageNet-style (synthetic 1k-class smoke test
  first), MobileNet v2 + grouped-conv backward gradcheck, ViT-B/16 fine-tune
  on a small classification set, YOLOv5n on a small detection benchmark
  (needs box loss + assigners).

---

## Candidates: open-weight releases Jun–Oct 2026

Web survey of 2026-10-27, filtered for a single 16 GB GPU. Items marked
*[unverified]* rest on secondary sources; check the model card before
implementing. Already done from this survey: Qwen3.5 architecture (covers
Qwen3.6 / 3.8), Muse Glimmer 30B, Mellum 2.1, EmbeddingGemma 2, Qwen3-ASR.

| Model | Month | Size | What it needs from us | License | Fits 16 GB |
|-------|-------|------|-----------------------|---------|------------|
| **Qwen4-35B-A3B** (`Qwen/Qwen4-35B-A3B`, +FP8), **Qwen3.8-Flash-Next** (`qwen4_exp`) | Dec / Aug | 35B-A3B + 20B n-gram embedding + 2B MTP | Qwen3.5 MoE's Gated DeltaNet and experts (implemented) plus an indexer-based sparse attention (budget 2,048 tokens), 4-branch hyper-connections, n-gram per-layer embedding, its own tokenizer; references: transformers `qwen4_exp`, `qwen4_moe` (5.26+) | Apache-2.0 / other | Q4 with expert streaming |
| **Qwen3.8-27B** (`Qwen/Qwen3.8-27B`, +FP8) | Aug | 27B dense (+1B ViT) | Same hybrid stack as Qwen3.5 (implemented); checkpoint validation, MRoPE + vision tower for images, MTP head | Apache-2.0 | Q4 only |
| **Jais 3** (`inception42/Jais-3-*`) | Oct | 0.9B / 3.7B / 7B / 32B, 36B-A4B MoE | custom `k2_horizon` arch, `trust_remote_code` *[arch unverified]* | Apache-2.0 | 0.9B–7B BF16 |
| **Apertus 1.5** (`swiss-ai/Apertus-v1.5-8B`) | Jul | 8B / 70B | xIELU activation, 262K ctx *[1.5 details unverified]* | Apache-2.0 (gated) | 8B BF16 |
| **Nemotron 3.5 Embed-1B / Rerank-8B** (`nvidia/Nemotron-3.5-*`) | Oct | 1B / 8B | Bidirectional Ministral-3 tower (+ Pixtral vision encoder), mean pool + MLP head | OpenMDW-1.1 | yes |
| **WeVisOne-VL 2B/4B** (`tencent/WeVisOne-VL-2B`) | Oct | 2.4B / 4.8B | Qwen3-VL base + box-guided query decoder + mask head (detection, grounding, OCR, segmentation); needs the Qwen3-VL tower | Apache-2.0 | yes |
| **Qwen-Image-2.1** (`Qwen/Qwen-Image-2.1`) | Sep | 7B DiT | 32 single-stream DiT layers, Qwen3-VL-8B text encoder, 64-ch VAE *[encoder/VAE from secondaries]* | Qwen Research (non-commercial) | FP8 |
| MiniMax-H3-Image: real weights | Nov | 33B DiT | done on tiny pipelines (STATUS); to do: vs diffusers on CUDA, speed and memory on a 16 GB card | excludes EU / UK / KR / US | FP8, streamed |
| Qwen-Image-2.1: real weights | Nov | 7B DiT | done on tiny pipelines (STATUS); to do: FP8 and a 4-step LoRA vs diffusers on CUDA, speed and memory on a 16 GB card, Turbo | Qwen Research (non-commercial) | FP8 |
| Ming-Image-0.2-Design: real weights | Nov | 6B DiT | done on tiny models (STATUS); to do: vs the release's code on CUDA, speed and memory on a 16 GB card. Editing needs the Qwen2.5-VL vision tower and its projection, image tokens in the prompt, the VAE encoder and the reference's latents as extra frames; Ming-Image-0.1-Design-Layer (layer decomposition) also learned pad tokens and several output frames. Ling-lite 2 as a chat model needs a KV cache, its LM head and its chat template | MIT | FP8: DiT 6.2 GB, encoder 16 GB streamed |
| **Nemotron 3 Nano 4B** (`nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16`) | Mar | 4B | Done (tiny-verified), with Nano 9B v2; real weights and CUDA timing next. 30B-A3B and larger are refused: they need `nemotron_h`'s MoE layers (sigmoid top-k router with group limits, shared expert; latent projections from Super on) | NVIDIA open model | yes |
| Krea 2: real weights | Jun | 12.8B DiT | done on tiny pipelines (STATUS); to do: Turbo vs diffusers on CUDA, fused block kernels | restrictive, gated | FP8 ~12.3 GB |
| Ideogram 4.0 | Jun | 9.3B DiT | architecture not checked yet | restrictive | |
| Breeze TTS 2 (`BreezeBlue/Breeze-TTS-2`) | Aug | 3B | arch undisclosed | non-commercial | yes |

Too large for this box, for awareness: Kolibri-1 (Aleph Alpha, 78B-A3.5B),
GLM-5.3-Flash (320B-A18B), DeepSeek V4.1-Flash (552B), Kimi K3, Mistral
Large 4, Muse Spark Open (816B). No Phi-5, SmolLM4, OLMo 4, Gemma 5, new
Granite, YOLO27 weights, SAM 4 or open Whisper successor were found in the
window (Gemma 4 and Granite 4.1 were April; YOLO26 January).
