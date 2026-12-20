# Light — Roadmap

Open work only, in priority order. What already works is in
[`STATUS.md`](STATUS.md); an item moves there when real weights match the
reference implementation.

---

## 1. Next models

### 1.1 New generator families (first)

Strongest open models outside the plain latent DiT, ranked on the Artificial
Analysis open-weights arena where listed (Qwen-Image 911, FLUX.1 dev 808).

| # | Model | Family | Quality | What is needed | Licence |
|---|-------|--------|---------|----------------|---------|
| 1 | HiDream-O1-Image (8B, + Dev) | Unified pixel-space flow transformer, no VAE, no text encoder | Arena 978, editing, 2048 px | Done, verified on real weights (full and Dev) | MIT |
| 2 | GLM-Image | Autoregressive (GLM-4 9B over VQ tokens) + DiT decoder | Arena 888, best text rendering, editing | Done, verified on real weights | MIT |
| 3 | BitDance-14B | Autoregressive with binary tokens and a small diffusion head | GenEval 0.86, DPG 88.3 (about Qwen-Image) | Qwen3-14B (in Light), binary tokenizer, binary diffusion head | Apache 2.0 |
| 4 | Lumina-DiMOO | Masked discrete diffusion on LLaDA | GenEval 0.88, editing and understanding | LLaDA (in Light), its VQ tokenizer | Apache 2.0 |
| 5 | Helios (14B: Base, Mid, Distilled) | Causal video on Wan | Minute-long video; the distilled one at 17 to 19 FPS on an H100 | Done, verified on real weights (Base, Mid, Distilled) | Apache 2.0 (all three repos and the code) |
| 6 | LongLive-H3 | Causal few-step MiniMax-H3 (LoRAs) | Streams the top open video model | H3 (in Light), causal attention, the LoRAs | H3 licence |
| 7 | NextStep-1.1 (+ Large-Edit) | Autoregressive with a flow head | Best of its kind per its paper | 14B decoder, 157M flow head, its VAE | Apache 2.0 |
| 8 | Emu3.5-Image | Pure next-token image generation, 34B | Claims Nano Banana level; slow | Its VQ tokenizer, the 34B decoder | Apache 2.0 |

Held: HunyuanImage 3.0 (80B, licence excludes EU / UK / KR); GANs, Meissonic,
Switti (below SDXL). Already in Light and at the top of the arena, waiting
for real-weight runs (§2): none.

Sampling tricks, not models: FreeLong++ (training-free, plugs into Wan and
LTX-Video; longer clips with better consistency by fusing a long window's
low frequencies with a short window's detail) is worth one test on Wan past
its trained length. FreeInit is not planned: it re-runs the whole sampling
2 to 3 times and was shown only on older U-Net video models.

### 1.2 Breadth: new kinds of model

Light is a general inference framework: any promising model is worth queuing,
and one of a new kind tests how far Light reaches. In order.

| # | Model | What it is | What it tests in Light | Licence |
|---|-------|------------|------------------------|---------|
| 1 | GenComplete | Indoor scan completion: TRELLIS.2 with LoRAs and scan conditioning | LoRAs on TRELLIS.2 (TRELLIS.2 is in); waiting for its code and weights (README: "coming soon") | None yet |

Looked at and not queued: HappyWan 4 (API only), Botika (closed service),
OrthoSLAM (drone SLAM, mostly geometry). Not found yet: Span-03, MoLT; Span-02 has no open weights on the Hub.

### 1.3 Other models

In order. "Licence" is the weights' licence; non-commercial models are for
comparison only.

| # | Model | What it is | What is needed | Licence |
|---|-------|------------|----------------|---------|
| 2 | LTX-2.5 (encoder, duration head, diffusion decoder, keyframes and motion speed are in) | Video with sound, Gemma 4 text encoder | The decoder's tiled decode for long or large clips; video (multi-frame) conditions and keyframes in the two-stage recipe; the DFR pipelines (keyframes_abs_pos_embedding); the Gemma 4 prompt enhancer | LTX-2 community licence |
| 6 | TTS and voice: the rest of IndicF5's pipeline (IndicF5 and indic-speak are in) | Reference-clip and output clean-up around the ported model | pydub's silence-based clipping of the reference clip and the output's silence removal (Light only trims the edges and cuts the clip at 15 s); pinyin for Chinese text; torchaudio's resampler (Light's own is used) | IndicF5 MIT but gated |
| 14 | Torchvision catalogue (classifiers, FCN / DeepLab v3 / LRASPP, Faster / Mask / Keypoint R-CNN, RetinaNet, FCOS, SSD, SSDlite done) | Video and quantized models | See below | BSD |
| 15 | Loyal 6GB (LoyalAI/loyal-6gb) | Qwen3.8-27B (GGUF `qwen35`, hybrid linear and full attention, in Light) with ternary weights: one 6.16 GB file, 27B on a 16 GB card or a laptop | TQ1_0 dequantization (CPU and CUDA) and the Prism Hadamard input rotation (normalized Walsh-Hadamard in blocks of 1,024 on each listed weight's input, explicit signs applied after: `prism.hadamard.*` keys); check against llama.cpp at its pinned commit with the repo's patch | Apache 2.0 |
| 16 | Muse Glimmer 1.5 30B (meta-models/Muse-Glimmer-1.5-30B) | New checkpoint of Muse Glimmer (text config unchanged: Light's loader reads it); vision tower and video in the release | Real-weight greedy text against transformers (60 GB BF16); the ViT (50 layers, window and full attention) and its projector, then images and video | Apache 2.0 |
| 17 | Caramel-2 (naklecha/caramel-2, 1.1B) | Expressive English TTS (two voices, six tones, pauses, laughs, 48 kHz), released for Apple MLX only | Port from its single `caramel.py`: the 14-layer backbone (LongRoPE), FSQ latent patches, the vocoder and voice embeddings; check against the MLX code on a CPU | Apache 2.0 |
| 18 | Nemotron-Labs Cascade-3-30B-A3B | Agentic-coding MoE on Nemotron 3 Nano (Mamba-2, attention, 128-expert MoE with relu2) | Nemotron-H MoE layers (Light refuses them today), then real weights (63 GB) against its remote code | OpenMDW 1.1 |
| 19 | Dust 9B (Sandflow/dust-research-v1-9b, + 2B, 4B) | Qwen3.5-9B fine-tune that writes Sand3D programs (editable 3D) from photos or text | Stock `qwen3_5` with images (in Light): a real-weight check only; running the programs needs Sand3D (Python), outside Light | CC BY-NC 4.0 |
| 20 | Dexter-1 0.8B (SteelmanLabs) | Computer-use action model on Holo-3.1 / Qwen3.5-0.8B: screen frames, a cursor crop and mouse history in, the next mouse action out | Its pointer, gesture and task-status heads, the fovea crop and history embedding; its server and client are separate | Apache 2.0 |
| 21 | ACE Music V1 Flash (ACE-Music/ACE-Music-V1-Flash) | Song generation: up to 10 min of 48 kHz stereo with vocals in 30 languages; first open model of its kind in Light (the hosted v1 tops the vocal music leaderboard) | The looped Qwen3.5-2B language model (8 middle layers run twice, loop weights), the DSpark drafter, the 2B DiT and the convolutional decoder over 30.72 s windows; its INT8 / INT4 / FP8 folders after BF16 | Community licence: commercial use until USD 500k annual revenue, an "ACE Music" credit, outputs labelled as AI |
| 22 | FLiTo (apple/FLiTo) | One-step image-to-3D: LiTo latent tokens decoded to 3D Gaussians with view-dependent colour, and meshes (0.2 s on a B200) | DINOv2 image encoder, the FLiTo generator, the LiTo tokenizer's decoders (Gaussians, voxels); torch `.ckpt` files (4.1 + 1.1 GB) | Apple research licence (non-commercial) |
| 23 | MiniMax-H3 NVFP4 (nvidia/MiniMax-H3-NVFP4) | NVIDIA's own NVFP4 transformer (43 GB; ModelOpt, weights and static input scales per 16, first and last blocks and the AdaLN projections left in BF16) | Read the ModelOpt NVFP4 layout directly (Light makes its own with `light convert -format nvfp4` today); compare with Light's conversion | H3 licence (regions) |
| 24 | PAN 2 and FastPAN2 (IFM) | World model: video of up to 20 s at 1248×704 from a structured caption and an optional first frame; FastPAN2 is its 8-step distilled student with VSA2 sparse attention | `PAN2Transformer3DModel` (44 blocks, 4 refiner blocks, 97 input channels), Qwen3.5-9B text encoder and Wan 2.2 VAE (both in Light); VSA2 block-sparse attention for the student | Apache 2.0 |
| 25 | MobileWan (Qualcomm-AI-Research/mobilewan) | Wan 2.2 TI2V-5B with 23 % of heads pruned, recurrent hybrid (linear and local) attention and 3-step distillation | The pruned head counts and the hybrid attention; the Wan 2.2 VAE is in Light | BSD 3-Clause Clear + Qualcomm responsible-AI licence (research) |
| 26 | LTX-2.3 / 2.5 single-file checkpoints | Community fine-tunes and merges ship as one ComfyUI-layout file (BF16, FP8, FP8 scaled, INT8) or GGUF (Q4_K_M to Q8_0) | Map the ComfyUI key layout onto Light's LTX-2 transformer, and the GGUF quantized blocks; the rest of the pipeline from the Lightricks repos | Each fine-tune's own |
| 27 | CogVideoX-5B (zai-org) | 2024 text-to-video (49 frames, 720×480), older and below Wan 2.x | 3D full-attention expert transformer, T5-XXL (in Light), its 3D VAE | CogVideoX licence |

**Torchvision catalogue (#14):**
- Classifiers: done (`light classify -model`); quantized (INT8) variants not ported.
- Detection (`light detect`; every torchvision.models.detection builder done): YOLOv8 and v11, YOLOX, DETR, pretrained YOLOv5 weights.
- Segmentation: SAM 2 (FCN, DeepLab v3, LRASPP done: `light segment -model`).
- Video and flow: R3D-18, MC3-18, R(2+1)D-18, MViT, S3D, Swin3D, RAFT.
- Ops still needed: RoI Pool (no torchvision model uses it), INT8 ops for the quantized models; NMS, RoI Align, anchors, box coding and dilated Conv2d are done.

### 1.4 Real-time (for a separate voxel engine)

Upscale and restyle a game's frames live, as DLSS does. The engine supplies
depth, normals, motion vectors and camera jitter, so the models can use them.
Budget: about 1 to 2 ms a frame for upscaling, under 16 ms for everything.

| # | Item | What it is | What it tests in Light | Licence |
|---|------|------------|------------------------|---------|
| 1 | Engine interop (code done: package `realtime`, see STATUS.md; host cost per frame measured, `light upscale -bench N -replay`; left: a run inside the voxel engine on its own device via `UseDevice`, fp16 storage for the nets) | Share GPU memory with an external WebGPU renderer (no copy to the CPU); record a frame's graph once and replay it | Zero-copy textures in and out; per-frame replay with no setup cost on WebGPU (CUDA has graph replay) | - |
| 2 | Per-frame upscalers: FSRCNN, ESPCN, Anime4K-class CNNs | Small super-resolution networks, 1080p to 4K. In progress: FSRCNN, ESPCN and Real-ESRGAN compact done and verified on real weights (`light upscale -bench`; 1080p on an RTX 4090: FSRCNN x2 34 ms, ESPCN x3 7.7 ms); fast WebGPU conv done (tiled WGSL, fused epilogues; FSRCNN x2 1080p about 95 ms replayed on an Intel iGPU, was 1376); left: fp16 (shader-f16), fusing FSRCNN's 56-channel layers (memory-bound), a discrete-GPU WebGPU run against the budget | ms per frame; pixel shuffle; fp16 | yjn870 weights unlicensed; Real-ESRGAN BSD-3 |
| 4 | Multi-style transfer: conditional instance norm, AdaIN | One network, many styles (realistic, neon, night, fantasy); switch or blend with a style vector. In progress: both done (`light stylize -bench`, §2); speed: CIN 1080p about 0.75 s replayed on the Intel iGPU (was 16.7 s), compute-bound at 640 GFLOP a frame, so 16 ms needs a discrete GPU and fp16; styles of our own would need training (not planned) | Real-time conv nets at 1080p; style vectors | kewellcjj BSD-3, pytorch-AdaIN MIT |
| 5 | One-step diffusion restyle: SD-Turbo, SDXL-Turbo, LCM-LoRA in a StreamDiffusion-style pipeline | img2img in 1 to 4 steps with depth ControlNet from the engine; style LoRAs switched or cross-faded at run time | LoRA as a side branch with a live scale (no re-merge); batched denoising across frames; frame-to-frame consistency. **Progress:** live LoRAs, turbo / LCM samplers, SD 2.x layout, `models.Restyler` and `light restyle -bench` done on tiny weights; left: real runs and speed (section 2), StreamDiffusion's stream batch and residual CFG, CUDA fused kernels with live LoRAs (they fall back to the plain path) | SD-Turbo / SDXL-Turbo non-commercial; LCM-LoRA open |
| 6 | Streaming video restyle: StreamDiffusionV2 (Wan-based) | Video-to-video with temporal consistency | Streaming KV caches for video DiTs. **Progress:** causal Wan (block KV cache, sinks, adaptive sink refresh, RoPE rewind and realign), stream batch, motion-aware noise, streaming Wan2.1 VAE encode / decode, model.pt and Wan2.1_VAE.pth loading and `light restyle -model streamdiffusionv2 -bench` done on tiny weights; left: real runs and speed (section 2), TAEHV decoder, CUDA fused path and BF16 activations, multi-GPU pipeline | Apache 2.0 (code and weights) |

## 2. Real-weight runs pending

Code done and tiny-verified; a real run against the reference is left.

| Model | What is left |
|-------|--------------|
| Multi-style transfer (CIN, AdaIN) | Real weights verified (kewellcjj, pytorch-AdaIN). pytorch/examples' saved_models load (candy.pth matches). Left: WebGPU speed on the RTX 5060 Ti (CUDA, RTX 4090, 1080p: CIN 55 ms, AdaIN 77 ms vs 16 ms) |
| Temporal upscaler (TecoGAN, FRVSR) | The released .pth files (Google Drive links in TecoGAN-PyTorch's README, a few MB each; not downloaded: ask first) vs its own test script on Vid4; then speed at 480x270 to 1080p (`light upscale -model tecogan-bd -bench 50 -device webgpu -bench-size 480x270`): on an Intel iGPU (WebGPU, tiled conv, fused epilogues) 160x96 takes about 0.1 s and 480x270 about 1 s a frame, so real time needs a discrete GPU and fp16 |
| LTX-2.5 | Real weights verified (the distilled recipe with the duration head, then the diffusion decoder, vs diffusers): `bash scripts/verify/run_real_port_checks.sh <cache> <out> ltx25` on a 96 GB card, HF_TOKEN with the gated Lightricks/LTX-2.5-Diffusers accepted, about 116 GB (not transformer_full/ or the prompt enhancer). Speed: 0.32 s a step with the fused CUDA blocks, as diffusers. Left: keyframes and motion speed on real weights (the diffusion decoder's config sets `decoder_keyframe_type_embedding`, which Light does not read yet); the linears' bias adds in the GEMM (7 % of a step) |
| LTX-2.3 | One pass rerun with the F32-activation yardstick: each step's velocity within 3.15 % of diffusers with F32 activations (bar 3 %, step 3; diffusers' own BF16 run 7.8 %), the free run 22 % off at step 8, where diffusers' F32-activation and exact-F32 runs differ by 32 %: find the step-3 gap. Two-stage verified; in Light's default arithmetic the spatial recipe's step 9 is 4.1 % (diffusers' BF16 7.1 %) |
| MeshFM | The released .pth (Google Drive) against MeshFM's own code (WebGPU passes on tiny weights) |
| Florence-2 | Real base and large verified; beam search (the cards use 3 beams) is not ported |
| Mirage | Real weights vs swedishembedded/brain's Rust crate (`cargo run` on its CLI; Cactus's own engine is closed): describe JSON, masks and forms on a few photos. TestMirageRealWeights (`LIGHT_MIRAGE_DIR`) checks the tokenizer against the crate's golden encodings |
| Moondream 2 | Real weights verified on the CPU. Left: the GPU run; image encoding is slow on the CPU (about 6 minutes for one photo on 2 cores; check against the repo's own code's time); the reasoning mode, spatial references in a query, LoRA variants and gaze detection are not ported |
| TRELLIS.2 | Real run against its own code (1024_cascade, 12 steps, A100): outputs match (decoded voxels IoU 0.999, mesh vertices and faces within 0.01 %, PBR values 5e-4; DINOv3 tokens 4e-3), but the sparse-structure, LR-shape and shape latents are 15 %, 9 % and 12 % off (bar 8 %; texture 0.7 %): add a teacher-forced pass to tell drift from a bug. Speed: 7 min 17 s against 35.5 s (the shape stage 209 s against 22 s), peak 41.6 GB against 21.3 GB. The reference needs its compiled extensions: the CUDA toolkit on the machine, flash-attn from its wheel. CuMesh remeshing and to_glb's UV bake are not ported |
| Pixal3D | TencentARC/Pixal3D (MIT, about 29 GB: four 1.3B proj-mode flows stored in F32, TRELLIS.2's decoders) with camenduru/dinov3-vitl16-pretrain-lvd1689m and NAF's naf_release.pth against its own inference.py --fov on a GPU; the NAF query map at 1024 px (1024² x 256 F32 on the host) and its 1024² encoder on WebGPU; MoGe-2 camera estimation and the multi-view pipeline are not ported |
| CatVTON | A real try-on of a top with the new mask (`-part top`, its own mask maker's recipe on SegFormer labels) checked by eye against CatVTON's demo |
| StableVITON | VITONHD.ckpt (10 GB) against its own inference.py, with a VITON-HD DensePose map; BF16 memory and speed |
| FitDiT | Real weights (gated, CC BY-NC-SA 4.0) against FitDiT's own code; a DWPose pose image and FitDiT's relaxed mask are inputs Light cannot make yet |
| CatV2TON | A real video vs CatV2TON's code (EasyAnimate V4 XL: 1.7B parameters used, about 7 GB in F32, plus the 512-64K attention and PoseNet); its DensePose video is not made in Light, and the 40-block DiT runs in F32 only |
| Vidu S3 Editing Mini | A real edit vs Vidu's code (BF16 backbone + W8A8 refiner, 38 GB of weights; T5Gemma 9B encoder, 18 GB); ids now match (674); next run: caption states within 2 % with the softcap dropped as Vidu's sdpa does, then the refiner chunks, fed-back latents and video (the refiner has not run in Light on CUDA yet). Avatar Mini: a real run vs Vidu's code (avatar backbone + avatar refiner + DAC audio VAE + wav2vec2-base-960h), checking lip sync; Vidu's torch noise is not reproduced |
| FastWan 2.2 | Quality check against FastVideo |
| Helios (14B) | Real weights verified (text to video, all three). Left: the fused CUDA blocks with the history (never run), speed against diffusers, and -image and -video clips by eye |
| Kandinsky 6.0 Pro distilled | Clips now look right (the video was returned in [-1, 1]); latents still drift to 16% over 10 steps even with diffusers' prompt encodings, while each forced step is within 0.6%; audio 7% off |
| Qwen-Image-Edit | A real run from lightx2v's scaled FP8 2511 file (20 GB), with and without the Lightning merge, vs the BF16 output; speed and memory |
| LocateAnything-3B | Prefill memory and speed at the 25,600-patch limit (replies verified against the release worker: `scripts/verify/ref_ground_real.py`, `cmp_ground_real.py`) |
| FLUX 3 Image Klein | Real run done: one teacher-forced step at 3.1x the first step's error (bar 3x); rerun or check step 3. Rerun: `REDO_REF=1 bash scripts/verify/run_real_image_checks.sh <cache> <out> flux3`; 16 GB card speed runs of it and Ming-Image still to do (VRAM16=1) |
| GLM-Image | Real weights verified (text to image, an edit). Left: speed on a 16 GB card with `-encoder-device cpu -stream` (the decoder on the CPU); not ported: FP8 for the decoder, LoRAs |
| Port check scripts | `run_real_small_checks.sh` (16 GB card): every model verified but IndicF5 (its row). `run_real_port_checks.sh` (96 GB card): OOTDiffusion and the LTX-2 recipes verified, TRELLIS.2 run (its row); left: Vidu S3 (`VIDU_LICENCE_OK=1` where its licence allows), StableVITON and CatV2TON (DensePose inputs, see the scripts); FitDiT not covered (gated) |
| MiniMax-H3 AnyFlow 2.0 | Ref2VA off vs NVlabs/AnyFlow (video 0.079 of the range; T2VA 0.041 is verified): the conditioner already differs (mean 0.238 vs 0.044), but the resized image, pixel patches and rope positions equal diffusers' exactly and the 32B vision tower matches transformers (6e-5): the conditioner's text rows are 1.3% off (relative RMS) but its 578 vision rows 25%: check how the vision features enter Qwen3-VL-32B (the pad rows they replace, the deepstack additions after layers 0 to 2) |
| Wan 2.2 A14B, Lightning 4-step | Real check still off: without the LoRAs step 1 matches (0.07%), with them block 0 is already 0.92% off; diffusers attaches all 400 adapters with the same 0.125 scale as Light, so the cause is elsewhere in the LoRA path |
| Qwen4-35B-A3B, Qwen3.8-Flash-Next, Nemotron-H | Real weights and CUDA. Qwen4 NVFP4: the CUDA kernels, `TestQwen4NVFP4MatchesTransformers` (`scripts/verify/ref_qwen4_nvfp4.py`) and `light bench -preset basalt` pass on real weights, decode at 174 tok/s (247 with MTP) on an RTX 5090; still behind Basalt (294 and 597): int8 dense weights by default, fewer launches a step, and a drafter of several tokens |
| Qwen3-MoE, MiniMax-Text-01 | Real weights vs transformers (tiny weights match): Qwen3-30B-A3B (61 GB BF16) and MiniMax-Text-01 (456B, streamed or quantized) |
| Jais 3 | 0.9B and 7B verified (the reference needs NO_CACHE=1: the remote code's KV cache repeats one token under transformers 5.24); 3.7B and 32B cannot be checked: their repos are no longer on the Hub (only IFM's GGUF copies); NFC normalization is skipped by Light's tokenizer; MoVA-36B-A4B (MoVA attention, softplus gate) and 375B-A23B (MoE, partial RoPE) are not ported |
| Apertus 1.5 | Text verified; left: prefetch should skip the vision and audio tokenizers; image and audio input not ported |
| Qwen3-Omni 30B-A3B | Text verified (BF16); left: an F32 check (needs more than 188 GB of host memory or a split), video input and speech output on real weights, `light voice` wiring (`light run -audio / -image / -speak` only) |
| GLM-5.3 Flash, DeepSeek-V4.1 Flash, Kimi K3.1 | A streamed real run |
| Phi-4 14B (4-bit) | Phi-3-mini GPTQ verified against ref_int4.py; Phi-4-mini's Q4_K_M GGUF against llama.cpp (`scripts/verify/ref_gguf_llamacpp.py`, then TestLLMRealGreedy with LIGHT_LLM_GGUF); Phi-4's Q4_0 GGUF verified; left: stelterlab/phi-4-AWQ (9.1 GB) |
| Kimi-Audio | Real weights against Kimi-Audio's own code (7B decoder in BF16, the 19 GB detokenizer checkpoint of which only the DiT is read) |
| LoopMap | Real weights (gated) against LoopMap's own code; speed and memory with many views (global attention over every token of every view) |
| GLM-4-Voice | The released weights (9B LM in BF16, tokenizer, decoder) against GLM-4-Voice's own code; the GLM-4 tiktoken tokenizer against ChatGLM4Tokenizer; streamed decoding (chunks with the mel prompt, fades and the HiFT source cache) |
| Try-on LoRAs (klein9b-fal / avisw, qwen-edit-tryon) | Real runs: fal's LoRA on FLUX.2 klein base 9B (gated) against fal's examples; FoxBaze's on Qwen-Image-Edit against its ComfyUI workflow (shift 3, 30 steps, CFG 2.5) |
| IndicF5 | Real run fails its bar: the ODE states drift from the official infer_batch_process (reference F32 on the CPU, Light F32 on CUDA; 4e-4 at step 4, 0.05 at step 32, audio within 2e-3): find whether this is CPU-vs-GPU rounding through CFG (rerun with REF_DEVICE=cuda once ref_indicf5_real.py keeps the STFT window on the input's device) or a per-step error (teacher-force each state); then voice cloning by ear and speed |
| indic-speak | Verified (F32); left: sampled speech by ear |
| Parakeet TDT 0.6B v3 | Verified on real weights. Left: audio over 40 s is cut into 40 s chunks (no overlap); NeMo's long-audio local attention is not ported |
| IndicWhisper (Vistaar) | Hindi medium and large and Odia verified; left: transcripts checked by a speaker |
| IndicConformer 600M | The official repo is gated: accept it, download (about 2.5 GB), convert with `python -I scripts/verify/convert_indicconformer.py <snapshot> <converted>` (the ONNX-to-safetensors mapping is untested on the real export: `--dump` lists its names if it fails), reference with `python -I scripts/verify/ref_indicconformer_real.py <out> <snapshot>` (onnxruntime), then `LIGHT_INDICCONFORMER_REF=<out> LIGHT_INDICCONFORMER=<converted> go test ./models -run TestIndicConformerRealMatchesReference -v`; transcripts in a few languages checked by a speaker |
| Breeze TTS 2 | Verified (BF16 and F32); left: listen to the clips and voice cloning (the Mimi-based encoder) |
| NeDO | NeDO's example scenes: self-collision (hash-grid detection and DAT), body-mesh colliders, stitches and volumetric bodies |
| Qwen2.5-Omni (7B, 3B) | 3B and 7B text from audio and image verified (`scripts/verify/ref_qwen25_omni_real.py`, TestQwen25OmniRealMatchesTransformers); left: video in and speech out against transformers; audio, image and speech in `light run` / `serve` (text chat only so far) |
| Greedy LLM checks | chat templates through the engine |
| RWKV v6 Finch 1.6B | Greedy text verified on the CPU and CUDA against BlinkDL's code; left: chat through the engine, a BlinkDL .pth through the engine (no config.json) |
| Restyle (SD-Turbo, SDXL-Turbo, LCM-LoRA; ROADMAP 1.4 item 5) | SD-Turbo and SDXL-Turbo image-to-image verified at F32; on CUDA `light restyle` runs F16 convolutions and GEMMs under F32 streams. A 512 x 512 frame, one UNet call, from captured graphs on an RTX 4090: SD-Turbo 68 ms, 31 with `-tiny-vae`; SDXL-Turbo 106 and 40; with a live style LoRA (nerijs/pixel-art-xl) 112 and 52, on the fused kernels. Left: a cross-fade's UNet as a graph (its weights read on the device). Real runs vs diffusers: latent-consistency/lcm-lora-sdv1-5 (135 MB) and lcm-lora-sdxl (394 MB) on SD 1.5 / SDXL base; a depth ControlNet (diffusers/controlnet-depth-sdxl-1.0-small, 320 MB fp16; lllyasviel/control_v11f1p_sd15_depth, 1.4 GB); two real style LoRAs cross-faded. Speed: `light restyle -model stabilityai/sdxl-turbo -bench 20 -depth depth.png frame.png` (ms per 512 x 512 frame) on CUDA and WebGPU, live LoRAs vs merged |
| StreamDiffusionV2 (ROADMAP 1.4 item 6) | Real run vs the official code: jerryfeng/StreamDiffusionV2 wan_causal_dmd_v2v/model.pt (5.7 GB F32, 1.3B) with Wan-AI/Wan2.1-T2V-1.3B-Diffusers (UMT5, VAE) on a 480 x 832 clip, 2 steps: per-chunk latents and frames. Speed: `light restyle -model streamdiffusionv2 -bench 20 -prompt ... in.mp4` (ms per chunk and per output frame) on CUDA and WebGPU; the paper reports about 16 fps for 1.3B on one H100. The 14B generator (28.6 GB) after that |
| CUDA decode graph | A failed capture now rolls back (TestDecodeGraphFailedCaptureCUDA passes on CUDA); left: the case that showed it, Jais-3-7B with 16-bit weights on a 24 GB card |
| CUDA runs | MiMo and Qwen3.5 speculative decoding speed (GPTQ act-order, DeepSeek routing, MiniMax lightning attention and 4-bit MoE experts pass on tiny weights) |

## 3. Model coverage gaps

- Vision towers: Gemma 3 SigLIP, Gemma 4 audio, Muse Glimmer's ViT, EmbeddingGemma 2 vision / audio.
- Images in the interactive shell, video frames as input.
- Gemma 4 26B-A4B MoE blocks; Nemotron-H MoE layers.
- DeepSeek-V3 MTP layer; Muse Glimmer DFlash drafter.
- Nemotron-Mini-4B from `pytorch_model.bin`.
- SAM mask prompts, SigLIP 2.
- JPEG inputs: Go's decoder differs from Pillow's (libjpeg) on about a quarter of the pixels, up to 43 levels (HiDream-O1-Image's assets/IP_2.jpg); a model fed a JPEG photo sees slightly other pixels than its reference code. PNG inputs match.
- AniGen texture baking, TRELLIS GLB export with baked textures.

## 4. Backends

- **WebGPU:** BF16 / F16 arithmetic; memory on the Intel iGPU (klein 4B runs out); Q8_0 GEMV speed; remaining per-token cost.
- **CUDA:** native FP8 / NVFP4 compute for MiniMax-H3 ran on real weights, 12 % and 20 % less time a step than BF16 (`docs/desktop-checks.md`, 8): more prompts and seeds, small text above all, before `-nvfp4` is advised; whether FP8 weights use `-native-fp` by default; Wan's and the image models' real runs; why a MiniMax-H3 step takes 128 s on an A100 80 GB (profile with `LIGHT_PROFILE_GPU=1`, not run yet); a fused 16-bit GEMM for `matmul_w16`; faster GGUF decode; tensor-core MoE GEMM; paged and varlen attention; F64 einsum on the device; the first GPU run of the new recurrent, vision and F16 kernels (`TestMambaScan`, `TestWKV`, `TestBackendGapsVision`, `TestBackendGapsCUDAHalf`).
- **Host compute left in forwards (CUDA and WebGPU):** Kimi delta rule (`ops.KimiDeltaRule`), deformable conv's column gather (BiRefNet), detection post-processing (RPN / RetinaNet / FCOS scores, box decode, NMS), SegFormer's argmax after upsampling, EnCodec's LSTM recurrence and quantizer, Vocos' inverse STFT (IndicF5, indic-speak), SNAC's quantizer and code lookup, Florence-2's decoder token embedding, MPT's ALiBi bias rebuilt per token.
- **CPU:** small-op prefill cost; row decoders for the remaining GGUF formats; Qwen3.5's delta rule.
- **Other:** IQ / TQ GGUF types, `Unique`, a benchmark harness against Candle / vLLM / llama.cpp, the CUDA column of the kernel matrix (needs a CUDA build), Metal, an ONNX importer.

## 5. Training (on hold)

Inference comes first. When training resumes: autograd for RoPE, GroupNorm,
flash attention, Conv1d / Conv3d and casts on CUDA; `no_grad`; LoRA modules;
mixed precision; a DataLoader; gradient clipping and checkpoints.
