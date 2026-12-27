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
| 3 | BitDance-14B (64x, 16x) | Autoregressive with binary tokens and a small diffusion head | GenEval 0.86, DPG 88.3 (about Qwen-Image) | Verified on real weights (64x). Left: speed (a 1024 px image takes 217 s, the release 39 s on the same card; not profiled yet); the decoder's image steps with an F32 residual stream as the release's autocast keeps them; a run of the 16x repo | Apache 2.0 |
| 4 | Lumina-DiMOO | Masked discrete diffusion on LLaDA | GenEval 0.88, editing and understanding | Done, verified on real weights (`light dimoo`). Left: speed (a 1024 px image takes 757 s; at 512 px 162 s against the release's 28 s on the same card; an understanding answer 968 s, the release 153 s); the release's ML-Cache option (cache_ratio, refresh) | Apache 2.0 |
| 6 | NextStep-1.1 (+ Large-Edit) | Autoregressive with a flow head | Best of its kind per its paper | Done, verified on real weights (both repos). Left: speed (a 512 x 512 image takes 239 s with 1.1, the release 153 s on the same card; Edit 458 s, the release 244 s): the flow head alone takes 164 s for 1.1's 1024 tokens (about 5.7 ms per sampling step; not profiled), and the guidance rows run as separate passes (batch them) | Apache 2.0 |
| 7 | Emu3.5-Image (+ Emu3.5) | Pure next-token image generation, 34B | Claims Nano Banana level; slow | Verified on real weights (BF16, 96 GB card; 0.106 s a token, about 7 min for a default 55 x 73 image). Left: speed (one batch of 2 for the two prompts, as its vLLM path does) and FP8 to fit 48 GB cards. Not ported: DiDA (weights not out), the interleaved tasks (story, howto, explore, vla) of Emu3.5 | Apache 2.0 |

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
| 2 | LTX-2.5 (encoder, duration head, diffusion decoder with tiled decode, keyframes, video conditions in both recipes, motion speed, the DFR recipe are in) | Video with sound, Gemma 4 text encoder | DFR: the Pixel Spatial Upscaler IC-LoRA of the full-size pass (no LTX-2 LoRA loader yet), the spatial epilogue in `light video` and on real weights (tiny weights match); the Gemma 4 prompt enhancer; the tiled decode's speed (2.8x diffusers' time) | LTX-2 community licence |
| 6 | TTS and voice: the rest of IndicF5's pipeline (IndicF5 and indic-speak are in) | Chinese text for the F5 vocabulary | Pinyin for Chinese text (convert_char_to_pinyin: jieba's word cut and pypinyin's TONE3 with tone sandhi; the vocabulary has 1295 pinyin tokens): needs jieba's dictionary (about 350k words) and pypinyin's phrase tables, too large to port faithfully as code; Chinese characters go in as they are. The clean-up around the model and torchaudio's resampler are done | IndicF5 MIT but gated |
| 14 | Torchvision catalogue (classifiers, every video classifier, RAFT optical flow, FCN / DeepLab v3 / LRASPP, Faster / Mask / Keypoint R-CNN, RetinaNet, FCOS, SSD, SSDlite done) | Quantized models | See below | BSD |
| 15 | ACE Music V1 Flash (ACE-Music/ACE-Music-V1-Flash) | Song generation: up to 10 min of 48 kHz stereo with vocals in 30 languages; first open model of its kind in Light (the hosted v1 tops the vocal music leaderboard) | Verified on real weights (see STATUS), streaming windows and the DSpark drafter included. Left: the lm-int8 / lm-int4 / lm-fp8 folders (compressed-tensors: int8 and int4 pack-quantized in groups of 32, int4 with zero points; FP8 E4M3 per channel), and a DSpark round that pays off (in Light it is exact but takes 2x as long as plain decoding: one eager verify forward, a host softmax and top-k per slot) | Community licence: commercial use until USD 500k annual revenue, an "ACE Music" credit, outputs labelled as AI |
| 17 | Caramel-2 (naklecha/caramel-2, 1.1B) | Expressive English TTS (two voices, six tones, pauses, 48 kHz), released for Apple MLX only | Verified on real weights (see STATUS). Left: check the best-of-4 scorer against the release on real weights (scripts/verify/ref_caramel_best_real.py, TestCaramelBestReal); the release's Opus round trip and LUFS meter in the mastering (no pure-Go Opus codec in Light) | Apache 2.0 |
| 18 | PAN 2 (IFM/PAN2) | World model: video of up to 20 s at 1248×704 from a structured caption and an optional first frame | Verified on real weights (text and image to video). Left: FastPAN2's sparse attention (VSA), the guardrail | Apache 2.0 |
| 19 | MiniMax-H3 NVFP4 (nvidia/MiniMax-H3-NVFP4) | NVIDIA's own NVFP4 transformer (41 GB; ModelOpt: blocks 1 and 31-37 and the AdaLN projections left in BF16) | Loads and runs in Light as is (the same layout `light convert -format nvfp4` writes). One forward on seeded inputs (256x448, 17 frames; `TestMiniMaxH3CheckpointsAgree`): video velocity 11.9 % from the BF16 release, Light's own conversion 18.3 % (audio 39 % and 45 %), though Light's weights are nearer (8.6 % vs 12.7 % RMS on a sampled matrix): NVIDIA keeps the sensitive blocks in BF16. Left: keep those blocks in 16-bit in Light's converter, then clips by eye | H3 licence (regions) |
| 20 | FLiTo (apple/FLiTo) | Gaussians, the SDF mesh (`-mesh`) and all four checkpoints (`-ckpt`) verified on real weights (`light flito`); `-decontaminate` and the mesh's vertex colours match the release's code on tiny weights. Left: the demo's PBR mesh (TRELLIS.2 decoders, O-Voxel head) | the PBR mesh: TRELLIS.2's shape and material decoders on LiTo's O-Voxel head | Apple research licence (non-commercial) |
| 21 | CogVideoX (zai-org: 5B, 2B, 1.5) | 2024 text and image to video (49 frames, 720×480; 1.5: 81 frames, 1360×768, 16 fps), older and below Wan 2.x | Verified on the real weights: the 5B, 5B-I2V and 2B (`light video`, `-image`), DDIM and DPM; CogVideoX 1.5 (temporal patches, the ofs embedding) matches diffusers on tiny weights, and its real 5B and 5B-I2V stages teacher-forced. The VAE's tiled decode (diffusers' enable_tiling, used by itself when the whole decode would not fit) matches diffusers; 1.5's whole run at 1360x768 matches diffusers' F32 run when Light runs at F32. Left: with BF16 weights 1.5's whole run is only as close to diffusers' F32 run as diffusers' own BF16 run (0.10 against 0.097; the 5B and 2B runs are within half); the 1.5-I2V's BF16 whole-run latents miss the half-distance bar too (0.038, diffusers' BF16 run 0.057, bar 0.029; its frames pass, and at F32 it matches to 1.2e-5), and its image latents are 0.022 from diffusers' BF16 ones against a fixed 0.02 bar (0.004 from diffusers' F32 encode's, which its BF16 encode is 0.022 from); the tiled decode is 3x slower than diffusers' (37 s against 13 s at F32) | CogVideoX licence |
| 22 | Inkling-2-Mini (thinkingmachines/Inkling-2-Mini) | Looped reasoning MoE with image input: 24 layers of 2304 (128 experts, 8 active), layers 6-17 run 3 times through a rank-64 loop gate; 20 local sliding-window layers with relative-position attention, a short conv, attention residual blocks, softcapped gates and logits; MTP head; 20 GB in BF16 | Verified on real weights (see STATUS). Left: the MTP head (mtp.safetensors) for speculative decoding, which transformers does not implement (no reference yet); video input; a graph-captured decode (decode runs eagerly at about 6.6 tok/s on an RTX 4090) | Apache 2.0 |
| 23 | Cohere Transcribe 2 (CohereLabs/cohere-transcribe-2.0, + -nano) | Speech recognition in 14 languages with word timestamps, language detection, verbatim or clean transcripts, forced alignment; 2B and 450M | Verified on the real 2B and nano weights, long audio and BF16 weights included (see STATUS). Left: the encoder's CPU speed (about 2x PyTorch's time); batching several chunks or files in one pass | Apache 2.0 |
| 24 | Mistral 5 Nano (mistralai/NemoChonk-Nano-95B-A7B-Preview) | MoE, 95B total and 6.7B active, text and image in, 1M context, tunable reasoning effort; one 80-96 GB card | Text model verified against Mistral's vLLM fork and in `light run`. Left: the MTP head (speculative decoding), the Pixtral tower with patch merger (image input), a check on prompts past 2048 tokens (the indexer's top-k selection, FP8 in the fork), a device-position decode path for graph capture, speed | Mistral 5 open-weight licence |
| 25 | Nemotron Dory 2.0 4B (nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16) | Looped LM: Gated DeltaProduct and attention layers, a shared block repeated a chosen number of times at inference | Verified on real weights, CPU and CUDA (see STATUS). Left: CUDA decode graphs (decode runs eagerly: Dory2Cache has no device-position path), the NVFP4 / MXFP8 release, self-speculative decoding (draft at 1 loop; small gain expected, the 1-loop step costing about half a 4-loop one) | OpenMDW 1.1 |
| 26 | NeuTTS Mini 1 (neuphonic/neutts-mini-1) | On-device TTS, 9 languages, streaming, word timings, voice cloning from seconds of audio; 0.4 GB, CPU first | Verified on real weights (see STATUS). Left: speed (about 0.4x real time on 2 CPU cores, the release's runtime 3x: int8 matmuls), the release's ICU text normaliser (dates, money, units, other languages' numbers), the Chinese G2P (its zh_g2p.bin) and Japanese (MeCab) front ends, streaming and long-text splitting | NeuTTS open licence 1.1 (gated) |
| 27 | DeFormer (facebook/DeFormer) | Music source separation into 12 stems in one pass (latent space, time-frequency attention, shared decoder) | Verified on real weights (see STATUS). Left: CPU speed (about 20 min per 4 s window on 8 threads, some 5x slower than torch; a stack sample mid-window sat in nn.SDPA's CPU matmuls, which copy kᵀ row-major and so take the Axpy path of kernels/cpu matmulF32Fast instead of the MatTB register tiles; profile before changing), BF16 on GPU (the release autocasts), the whole-song check of deformer_paper_adv.pt, non-WAV input | CC BY-NC 4.0 |
| 28 | Kyutai STT (kyutai/stt-1b-en_fr, kyutai/stt-2.6b-en) | Streaming speech to text with word timestamps: Mimi codes into a decoder-only transformer that writes text with a fixed delay (0.5 s for the 1B, English and French; 2.5 s for the 2.6B, English) | Verified on real weights, both models (see STATUS). Left: the semantic VAD heads (shipped only in the candle repos); a streaming resampler for live input other than 24 kHz (the file path resamples the whole clip, as the release does); batching several streams; Q8 weights are slower than BF16 on CPU and move two word times by a frame | CC BY 4.0 |
| 29 | HunyuanVideo 1.5 (tencent/HunyuanVideo-1.5, 8.3B) | Text and image to video at 480p and 720p, step-distilled and sparse-attention variants, a 1080p super-resolution stage | Port the transformer, VAE and upsampler against diffusers' HunyuanVideo 1.5 pipelines; one 48 GB card per check; runs must avoid EU, UK and KR machines | Tencent Hunyuan Community (excludes EU, UK, KR) |
| 30 | SkyReels-V2 (Skywork, 1.3B and 14B; T2V, I2V, DF) | Wan 2.1 transformers with Diffusion Forcing: long and extendable video, one noise level per frame chunk | Diffusers' SkyReelsV2 pipelines on top of Light's Wan 2.1: per-frame timesteps, the DF scheduler and video extension; check the 1.3B DF 540P first | Skywork Community |

Someday (too large to check cheaply now, or narrow): MAGI-2 Preview (sand-ai, Apache 2.0; audio and video MoE, 114B total and 6B active, 10 s clips with a 1080p refiner; the release needs 8 Hopper GPUs, a 307 GB repo), ZONOS3-Small (Zyphra, Apache 2.0; one audio-language MoE for TTS, ASR and audio understanding, 61B total and 3.9B active, a 500 GB repo), GLM-5.4 (Z.ai's loop-transformer flagship, 780 GB; a streamed run), Hy4.1-flash (Tencent, 440 GB; licence excludes EU / UK / KR), Magenta RealTime 3 (Google DeepMind, real-time music, CC BY 4.0 weights), ActionMeshV2 and CoWTracker2 (Meta, mesh animation from video and point tracking; non-commercial), GNM v4 / GMR v4 (Google's parametric head model and its regressor).

**Torchvision catalogue (#14):**
- Classifiers: done (`light classify -model`); quantized (INT8) variants not ported.
- Detection (`light detect`; every torchvision.models.detection builder done): YOLOv8 and v11, YOLOX, DETR, pretrained YOLOv5 weights.
- Segmentation: SAM 2 (FCN, DeepLab v3, LRASPP done: `light segment -model`).
- Video and flow: done (every torchvision.models.video classifier: `light classify -model r3d_18 <video>`; RAFT large / small: `light flow`).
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
| Neutrino-8B (FV5 GGUF) | CPU verified against the fork (see STATUS; engine/neutrino_real_test.go). Left: a GPU run (FV5 is widened to F16 there, about 18 GB; native FV5 CUDA kernels would keep it near 4.7 GB); Neutrino-0.6B's pack (the draft; tied FV5B head, no chat template) is untested |
| Multi-style transfer (CIN, AdaIN) | Real weights verified (kewellcjj, pytorch-AdaIN). pytorch/examples' saved_models load (candy.pth matches). Left: WebGPU speed on the RTX 5060 Ti (CUDA, RTX 4090, 1080p: CIN 55 ms, AdaIN 77 ms vs 16 ms) |
| Temporal upscaler (TecoGAN, FRVSR) | The released .pth files (Google Drive links in TecoGAN-PyTorch's README, a few MB each; not downloaded: ask first) vs its own test script on Vid4; then speed at 480x270 to 1080p (`light upscale -model tecogan-bd -bench 50 -device webgpu -bench-size 480x270`): on an Intel iGPU (WebGPU, tiled conv, fused epilogues) 160x96 takes about 0.1 s and 480x270 about 1 s a frame, so real time needs a discrete GPU and fp16 |
| LTX-2.5 | Real weights verified (the distilled recipe with the duration head, then the diffusion decoder, vs diffusers): `bash scripts/verify/run_real_port_checks.sh <cache> <out> ltx25` on a 96 GB card, HF_TOKEN with the gated Lightricks/LTX-2.5-Diffusers accepted, about 116 GB (not transformer_full/ or the prompt enhancer). Speed: 0.32 s a step with the fused CUDA blocks, as diffusers. Left: keyframes and motion speed on real weights (the diffusion decoder's config sets `decoder_keyframe_type_embedding`, which Light does not read yet); the linears' bias adds in the GEMM (7 % of a step) |
| LTX-2.3 | One pass rerun with the F32-activation yardstick: each step's velocity within 3.15 % of diffusers with F32 activations (bar 3 %, step 3; diffusers' own BF16 run 7.8 %), the free run 22 % off at step 8, where diffusers' F32-activation and exact-F32 runs differ by 32 %: find the step-3 gap. Two-stage verified; in Light's default arithmetic the spatial recipe's step 9 is 4.1 % (diffusers' BF16 7.1 %) |
| MeshFM | The released .pth (Google Drive) against MeshFM's own code (WebGPU passes on tiny weights) |
| Mirage | Real weights vs swedishembedded/brain's Rust crate (`cargo run` on its CLI; Cactus's own engine is closed): describe JSON, masks and forms on a few photos. TestMirageRealWeights (`LIGHT_MIRAGE_DIR`) checks the tokenizer against the crate's golden encodings |
| Moondream 2 | Real weights verified on the CPU and CUDA. Left: image encoding is slow on the CPU (about 6 minutes for one photo on 2 cores; check against the repo's own code's time); the reasoning mode, spatial references in a query, LoRA variants and gaze detection are not ported |
| TRELLIS.2 | Real run against its own code (1024_cascade, 12 steps, A100): outputs match (decoded voxels IoU 0.999, mesh vertices and faces within 0.01 %, PBR values 5e-4; DINOv3 tokens 4e-3), but the sparse-structure, LR-shape and shape latents are 15 %, 9 % and 12 % off (bar 8 %; texture 0.7 %): add a teacher-forced pass to tell drift from a bug. Speed: 7 min 17 s against 35.5 s (the shape stage 209 s against 22 s), peak 41.6 GB against 21.3 GB. The reference needs its compiled extensions: the CUDA toolkit on the machine, flash-attn from its wheel. CuMesh remeshing and to_glb's UV bake are not ported |
| Pixal3D | Real weights verified (1024_cascade, `TestPixal3DRealMatchesReference`, `scripts/verify/ref_pixal3d_real.py`). Left: speed (Light's run 186 s against the reference's 29 s on a 48 GB card, peak 32 GB against 28.6 GB), 1536_cascade on the real weights, the NAF query map at 1024 px (1024² x 256 F32 on the host) and its 1024² encoder on WebGPU; MoGe-2 camera estimation and the multi-view pipeline are not ported |
| CatVTON | A real try-on of a top with the new mask (`-part top`, its own mask maker's recipe on SegFormer labels) checked by eye against CatVTON's demo |
| StableVITON | VITONHD.ckpt (10 GB) against its own inference.py, with a VITON-HD DensePose map; BF16 memory and speed |
| FitDiT | Real weights (gated, CC BY-NC-SA 4.0) against FitDiT's own code; a DWPose pose image and FitDiT's relaxed mask are inputs Light cannot make yet |
| CatV2TON | A real video vs CatV2TON's code (EasyAnimate V4 XL: 1.7B parameters used, about 7 GB in F32, plus the 512-64K attention and PoseNet); its DensePose video is not made in Light, and the 40-block DiT runs in F32 only |
| Vidu S3 Editing Mini | A real edit vs Vidu's code (BF16 backbone + W8A8 refiner, 38 GB of weights; T5Gemma 9B encoder, 18 GB); ids now match (674); next run: caption states within 2 % with the softcap dropped as Vidu's sdpa does, then the refiner chunks, fed-back latents and video (the refiner has not run in Light on CUDA yet). Avatar Mini: a real run vs Vidu's code (avatar backbone + avatar refiner + DAC audio VAE + wav2vec2-base-960h), checking lip sync; Vidu's torch noise is not reproduced |
| FastWan 2.2 | Quality check against FastVideo |
| Helios (14B) | Real weights verified (text to video, all three). Left: the fused CUDA blocks with the history (never run), speed against diffusers, and -image and -video clips by eye |
| Kandinsky 6.0 Pro distilled | Clips now look right (the video was returned in [-1, 1]); latents still drift to 16% over 10 steps even with diffusers' prompt encodings, while each forced step is within 0.6%; audio 7% off |
| LocateAnything-3B | Prefill memory and speed at the 25,600-patch limit (replies verified against the release worker: `scripts/verify/ref_ground_real.py`, `cmp_ground_real.py`) |
| Ming-Image | Speed run on a 16 GB card still to do (VRAM16=1 in `scripts/verify/run_real_image_checks.sh`; FLUX 3 Klein's done) |
| GLM-Image | Real weights verified (text to image, an edit). Left: speed on a 16 GB card with `-encoder-device cpu -stream` (the decoder on the CPU); not ported: FP8 for the decoder, LoRAs |
| Port check scripts | `run_real_small_checks.sh` (16 GB card): every model verified but IndicF5 (its row). `run_real_port_checks.sh` (96 GB card): OOTDiffusion and the LTX-2 recipes verified, TRELLIS.2 run (its row); left: Vidu S3 (`VIDU_LICENCE_OK=1` where its licence allows), StableVITON and CatV2TON (DensePose inputs, see the scripts); FitDiT not covered (gated) |
| MiniMax-H3 AnyFlow 2.0 | Ref2VA off vs NVlabs/AnyFlow (video 0.079 of the range; T2VA 0.041 is verified): the conditioner already differs (mean 0.238 vs 0.044), but the resized image, pixel patches and rope positions equal diffusers' exactly and the 32B vision tower matches transformers (6e-5): the conditioner's text rows are 1.3% off (relative RMS) but its 578 vision rows 25%: check how the vision features enter Qwen3-VL-32B (the pad rows they replace, the deepstack additions after layers 0 to 2) |
| Wan 2.2 A14B, Lightning 4-step | Real check still off: without the LoRAs step 1 matches (0.07%), with them block 0 is already 0.92% off; diffusers attaches all 400 adapters with the same 0.125 scale as Light, so the cause is elsewhere in the LoRA path |
| Qwen4-35B-A3B, Qwen3.8-Flash-Next, Nemotron-H | Real weights and CUDA. Qwen4 NVFP4: the CUDA kernels, `TestQwen4NVFP4MatchesTransformers` (`scripts/verify/ref_qwen4_nvfp4.py`) and `light bench -preset basalt` pass on real weights, decode at 174 tok/s (247 with MTP) on an RTX 5090; still behind Basalt (294 and 597): int8 dense weights by default, fewer launches a step, and a drafter of several tokens |
| MiniMax-Text-01 | Real weights vs transformers (tiny weights match; Qwen3-MoE verified): 456B, streamed or quantized |
| Jais 3 | 0.9B and 7B verified (the reference needs NO_CACHE=1: the remote code's KV cache repeats one token under transformers 5.24); 3.7B and 32B cannot be checked: their repos are no longer on the Hub (only IFM's GGUF copies); NFC normalization is skipped by Light's tokenizer; MoVA-36B-A4B (MoVA attention, softplus gate) and 375B-A23B (MoE, partial RoPE) are not ported |
| Apertus 1.5 | Text verified; left: prefetch should skip the vision and audio tokenizers; image and audio input not ported |
| Qwen3-Omni 30B-A3B | Text, video in and speech out checked on real weights against a BF16 reference; left: an F32 check (needs more than 188 GB of host memory or a split; would settle the BF16-against-BF16 gaps: logits 6.8 to 7.6 %, residual codes 85 to 95 % teacher-forced), `light voice` wiring (`light run -audio / -image / -video / -speak` only) |
| GLM-5.3 Flash, DeepSeek-V4.1 Flash, Kimi K3.1 | A streamed real run |
| Kimi-Audio | Long clip and multi-turn checked on real weights; left: 2 of 938 GLM-4-Voice codes on a 75 s clip differ from the release's at VQ near ties (margins 3e-4, 2e-4), and a BF16 multi-turn answer parts at step 23 where the release's BF16 margin is 1.0 (F32 all equal) |
| LoopMap | Real weights (gated) against LoopMap's own code; speed and memory with many views (global attention over every token of every view) |
| GLM-4-Voice | Streamed decoding, long clips and multi-turn verified; left: one code of 420 on a 33.6 s question differs from the release's at a 3-ulp VQ tie, and a greedy BF16 reply to it ran on to 954 speech tokens after 44 text ones (76 s; the release's greedy reply, which parts from Light's at a near tie at token 2, stops at 237): check by ear |
| Try-on LoRAs (klein9b-fal / avisw, qwen-edit-tryon) | Real runs: fal's LoRA on FLUX.2 klein base 9B (gated) against fal's examples; FoxBaze's on Qwen-Image-Edit against its ComfyUI workflow (shift 3, 30 steps, CFG 2.5) |
| IndicF5 | The real run's late-step drift (0.05 at step 32 against the reference on the CPU) is device rounding through CFG: the official code's own F32 runs on the CPU and on CUDA drift 1.2e-2 apart by step 32 (4.9e-4 at step 4, as Light) and their audio 1.3e-2. Left: compare Light on CUDA against a CUDA reference (ref_indicf5_real.py DEVICE=cuda now runs) or relax the late-step bar; then voice cloning by ear and speed |
| indic-speak | Verified (F32); left: sampled speech by ear |
| IndicWhisper (Vistaar) | Hindi medium and large and Odia verified; left: transcripts checked by a speaker |
| IndicConformer 600M | The official repo is gated: accept it, download (about 2.5 GB), convert with `python -I scripts/verify/convert_indicconformer.py <snapshot> <converted>` (the ONNX-to-safetensors mapping is untested on the real export: `--dump` lists its names if it fails), reference with `python -I scripts/verify/ref_indicconformer_real.py <out> <snapshot>` (onnxruntime), then `LIGHT_INDICCONFORMER_REF=<out> LIGHT_INDICCONFORMER=<converted> go test ./models -run TestIndicConformerRealMatchesReference -v`; transcripts in a few languages checked by a speaker |
| Breeze TTS 2 | Verified (BF16 and F32); left: listen to the clips and voice cloning (the Mimi-based encoder) |
| NeDO | NeDO's example scenes: self-collision (hash-grid detection and DAT), body-mesh colliders, stitches and volumetric bodies |
| Qwen2.5-Omni (7B, 3B) | 3B and 7B text from audio and image verified (`scripts/verify/ref_qwen25_omni_real.py`, TestQwen25OmniRealMatchesTransformers); left: video in and speech out against transformers; audio, image and speech in `light run` / `serve` (text chat only so far) |
| Greedy LLM checks | chat templates through the engine |
| RWKV v6 Finch 1.6B | Greedy text verified on the CPU and CUDA against BlinkDL's code; left: chat through the engine, a BlinkDL .pth through the engine (no config.json) |
| Restyle (SD-Turbo, SDXL-Turbo, LCM-LoRA; ROADMAP 1.4 item 5) | SD-Turbo and SDXL-Turbo image-to-image verified at F32; on CUDA `light restyle` runs F16 convolutions and GEMMs under F32 streams. A 512 x 512 frame, one UNet call, from captured graphs on an RTX 4090: SD-Turbo 68 ms, 31 with `-tiny-vae`; SDXL-Turbo 106 and 40; with a live style LoRA (nerijs/pixel-art-xl) 112 and 52, on the fused kernels. Left: a cross-fade's UNet as a graph (its weights read on the device). Real runs vs diffusers: latent-consistency/lcm-lora-sdv1-5 (135 MB) and lcm-lora-sdxl (394 MB) on SD 1.5 / SDXL base; a depth ControlNet (diffusers/controlnet-depth-sdxl-1.0-small, 320 MB fp16; lllyasviel/control_v11f1p_sd15_depth, 1.4 GB); two real style LoRAs cross-faded. Speed: `light restyle -model stabilityai/sdxl-turbo -bench 20 -depth depth.png frame.png` (ms per 512 x 512 frame) on CUDA and WebGPU, live LoRAs vs merged |
| StreamDiffusionV2 (ROADMAP 1.4 item 6) | 1.3B verified at F32 on the CPU against the release's code (TestStreamDiffusionV2RealMatchesReference); left: Light's free run past its first 2 of 6 outputs, a CUDA run (F32 with the stream-batch KV cache needs more than 16 GB), speed with `light restyle -model streamdiffusionv2 -bench 20` on CUDA and WebGPU (the paper reports about 16 fps for 1.3B on one H100), the 14B generator (28.6 GB) |
| CUDA decode graph | A failed capture now rolls back (TestDecodeGraphFailedCaptureCUDA passes on CUDA); left: the case that showed it, Jais-3-7B with 16-bit weights on a 24 GB card |
| CUDA runs | MiMo and Qwen3.5 speculative decoding speed (GPTQ act-order, DeepSeek routing, MiniMax lightning attention and 4-bit MoE experts pass on tiny weights) |

## 3. Model coverage gaps

- Vision towers: Gemma 3 SigLIP, Gemma 4 audio, EmbeddingGemma 2 vision / audio.
- Images in the interactive shell.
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
- **Mixed-precision conversion (`light convert`, any model):** choose which layers stay 16-bit from measured sensitivity, not weight error (H3: Light's NVFP4 weights are nearer than NVIDIA's, 8.6 % vs 12.7 %, but its output is further, 18.3 % vs 11.9 %, because NVIDIA keeps blocks 1 and 31-37 in BF16). Plan: (1) reuse a release's own list when it has one (ModelOpt's `quantization_config.ignore`); (2) otherwise calibrate: run the 16-bit model once on a few inputs (prompts, timesteps) capturing each block's input, quantize one block at a time and measure its output error (block-local, streams on a small card), then rank by error per byte saved and keep the worst in 16-bit within a size budget (`-keep auto`, `-keep-budget 40GB`, or an explicit list), written to the manifest; (3) confirm with `TestMiniMaxH3CheckpointsAgree`-style end-to-end checks; (4) later, pick block scales by output error on the captured activations (AWQ / GPTQ-style) instead of weight MSE. First targets: MiniMax-H3, Wan, Qwen4 NVFP4.
- **CPU:** small-op prefill cost; row decoders for the remaining GGUF formats; Qwen3.5's delta rule.
- **Other:** IQ / TQ GGUF types, `Unique`, a benchmark harness against Candle / vLLM / llama.cpp, the CUDA column of the kernel matrix (needs a CUDA build), Metal, an ONNX importer.

## 5. Training (on hold)

Inference comes first. When training resumes: autograd for RoPE, GroupNorm,
flash attention, Conv1d / Conv3d and casts on CUDA; `no_grad`; LoRA modules;
mixed precision; a DataLoader; gradient clipping and checkpoints.
