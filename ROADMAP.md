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
| 1 | HiDream-O1-Image (8B, + Dev) | Unified pixel-space flow transformer, no VAE, no text encoder | Arena 978, editing, 2048 px | Done: Dev verified on real weights; the full model's real run remains | MIT |
| 2 | GLM-Image | Autoregressive (GLM-4 9B over VQ tokens) + DiT decoder | Arena 888, best text rendering, editing | GLM-4 decoder, X-Omni VQ tokenizer, CogView4-style DiT with a glyph encoder | MIT |
| 3 | BitDance-14B | Autoregressive with binary tokens and a small diffusion head | GenEval 0.86, DPG 88.3 (about Qwen-Image) | Qwen3-14B (in Light), binary tokenizer, binary diffusion head | Apache 2.0 |
| 4 | Lumina-DiMOO | Masked discrete diffusion on LLaDA | GenEval 0.88, editing and understanding | LLaDA (in Light), its VQ tokenizer | Apache 2.0 |
| 5 | Helios (14B, distilled) | Causal real-time video on Wan | Minute-long video at 17 to 19 FPS on an H100 | Wan VAE and UMT5 (in Light), pyramid and DMD schedulers | Apache 2.0 (to confirm) |
| 6 | LongLive-H3 | Causal few-step MiniMax-H3 (LoRAs) | Streams the top open video model | H3 (in Light), causal attention, the LoRAs | H3 licence |
| 7 | NextStep-1.1 (+ Large-Edit) | Autoregressive with a flow head | Best of its kind per its paper | 14B decoder, 157M flow head, its VAE | Apache 2.0 |
| 8 | Emu3.5-Image | Pure next-token image generation, 34B | Claims Nano Banana level; slow | Its VQ tokenizer, the 34B decoder | Apache 2.0 |

Held: HunyuanImage 3.0 (80B, licence excludes EU / UK / KR); GANs, Meissonic,
Switti (below SDXL). Already in Light and at the top of the arena, waiting
for real-weight runs (§2): Ming-Image-0.2-Design.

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
| 2 | LTX-2.5 (encoder, duration head, diffusion decoder, keyframes and motion speed are in) | Video with sound, Gemma 4 text encoder | A CUDA neighbourhood-attention kernel (the decoder's attention runs on the CPU under CUDA) and the decoder's tiled decode for long or large clips; video (multi-frame) conditions and keyframes in the two-stage recipe; the DFR pipelines (keyframes_abs_pos_embedding); the Gemma 4 prompt enhancer | LTX-2 community licence |
| 6 | TTS and voice: the rest of IndicF5's pipeline (IndicF5 and indic-speak are in) | Reference-clip and output clean-up around the ported model | pydub's silence-based clipping of the reference clip and the output's silence removal (Light only trims the edges and cuts the clip at 15 s); pinyin for Chinese text; torchaudio's resampler (Light's own is used) | IndicF5 MIT but gated |
| 9 | Mirage (Cactus-Compute/mirage, 54M, F32 safetensors) | Image understanding and extraction: scene, boxes, masks, OCR and forms as JSON | Its own architecture: conv stem, 16 HConvGLU blocks (65-tap conv), 12 attention layers with registers, a dense box / mask head, a CTC text reader, an 8-layer decoder (4 hyper-connection lanes, engram n-gram memory, Hadamard MLP); the tokenizer is only in mirage.cact. No official model code: Cactus runs it in a closed engine (libcactus); the only open code is an unofficial Rust port, swedishembedded/brain crates/mirage (Apache 2.0). Port from that crate, then check end to end against the vendor engine | Apache 2.0 |
| 13 | Breeze TTS 2 (PixelGen and Ideogram 4 done) | Taiwanese Mandarin TTS | Breeze TTS 2 (MediaTek BreezeBlue): CSM-style backbone and depth decoder, T5Gemma2 text encoder, Qwen3-TTS-Tokenizer-12Hz decoder (not in Light) | Breeze TTS 2 weights non-commercial |
| 14 | Torchvision catalogue (classifiers, FCN / DeepLab v3 / LRASPP, Faster / Mask R-CNN, RetinaNet, FCOS done) | SSD, SSDlite, Keypoint R-CNN, MobileNet Faster R-CNN, video and quantized models | See below | BSD |
| 15 | Candle modules not ported | moondream; mamba and rwkv on CUDA (the scan and WKV kernels are CPU and WebGPU only) | Moondream 2 has no transformers model (its Hub code needs trust_remote_code), so there is no reference to check against; CUDA kernels | Varies |

**Torchvision catalogue (#14):**
- Classifiers: done (`light classify -model`); quantized (INT8) variants not ported.
- Detection (`light detect`; Faster / Mask R-CNN ResNet-50 FPN v1 / v2, RetinaNet v1 / v2, FCOS done): SSD300 VGG16 and SSDlite320 MobileNet v3 (DefaultBoxGenerator, L2Norm, extra blocks, fixed-size transform), Keypoint R-CNN (heatmaps_to_keypoints needs a bicubic resize), Faster R-CNN MobileNet v3 FPN (320 and full), YOLOv8 and v11, YOLOX, DETR, pretrained YOLOv5 weights.
- Segmentation: SAM 2 (FCN, DeepLab v3, LRASPP done: `light segment -model`).
- Video and flow: R3D-18, MC3-18, R(2+1)D-18, MViT, S3D, Swin3D, RAFT.
- Ops still needed: RoI Pool (no torchvision model uses it), INT8 ops for the quantized models; NMS, RoI Align, anchors, box coding and dilated Conv2d are done.

### 1.4 Real-time (for a separate voxel engine)

Upscale and restyle a game's frames live, as DLSS does. The engine supplies
depth, normals, motion vectors and camera jitter, so the models can use them.
Budget: about 1 to 2 ms a frame for upscaling, under 16 ms for everything.

| # | Item | What it is | What it tests in Light | Licence |
|---|------|------------|------------------------|---------|
| 1 | Engine interop | Share GPU memory with an external WebGPU renderer (no copy to the CPU); record a frame's graph once and replay it | Zero-copy textures in and out; per-frame replay with no setup cost on WebGPU (CUDA has graph replay) | - |
| 2 | Per-frame upscalers: FSRCNN, ESPCN, Anime4K-class CNNs | Small super-resolution networks, 1080p to 4K. In progress: FSRCNN, ESPCN and Real-ESRGAN compact done (`light upscale -bench`, §2); left: fp16, a fast conv kernel to reach the budget | ms per frame; pixel shuffle; fp16 | yjn870 weights unlicensed; Real-ESRGAN BSD-3 |
| 3 | Temporal upscaler | A small network that reprojects the last output with motion vectors and blends it with the new low-resolution frame (DLSS-style). No open weights found: needs training on the engine's own renders | grid_sample warping, history buffers | Own |
| 4 | Multi-style transfer: conditional instance norm, AdaIN | One network, many styles (realistic, neon, night, fantasy); switch or blend with a style vector. In progress: both done (`light stylize -bench`, §2); left: speed; styles of our own would need training (not planned) | Real-time conv nets at 1080p; style vectors | kewellcjj BSD-3, pytorch-AdaIN MIT |
| 5 | One-step diffusion restyle: SD-Turbo, SDXL-Turbo, LCM-LoRA in a StreamDiffusion-style pipeline | img2img in 1 to 4 steps with depth ControlNet from the engine; style LoRAs switched or cross-faded at run time | LoRA as a side branch with a live scale (no re-merge); batched denoising across frames; frame-to-frame consistency. **Progress:** live LoRAs, turbo / LCM samplers, SD 2.x layout, `models.Restyler` and `light restyle -bench` done on tiny weights; left: real runs and speed (section 2), StreamDiffusion's stream batch and residual CFG, CUDA fused kernels with live LoRAs (they fall back to the plain path) | SD-Turbo / SDXL-Turbo non-commercial; LCM-LoRA open |
| 6 | Streaming video restyle: StreamDiffusionV2 (Wan-based) | Video-to-video with temporal consistency | Streaming KV caches for video DiTs | Apache 2.0 |

## 2. Real-weight runs pending

Code done and tiny-verified; a real run against the reference is left.

| Model | What is left |
|-------|--------------|
| Real-time upscalers (FSRCNN, ESPCN, Real-ESRGAN compact) | Real weights vs the reference scripts: yjn870 fsrcnn_x2/x3/x4.pth and espcn_x3.pth (Dropbox, kB each), realesr-animevideov3.pth (2.5 MB) and realesr-general-x4v3.pth (4.9 MB) from Real-ESRGAN v0.2.5.0, on a few images; speed: `light upscale -model fsrcnn-x2 -bench 100 -device webgpu` (and espcn-x3, realesr-animevideov3 at -bench-size 960x540) on the RTX 5060 Ti vs the 1 to 2 ms budget |
| Multi-style transfer (CIN, AdaIN) | Real weights vs the reference code: kewellcjj's 19-style .model (6.8 MB, PyTorch 0.4 save), pytorch/examples saved_models (26 MB), pytorch-AdaIN decoder.pth (14 MB) and vgg_normalised.pth (80 MB); speed: `light stylize -model cin -bench 50 -device webgpu` and `-model adain` vs 16 ms |
| PixelGen | PixelGen-XL-16-256 (2.7 GB) and PixelGen-XXL-16-512-t2i (4.5 GB plus Qwen3-1.7B, 3.4 GB) against PixelGen's own code; its conditioner casts the Qwen3 features to BF16 |
| torchvision classifiers | Real .pth files (e.g. resnet50, efficientnet_b0, convnext_tiny, vit_b_16, swin_t, maxvit_t; CPU is fine) vs torchvision: `python -I scripts/verify/ref_torchvision_real.py <weights dir> <out dir>`, then `LIGHT_TV_WEIGHTS=<weights dir> LIGHT_TV_REF=<out dir> go test ./models -run TestTorchvisionReal -v` |
| torchvision detection and segmentation | Real .pth files (e.g. maskrcnn_resnet50_fpn_v2, retinanet_resnet50_fpn_v2, fcos_resnet50_fpn, deeplabv3_resnet50, lraspp_mobilenet_v3_large; CPU is fine) vs torchvision: `python -I scripts/verify/ref_torchvision_det_real.py <weights dir> <out dir>`, then `LIGHT_TV_WEIGHTS=<weights dir> LIGHT_TV_DET_REF=<out dir> go test ./models -run TestTorchvisionDetReal -v` |
| LTX-2.5 | Ready, not run: `bash scripts/verify/run_real_port_checks.sh <cache> <out> ltx25` on a 96 GB card (HF_TOKEN with the gated Lightricks/LTX-2.5-Diffusers accepted; about 72 GB: the distilled DiT, Gemma 4 Unified, the duration head and the diffusion decoder, not transformer_full/): the distilled recipe with the duration head, then the diffusion decoder, vs diffusers |
| LTX-2 upsamplers, LTX-2.3 | Real runs: two-stage with ltx-2-spatial-upscaler-x2 and the temporal upscaler (converted to diffusers), diffusers/LTX-2.3-Distilled-Diffusers vs diffusers |
| MeshFM | The released .pth (Google Drive) against MeshFM's own code (WebGPU passes on tiny weights) |
| RMBG-2.0 | The gated weights (CC BY-NC 4.0) against Bria's birefnet.py: the matte for a few photos, CPU and GPU |
| Florence-2 | Real base and large verified; beam search (the cards use 3 beams) is not ported |
| TRELLIS.2 | TRELLIS.2-4B (4 x 1.3B flows, gated DINOv3) against its own code on a GPU; speed and memory with up to 49k voxel tokens and millions of output voxels; CuMesh remeshing and to_glb's UV bake are not ported |
| Pixal3D | TencentARC/Pixal3D (MIT, about 29 GB: four 1.3B proj-mode flows stored in F32, TRELLIS.2's decoders) with camenduru/dinov3-vitl16-pretrain-lvd1689m and NAF's naf_release.pth against its own inference.py --fov on a GPU; the NAF query map at 1024 px (1024² x 256 F32 on the host) and its 1024² encoder on WebGPU; MoGe-2 camera estimation and the multi-view pipeline are not ported |
| CatVTON | A real try-on of a top with the new mask (`-part top`, its own mask maker's recipe on SegFormer labels) checked by eye against CatVTON's demo |
| Leffa | The real virtual_tryon.pth (7.2 GB) vs Leffa's code; a DensePose map and Leffa's agnostic mask (SCHP parser + OpenPose) are not made in Light yet |
| OOTDiffusion (hd, dc) | Real weights (two 3.4 GB F32 UNets per model, the .bin VAE and text encoder, CLIP-L) vs its pipeline on a GPU; its own masks (OpenPose arms and the ATR / LIP parsers) are not ported: Light's clothes parser or -mask stand in |
| StableVITON | VITONHD.ckpt (10 GB) against its own inference.py, with a VITON-HD DensePose map; BF16 memory and speed |
| WeVisOne-VL 2B / 4B | tencent/WeVisOne-VL-2B (4.9 GB) and the mask_decoder.pt sidecar against the release's engine (transformers backend, F32 on the CPU): replies for each task, the `<OBJ>` states and the mattes; Light's greedy decoding has no repetition penalty (the release uses 1.05) |
| FitDiT | Real weights (gated, CC BY-NC-SA 4.0) against FitDiT's own code; a DWPose pose image and FitDiT's relaxed mask are inputs Light cannot make yet |
| IDM-VTON | A real try-on vs IDM-VTON's code (try-on UNet a 12 GB F32 .bin, garment UNet 10 GB; CC BY-NC-SA 4.0); the DensePose map comes from detectron2 |
| CatV2TON | A real video vs CatV2TON's code (EasyAnimate V4 XL: 1.7B parameters used, about 7 GB in F32, plus the 512-64K attention and PoseNet); its DensePose video is not made in Light, and the 40-block DiT runs in F32 only |
| Vidu S3 Editing Mini | A real edit vs Vidu's code (BF16 backbone + W8A8 refiner, 38 GB of weights; T5Gemma 9B encoder, 18 GB); check T5Gemma's tokenizer adds the same special tokens. Avatar Mini: a real run vs Vidu's code (avatar backbone + avatar refiner + DAC audio VAE + wav2vec2-base-960h), checking lip sync; Vidu's torch noise is not reproduced |
| FastWan 2.2 | Quality check against FastVideo |
| Kandinsky 6.0 Pro distilled | Clips now look right (the video was returned in [-1, 1]); latents still drift to 16% over 10 steps even with diffusers' prompt encodings, while each forced step is within 0.6%; audio 7% off |
| Qwen-Image-Edit | A real run from lightx2v's scaled FP8 2511 file (20 GB), with and without the Lightning merge, vs the BF16 output; speed and memory |
| LocateAnything-3B | nvidia/LocateAnything-3B (7.6 GB BF16, NVIDIA License, non-commercial) against the release worker on a few images in hybrid mode, greedy; prefill memory and speed at the 25,600-patch limit |
| FLUX 3 Image Klein, Ming-Image | Real runs done (Qwen-Image 2.1, Krea 2 and MiniMax-H3-Image passed). FLUX 3: one teacher-forced step at 3.1x the first step's error (bar 3x); rerun or check step 3. Ming: prompt states 11% off the reference with both sides at BF16; find where. Rerun: `REDO_REF=1 H3_LICENCE_OK=1 bash scripts/verify/run_real_image_checks.sh <cache> <out> flux3 ming_image`; 16 GB card speed runs still to do (VRAM16=1) |
| Ideogram 4 | Real weights vs diffusers, speed and memory on a 16 GB card. Ready, not run: on a 96 GB card, `HF_TOKEN=<token> bash scripts/verify/run_real_image_checks.sh <cache> <out> ideogram4` (ideogram-ai/ideogram-4-fp8, gated, a 27.5 GB download); pairs scripts/verify/ref_ideogram4_real.py with diffusion/ideogram4_real_test.go, then reruns Light with LIGHT_REAL_VRAM_GB=16; table in <out>/summary.md |
| Small ports (RMBG-2.0: needs access to the gated repo; IndicF5 and indic-speak: new; the rest verified) and large ports (Vidu S3, IDM-VTON, Leffa, CatVTON, LTX-2.3 and upsamplers, TRELLIS.2, OOTDiffusion, StableVITON, CatV2TON) | Ready, not run: `bash scripts/verify/run_real_small_checks.sh <cache> <out>` on a 16 GB card and `bash scripts/verify/run_real_port_checks.sh <cache> <out>` on a 96 GB one (VIDU_LICENCE_OK=1 adds Vidu S3 where its licence allows; StableVITON and CatV2TON need DensePose inputs, see the scripts); table in <out>/summary.md. FitDiT not covered (gated) |
| MiniMax-H3 AnyFlow 2.0 | Ref2VA off vs NVlabs/AnyFlow (video 0.079 of the range; T2VA 0.041 is verified): the conditioner already differs (mean 0.238 vs 0.044), but the resized image, pixel patches and rope positions equal diffusers' exactly and the 32B vision tower matches transformers (6e-5): the conditioner's text rows are 1.3% off (relative RMS) but its 578 vision rows 25%: check how the vision features enter Qwen3-VL-32B (the pad rows they replace, the deepstack additions after layers 0 to 2) |
| Wan 2.2 A14B, Lightning 4-step | Real check still off: without the LoRAs step 1 matches (0.07%), with them block 0 is already 0.92% off; diffusers attaches all 400 adapters with the same 0.125 scale as Light, so the cause is elsewhere in the LoRA path |
| Qwen4-35B-A3B, Qwen3.8-Flash-Next, Nemotron-H | Real weights and CUDA |
| Jais 3 | inception42/Jais-3-0.9B and -7B vs the remote code (K2HorizonForCausalLM); NFC normalization is skipped by Light's tokenizer; MoVA-36B-A4B (MoVA attention, softplus gate) and 375B-A23B (MoE, partial RoPE) are not ported |
| Apertus 1.5 | swiss-ai/Apertus-v1.5-8B (gated) vs transformers main (Apertus1p5); prefetch should skip the vision and audio tokenizers; image and audio input not ported |
| Qwen3-Omni 30B-A3B | Real weights (70 GB) vs transformers on a GPU; `light voice` wiring (`light run -audio / -image / -speak` only) |
| GLM-5.3 Flash, DeepSeek-V4.1 Flash, Kimi K3.1 | A streamed real run |
| GPT-2 large, xl | `scripts/colab/llm_greedy_check.py openai-community/gpt2-large <out>`, then TestLLMRealGreedy (3.2 GB; gpt2-xl 6.4 GB) |
| Phi-4 14B (4-bit) | Small first: kaitchup/Phi-3-mini-4k-instruct-gptq-4bit (2.3 GB, fused 4-bit phi3) against ref_int4.py, and unsloth/Phi-4-mini-instruct-GGUF Q4_K_M (2.5 GB) against llama.cpp; then microsoft/phi-4-gguf phi-4-Q4_0.gguf (8.4 GB) and stelterlab/phi-4-AWQ (9.1 GB) |
| Mixtral | Small first: Isotonic/TinyMixtral-4x248M-MoE (2.8 GB) with `scripts/colab/llm_greedy_check.py`, then TestLLMRealGreedy; later Mixtral-8x7B-Instruct-v0.1 (93 GB BF16: LIGHT_EXPERT_SLOTS, or a Q4_K_M GGUF of 26 GB) |
| Kimi-Audio | Real weights against Kimi-Audio's own code (7B decoder in BF16, the 19 GB detokenizer checkpoint of which only the DiT is read) |
| LoopMap | Real weights (gated) against LoopMap's own code; speed and memory with many views (global attention over every token of every view) |
| GLM-4-Voice | The released weights (9B LM in BF16, tokenizer, decoder) against GLM-4-Voice's own code; the GLM-4 tiktoken tokenizer against ChatGLM4Tokenizer; streamed decoding (chunks with the mel prompt, fades and the HiFT source cache) |
| Try-on LoRAs (klein9b-fal / avisw, qwen-edit-tryon) | Real runs: fal's LoRA on FLUX.2 klein base 9B (gated) against fal's examples; FoxBaze's on Qwen-Image-Edit against its ComfyUI workflow (shift 3, 30 steps, CFG 2.5) |
| Veena | The released 3B weights (6.6 GB BF16) against the model card's generate_speech on a GPU (greedy reply tokens, then audio by ear); speed of `light tts` on CPU and GPU |
| IndicF5 | ai4bharat/IndicF5 (gated; 1.4 GB model.safetensors with its Vocos) against the official infer_batch_process, F32: `run_real_small_checks.sh <cache> <out> indicf5` (scripts/verify/ref_indicf5_real.py, TestIndicF5RealMatchesReference: text ids, ODE states, mel and audio from recorded noise); then voice cloning by ear and speed on CPU and GPU |
| indic-speak | bodhan-ai/indic-speak (gated; 6.6 GB BF16 model.safetensors, 467 MB vocos/best.pt, plus hubertsiuzdak/snac_24khz 80 MB) against its inference.py, greedy, on a GPU: `run_real_small_checks.sh <cache> <out> indicspeak` (ref_indicspeak_real.py, TestIndicSpeakRealMatchesReference: prompt ids, logits, reply tokens, z_q and audio); sampled speech by ear |
| NeDO | NeDO's example scenes: self-collision (hash-grid detection and DAT), body-mesh colliders, stitches and volumetric bodies |
| Qwen2.5-Omni (7B, 3B) | Real weights vs transformers (text from audio / image / video, then speech); audio, image and speech out in `light run` / `serve` (text chat only so far) |
| LLaVA 1.5 / 1.6, PaliGemma 1 / 2, Pixtral 12B | Real weights vs transformers on a photo (features, prefill logits, greedy reply): llava-hf/llava-1.5-7b-hf and llava-v1.6-mistral-7b-hf (14 GB F16 each; NeXT's token count at a few aspect ratios), google/paligemma2-3b-pt-224 (gated, 6 GB; "caption en"), mistral-community/pixtral-12b (25 GB BF16); `light run -image` with each chat template |
| TimesFM 2.5, 2.0 | google/timesfm-2.5-200m-pytorch (0.9 GB) and timesfm-2.0-500m-pytorch (2 GB) on the CPU against the official 2.5 code and transformers: `python -I scripts/verify/ref_timesfm.py` builds tiny ones only, a real script is still to write |
| Phi-2, Gemma 1.1 2B, StarCoder2-3B, StableLM 2 1.6B, OLMo 2 1B, SmolLM3-3B, MPT-7B, Mamba-130m / 370m | Small real runs vs transformers, CPU is fine: microsoft/phi-1_5 and phi-2, google/gemma-1.1-2b-it (gated), bigcode/starcoder2-3b, stabilityai/stablelm-2-1_6b, allenai/OLMo-2-0425-1B-Instruct, HuggingFaceTB/SmolLM3-3B, state-spaces/mamba-130m-hf; MPT-7B (13 GB, .bin shards) on a bigger box; their chat templates through the engine |
| Marian (opus-mt) | Helsinki-NLP/opus-mt-en-hi (300 MB) vs transformers on the CPU: encoder output, logits, beam translations of a few sentences with `light translate`; the SentencePiece NFKC charsmap is not applied |
| RWKV v6 Finch 1.6B | RWKV/v6-Finch-1B6-HF (or the BlinkDL .pth) vs RWKV-LM's own code on the CPU: logits, greedy text, World tokenizer ids on the full vocabulary; chat through the engine. The HF v5 remote code uses GroupNorm eps 1e-5 without RWKV-LM's /8, Light follows RWKV-LM; a BlinkDL .pth loads with LoadRWKV but not through the engine (no config.json) |
| Restyle (SD-Turbo, SDXL-Turbo, LCM-LoRA; ROADMAP 1.4 item 5) | Real runs vs diffusers: stabilityai/sd-turbo (2.6 GB fp16, 5.2 GB fp32) and stabilityai/sdxl-turbo (6.9 GB fp16), both non-commercial (Stability AI community licence); latent-consistency/lcm-lora-sdv1-5 (135 MB) and lcm-lora-sdxl (394 MB) on SD 1.5 / SDXL base; a depth ControlNet (diffusers/controlnet-depth-sdxl-1.0-small, 320 MB fp16; lllyasviel/control_v11f1p_sd15_depth, 1.4 GB); two real style LoRAs cross-faded. Speed: `light restyle -model stabilityai/sdxl-turbo -bench 20 -depth depth.png frame.png` (ms per 512 x 512 frame) on CUDA and WebGPU, live LoRAs vs merged |
| CUDA runs | GPTQ act-order, DeepSeek routing, MiniMax lightning attention, MiMo and Qwen3.5 speculative decoding speed, 4-bit MoE experts |

## 3. Model coverage gaps

- Vision towers: Gemma 3 SigLIP, Gemma 4 audio, Muse Glimmer's ViT, EmbeddingGemma 2 vision / audio.
- Images in the interactive shell, video frames as input.
- Gemma 4 26B-A4B MoE blocks; Nemotron-H MoE layers.
- DeepSeek-V3 MTP layer; Muse Glimmer DFlash drafter.
- Nemotron-Mini-4B from `pytorch_model.bin`.
- SAM mask prompts, SigLIP 2.
- AniGen texture baking, TRELLIS GLB export with baked textures.

## 4. Backends

- **WebGPU:** BF16 / F16 arithmetic; memory on the Intel iGPU (klein 4B runs out); Q8_0 GEMV speed; remaining per-token cost.
- **CUDA:** a fused 16-bit GEMM for `matmul_w16`; faster GGUF decode; tensor-core MoE GEMM; paged and varlen attention; F64 einsum on the device; strided unary inputs.
- **CPU:** small-op prefill cost; row decoders for the remaining GGUF formats; Qwen3.5's delta rule.
- **Other:** IQ / TQ GGUF types, `Unique`, a benchmark harness against Candle / vLLM / llama.cpp, the CUDA column of the kernel matrix (needs a CUDA build), Metal, an ONNX importer.

## 5. Training (on hold)

Inference comes first. When training resumes: autograd for RoPE, GroupNorm,
flash attention, Conv1d / Conv3d and casts on CUDA; `no_grad`; LoRA modules;
mixed precision; a DataLoader; gradient clipping and checkpoints.
