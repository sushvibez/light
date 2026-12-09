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
for real-weight runs (§2): Ming-Image-0.2-Design, MiniMax-H3-Image, Qwen-Image 2.1.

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
| 1 | Vidu S3 Editing Mini (12.8B + 6.5B refiner), then Avatar Mini | Video editing from text and reference images (outfit, props, background); talking avatars | Video-to-video, a backbone + refiner chain, streaming output | Vidu S3 licence: commercial outside EU / UK / US / KR, under $1M revenue |
| 2 | NeDO | Learned solver inside cloth and soft-body simulation | Physics stepping in a loop, mesh in and out, WebGPU | Apache 2.0 |
| 3 | LoopMap (Meta) | Structure-from-motion by looping one transformer | Iterative refinement over many images, camera and point outputs | Non-commercial, gated |
| 4 | GenComplete | Indoor scan completion: TRELLIS.2 with LoRAs and scan conditioning | LoRAs on TRELLIS.2 (after it is in) | Not stated |
| 5 | MeshFM | Per-point features on meshes and point clouds, distilled from 2D models | Point-cloud encoders, feature-field queries | No licence yet |
| 6 | Span-02 | Open-weight model that scores and classifies LLM outputs | Classification heads on a language model | Check |
| 7 | Qwen3-Omni (30B-A3B) | One model that listens, sees, thinks and speaks: audio / image / video in, text and streamed speech out | A MoE thinker plus a talker and a streaming speech codec, end to end; would join Moshi as an all-in-one voice model | Apache 2.0 |
| 8 | Qwen2.5-Omni (7B, 3B) | The smaller thinker-talker omni model | The same thinker-talker path at a size that fits a 16 GB card | 7B Apache 2.0, 3B Qwen research licence |
| 9 | Kimi-Audio (7B) | Audio understanding, speech recognition and spoken chat in one model | Continuous audio features plus discrete audio tokens in one LLM, a flow-matching detokenizer | MIT |
| 10 | GLM-4-Voice (9B) | End-to-end spoken chat in Chinese and English | A speech tokenizer, the GLM-4 LM and a flow-matching speech decoder | GLM-4 licence (check) |

Looked at and not queued: HappyWan 4 (API only), Botika (closed service),
OrthoSLAM (drone SLAM, mostly geometry). Not found yet: Span-03, MoLT.

### 1.3 Other models

In order. "Licence" is the weights' licence; non-commercial models are for
comparison only.

| # | Model | What it is | What is needed | Licence |
|---|-------|------------|----------------|---------|
| 1 | Leffa | Try-on on SD 1.5 with a reference UNet | The reference UNet's features fed into attention | MIT (trained on research-only photos) |
| 2 | IDM-VTON | Try-on on SDXL with a garment UNet | A second UNet feeding attention, IP-Adapter garment features | Non-commercial |
| 3 | OOTDiffusion | Try-on with two SD 1.5 UNets | Outfitting-UNet fusion | Non-commercial |
| 4 | StableVITON | Try-on on SD 1.5 with zero cross-attention | Its ControlNet-like encoder | No licence given |
| 5 | FitDiT | Try-on on an SD3-like DiT | Garment-texture DiT branch | Non-commercial |
| 6 | Try-on LoRAs for klein 9B (fal, avisw) and Qwen-Image-Edit | LoRAs on models Light already runs | Name mapping, a real run | 9B base non-commercial; Qwen Apache 2.0 |
| 7 | CatV2TON | Video try-on | A video DiT path for CatVTON | Non-commercial |
| 8 | LTX-2 latent upsampler, LTX-2.3 / 2.5 | Two-stage higher-resolution video | The upsampler network, the newer DiTs | LTX-2 community licence |
| 9 | MotionBricks | Real-time motion in-betweening (SOMA human, Unitree G1) | Three small networks, `light motion` with BVH / GLB out | Code Apache 2.0, weights NVIDIA open (commercial) |
| 10 | RMBG-2.0, Florence-2 | Background removal; captioning and detection | New architectures | RMBG non-commercial; Florence MIT |
| 11 | Qwen3-Embedding-0.6B, ModernBERT, RoBERTa, Nemotron 3.5 Embed | Text embeddings | Encoder variants | Apache 2.0 / MIT / OpenMDW |
| 12 | TTS and voice: EnCodec, SNAC, IndicF5, Veena, indic-speak, Qwen3-Omni | Codec-token TTS and speech-to-speech | Codecs, token contracts, a Vocos vocoder | Check each |
| 13 | WeVisOne-VL 2B / 4B | Detection, grounding, OCR, segmentation on Qwen3-VL | Box query decoder and mask head | Apache 2.0 |
| 14 | LocateAnything-3B | Box and point grounding | MoonViT tower, parallel box decoding | Non-commercial |
| 15 | Mirage | Image understanding and extraction | Identify the architecture first | Apache 2.0 |
| 16 | TimesFM | Time-series forecasting | A forecasting API | Apache 2.0 |
| 17 | Jais 3, Apertus 1.5 | Language models | Their architectures | Apache 2.0 |
| 18 | TRELLIS.2, Pixal3D | Image to 3D | Sparse ops (FlexGEMM, CuMesh-style) | MIT |
| 19 | PixelGen, Ideogram 4.0, Breeze TTS 2 | Image and speech | Check architectures and licences | Varies |
| 20 | Torchvision catalogue (not started) | Classic vision models | See below | BSD |
| 21 | Candle modules not ported | phi 1 / 2, gemma v1, starcoder2, mpt, olmo 2, stable_lm, SmolLM3, mamba, rwkv, llava, moondream, paligemma, pixtral, marian | Loaders on existing blocks; SSM scans | Varies |

**Torchvision catalogue (#20):**
- Classifiers: SqueezeNet, DenseNet, GoogLeNet, Inception v3, ResNeXt, Wide ResNet, MnasNet, MobileNet v3, ShuffleNet v2, EfficientNet and v2, RegNet, ConvNeXt, Swin, MaxViT.
- Detection: YOLOv8 and v11, YOLOX, Faster and Mask R-CNN, RetinaNet, SSD, FCOS, DETR, pretrained YOLOv5 weights.
- Segmentation: FCN, DeepLab v3, LRASPP, SAM 2.
- Video and flow: R3D-18, MC3-18, R(2+1)D-18, MViT, S3D, Swin3D, RAFT.
- Needed first: Squeeze-and-Excitation, window attention, RoI Align and RoI Pool, INT8 ops for the quantized models.

## 2. Real-weight runs pending

Code done and tiny-verified; a real run against the reference is left.

| Model | What is left |
|-------|--------------|
| CatVTON | A mask shaped like its own mask maker's for tops (dresses already work) |
| FastWan 2.2 | Quality check against FastVideo |
| Kandinsky 6.0 Pro distilled | Clips now look right (the video was returned in [-1, 1]); latents still drift to 16% over 10 steps even with diffusers' prompt encodings, while each forced step is within 0.6%; audio 7% off |
| Qwen-Image-Edit | FP8 weights (lightx2v's scaled FP8) |
| Qwen-Image 2.1, FLUX 3 Image Klein, Krea 2, MiniMax-H3-Image, Ming-Image | Real weights vs the reference, speed and memory on a 16 GB card |
| MiniMax-H3 AnyFlow 2.0 | Ref2VA off vs NVlabs/AnyFlow (video 0.079 of the range; T2VA 0.041 is verified): the conditioner already differs (mean 0.238 vs 0.044), but the resized image, pixel patches and rope positions equal diffusers' exactly and the 32B vision tower matches transformers (6e-5): the conditioner's text rows are 1.3% off (relative RMS) but its 578 vision rows 25%: check how the vision features enter Qwen3-VL-32B (the pad rows they replace, the deepstack additions after layers 0 to 2) |
| Wan 2.2 A14B, Lightning 4-step | Real check still off: without the LoRAs step 1 matches (0.07%), with them block 0 is already 0.92% off; diffusers attaches all 400 adapters with the same 0.125 scale as Light, so the cause is elsewhere in the LoRA path |
| Qwen4-35B-A3B, Qwen3.8-Flash-Next, Nemotron-H | Real weights and CUDA |
| GLM-5.3 Flash, DeepSeek-V4.1 Flash, Kimi K3.1 | A streamed real run |
| GPT-2 large | Standalone check: the engine does not load model_type gpt2 yet (TestLLMRealGreedy) |
| Phi-4 14B | A 4-bit path |
| Mixtral | Route the HF model type |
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
