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
| 2 | GLM-Image | Autoregressive (GLM-4 9B over VQ tokens) + DiT decoder | Arena 888, best text rendering, editing | Done on tiny weights; the real run remains (section 2) | MIT |
| 3 | BitDance-14B | Autoregressive with binary tokens and a small diffusion head | GenEval 0.86, DPG 88.3 (about Qwen-Image) | Qwen3-14B (in Light), binary tokenizer, binary diffusion head | Apache 2.0 |
| 4 | Lumina-DiMOO | Masked discrete diffusion on LLaDA | GenEval 0.88, editing and understanding | LLaDA (in Light), its VQ tokenizer | Apache 2.0 |
| 5 | Helios (14B: Base, Mid, Distilled) | Causal video on Wan | Minute-long video; the distilled one at 17 to 19 FPS on an H100 | Done on tiny weights; the real runs remain (section 2) | Apache 2.0 (all three repos and the code) |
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
| 2 | LTX-2.5 (encoder, duration head, diffusion decoder, keyframes and motion speed are in) | Video with sound, Gemma 4 text encoder | A CUDA run of the new neighbourhood-attention kernel (written, untested on a GPU; it replaces the CPU round trip) and the decoder's tiled decode for long or large clips; video (multi-frame) conditions and keyframes in the two-stage recipe; the DFR pipelines (keyframes_abs_pos_embedding); the Gemma 4 prompt enhancer | LTX-2 community licence |
| 6 | TTS and voice: the rest of IndicF5's pipeline (IndicF5 and indic-speak are in) | Reference-clip and output clean-up around the ported model | pydub's silence-based clipping of the reference clip and the output's silence removal (Light only trims the edges and cuts the clip at 15 s); pinyin for Chinese text; torchaudio's resampler (Light's own is used) | IndicF5 MIT but gated |
| 14 | Torchvision catalogue (classifiers, FCN / DeepLab v3 / LRASPP, Faster / Mask / Keypoint R-CNN, RetinaNet, FCOS, SSD, SSDlite done) | Video and quantized models | See below | BSD |
| 15 | Candle modules not ported (Moondream 2 done) | mamba and rwkv on CUDA: kernels written (`mamba_scan`, `rwkv_wkv`), not yet run on a GPU | A CUDA run of `TestMambaScan`, `TestWKV` and the tiny Mamba / RWKV tests | Varies |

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
| torchvision SSD300, SSDlite320, Keypoint R-CNN, Faster R-CNN MobileNet v3 | Real .pth files (ssd300_vgg16, ssdlite320_mobilenet_v3_large, keypointrcnn_resnet50_fpn, fasterrcnn_mobilenet_v3_large_fpn and _320_fpn; CPU is fine) vs torchvision: `python -I scripts/verify/ref_torchvision_det_real.py <weights dir> <out dir>` (it now applies overwrite_eps for the COCO_V1 R-CNN / RetinaNet v1 weights, as torchvision's builders do), then `LIGHT_TV_WEIGHTS=<weights dir> LIGHT_TV_DET_REF=<out dir> go test ./models -run TestTorchvisionDetReal -v` |
| LTX-2.5 | Ready, not run: `bash scripts/verify/run_real_port_checks.sh <cache> <out> ltx25` on a 96 GB card (HF_TOKEN with the gated Lightricks/LTX-2.5-Diffusers accepted; about 72 GB: the distilled DiT, Gemma 4 Unified, the duration head and the diffusion decoder, not transformer_full/): the distilled recipe with the duration head, then the diffusion decoder, vs diffusers |
| LTX-2 upsamplers, LTX-2.3 | Real runs: two-stage with ltx-2-spatial-upscaler-x2 and the temporal upscaler (converted to diffusers). LTX-2.3 one-pass: rerun ref_ltx2_23_real.py with LTX_REF_DIAG=1 (now also an all-steps F32-activation free run, f32_*) and TestLTX23RealMatchesDiffusers; it must pass the usual bars against that free run (latents after step 8, video; waveform logged) and the per-step teacher bars against the F32-activation calls (3e-2 video, 1e-2 audio). If the free run still fails, the drift is Light's |
| MeshFM | The released .pth (Google Drive) against MeshFM's own code (WebGPU passes on tiny weights) |
| RMBG-2.0 | The gated weights (CC BY-NC 4.0) against Bria's birefnet.py: the matte for a few photos, CPU and GPU |
| Florence-2 | Real base and large verified; beam search (the cards use 3 beams) is not ported |
| Mirage | Real weights vs swedishembedded/brain's Rust crate (`cargo run` on its CLI; Cactus's own engine is closed): describe JSON, masks and forms on a few photos. TestMirageRealWeights (`LIGHT_MIRAGE_DIR`) checks the tokenizer against the crate's golden encodings |
| Moondream 2 | vikhyatk/moondream2 (model.safetensors, 3.85 GB BF16; about 8 GB at F32) against its own code: captions, a query, detect and point on a few photos, CPU and GPU; the reasoning mode, spatial references in a query, LoRA variants and gaze detection are not ported |
| TRELLIS.2 | TRELLIS.2-4B (4 x 1.3B flows, gated DINOv3) against its own code on a GPU; speed and memory with up to 49k voxel tokens and millions of output voxels; CuMesh remeshing and to_glb's UV bake are not ported |
| Pixal3D | TencentARC/Pixal3D (MIT, about 29 GB: four 1.3B proj-mode flows stored in F32, TRELLIS.2's decoders) with camenduru/dinov3-vitl16-pretrain-lvd1689m and NAF's naf_release.pth against its own inference.py --fov on a GPU; the NAF query map at 1024 px (1024² x 256 F32 on the host) and its 1024² encoder on WebGPU; MoGe-2 camera estimation and the multi-view pipeline are not ported |
| CatVTON | A real try-on of a top with the new mask (`-part top`, its own mask maker's recipe on SegFormer labels) checked by eye against CatVTON's demo |
| OOTDiffusion (hd, dc) | Real weights (two 3.4 GB F32 UNets per model, the .bin VAE and text encoder, CLIP-L) vs its pipeline on a GPU; its own masks (OpenPose arms and the ATR / LIP parsers) are not ported: Light's clothes parser or -mask stand in |
| StableVITON | VITONHD.ckpt (10 GB) against its own inference.py, with a VITON-HD DensePose map; BF16 memory and speed |
| WeVisOne-VL 4B | tencent/WeVisOne-VL-4B against the release's engine (the 2B is verified: `python -I scripts/verify/ref_ground_real.py` and `cmp_ground_real.py` with `light ground -dtype f32`) |
| FitDiT | Real weights (gated, CC BY-NC-SA 4.0) against FitDiT's own code; a DWPose pose image and FitDiT's relaxed mask are inputs Light cannot make yet |
| CatV2TON | A real video vs CatV2TON's code (EasyAnimate V4 XL: 1.7B parameters used, about 7 GB in F32, plus the 512-64K attention and PoseNet); its DensePose video is not made in Light, and the 40-block DiT runs in F32 only |
| Vidu S3 Editing Mini | A real edit vs Vidu's code (BF16 backbone + W8A8 refiner, 38 GB of weights; T5Gemma 9B encoder, 18 GB); ids now match (674); next run: caption states within 2 % with the softcap dropped as Vidu's sdpa does, then the refiner chunks, fed-back latents and video (the refiner has not run in Light on CUDA yet). Avatar Mini: a real run vs Vidu's code (avatar backbone + avatar refiner + DAC audio VAE + wav2vec2-base-960h), checking lip sync; Vidu's torch noise is not reproduced |
| FastWan 2.2 | Quality check against FastVideo |
| Helios (14B) | Ready, not run. Each of BestWishYsh/Helios-Base, -Mid and -Distilled is an 80.5 GB download (the F32 transformer 57.2 GB, UMT5-XXL 22.7 GB, the Wan2.1 VAE 0.5 GB). `python -I scripts/verify/ref_helios_real.py <out> BestWishYsh/Helios-Distilled` on an 80 GB card (`--no-f32`: 40 GB; also `--offload`: 16 GB), then `LIGHT_HELIOS_REF=<out> go test ./diffusion -run TestHeliosRealMatchesDiffusers -v` on a 48 GB card (the BF16 transformer is 28.6 GB; `LIGHT_HELIOS_RESIDENT=8` streams it on 16 GB); 64 GB of host memory; the memory figures are estimates. Then the same with -Base and -Mid. Also left: the fused CUDA blocks with the history (never run), speed, and -image and -video clips by eye |
| Kandinsky 6.0 Pro distilled | Clips now look right (the video was returned in [-1, 1]); latents still drift to 16% over 10 steps even with diffusers' prompt encodings, while each forced step is within 0.6%; audio 7% off |
| Qwen-Image-Edit | A real run from lightx2v's scaled FP8 2511 file (20 GB), with and without the Lightning merge, vs the BF16 output; speed and memory |
| LocateAnything-3B | Prefill memory and speed at the 25,600-patch limit (replies verified against the release worker: `scripts/verify/ref_ground_real.py`, `cmp_ground_real.py`) |
| FLUX 3 Image Klein, Ming-Image | Real runs done (Qwen-Image 2.1, Krea 2 and MiniMax-H3-Image passed). FLUX 3: one teacher-forced step at 3.1x the first step's error (bar 3x); rerun or check step 3. Ming: prompt states 11% off the reference with both sides at BF16; find where. Rerun: `REDO_REF=1 H3_LICENCE_OK=1 bash scripts/verify/run_real_image_checks.sh <cache> <out> flux3 ming_image`; 16 GB card speed runs still to do (VRAM16=1) |
| Ideogram 4 | Real weights vs diffusers, speed and memory on a 16 GB card. Ready, not run: on a 96 GB card, `HF_TOKEN=<token> bash scripts/verify/run_real_image_checks.sh <cache> <out> ideogram4` (ideogram-ai/ideogram-4-fp8, gated, a 27.5 GB download); pairs scripts/verify/ref_ideogram4_real.py with diffusion/ideogram4_real_test.go, then reruns Light with LIGHT_REAL_VRAM_GB=16; table in <out>/summary.md |
| GLM-Image | Real weights vs diffusers, text to image and an edit. Ready, not run: `bash scripts/verify/run_real_image_checks.sh <cache> <out> glm_image` (zai-org/GLM-Image, a 36 GB download; a 24 GB card should do, models in turn: the decoder takes 18 GB, the transformer 14 GB; from 48 GB up the reference keeps all on the card); pairs scripts/verify/ref_glm_image_real.py with diffusion/glm_image_real_test.go; by hand `python -I scripts/verify/ref_glm_image_real.py <out>/glm_image`, then `LIGHT_GLM_IMAGE_REF=<out>/glm_image LIGHT_REAL_TEACHER=1 go test ./diffusion -run 'TestGLMImageReal(Edit)?MatchesDiffusers' -v -timeout 120m`. Look at light-own.png (Light's own image tokens). On a 16 GB card: `-encoder-device cpu -stream` (the decoder then runs on the CPU; speed not measured). Not ported: FP8 for the decoder, LoRAs |
| Small ports (RMBG-2.0: needs access to the gated repo; IndicF5 and indic-speak: see their rows; the rest verified) and large ports (Vidu S3, LTX-2.3 and upsamplers, TRELLIS.2, OOTDiffusion, StableVITON, CatV2TON) | Ready, not run: `bash scripts/verify/run_real_small_checks.sh <cache> <out>` on a 16 GB card and `bash scripts/verify/run_real_port_checks.sh <cache> <out>` on a 96 GB one (VIDU_LICENCE_OK=1 adds Vidu S3 where its licence allows; StableVITON and CatV2TON need DensePose inputs, see the scripts); table in <out>/summary.md. FitDiT not covered (gated) |
| MiniMax-H3 AnyFlow 2.0 | Ref2VA off vs NVlabs/AnyFlow (video 0.079 of the range; T2VA 0.041 is verified): the conditioner already differs (mean 0.238 vs 0.044), but the resized image, pixel patches and rope positions equal diffusers' exactly and the 32B vision tower matches transformers (6e-5): the conditioner's text rows are 1.3% off (relative RMS) but its 578 vision rows 25%: check how the vision features enter Qwen3-VL-32B (the pad rows they replace, the deepstack additions after layers 0 to 2) |
| Wan 2.2 A14B, Lightning 4-step | Real check still off: without the LoRAs step 1 matches (0.07%), with them block 0 is already 0.92% off; diffusers attaches all 400 adapters with the same 0.125 scale as Light, so the cause is elsewhere in the LoRA path |
| Qwen4-35B-A3B, Qwen3.8-Flash-Next, Nemotron-H | Real weights and CUDA. Qwen4 NVFP4: the CUDA kernels, `TestQwen4NVFP4MatchesTransformers` (`scripts/verify/ref_qwen4_nvfp4.py`) and `light bench -preset basalt` are ready, not run; the CUDA decode graph and MTP verify graphs (device step) and the fused NVFP4 decode kernels pass on tiny weights on CUDA; their speed on real weights is not measured |
| Jais 3 | 0.9B and 7B verified (the reference needs NO_CACHE=1: the remote code's KV cache repeats one token under transformers 5.24); 3.7B and 32B not run; NFC normalization is skipped by Light's tokenizer; MoVA-36B-A4B (MoVA attention, softplus gate) and 375B-A23B (MoE, partial RoPE) are not ported |
| Apertus 1.5 | swiss-ai/Apertus-v1.5-8B (gated) vs transformers main (Apertus1p5); prefetch should skip the vision and audio tokenizers; image and audio input not ported |
| Qwen3-Omni 30B-A3B | Real weights (70 GB) vs transformers on a GPU; `light voice` wiring (`light run -audio / -image / -speak` only) |
| GLM-5.3 Flash, DeepSeek-V4.1 Flash, Kimi K3.1 | A streamed real run |
| GPT-2 xl | large verified; xl (6.4 GB): `scripts/colab/llm_greedy_check.py openai-community/gpt2-xl <out>`, then TestLLMRealGreedy |
| Phi-4 14B (4-bit) | Phi-3-mini GPTQ verified against ref_int4.py; left: unsloth/Phi-4-mini-instruct-GGUF Q4_K_M (2.5 GB) against llama.cpp; then microsoft/phi-4-gguf phi-4-Q4_0.gguf (8.4 GB) and stelterlab/phi-4-AWQ (9.1 GB) |
| Kimi-Audio | Real weights against Kimi-Audio's own code (7B decoder in BF16, the 19 GB detokenizer checkpoint of which only the DiT is read) |
| LoopMap | Real weights (gated) against LoopMap's own code; speed and memory with many views (global attention over every token of every view) |
| GLM-4-Voice | The released weights (9B LM in BF16, tokenizer, decoder) against GLM-4-Voice's own code; the GLM-4 tiktoken tokenizer against ChatGLM4Tokenizer; streamed decoding (chunks with the mel prompt, fades and the HiFT source cache) |
| Try-on LoRAs (klein9b-fal / avisw, qwen-edit-tryon) | Real runs: fal's LoRA on FLUX.2 klein base 9B (gated) against fal's examples; FoxBaze's on Qwen-Image-Edit against its ComfyUI workflow (shift 3, 30 steps, CFG 2.5) |
| Veena | The released 3B weights (6.6 GB BF16) against the model card's generate_speech on a GPU (greedy reply tokens, then audio by ear); speed of `light tts` on CPU and GPU |
| IndicF5 | Real run fails its bar: the ODE states drift from the official infer_batch_process (reference F32 on the CPU, Light F32 on CUDA; 4e-4 at step 4, 0.05 at step 32, audio within 2e-3): find whether this is CPU-vs-GPU rounding through CFG (rerun with REF_DEVICE=cuda once ref_indicf5_real.py keeps the STFT window on the input's device) or a per-step error (teacher-force each state); then voice cloning by ear and speed |
| indic-speak | Real run (reference with transformers 5, which its tokenizer needs): z_q and audio exact, prompt logits 0.3-0.4% relative RMS at BF16; one of three greedy replies parts at token 8 with a 0.25 margin (the test calls under ~0.1 a near tie): check at F32 on both sides; sampled speech by ear |
| Parakeet TDT 0.6B v3 | Real weights (2.5 GB F32) vs transformers' ParakeetForTDT: `python -I scripts/verify/ref_parakeet_real.py <out> [repo] [clip.wav ...]`, then `LIGHT_PARAKEET_REF=<out> go test ./models -run TestParakeetRealMatchesReference -v` (LIGHT_ASR_DEVICE cpu / webgpu / cuda); then speed of `light transcribe` on CPU and GPU. Audio over 40 s is cut into 40 s chunks (no overlap); NeMo's long-audio local attention is not ported |
| Canary-Qwen 2.5B | Real weights (5.1 GB BF16, Qwen/Qwen3-1.7B's config and tokenizer) against NeMo's SALM (NeMo from its main branch): `python -I scripts/verify/ref_canary_qwen_real.py <out> [clip.wav ...]` (DTYPE float32), then `LIGHT_CANARY_QWEN_REF=<out> go test ./models -run TestCanaryQwenRealMatchesReference -v` (it also checks that NeMo runs with the stored BF16 window and filterbank, as Light assumes); then the LLM at BF16 and speed of `light transcribe` on CPU and GPU. The encoder runs at F32 (3.2 GB) |
| IndicWhisper (Vistaar) | Real weights: unzip one language from the Vistaar README (MIT; e.g. hindi_models.zip, 4.3 GB: whisper-medium and whisper-large folders), `python -I scripts/verify/ref_indicwhisper_real.py <out> <model folder> hi [clip.wav ...]`, then `LIGHT_INDICWHISPER_REF=<out> go test ./models -run TestIndicWhisperRealMatchesReference -v`; once with a whisper-large folder (no lang_to_id) and once with Odia; transcripts checked by a speaker. Hub mirrors (kavyamanohar/AI4B-Indicwhisper-ml, -or) load as repo ids |
| IndicConformer 600M | The official repo is gated: accept it, download (about 2.5 GB), convert with `python -I scripts/verify/convert_indicconformer.py <snapshot> <converted>` (the ONNX-to-safetensors mapping is untested on the real export: `--dump` lists its names if it fails), reference with `python -I scripts/verify/ref_indicconformer_real.py <out> <snapshot>` (onnxruntime), then `LIGHT_INDICCONFORMER_REF=<out> LIGHT_INDICCONFORMER=<converted> go test ./models -run TestIndicConformerRealMatchesReference -v`; transcripts in a few languages checked by a speaker |
| Breeze TTS 2 | Real weights verified at BF16; left: listen to the clips, an F32 run (greedy frames equal for longer) and voice cloning (the Mimi-based encoder) |
| NeDO | NeDO's example scenes: self-collision (hash-grid detection and DAT), body-mesh colliders, stitches and volumetric bodies |
| Qwen2.5-Omni (7B, 3B) | 3B text from audio and image verified (`scripts/verify/ref_qwen25_omni_real.py`, TestQwen25OmniRealMatchesTransformers); left: video in, speech out and the 7B against transformers; audio, image and speech in `light run` / `serve` (text chat only so far) |
| LLaVA 1.6, PaliGemma 1, Pixtral 12B | Real weights vs transformers (LLaVA 1.5 7B and PaliGemma 2 3B verified): `python -I scripts/verify/ref_vlm_real.py <dir> <repo> <photo>`, then `LIGHT_VLM_REF=<dir> go test ./models -run TestVLMRealMatchesTransformers`; llava-hf/llava-v1.6-mistral-7b-hf (14 GB F16; NeXT's token count at a few aspect ratios), google/paligemma-3b-pt-224 (gated), mistral-community/pixtral-12b (25 GB BF16; the test does not cover Pixtral's layout yet) |
| MPT-7B, Phi-1.5, Mamba-370m | MPT-7B (13 GB, .bin shards), microsoft/phi-1_5, state-spaces/mamba-370m-hf vs transformers with llm_greedy_check.py; chat templates through the engine. Mamba-370m and an RWKV model through the CUDA kernels (mamba_scan, rwkv_wkv pass their parity tests) |
| RWKV v6 Finch 1.6B | Greedy text verified on the CPU against BlinkDL's code; left: chat through the engine, a BlinkDL .pth through the engine (no config.json) |
| Restyle (SD-Turbo, SDXL-Turbo, LCM-LoRA; ROADMAP 1.4 item 5) | Real runs vs diffusers: stabilityai/sd-turbo (2.6 GB fp16, 5.2 GB fp32) and stabilityai/sdxl-turbo (6.9 GB fp16), both non-commercial (Stability AI community licence); latent-consistency/lcm-lora-sdv1-5 (135 MB) and lcm-lora-sdxl (394 MB) on SD 1.5 / SDXL base; a depth ControlNet (diffusers/controlnet-depth-sdxl-1.0-small, 320 MB fp16; lllyasviel/control_v11f1p_sd15_depth, 1.4 GB); two real style LoRAs cross-faded. Speed: `light restyle -model stabilityai/sdxl-turbo -bench 20 -depth depth.png frame.png` (ms per 512 x 512 frame) on CUDA and WebGPU, live LoRAs vs merged |
| StreamDiffusionV2 (ROADMAP 1.4 item 6) | Real run vs the official code: jerryfeng/StreamDiffusionV2 wan_causal_dmd_v2v/model.pt (5.7 GB F32, 1.3B) with Wan-AI/Wan2.1-T2V-1.3B-Diffusers (UMT5, VAE) on a 480 x 832 clip, 2 steps: per-chunk latents and frames. Speed: `light restyle -model streamdiffusionv2 -bench 20 -prompt ... in.mp4` (ms per chunk and per output frame) on CUDA and WebGPU; the paper reports about 16 fps for 1.3B on one H100. The 14B generator (28.6 GB) after that |
| CUDA decode graph | When the capture fails for lack of memory (Jais-3-7B with 16-bit weights on an L4: cudaMalloc out of memory during capture), the eager fallback writes garbage from the second token; LIGHT_CUDA_GRAPHS=0 gives the right text. Leave the cache as it was after a failed capture, or skip the graph when memory is short |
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
- **CUDA:** native FP8 / NVFP4 compute for MiniMax-H3 ran on real weights, 12 % and 20 % less time a step than BF16 (`docs/desktop-checks.md`, 8): more prompts and seeds, small text above all, before `-nvfp4` is advised; whether FP8 weights use `-native-fp` by default; Wan's and the image models' real runs; why a MiniMax-H3 step takes 128 s on an A100 80 GB (profile with `LIGHT_PROFILE_GPU=1`, not run yet); a fused 16-bit GEMM for `matmul_w16`; faster GGUF decode; tensor-core MoE GEMM; paged and varlen attention; F64 einsum on the device; the first GPU run of the new recurrent, vision and F16 kernels (`TestMambaScan`, `TestWKV`, `TestBackendGapsVision`, `TestBackendGapsCUDAHalf`); BF16 versions of the SD fused kernels (SDXL's BF16 UNet skips them and runs unfused, slower than F32).
- **Host compute left in forwards (CUDA and WebGPU):** Kimi delta rule (`ops.KimiDeltaRule`), deformable conv's column gather (BiRefNet), detection post-processing (RPN / RetinaNet / FCOS scores, box decode, NMS), SegFormer's argmax after upsampling, EnCodec's LSTM recurrence and quantizer, Vocos' inverse STFT (IndicF5, indic-speak), SNAC's quantizer and code lookup, Florence-2's decoder token embedding, MPT's ALiBi bias rebuilt per token.
- **CPU:** small-op prefill cost; row decoders for the remaining GGUF formats; Qwen3.5's delta rule.
- **Other:** IQ / TQ GGUF types, `Unique`, a benchmark harness against Candle / vLLM / llama.cpp, the CUDA column of the kernel matrix (needs a CUDA build), Metal, an ONNX importer.

## 5. Training (on hold)

Inference comes first. When training resumes: autograd for RoPE, GroupNorm,
flash attention, Conv1d / Conv3d and casts on CUDA; `no_grad`; LoRA modules;
mixed precision; a DataLoader; gradient clipping and checkpoints.
