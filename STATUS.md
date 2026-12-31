# Light — Status

What works today. Open work lives in [`ROADMAP.md`](ROADMAP.md); the evidence
behind each row is in the commit that landed it (`git log`).

**Validation bar:** a model is verified when its outputs match the reference
implementation (transformers, diffusers or the upstream code, via
`scripts/verify/ref_*.py`) with real weights, and the CPU and GPU paths agree.

Contents: [1. Models](#1-models) · [2. Features](#2-features) ·
[3. Kernel coverage](#3-kernel-coverage) · [4. Light vs Candle](#4-light-vs-candle) ·
[5. Performance snapshots](#5-performance-snapshots)

---

## 1. Models

Each model has a one-call loader in `models/`; language models are routed by
`model_type` (safetensors) or `general.architecture` (GGUF). The numbers
behind each row are in its commits.

- **✅ Verified:** run on the real released weights, and the output matches the
  reference implementation (transformers, diffusers or the authors' code).
- **Done:** implemented and working, but checked only on tiny random weights
  against the reference, by training, or by loading; the real-weight check is
  still to do (listed in ROADMAP.md).

### 1.1 Language models

| Model | Status | Notes |
|-------|--------|-------|
| GPT-2 (small, medium) | ✅ Verified | Greedy output matches PyTorch on CPU, CUDA and WebGPU. |
| GPT-2 large, xl | ✅ Verified | The engine loads model_type gpt2 (KV cache, n_inner, activation and attention-scale options); greedy text matches transformers: gpt2-large on CUDA, gpt2-xl on CPU (F32, 32 tokens). |
| Qwen2, Qwen2.5 | ✅ Verified | Matches transformers, including GGUF, GPTQ and AWQ weights. |
| Qwen3 (dense) | ✅ Verified | Checked as the decoder inside Qwen3-ASR and SDAR. |
| Neutrino-8B (FV5 GGUF) | ✅ Verified | The GGUF packs of the llama.cpp fork fermion-fv5 load as released: FV5 five-value ternary linears and FV5B int8 embedding / head stay packed on the CPU (AVX2 kernels on the bit-planes), dequantized to F16 on GPUs. On tiny weights in the release layout, values equal the fork's dequantizer bit for bit and logits are within 2e-5 of transformers. On the released gguf/neutrino-8b-fv5.gguf (CPU), two chat prompts (thinking on and off) tokenize as the fork's llama-tokenize, and 32 greedy ids each equal the fork's llama-fermion-greedy, with no teacher-forced argmax difference (smallest top-2 margin 0.017). 8 CPU threads: decode 1.16 tok/s against the fork's 0.88-0.91, 5.8 GB resident. The draft pack gguf/neutrino-0.6b-base-fv5.gguf of Neutrino-0.6B (28 layers, no output matrix: the head is the token embedding) on the CPU, two plain-text prompts (`LIGHT_NEUTRINO_RAW=1`): ids equal llama-tokenize's, 32 of 32 greedy ids equal the fork's on both, no teacher-forced argmax difference (smallest top-2 margin 0.026). |
| Qwen3-MoE | ✅ Verified | Qwen3-30B-A3B-Instruct-2507 on CUDA in BF16: all 32 greedy tokens equal transformers'. Both expert layouts match on tiny weights. |
| Qwen3.5, 3.6, 3.8 text | ✅ Verified | 0.8B, 9B and 27B match transformers, with image input. |
| Qwen4-35B-A3B | ✅ Verified | Real NVFP4 Qwen4-35B-A3B (4-bit experts, BF16 dense) on CUDA matches transformers: same top-1, last logits within 1.06 of 19.5, 21 of 24 greedy tokens (bar 8). RTX 5090, decode step in fused kernels: 174 tok/s, 247 with MTP (206 and 280 with `LIGHT_DECODE_INT8=1`, a little less exact), prefill 4,800 tok/s at 16K and 5,000 at 64K. |
| Qwen3.8-Flash-Next | Done | Matches the reference on tiny weights. |
| Qwen3-VL (dense, MoE) | ✅ Verified | Text and image input match transformers. |
| Llama 3, 3.1, 3.2 | ✅ Verified | Llama-3.2-1B matches transformers, including GGUF and GPTQ. |
| Mistral 7B | ✅ Verified | Mistral-7B-Instruct-v0.3 matches transformers. |
| Granite 3.x, 4.0 (attention) | ✅ Verified | granite-4.0-micro matches transformers; Mamba layers not supported. |
| Ministral 3 (text) | ✅ Verified | The 3B FP8 checkpoint matches transformers. |
| Mistral 5 Nano (NemoChonk) | ✅ Verified | `light run` (text): Gated DeltaProduct, NoPE sparse MQA with its top-2048 indexer, latent shortcut MoE (MXFP4 experts, exact to BF16), 3 residual streams and the MXFP8 trunk match Mistral's vLLM fork on the real weights: teacher-forced block updates within 2.3 percent (rel RMS), streams after 40 blocks 2.7 percent, all 24 greedy tokens equal. Left: MTP head, image input (Pixtral), a check past 2048 tokens where the indexer selects. |
| Mixtral | ✅ Verified | model_type mixtral loads (the Hub and transformers 5 expert layouts, GPTQ / AWQ experts, llama-arch GGUF) and routes as transformers' MixtralTopKRouter. Real Isotonic/TinyMixtral-4x248M-MoE matches transformers per layer (relative 2e-6, despite near-tied routings) and over 32 greedy tokens, on CPU and CUDA. |
| Phi-3, Phi-3.5 | ✅ Verified | Phi-3.5-mini matches transformers. |
| Phi-4-mini | ✅ Verified | Matches transformers. The Q4_K_M GGUF gives llama.cpp's greedy text on CUDA but for one near-tie in each of two prompts (top two 0.07 and 0.03 apart), and all the tokens after it. |
| Phi-4 (14B) | ✅ Verified | Same code as Phi-4-mini. 4-bit: GPTQ and AWQ (the fused qkv_proj / gate_up_proj split at load, kept in 4 bits) and phi3-architecture GGUFs (also Phi-4-mini's LongRoPE and partial rotary); tiny ones match transformers on CPU and WebGPU. Real Phi-3-mini-4k GPTQ (kaitchup) matches ref_int4.py's dequantized F32 model (greedy up to <|end|>, CPU and CUDA); microsoft/phi-4-gguf's Q4_0 gives llama.cpp's 32 greedy tokens on CUDA and CPU; real Phi-4 AWQ (stelterlab, sharded) gives the dequantized F32 model's greedy text on CUDA. |
| Phi-1, Phi-1.5, Phi-2 | ✅ Verified | Llama path with LayerNorm, parallel block and biases; phi-1.5's greedy text matches transformers on CPU and CUDA (F32 and 16-bit weights), phi-2's on the CPU (F32), and on CUDA (F32 and BF16) phi-2 gives the CPU's 32 greedy tokens; the decode step runs eagerly (no decode graph at head dim 80). |
| Gemma (v1) | ✅ Verified | GeGLU, √D embedding scale, (1 + w) norms; gemma-1.1-2b-it's greedy text matches transformers on CPU and CUDA. |
| StarCoder2 | ✅ Verified | LayerNorm, GELU MLP, biases, sliding window; starcoder2-3b's greedy text matches transformers on CPU and CUDA. |
| StableLM 2 | ✅ Verified | Partial rotary, LayerNorm, per-head qk norm, parallel residual; stablelm-2-1_6b's greedy text matches transformers on CUDA. |
| OLMo 2 | ✅ Verified | Post-norm blocks, q / k norm over the whole projection; OLMo-2-0425-1B-Instruct's greedy text matches transformers on CUDA. |
| SmolLM3 | ✅ Verified | NoPE layers; SmolLM3-3B's greedy text matches transformers on CUDA. |
| MPT | ✅ Verified | ALiBi, bias-free LayerNorm, clip_qkv, sharded pytorch_model.bin; matches transformers on tiny weights; MPT-7B gives transformers' 32 greedy tokens on CUDA and CPU. |
| Mamba | ✅ Verified | Selective scan on CPU, CUDA and WebGPU; mamba-130m's greedy text matches transformers on the CPU, mamba-370m's on CPU and CUDA (F32 and 16-bit weights). On CUDA it decodes eagerly (no decode graph). |
| RWKV v5 (Eagle), v6 (Finch) | ✅ Verified | WKV state op on CPU, CUDA and WebGPU, BlinkDL .pth (also through the engine and `light run -model <file>.pth`, no config.json) and RWKV/*-HF layouts, World tokenizer, engine chat; v6-Finch-1B6-HF's greedy text matches BlinkDL's own code (pip rwkv, fp32) on the CPU and on CUDA. Chat through the engine on the BlinkDL .pth itself (RWKV-x060-World-1B6, 16-bit weights, F32 compute, CPU): one turn and a multi-turn chat with a system prompt give the prompt ids of the RWKV World chat format and the same greedy reply as BlinkDL's code with ChatRWKV's stop (62 tokens ending at token 0; 24 ending at the blank line). Tiny v5 and v6 match the reference on CUDA too. |
| Gemma 2 | ✅ Verified | 2B matches transformers. |
| Gemma 3 (text) | ✅ Verified | 1B matches transformers. |
| Gemma 4 (text and image) | ✅ Verified | E2B matches transformers on CPU, CUDA and WebGPU. |
| LLaVA 1.5 | ✅ Verified | CLIP tower at feature layer -2, GELU projector, Llama / Vicuna decoder; real llava-1.5-7b-hf matches transformers in F32 on CUDA (features 9e-5, prefill logits 8e-6 relative RMS, 24 greedy tokens equal; `light run -image` gives the same reply). |
| LLaVA-NeXT (1.6) | ✅ Verified | Anyres tiles with image_newline, Mistral decoder; real llava-v1.6-mistral-7b-hf matches transformers in F32 on CUDA (pixel_values exact, features 9e-6, prefill logits 1.6e-6 relative RMS, 24 greedy tokens equal). |
| PaliGemma 2 | ✅ Verified | SigLIP tower, linear projector, prefix-LM Gemma 2 (image and prompt attend both ways); real paligemma2-3b-pt-224 matches transformers in F32 on CUDA (features 1.1e-4, prefill logits 1.6e-5 relative RMS, 24 greedy tokens equal; `light run -image` gives the same caption). |
| PaliGemma 1 | ✅ Verified | The same with Gemma 1 (transformers applies no final logit softcap here); real paligemma-3b-pt-224 matches transformers in F32 on CUDA (features 1.8e-4, prefill logits 7e-5 relative RMS, 24 greedy tokens equal). Text-only Gemma 1 runs on the same Gemma blocks. |
| Pixtral 12B | ✅ Verified | Pixtral tower (2D RoPE, any size), [IMG_BREAK] / [IMG_END] layout, LLaVA projector, Mistral decoder; real pixtral-12b matches transformers in F32 on CUDA (a 640 x 480 photo: the 1,230-token run as the processor's, features 4.5e-6, prefill logits 2.1e-5 relative RMS, 24 greedy tokens equal). |
| Muse Glimmer 30B, 1.5 30B (text, images and video) | ✅ Verified | The 30B GGUF Q4 checkpoint matches the reference. 1.5 (safetensors, BF16 on CUDA): all 32 greedy tokens equal transformers' BF16 run. Images: the 50-layer ViT (window and full attention), adapter and projection in F32 are within 2e-5 of transformers' F32 run on a photo; the expanded prompt ids equal the processor's, and the greedy reply about the photo equals transformers' with the same F32 image path. Video (`light run -video`, ffmpeg decodes only the sampled frames): frame sampling, temporal patches, the timestamped prompt layout and the tower on frame groups match transformers on tiny weights; on a drawn 4 s clip (8 fps, 8 frames sampled, 936 video tokens) the expanded prompt ids equal the processor's, the video features are within 6.9e-5 of the F32 reference, the last prompt logits have the same argmax (rel 0.115; a 4-image prompt of the same length gives 0.041, text alone 0.028), 31 of 32 teacher-forced greedy tokens agree (the other is a near tie, margin 0.08), and the free run equals transformers' for 27 tokens. |
| Mellum 2.1 12B-A2.5B | ✅ Verified | Matches transformers. |
| DeepSeek-V2, V3 | ✅ Verified | V2-Lite-Chat matches transformers; V3 routing checked on tiny weights. |
| DeepSeek-V4.1 Flash (text) | Done | Matches the reference on tiny weights. |
| GLM-4 | ✅ Verified | GLM-4-9B-0414 matches transformers. |
| GLM-5.3, GLM-5.3-Flash | ✅ Verified | Tiny and truncated real weights match the reference. |
| Kimi K3.1 (text) | Done | Matches the reference on tiny weights. |
| Inkling-2-Mini | ✅ Verified | Matches transformers on the real weights (NVFP4 / MXFP8 experts kept quantized), text and an image prompt: same prompt ids through the chat template and processor, prefill and cached-decode logits within 4e-6 relative RMS in F32 (CPU, and CUDA with the exact expert GEMV), the same 32 greedy tokens; `light run` takes images (the vision tower falls back to the CPU on a 24 GB card). |
| Energraft-EBT-Qwen3-1.7B | ✅ Verified | Energy-refined tokens match the release's code. |
| Nemotron | ✅ Verified | Nemotron-4-Mini 4B matches transformers. |
| Nemotron-H | Done | The Mamba-2 hybrid matches transformers on tiny weights. |
| Nemotron Dory2.0 4B | ✅ Verified | The looped gated delta product / attention model matches the release's vLLM code (float64) on the real weights: prefill logits at 1 and 4 loops and 32 greedy tokens at 4 loops through the chat template, on the CPU and on CUDA (within 2.4e-6 relative RMS); the loop count is a runtime option (`light run -loops`). On the CPU with BF16 weights the checkpoint's weights are used in place (peak 10.5 GB). |
| Jais 3 (0.9B, 3.7B, 7B, 32B) | ✅ Verified | Dense K2-Horizon (grouped RMSNorm, YaRN); real Jais-3-0.9B (F32) and -7B (16-bit weights) give the remote code's greedy text on CUDA for an English and an Arabic prompt (32 tokens); tokenizer (its NFC normalizer included: text with combining marks gives the release tokenizer's ids) and chat template match. 3.7B and 32B not run (their repos are no longer on the Hub, only GGUF copies); MoVA and 375B MoE not ported. |
| Apertus, Apertus 1.5 (text) | ✅ Verified | xIELU MLP and Q/K norm match transformers on tiny weights; 1.5 loads text-only with its pruned head; tokenizer and chat template match. Apertus-v1.5-8B gives transformers' 32 greedy tokens in F32 on CUDA. A text-only load (and its prefetch) leaves out the shards of the vision and audio tokenizers (1.2 GB of the 19.6 GB repo). |
| MiMo-7B | ✅ Verified | Matches transformers, with speculative decoding through its MTP head. |
| MiniMax-Text-01 | Done | Matches transformers on tiny weights, CPU and CUDA. |
| Spark-X 2.5, 2.6 | ✅ Verified | 2.6-4B matches a PyTorch port of the remote code. |
| LFM3 | ✅ Verified | 1.7B matches a PyTorch port of the model code. |
| Falcon | ✅ Verified | falcon-rw-1b and 7b match transformers. |
| SDAR-1.7B-Chat | ✅ Verified | Block-diffusion decoding matches transformers. |
| LLaDA-8B, Dream-7B | ✅ Verified | Masked-diffusion decoding matches the reference code. |
| MercyLM | Done | A 15M GPT-style model that chats in `examples/38_mercy_chat`. |
| T5 encoders (T5, v1.1, Flan, UMT5) | ✅ Verified | t5-v1_1-small matches transformers; UMT5 checked on tiny weights. |
| Marian (Helsinki-NLP/opus-mt-*) | ✅ Verified | `light translate`: SentencePiece source / target with vocab.json, greedy and beam search as MarianMTModel.generate; opus-mt-en-hi's greedy and beam translations of 5 sentences equal transformers' on CPU and CUDA. |
| BERT | ✅ Verified | bge-small-en-v1.5 embeddings match PyTorch. |
| EmbeddingGemma 2 | ✅ Verified | Embeddings match transformers. |
| RoBERTa (roberta-base, all-distilroberta-v1) | ✅ Verified | Positions from padding_idx+1; mean-pooled embeddings match transformers on real roberta-base and all-distilroberta-v1 (CPU, CUDA F32 and BF16). |
| ModernBERT (base, large, modernbert-embed-base) | ✅ Verified | Global and sliding-window layers, RoPE, GeGLU; matches transformers on real ModernBERT-base and modernbert-embed-base. |
| Qwen3-Embedding-0.6B | ✅ Verified | Qwen3 decoder with last-token pooling; matches transformers on real weights (CPU, CUDA F32 and BF16). |
| Nemotron 3.5 Embed (1B, 8B; text) | ✅ Verified | Bidirectional Ministral 3 text model, mean pooling; the 1B matches transformers 5 on real weights. |

### 1.2 Speech and audio

| Model | Status | Notes |
|-------|--------|-------|
| Whisper (tiny to large-v3) | ✅ Verified | Transcripts match transformers. |
| Qwen3-ASR (0.6B, 1.7B) | ✅ Verified | 1.7B matches transformers. |
| Parakeet TDT 0.6B v3 (also Parakeet RNN-T and CTC) | ✅ Verified | FastConformer encoder (8x depthwise subsampling, relative-position attention, conv module), greedy TDT / RNN-T / CTC decoding, NeMo log-mel features; `light transcribe`, `light serve` STT. Real nvidia/parakeet-tdt-0.6b-v3 matches transformers on English, German and French clips (encoder 6e-6, ids and text exact) on CPU and CUDA; about 19 ms per second of audio on an L4 (transformers 21 ms). Audio over 40 s runs whole with NeMo's long-audio local attention (rel_pos_local_attn, 256 frames each side, up to 20 min a pass): a 300 s clip matches NeMo (encoder 1.1e-3, all 1,493 ids equal) at 63x real time on an L40S. |
| Canary-Qwen 2.5B | ✅ Verified | NeMo SALM: FastConformer encoder, projection and Qwen3-1.7B with its LoRA merged at load; `light transcribe`, `light serve` STT. Real nvidia/canary-qwen-2.5b at F32 against NeMo on an L4 and on CPU: stored window and filterbank exact, every id and transcript exact, encoder within 4e-6 of NeMo on CPU. 113 ms per second of audio on an L4 (NeMo 165). |
| IndicWhisper (Vistaar, 12 Indian languages) | ✅ Verified | AI4Bharat's Whisper fine-tunes on Light's Whisper path (pytorch_model.bin, vocab.json + merges.txt, language ids from added tokens, no language token for Odia; `-language`). Hindi medium and large and Odia medium match transformers on CUDA and on CPU: every id and transcript exact, encoder within 8e-6. Hindi 236 ms per second of audio on an L4 (transformers 286). |
| IndicConformer 600M (22 Indian languages) | ✅ Verified | Same Conformer encoder; per-language CTC and RNN-T decoding as the official model_onnx.py (`-language`, `-decoder ctc / rnnt`), from a folder made by scripts/verify/convert_indicconformer.py. The real ai4bharat/indic-conformer-600m-multilingual export converts as it is (628M parameters, 22 language heads) and matches the official model_onnx.py on onnxruntime (F32, CPU) on FLEURS Hindi, Tamil, Bengali, Marathi and Telugu clips (5 to 10 s): features within 1.7e-6 relative, encoder within 1.4e-5, and with every clip decoded by each of those five language heads all 25 CTC and 25 RNN-T id sequences and texts equal; `light transcribe` on its own features gives the same texts. Against FLEURS' transcripts the matched-language words are off by 0 (hi, te), 0.11 / 0.33 (ta, CTC / RNN-T), 0.05 / 0 (bn) and 0.23 / 0.08 (mr), as the official model. On 2 vCPUs Light runs at 1.1-1.6x real time, the official onnxruntime pipeline at 2.0-3.4x. |
| Cohere Transcribe 2 (2B and nano 450M; 14 languages) | ✅ Verified | Conformer encoder with RoPE and QK norm, Transformer decoder, the dithered NeMo features and the 35 s energy split of long audio, prompt (language or detection, verbatim or clean), the CTC and word boundary heads with forced alignment for word times; `light transcribe` (`-mode`, `-timestamps`, `-align "text"`), `light serve` STT. On the real 2B and nano weights (F32, CPU), three clips (the release's test clip, FLEURS English and Spanish; 8 to 29 s) and five requests (en verbatim and clean, es, language detection) match transformers: features rel 4e-6, encoder rel 2e-5 or better, step logits rel 1.5e-6, every greedy id and text equal, all 302 word times equal (with and without the boundary head). 8 CPU threads: nano 3.4-4.2x real time, 2B 0.9-1.4x (the encoder is about 2x slower than PyTorch's; decoding 2-3x faster). Long audio, on a 156 s clip of 16 LibriSpeech dev-clean utterances (CC BY 4.0) that the release splits into 5 chunks: the split, per-chunk features (rel 3e-6), both heads (rel 6e-7), every greedy id, the joined text and all word times match transformers for nano and 2B (2916 of 2916 and 2910 of 2910 word times equal): the chunk transcripts' times shifted by each chunk's start, and `-align` of one given text across the chunks (the LibriSpeech transcript; it plus words past the end; it five times over, its last 1444 words unaligned with the release's message), with and without the boundary head; `light transcribe` and `-align` give the same text and times. The encoder output is within 6e-6 of an F64 run, except nano's last chunk, where a few ill-conditioned frames put it 4.1e-4 off (the release's own F32 2.0e-4; its padded batch moves that chunk by 5.6e-4). The matmul weights stay at the checkpoint's BF16 by default (F32 compute, `-dtype f32` for F32 weights): the same ids, texts and word times as F32, encoder within 2e-5 and step logits within 1.2e-6 of transformers' F32, where the release's own BF16 is 1.5e-2 to 0.11 and 4.5e-3 to 6.5e-3 off; peak memory on the long clip 4.7 GB for 2B (15 GB at F32) and 1.4 GB for nano (3.5 GB), 6 to 8 percent slower (2B 1.6x real time, nano 4.5x). |
| Kyutai STT (1B en/fr, 2.6B en) | ✅ Verified | Streaming speech to text: Mimi (moshi weight names, moshi's ring-cache streaming) into a decoder-only transformer, 80 ms per step, text after a fixed delay, word times from the end-of-padding tokens; julius resampling to 24 kHz. `light transcribe` (`-stream` prints words as they are decided, `-timestamps`), `light serve` STT, a push API for live audio (`KyutaiSTTStream`). Real kyutai/stt-1b-en_fr and stt-2.6b-en against the release's own script on CPU: Mimi codes all equal on the short clips (English, French), teacher-forced text logits within 1.1e-5 relative, every token, the text and every word time equal (1B: 81/81 tokens and 17 words English, 125/125 and 28 words French; 2.6B: 119/119 and 17 words). On a 79 s English clip both equal the release's F32 run (1B: 998/998 tokens, 179/179 word times; 2.6B: 1036/1036 and 180/180, Mimi codes all equal; the release's BF16 run differs from its own F32 run at 6 and 3 near-tied steps). BF16 on a 4-core CPU, 4 threads: the 1B 0.65x real time (9 steps/s, the release's PyTorch 4.4), the 2.6B 0.21x (4.3 steps/s, PyTorch 1.9). |
| TinyASR (Zipformer packs: en-ru-uk, en-es-it-pt, pl-cs-sk, ...) | ✅ Verified | Telegram's on-device ASR: Kaldi fbank, the Zipformer encoder (ConvNeXt front end, 6 stacks with downsampling, compact relative attention, chunked causal convs, the language vector), the stateless decoder with the optional LSTM and per-language vector, the per-language restricted joiner, RNN-T and TDT greedy and beam 4 (modified beam search; TDT buckets), the streaming pass with layer caches, words with times and quote styles. Loads the float32 checkpoint folders, .tzf files and the INT4 .tzf.gz packs (dequantized). `light transcribe -model TelegramMessenger/TinyASR[/<pack>]` (-timestamps, -language, -decoder greedy), `light serve -model` for /v1/audio/transcriptions. Against the release's Rust library on real packs (en-ru-uk TDT+LSTM, en-es-it-pt RNN-T; FLEURS en 29 s and es, LibriSpeech en): features within 1e-6, front end within 6e-6, encoder within 5e-5 of a 0.9 scale (float32 and the INT4 pack against the library's f32 path), every greedy, beam-4 and streaming token, the text and every word time equal, streaming encoder within 5.1e-5; the streaming decode on the library's own streaming encoder output gives its tokens exactly. Light uses the library's polynomial exp and ln (softplus, sigmoid, tanh): with exact ones a near tie on the en-ru-uk 29 s clip (token 0.0005 above blank in the library's logits) went the other way and put one streaming token 4 frames later. The INT4 pack on the library's default integer path (int8 activations): equal text on es and LibriSpeech, 131/133 tokens on FLEURS en. pl-cs-sk, where the three languages write the same pl pieces and the per-language decoder vector tells them apart, on FLEURS pl, cs and sk clips (10 to 13 s): features within 1e-6, front end within 6.3e-5, encoder within 8.7e-5, streaming encoder within 2.5e-4, every greedy, beam-4 and streaming token, the text and every word time equal, float32 and INT4; the integer path gives the same text on all three. Its float32 folder holds only the shared and first-block rows of the decoder embedding and joiner; Light fills the other blocks as the runtime pack does (zero rows, bias -10000), and so does the reference script's .tzf writer, which the library refused before. A tiny random TDT and RNN-T fixture matches the library at every stage, f32 and INT4. Not ported: Zapformer packs, the library's Silero VAD piece cutting and end-of-turn head (Light cuts audio over 20 s at the quietest 40 ms), tinypar, tinylid, its integer kernels. CPU, INT4 pack (dequantized), 29 s clip on a 6-core i7-8700K, best of 3 interleaved rounds (each the mean of 3 runs, as the library times itself), Light / the library's f32 path: beam 4 1.88 s / 1.72 s at 1 thread, 1.13 / 0.98 at 2, 0.80 / 0.65 at 4, 0.74 / 0.66 at 6; greedy 1.52 / 1.38, 0.84 / 0.77, 0.53 / 0.46, 0.47 / 0.48, with other load on 2 to 4 cores during the run, so the 4- and 6-thread figures are noisy for both (before the beam's per-token LSTM input cache, vector sigmoid and tanh, dynamic task split and few-row products: beam 2.51, 1.54, 1.14, 1.12 s; greedy 1.73, 0.94, 0.63, 0.54 s). Outputs are the same at every thread count. On the 7.7 s FLEURS es clip (en-es-it-pt), beam 4: 0.37 s / 0.36 s at 1 thread, 0.18 / 0.20 at 4. |
| Kimi-Audio (7B) | ✅ Verified | Audio in, text and speech out (`light run -audio`, `-speak`). Real moonshotai/Kimi-Audio-7B-Instruct against Kimi-Audio's own code on CUDA (its transcription and spoken-question clips, a 75 s clip of three 30 s segments, and a multi-turn prompt with a spoken assistant turn): GLM-4-Voice codes all equal but 2 of 938 on the long clip at VQ near ties, Whisper features within 3e-6; in F32 the prefill's and every step's logits within 7e-5 relative RMS and all greedy text and audio tokens equal (the long clip's 176-token transcript too); in BF16 the logits 3.1 % off F32 (the release's own BF16: 3.4 %), the transcriptions equal, the spoken answers parting at near ties and the multi-turn text at step 23; the detokenizer's DiT within 5e-7 and the streamed speech within 1.2e-5 (F32). 48 steps in 1.6 s on an L40S (the release 1.8 s). The real test's long-clip codes and BF16 multi-turn subtests still fail on those near ties (no tolerance added). |
| Mimi (codec) | ✅ Verified | Codes and decoded audio match the reference. |
| Moshi (speech to speech) | ✅ Verified | Matches the reference and runs in real time on an L4. |
| duplex-v0 turn controller (RightNow Duplex v0: streaming audio encoder 38.7M + controller 89.0M; `light duplex`) | ✅ Verified | The release's two checkpoints: a causal log-mel front end and a 12-block rotary transformer with a 250-token window (one 1280-wide vector every 40 ms), and a 12-block controller with a 375-frame window that reads the caller's and the agent's own audio and gives WAIT / START / STOP / BACKCHANNEL every 80 ms; offline and frame by frame (`-stream`, the same function, as in the release), `-probs` CSV. Real RightNowAI/duplex-v0 against the release's own code on CPU in F32, on three scenes from its sample recordings (7 s listening, 6.4 s barge-in, 40 s of turns past both windows): log-mel within 4.3e-7 relative RMS, encoder features within 2.9e-5, controller logits teacher-forced within 4.6e-7, Light's own offline run within 4.3e-6 and its session within 1.5e-6, all 667 frame labels equal in both. One CPU thread: a session step 56-71 ms per 80 ms frame (PyTorch 67-69 ms), 40 s offline in 11.3 s. The speech model the release serves behind it (Step-Audio R1.1, 33B) and its audio decoder are not in the release and not in Light, so there is no reply audio. |
| Haru-4B (full-duplex speech to speech: Qwen3.5-4B backbone, VibeVoice acoustic codec, MeanFlow audio head; `light run -audio -speak -speaker`) | ✅ Verified | One 133 ms frame per backbone position: the user's and the model's 64-dim audio latents and the model's text token summed into one input, the next text token from the tied embedding and the next latent from a one-step MeanFlow MLP; the causal 24 kHz codec streamed frame by frame (F32 in Light); the character card and voice reference prompt, greedy or top-k text with the release's DRY penalty, speak-first. Real higurashi-ai/Haru-4B against the release's PyTorch code on CUDA, on public LibriSpeech speech (a 9 s user turn, a 12.5 s voice reference), listening and speaking first: the codec (encode, stream encode, stream decode) within 3e-6 of the release's float32 codec; in F32 every pass teacher-forced within 4.1e-6 (hidden) and 2.6e-6 (logits) relative RMS, the head within 5.5e-7, all 67 argmaxes and all 67 greedy tokens of both free runs equal ("I'm Haru, I'm Haru, a twenty nine year..."), free-run audio within 2.1e-5; in BF16 hidden states 2.7-4.5 % and logits 1.9-2.7 % off the release's BF16 run, every argmax with a margin over 0.5 equal, the listening run's 67 tokens all equal, the speaking run's equal up to frame 59, where the release's top two BF16 logits tie (that free-run check still fails, kept strict). 28 ms a frame in BF16 on an RTX PRO 4500 (the release 44 ms), 38 ms in F32 (the release 41 ms). |
| Qwen3-Omni (audio, image, video in; text and speech out) | ✅ Verified | Real Qwen3-Omni-30B-A3B-Instruct (BF16, CUDA) matches transformers' thinker: audio and image features within 2.4 and 3.4 %, last logits within 5 %, the greedy reply equal to the end of the turn for a speech clip and a photo. Video in (`light run -video`, the clip's sound interleaved by time): frames sampled at 2 fps, patches equal to the processor's and the prompt ids equal for a drawn clip with and without a speech track; against a BF16 reference the video features differ by 7.7 % (the reference's own BF16 error: it is 7.7 % off an F32 tower), last logits by 6.8 to 7.6 %, greedy replies equal for 32 and 20 of 32 tokens. Speech out: teacher-forced on transformers' 65 frames of codes the talker picks 97 % of its codes and the code predictor 85 to 95 % per group (BF16 on both sides), the end code in place; code2wav on those codes within 1 % of transformers' waveform. Talker and code2wav also match on tiny weights, video and speech too. Video input and speech output are not yet held to the F32 bar: against the BF16 reference the real test misses its limits (logits within 5 %, 90 % of codes per group), which wait for an F32 reference. |
| Qwen2.5-Omni (7B, 3B) | ✅ Verified | Audio, image and video in; text and speech out. Real 3B and 7B in F32 on CUDA match transformers for a speech clip and a photo (log-mel 1e-6, audio features 2e-6, image features 2e-5, last logits 5e-6 relative RMS; all greedy tokens equal); video in and speech out checked on tiny weights only. `light run -image / -audio` and `light serve` (image_url and input_audio content parts) reach the encoders through the chat engine: on the real 3B at `-dtype w16` (BF16 weights, F32 compute) against transformers' thinker computing the same way, the expanded prompt ids are equal and every greedy token is equal for a photo (29 tokens) and a speech clip (20 tokens, the exact transcript), and `light run` and `light serve` give the same replies; `-speak` runs the talker and token2wav but is not yet checked against transformers. |
| Kokoro-82M (TTS) | ✅ Verified | Audio matches kokoro with the same noise. |
| Indic Parler-TTS | ✅ Verified | Matches parler_tts. |
| SNAC 24 kHz (codec: encoder, multi-scale quantizer, decoder) | ✅ Verified | Codes and audio match snac on the real snac_24khz (CPU and WebGPU); the 32 and 44 kHz checkpoints (local attention) match too, on CPU and CUDA. |
| EnCodec 24 kHz (codec) | ✅ Verified | Codes and audio match transformers on the real encodec_24khz at 6 kbps (CPU and WebGPU); the 48 kHz stereo checkpoint matches too, on CPU and CUDA. |
| Vocos mel 24 kHz (vocoder and its log mel features) | ✅ Verified | Mel and audio match Vocos on the real vocos-mel-24khz (CPU and WebGPU). Used by IndicF5 (its checkpoint's own copy, same config); its ConvNeXt blocks and iSTFT also serve indic-speak's decoder. |
| Veena (Hindi / English TTS: Llama-3.2-3B writing SNAC codes; `light tts -model maya-research/Veena`) | ✅ Verified | Token contract, generation and SNAC decoding match the model card's code on the real 3B (in F32 every greedy token of three sentences equal, prompt logits within 7e-5, audio within 5e-6; at BF16 replies part at near ties); 54 tokens/s on an L40S (transformers 34); the tokenizer matches transformers. |
| IndicF5 (11 Indian languages, voice cloning: F5-TTS DiT with flow matching, Vocos; `light tts -model ai4bharat/IndicF5 -ref-audio clip.wav -ref-text ...`) | Done | Character tokens, reference mel, CFG velocities, every Euler state with sway sampling, the mel and audio match the official infer_batch_process on tiny weights with recorded noise (CPU and WebGPU); text tokens and chunking match on the real vocab. The clean-up around the model matches IndicF5's own code sample for sample (pydub's silence functions, preprocess_ref_audio_text's clipping rules, INF5Model's silence removal and −20 dBFS gain, the cross-fade, soundfile's 16-bit write), and torchaudio's resampler matches with a bit-exact kernel; the reference clip is taken as 16-bit mono. Pinyin for Chinese text not ported. On the real weights the ODE states drift from the reference (CPU F32 vs CUDA F32: 4e-4 at step 4, 0.05 at step 32, audio within 2e-3), above the test's bar. |
| indic-speak (22 Indian languages and English: Llama-3.2-3B writing SNAC codes, its own Vocos decoder; `light tts -model bodhan-ai/indic-speak -voice Kavya -style ...`) | ✅ Verified | Prompt (speaker and style blocks), logits, greedy reply, ids_to_codes, SNAC's from_codes and the Vocos audio match the repo's inference.py and vocos/model.py on tiny weights (CPU and WebGPU); prompts match transformers with the real tokenizer. Real 3B at BF16: prompt logits 0.3-0.4% relative RMS, z_q and audio exact for the same codes, but one of three greedy replies parts at token 8 (margin 0.25). In F32 on CUDA every greedy token of three sentences is equal, prompt logits within 7e-7, audio within 6e-6. |
| Breeze TTS 2 (English / Chinese TTS with voice design: T5Gemma 2 text encoder, Qwen3 backbone, depth decoder, Qwen3-TTS 12 Hz codec decoder; `light tts -model BreezeBlue/Breeze-TTS-2`) | ✅ Verified | Real weights at BF16 on CUDA against the official breeze-tts code (English, Chinese, an instruction with CFG 4): first logits 0.5%, depth decoder logits 1% relative RMS, codec audio within 4e-6; BF16 greedy frames part from the reference's after the first frame; in F32 all frames of the three prompts are equal (first logits 4e-7, audio within 7e-6); 14 frames/s on an L4 (real time is 12.5). Voice cloning (the Mimi-based encoder) not ported. Weights: BreezeBlue Research and Non-Commercial License. |
| Caramel-2 (expressive English TTS, 48 kHz: a 14-layer LongRoPE backbone and residual model over the voice's KV prompt, FSQ, a flow estimator drawing 4-frame latent patches with guided Euler steps, a causal snake vocoder; `light tts -model naklecha/caramel-2`, two voices, six tones, `<p:…>` pauses; credit Cloudy, cloudy.so) | ✅ Verified | Real weights in F32 against the release's MLX code: text ids equal, prefill within 1.2e-6, the first patch's flow steps 6e-7, all 15 patches of a sentence with the release's noise within 0.6 % and the same stop, vocoder 4e-6; tiny random weights within 8e-6. 0.14 s a patch (80 ms of audio) on CUDA. Light draws its own noise, so a seed does not give the release's audio. Best-of-N is the release's (`-best-of 4` by default: candidates drawn in lockstep with its runaway limit, scored by its clarity, fry, pause-murmur, speaker and length terms); `-stream` writes audio while it is generated (the streamed vocoder equals the whole decode exactly on tiny weights); an interactive session; its mastering is the release's filters and a gated-RMS loudness, without the Opus round trip |
| NeuTTS Mini 1 (on-device TTS in 9 languages, 24 kHz, word timings, voice cloning: a looped pre-LN backbone writing continuous frames and timing events under a grammar, a flow head, a windowed-transformer and snake-SEANet decoder, a voice encoder; `light tts -model neuphonic/neutts-mini-1`, stock voices, `-ref` cloning) | ✅ Verified | On the real q8_0 weights against the release's own library (2.0.1): for two English stock voices and a German one, the same event streams and word timings; teacher-forced (the runtime's events and frames fed back), no event drawn differently, frames within 2e-2 per frame and the decoder's audio within 1e-2 to 2e-2 (the runtime runs q8_0 matmuls on q8_0 activations, Light in F32); a voice cloned from a 6 s recording gets the same frames, timed stream and warnings, latents within 1e-2. About 0.4x real time on 2 CPU cores (the runtime 3x real time). The ICU normaliser is not ported (numbers in English only), nor the Chinese G2P and Japanese (MeCab) front ends or streaming |
| Phonon S (gradium/phonon-31m-en: 31M English TTS, 24 kHz, a Pocket TTS model: a 6-layer causal transformer over voice-prompt latents and text, an end-of-speech head and a one-step LSD flow head drawing 32-dim latents, Mimi's decoder; `light tts -model gradium/phonon-31m-en`, `-voice` from gradium/phonon-voices) | ✅ Verified | Real weights in F32 against transformers' GradiumPhononTTSForConditionalGeneration (5.24) on four English sentences, two voices, sampled and greedy: tokenizer ids and normalised text equal on 18 strings (the normalizer's lookaround regexes hand-coded), prompt, frame budget and frames after end of speech equal; teacher forced, hidden states within 6.4e-6 (of 5.4), end-of-speech logits 7.6e-5, flow-head latents 3.3e-6; the codec on the reference's latents at 113-118 dB SNR; Light's own run on the reference's noise ends on the same frame (19 to 61), latents within 3.4e-3, waveform 48-82 dB. A tiny random fixture matches at every stage. 2 CPU threads: generation 1.2-1.3 s for 2.6-4.9 s of audio (transformers 0.6-4.6 s), the codec decode 2-4 s (transformers 0.4-1.8 s). Not ported: voice cloning from a recording (the speaker encoder), streaming, an interactive session and `light serve` |
| GLM-4-Voice (speech tokenizer, 9B LM, flow decoder + HiFT; `light glm4-voice`) | ✅ Verified | Spoken or typed chat, several turns, the reply's speech written as it is generated (web_demo.py's streamed decode: growing chunks, mel fades, HiFT source cache; `-offline` decodes in one pass, `-cuda-phase` sums the vocoder's sine phase as torch on CUDA). Real zai-org/glm-4-voice-9b, -tokenizer and -decoder against GLM-4-Voice's own code on CUDA (greedy): on a short question tokenizer mel within 2e-6, all 47 codes equal, F32 logits within 1.4e-5 relative RMS and all 232 reply tokens equal, BF16 logits 0.87 % (prefill) and 2.4 % (steps) off F32 (the release's own BF16: 0.89 % and 2.5 %); on a 33.6 s question (two 30 s segments, batched as extract_speech_token does) mels within 7.2e-7, 419 of 420 codes equal (the other a 3-ulp tie in the release's float32 distances), F32 steps within 1.6e-5 and every teacher-forced argmax of 282 equal; a second turn after the first: prompt and the first reply's text equal to ChatGLM4Tokenizer's, F32 every argmax of 167 equal; the flow's mel within 1.7e-6, the vocoder within 3e-6 (the release's CPU vocoder; its CUDA one 2.3e-4 with `-cuda-phase`, 6.3e-2 without); the streamed decode of a 237-token reply (4 chunks) within 1.6e-6 per chunk's mel and 1.0e-4 for the speech (3.1e-3 with Light's own F0; tiny weights 4e-6); the CUDA phase sum bit for bit equal to torch's. First audio 4.6 s into a reply, 214 tokens in 7.2 s on an L40S. Weights: glm-4-voice licence, academic use free, commercial use after registering with Zhipu AI; credit "Built with glm-4". The real test's long-clip code check still fails on that tie (kept strict). |
| ACE Music V1 Flash (songs with vocals: looped Qwen3.5-2B LM writes a plan, an ABC score and music tokens; DiT; 48 kHz stereo decoder; `light music`) | ✅ Verified | On real weights against the release's PyTorch code: the looped LM's logits (float32, on the cache) within 5e-7, top token equal at 24 of 24 positions; the DiT's whole-song pass over 300 frames with the release's seeded noise 1.2 % (16 midpoint intervals, BF16) and 1.6 % (2) off; the decoder 0.95 % off the release's float16 decoder. A 30 s song takes 2 min 11 s on a 16 GB card (7 GB GPU, 5.4 GB RAM). Light samples with its own generator, so a seed does not reproduce the release's song. `light music` now renders the release's streaming windows (a 256-frame first window, then 768-frame windows that continue 256 frames with a 16-frame redo, each decoded and crossfaded; `-whole` keeps the single pass): on an 800-frame song (BF16, 8 midpoint intervals) each window given the release's overlap is 1.0 %, 1.4 % and 0.3 % off, Light's own windows end 1.3 % off, and the audio is 0.74 % off from the release's latents and 3.2 % from Light's; a 30 s song takes 1 min 41 s on a 24 GB card. The DSpark drafter (`-draft`, 7 drafts a round in the plan and the score, as the release) matches the release's DSparkDrafter in float32: the first round's slot scores 4.7e-4 off, 96 greedy plan tokens equal to plain decoding in both, 43 of 47 rounds identical (the other four differ only in rejected drafts), 48 of 329 drafts accepted in both (2.0 tokens a round); in Light it is exact but slower than decoding token by token (the 30 s song took 3 min 33 s). The quantized LM folders are not ported. |
| DeFormer (music source separation into 12 stems: drums, bass, vocals, piano, acoustic and electric guitar, wind, pitched percussion, keys, sitar, sfx, strings; `light separate`) | ✅ Verified | Matches the release's own code on the real deformer_paper.pt (F32, CPU) on 10 s of a band recording: STFT, encoder, De-Mix and stems of the first window within 2e-6 relative RMS, and the whole song's overlap-add within 9.7e-7 (per stem up to 1.8e-4 on near-silent stems, max diff 1.1e-6); deformer_paper_adv.pt matches on the first window (stems 1.0e-6). CPU speed with random weights at the paper shapes on a 6-core AVX2 CPU, a 0.5 s window (the 4 s window needs more than 10 GB in both Light and torch): 26.5 s on 6 threads (torch 16.1 s), 84.5 s on one (torch 65.8 s); the linears' register-tile GEMM is now most of it. |
| Stem Fission (music source separation: vocals, drums, bass and other with v1-Large or v1-Small; isolated vocals into dry vocals and reverb with dereverb-v1-Large; `light separate -model facebook/stem-fission -variant ...`) | ✅ Verified | Matches the release's own code (F32 on CUDA, TF32 off) on 10 to 13 s of a song Light made with ACE Music (48 kHz, so resampled to 44.1 kHz and back). First 8 s chunk, stage by stage (relative RMS): log-mel 3.8e-6 to 8.5e-6, encoder features 2.0e-5 to 2.6e-4 (all layers, layer-normed), each separator's spectral encoder 5e-7 to 5.4e-6, masks 6e-8 to 1.3e-5, v1-Large's refinement passes 1.7e-7 to 1.6e-6, chunk stems 2.2e-7 to 1.3e-6 (1.4e-6 or less with the reference's features fed in). Whole excerpt (cross-faded chunks): v1-Large 4.7e-5, v1-Small 1.4e-5, dereverb-v1-Large 6.5e-6, max |diff| 5.1e-6 to 6.7e-5. Near-silent stems sit higher in relative terms at the same absolute error: v1-Large drums 7.1e-4, v1-Small drums 5.0e-4 (max |diff| under 4e-6), and the dereverb run's reverb 9.4e-3, above its 1e-3 bar (max |diff| 5.1e-6, the same as the vocals stem's: reverb is the input minus the vocals, and the input was already dry; the check is kept strict). On a T4 in F32 Light is 2x slower than PyTorch for v1-Large (859 s against 433 s for 10 s at the highest quality: 3 separators, 3 passes, 4 chunks per sample) and dereverb (39 s against 23 s), 4.5x for v1-Small (49 s against 11 s for 13 s); host memory 5.2 GB against 9.0 GB (v1-Large), PyTorch's peak GPU allocation 6.2 to 10.9 GB, Light's allocator fills the 15 GB card. |
| Drama 3 (fishaudio/drama-3, expressive TTS) | Not ported (licence) | The release's code (fish-speech) is itself under the Fish Audio Community License 1.0, which covers translations of it as Derivative Works: they must ship under that licence (its text, a Notice file, "Built with Fish Audio"), it is non-sublicensable and forbids hosted TTS / voice-cloning services, so a port cannot sit under Light's Apache 2.0. Weights: research and non-commercial use free; commercial use allowed only while the user's annual revenue is under USD 500k (a written licence above that), no hosted service, no voice imitation without consent, no training other speech models on outputs. |
| Voice isolator (inworld/voice-isolator-v1.5 and v1: keeps the voice, drops noise, music and room; a band-split dual-path network on the 48 kHz STFT, 46 bands, time attention with rotary positions and exclusive self attention, attention across bands, bidirectional Mamba along time and across bands, per-band heads giving a bounded complex mask and residual; `light isolate`, `-policy foreground|both`, `-rest`) | ✅ Verified | Real offline checkpoints in F32 against the release's package (inworld-voice-isolation 1.5.0, CPU) on speech from Light's fixtures and Phonon mixed with pink noise, chords and clicks at 0 dB: STFT within 1.5e-5 (of 109), band tokens 1.9e-4 (of 4.7), every block teacher forced within 2.3e-5 (the last 6.6e-3 of 7600), the first 8 s window's decoder output from Light's own chain within 1.7e-5, and the voice of a 13.6 s clip (two windows, 2 s crossfade) 126 dB from the release's for v1.5 foreground and both and for v1; SI-SDR from -0.1 to 14.5 dB, the release's to 0.01 dB. The release's kaiser_best resampling (for other input rates) matches within 2e-5. A tiny random fixture matches at every stage. CPU, 2 threads: about 450 s per 8 s window, 0.02x real time (the release with its default scan 200 s), before the four-channel AVX2 Mamba scan (the scalar scan's bits) and the fused CPU attention; with random weights at v1.5's shapes on a 6-core AVX2 CPU an 8 s window now takes 32.4 s on 6 threads (was 50.5 s; the release 35.6 s), a 2 s window 28.6 s on one thread (was 47.8 s; the release 25.7 s). Not ported: the vocals policy and stereo branch of v1.5, the causal realtime checkpoint and streaming, the release's C and Triton scans |

### 1.3 Diffusion, video and 3D

| Model | Status | Notes |
|-------|--------|-------|
| Stable Diffusion 1.5 | ✅ Verified | Text to image and img2img match diffusers. |
| SDXL base | ✅ Verified | Matches diffusers. |
| SD3, SD3.5 (Large, Large Turbo, Medium) | ✅ Verified | Medium and Large Turbo match diffusers. |
| FLUX.1 (schnell, dev) | ✅ Verified | Matches diffusers, with LoRAs. |
| FLUX.1 Fill (inpainting) | ✅ Verified | Matches diffusers on the real weights. |
| FLUX.1-dev + XLabs IP-Adapter v2 | ✅ Verified | Matches diffusers on the real weights, true CFG included. |
| FLUX.2 (dev, klein) | ✅ Verified | Text to image and multi-reference editing match diffusers. |
| FLUX 3 Image Klein | ✅ Verified | Real weights: text encoder matches F32 to 6e-7; fed the reference's inputs, every step's velocity is 0.25-1.4% from the transformer run at F32, closer than diffusers' own BF16 run (1.3-2.8%, part of it from rounding the timestep to BF16). 1024x1024, 8 steps on a 16 GB card: 2.7 s a step, 28.5 s an image, 15.5 GB peak. |
| Z-Image (Turbo) | ✅ Verified | Matches diffusers, with LoRAs. |
| Qwen-Image 2.1 | ✅ Verified | Real weights: text encoder matches F32 to 2e-6, each step within 1.9x the first step's error, final image 1.3% off the BF16 reference. |
| Qwen-Image-2.1-Turbo | ✅ Verified | `light image Qwen/Qwen-Image-2.1-Turbo`: the checkpoint's own 8-step schedule (sample_sigmas), no CFG, on the Qwen-Image 2.1 path (same architecture). Real weights at 2048x2048 against diffusers: text encoder matches F32 to 2.7e-6; fed the reference's inputs, every step's velocity is 0.18-1.3% from the transformer run at F32, closer than diffusers' own BF16 run (0.6-5.8%, most of it from rounding the timestep to BF16); free-run image 6.4% off diffusers' BF16 one (same picture). On a 48 GB card: 3.27 s a step and 35.8 s an image (diffusers 2.31 s, 28.9 s), 26.6 GB peak loading the models in turn (diffusers 39.1 GB). Licence: Qwen Research License, non-commercial only (commercial use needs a separate licence from Qwen). |
| HiDream-O1-Image (full and Dev) | ✅ Verified | Text to image and editing match the authors' code on the real weights of both models (the full model's UniPC with CFG, Dev's Flash and Euler samplers). |
| Qwen-Image-Edit 2509, 2511 | ✅ Verified | Edits with 1 to 3 pictures match diffusers, with the Lightning LoRA. FP8: lightx2v's and ComfyUI's scaled FP8 files load with -transformer and stay at 8 bits; on the real 2511 weights one transformer pass of lightx2v's FP8 file is 1.5 to 2.2% off BF16 (relative RMS, teacher-forced at sigma 1, 0.6, 0.3), its Lightning-merged file 3.6 to 7.8% off BF16 with the Lightning LoRA, and the 40-step edit is 26.8 dB PSNR from the BF16 one (22.8 dB for the 4-step Lightning pair) at 42 GB peak instead of 61 GB and the same speed (2.9 s a step at about 1 MP; Lightning 4 steps in 15 s). |
| TwinFlow-Qwen-Image | ✅ Verified | 2-step images match TwinFlow's code on the real weights. |
| Krea 2 (Turbo, Raw) | ✅ Verified | Real weights: text encoder matches F32 to 1e-6, each step within 2.3x the first step's error. |
| MiniMax-H3-Image | ✅ Verified | Real weights: each step within 2.1x the first step's error; 6-step drift gives a 13% different image of the same scene. |
| Ming-Image-0.2-Design | ✅ Verified | RGBA text to image. Real weights: the language model matches the reference's F32 run at every layer (to 1e-6); the reference's own BF16 run is 11 % off its F32 one, so its prompt states differ from Light's by that much. Each step within 2.9x the first step's error. On a 16 GB RTX 5060 Ti: 1024x1024 in 8 steps at 3.2 s a step (94 s with the language model read from disk); 2048x2048 does not fit the card. |
| PixelGen (XL class to image, XXL text to image) | ✅ Verified | Pixel-space JiT, no VAE (`light image BiliSakura/PixelGen-diffusers/PixelGen-XL-16-256 "golden retriever"`, or `.../PixelGen-XXL-16-512-t2i` with text); matches PixelGen's own code and samplers on tiny weights (CPU and WebGPU) and on the real XL and XXL in F32 on CUDA (forward 2e-6, 10-step samples 5e-6 / 7e-5 relative RMS; Qwen3 text features 2e-5). Weights Apache 2.0. |
| Ideogram 4 | ✅ Verified | Real weights (ideogram-ai/ideogram-4-fp8, FP8 kept) match diffusers step by step: each teacher-forced step within 2.0x the first; 0.87 s a step at 1024² (diffusers 1.42), 33 GB peak (diffusers 54); 9.4 GB on a 16 GB card. ComfyUI's scaled FP8 files load too. Non-commercial licence. |
| MOSS-Image (SFT, Base) | ✅ Verified | Text to image (`light image OpenMOSS-Team/MOSS-Image-SFT "..."`; Apache 2.0). On the SFT weights against the release's pipeline_moss_image.py at the card's settings (1024², 50 steps, guidance 3 with block 22 skipped in the negative branch), teacher-forced on its latents: every step's velocity 0.7-1.8 % from the release's transformer run at F32, at most 0.38x the release's own BF16 error (2.8-4.9 %); with F32 arithmetic Light's transformer equals that F32 run to 2e-6 to 2e-5 at every step. Prompt ids equal; text states 1.2 % from the release's BF16 encoder (Light computes it in F32). A seed gives the release's noise (torch's CPU randn, within 2e-6). 1.85 s a step on a 48 GB card (the release 1.54), 17 GB peak on the device (the release 28.4 GB). Tiny weights match the release's code on the CPU at F32 (2e-5). The Base weights are the same architecture, not run. |
| GLM-Image (text to image and editing) | ✅ Verified | zai-org/GLM-Image at 1024 x 1024, 50 steps, vs diffusers on an L40S: the image from the reference's tokens 0.3 % off, every step within 2.1x of the first (teacher-forced); an edit's source tokens equal diffusers' F32 vision tower's in 1022 of 1024 (its BF16 tower's differ in a quarter). 1.12 s a step (diffusers 0.83), 22 GB; with 16 GB of the card 2.79 s, 9.5 GB. On a 16 GB RTX 5060 Ti with 30 GB of host memory, `-encoder-device cpu -stream` does not fit the host (21.9 GB resident with the decoder on the CPU, then swap; stopped). Tiny weights match on CPU and WebGPU too; FP8 transformer. |
| BitDance-14B (64x, 16x) | ✅ Verified | Text to image (`light image shallowdream204/BitDance-14B-64x "..."`): the Qwen3 decoder over 32-bit binary tokens, 64 or 16 tokens a step, the diffusion head's Euler-Maruyama sampler with CFG and the binary autoencoder's decoder. On BitDance-14B-64x's weights against the release's own code at BF16 (1024 x 1024, 50 head steps, CFG 7.5), teacher forced on its draws and bits: prompt tokens equal; the head on the release's conditions gives its F32 run (every sign equal; the release's BF16 flips 0.2 to 0.6 percent); decoder states 2.7 percent from F32 on average (the release's BF16 2.2); the image 0.23 percent from F32 (the release's 0.33). On tiny weights (F32) every bit equal from the same seeded draws. |
| NextStep-1.1 and NextStep-1-Large-Edit | ✅ Verified | Text to image (`light image stepfun-ai/NextStep-1.1 "..."`) and editing (`light image -image photo.png stepfun-ai/NextStep-1-Large-Edit "..."`): the Qwen2 decoder over continuous tokens, the flow-matching head's SDE sampler with text and image CFG, and the VAE match both releases' own code on tiny weights (F32, CPU: every sampled token within 7.5e-7, the image's bytes equal) and on the real weights at 512 x 512, BF16 on CUDA, each stage judged against an F32 run of the release's code next to the release's own BF16 error (scripts/verify/ref_nextstep_real.py, diffusion/nextstep_real_test.go). 1.1: VAE decode 4.1e-4 (the release 1.0e-2), the head on all 1024 tokens from the release's conditions and noise 3.8e-3 (2.5e-2), the decoder teacher-forced 3.2e-2 (3.6e-2). Edit: VAE decode 2.2e-4 (5.6e-3), encode 5.5e-4 (1.6e-2), head 2.6e-2 (4.1e-2), decoder 5.4e-2 (1.7e-1: in BF16 the release rounds its RoPE frequencies, which shows over the Edit's 1,058-token prompt). Light's own runs from the release's draws drift within the first tokens, as BF16 runs at CFG 7.5 do, and give images of the same prompt and quality. With `light image` a 512 x 512 image takes 239 s with 1.1 (the release 153 s) and 458 s with Edit (the release 244 s) on a 48 GB card, peak GPU memory 30.9 and 34.9 GB (the release 29.1 and 29.9 GiB allocated); loading takes 20 s (the release 28 to 29 s). |
| Jeveration | ✅ Verified | One-pass text to image matches the released pipeline. |
| Lumina-DiMOO (text to image, editing, in- and outpainting, questions about an image; `light dimoo`) | ✅ Verified | Masked discrete diffusion on LLaDA-8B over text and VQ image tokens. On the real weights against the release's own code (BF16) and its F32 yardstick, teacher forced on its canvases and draws: prompt tokens equal; the VQ tokenizer on a real 1024 px image gives strict F32's codes (4096 of 4096; the release's TF32 convolutions change 126) and decode within 2e-6; text-to-image logits equal F32's (the release's BF16 is 0.2 to 0.4 percent off) and the sampled codes are F32's picks from the same draws (99.7 percent and up; the release's BF16 Gumbel-max keeps only 27 to 42 percent of them); understanding (128 greedy steps over 1024 tokens) places F32's tokens at every step (the release's BF16 differs at 15 positions). Earlier, on tiny weights: On tiny weights against the release's own code and diffusers' VQModel (F32, CPU): encoder latents within 2e-6 and codes equal, decode within 3e-6 with the PNG bytes equal, joint text + image logits within 5e-6; seeded text to image, inpainting and editing give the release's canvas at every step (torch.manual_seed's CPU stream reproduced draw for draw), and understanding its tokens. Prompts tokenize as transformers does. The crop for editing and questions is centred (the release's is random). |
| Emu3.5-Image, Emu3.5 (text to image, any to image) | ✅ Verified | Pure next-token image generation (`light image BAAI/Emu3.5-Image "..."`, `-image` for any to image): the Qwen3-style 34B decoder, the release's sampler (guidance on the log-probabilities against a prompt without the text, per-modality top-k / top-p, forced size, rows and end) and the 131072-code vision tokenizer match the release's own code on tiny weights (F32, CPU): teacher-forced on its sampled tokens every step keeps the same tokens with scores within 4e-6 relative, VQ latents and images within 6e-6 with codes and uint8 images equal; prompts (with an encoded reference image) tokenize as the release does. On the real BAAI/Emu3.5-Image weights (BF16, CUDA) against the release's own code at a 32 x 32 token grid (512 x 512, 1104 tokens): prompt ids equal; teacher-forced on the release's run, hidden states after 1 to 64 layers and logits are as close to an F32 yardstick as the release's BF16 (logits 0.84% vs 0.99% relative RMS); on the 1024 guided image steps the processed scores' argmax matches F32 on 77.0% (the release 74.1%: guidance 5 amplifies BF16 rounding), forced steps all equal; the vision tokenizer within 4.7e-4 relative RMS. 0.106 s a token on an RTX PRO 6000 (the release 0.113), a 512 x 512 image in 113 s, 79 GB peak on the card (the release 73 GB). |
| Image editing (img2img, inpainting, ControlNet, IP-Adapter) | ✅ Verified | SD 1.5 and SDXL with h94's IP-Adapter match diffusers; the other models on tiny weights. |
| SD-Turbo, SDXL-Turbo, LCM-LoRA (1 to 4 steps) | Done | Euler and Euler ancestral with trailing timesteps and the LCM scheduler, read from the repo's scheduler config or chosen with a sampler option; SD 2.x layout (GELU OpenCLIP text encoder, "!" padding, linear projections, v-prediction). Text to image, img2img and LCM with LoRAs match diffusers on tiny weights (CPU and WebGPU). SD-Turbo / SDXL-Turbo weights are non-commercial. |
| Live LoRAs and `light restyle` (game-frame restyle) | Done | SD / SDXL LoRAs (kohya incl. SGM names and conv adapters, PEFT, diffusers) kept as side branches with a per-LoRA weight that changes between frames at no cost, or merged; two LoRAs at five mixes match diffusers' set_adapters on tiny weights (CPU, WebGPU, and CUDA on the fused kernels, which run the side branches beside their GEMMs and convolutions). `models.Restyler` keeps the model loaded, encodes the prompt once, takes a frame, a depth map and LoRA weights per call; ControlNet img2img with a cross-fade matches diffusers. `-bench N` times 512 x 512 frames. Real SD-Turbo and SDXL-Turbo image-to-image match diffusers in F32 on CUDA (2e-6 / 4e-5 relative RMS); on CUDA `light restyle` runs F16 convolutions and GEMMs under F32 streams (`-dtype f32`, `bf16` and `f16`), its pictures 58 to 63 dB from F32's. `-tiny-vae` (AutoencoderTiny: TAESD, TAESDXL; matches diffusers) makes and reads the latents instead of the VAE, with small changes of detail. The UNet (with its ControlNets) and the VAE run as captured CUDA graphs once a frame repeats the last one's weights and size, the eager frames' pictures; a LoRA cross-fade keeps the UNet eager. A 512 x 512 frame: SD-Turbo 68 ms, 31 with the tiny VAE (33 frames a second); SDXL-Turbo 106 and 40, on an RTX 4090. |
| Wan 2.1, 2.2 TI2V-5B, A14B | ✅ Verified | Text and image to video match diffusers. |
| StreamDiffusionV2 (streaming video restyle) | Done | The causal Wan2.1 with its rolling KV cache, sink refresh, RoPE rewind, stream batch and motion-aware noise matches the official code on tiny weights across 24 chunks (CPU and WebGPU), and on the real 1.3B weights (480 x 832, 25 frames, 2 steps, F32): the VAE encode within 2.6e-7, all 8 DiT calls within 4.9e-6 with the same 360 sink checks and 69 refreshes, the decode within 6.3e-6; Light's own run within 2.9e-6 on the latents of the 2 outputs checked so far (the release's BF16 run is 1.2e-2 off); `light restyle -model streamdiffusionv2`. |
| Wan 2.2 A14B Lightning (4 steps) | Done | Sampling matches on tiny weights; real weights pending. |
| Helios 14B (Base, Mid, Distilled) | ✅ Verified | Long videos from text, a picture or a video, 33 frames at a time. All three real models vs diffusers (640 x 384, 65 frames, text to video): one transformer call 3 to 7 times closer to F32 than diffusers' BF16; the clips 2.4 to 3.4 % off on average (BF16 drift over the steps). 65 frames on an RTX PRO 6000: Distilled 44 s, Mid 149 s, Base 244 s. Tiny weights match on CPU and WebGPU too. |
| SkyReels-V2 DF 1.3B (diffusion forcing) | ✅ Verified | Long, extendable video on Wan 2.1 (`light video skyreels-v2`), one noise level per latent frame. Real DF-1.3B-540P vs diffusers at F32 (960 x 544, 33 frames, 20 steps): one transformer call 2e-6 off (diffusers' BF16 1e-2), the frame-wise scheduling exact to 2e-8, the clip 3e-5 off; a 57-frame extension in three windows 0.0015 off. 7.7 s a step at F32 (diffusers 7.9 s), 1.5 s with BF16 on an L40S. Extension follows the Skywork release by default: diffusers' way breaks into noise after the first window (`-latent-history` keeps it). Tiny weights also cover the asynchronous mode, causal blocks and image to video. |
| Matrix-Game 4.0 (game-frame re-rendering, `light world`) | ✅ Verified | Skywork's causal Wan2.2-Fun-5B-Control re-renders a game engine's low-poly frames 4 at a time, with a 21-frame KV window and an identity sink (castle, ancient-egypt, racing). `light world` plays an action script in a toy engine (or takes `-control` recordings). Real castle weights vs the release's code (864 x 480, 97 frames, 25 chunks, 2 steps), teacher-forced on every step: the DiT at F32 within 1.2e-4 (the release's BF16 is 0.08 off on average, 0.21 at worst); the streamed control latents 0.010 and the sink 0.008 off its BF16 VAE, its latents decoded at 51 dB, UMT5 0.021. A free run from the same noise is 4e-4 off the release's F32 run after the first chunk, 0.012 after the second, 0.15 after the third, then parts ways (about 0.8 from the sixth chunk on), as the release's own BF16 and F32 runs do (0.18, then 0.76), so the test's free-run bar (0.01 on every chunk) fails. Speed: 0.69 fps against the release's 4.4 (encode and decode are slow). |
| FastWan 2.2 TI2V-5B | Done | The 3-step sampler matches FastVideo's on tiny weights. |
| LTX-2 | ✅ Verified | Video with sound matches diffusers, one model load for many clips. |
| LTX-2 two-stage (spatial and temporal latent upsamplers) | ✅ Verified | Half size or half frame rate, the x2 upsampler, then a short refinement (`-upscale`, `-temporal-upscale`). Real LTX-2.3 weights with F32 attention against diffusers with F32 activations: every step's video velocity within 2.4 % (bar 3 %), audio 0.2 %; the free runs are held where diffusers' own F32-activation and exact runs agree. |
| LTX-2.3 | ✅ Verified | Gated attention, prompt modulation, STG, the 48 kHz vocoder, the distilled 8-step recipe. Real weights, same arithmetic on both sides: with F32 attention the 8-step run is 0.065 from diffusers' F32-activation run, with exact F32 0.033 from diffusers' exact-F32 run (bar 0.08); per step within 1.8 %. Two diffusers runs that differ only in input rounding end 0.36 apart, so the drift against the BF16 reference is precision, not code. 0.90 s / step vs diffusers 0.31 s on an H200 (BF16). |
| LTX-2.5 | ✅ Verified | Gemma 4 Unified text encoder, the duration head (clip length from the prompt), the NATTEN diffusion decoder, keyframes and video conditions (`-keyframe` takes an image or a video, at latent frame 0 too, in the two-stage recipe as well), motion speed (`-motion-speed`), the decoder's tiled decode (`-decoder-tiles`). Real weights vs diffusers (768 x 512, 41 frames with sound, distilled 8 steps): in exact F32 on both sides the latents 0.6 % off and the video 0.3 %; each step 1 to 2.5 % from diffusers' F32 run. At BF16 the clips part over the last steps on both sides (diffusers' BF16 run ends 24 % from its F32 run, Light 22 %); the video 7 % off. RTX PRO 6000: 0.32 s a step with the fused CUDA blocks (diffusers 0.32; 0.66 unfused), 53.5 GB peak (diffusers 72). Tiled decode vs diffusers' tiled_decode, F32 both sides, 97 frames at 1280 x 768 (4 tiles): 8.7e-7 relative RMS; Light 49.9 s and 47.8 GB (untiled 35.3 s, 92 GB), diffusers 17.6 s and 31.6 GB. Video conditions in the two-stage recipe (a video at frame 0, a video and an image appended), BF16, each step teacher-forced: within 1.75 % of diffusers' latents. The DFR recipe (`-dfr`: keyframe slots on a padded canvas, half-size pass, upsampler, full-size pass with the reference, a temporal refine round; LTX2DFRPipeline / LTX2DFRTemporalRefinePipeline) on real weights, BF16, an image and a video condition, 768 x 512, 41 frames (a 49-frame canvas, 97 after the round): each step teacher-forced within 2.81 % of diffusers' latents (stage 1, 2 and both round tiles); the canvas layout and tile plans exact; `light video -dfr`, 49 frames: 97 frames at 48 fps in 40.1 s after a 3.2 s load. The spatial epilogue matches on tiny weights only (CPU and CUDA); the Pixel Spatial Upscaler IC-LoRA is not applied. The other tiny checks match on CPU and WebGPU too. |
| MiniMax-H3 (video with sound) | ✅ Verified | Matches the reference. |
| MiniMax-H3 AnyFlow 2.0 (4 steps) | ✅ Verified | NVIDIA's 4-step adapters match AnyFlow's own pipeline on the real weights (text to video); Ref2VA runs too. |
| Steppe-H3-Video (latent upscaler) | ✅ Verified | Doubles H3's resolution and / or frame rate before decoding; matches Steppe's own code on the real weights. |
| Kandinsky 6.0 (video with sound, distilled) | Done | Text and image to video with sound match diffusers on tiny weights. |
| CogVideoX-5B, -2B, 1.5 | ✅ Verified | Text to video (`light video zai-org/CogVideoX-5b`): the expert transformer with 3D RoPE, the VAE decoder in its frame batches, the DDIM and DPM schedulers with dynamic CFG. On the real weights at 720x480, 49 frames, 50 steps against diffusers (BF16 weights), each stage fed diffusers' own input: T5 ids equal, prompt states 1.1e-5 from F32, transformer calls 0.0008-0.005 from F32 (diffusers' BF16 0.004-0.017), DDIM steps 0.002, VAE decode 0.0003 from F32 on average; Light's whole run is 0.091 (latents) and 0.013 (frames) from diffusers' F32 run, where diffusers' BF16 run is 0.42 and 0.092. Image to video (`light video -image <file> zai-org/CogVideoX-5b-I2V`): the VAE encoder, the posterior sample, the image latents on doubled input channels and the learned position table. On the real weights at 720x480, 49 frames, 50 steps, each stage fed diffusers' own input: VAE encoder 0.0014 from F32 (diffusers' BF16 0.0049), transformer calls 0.001-0.004 from F32 (diffusers' BF16 0.004-0.016), DDIM steps 0.002, DPM steps (with diffusers' noise draws) 0.002, VAE decode 0.00014; Light's whole run is 0.037 (latents) and 0.0028 (frames) from diffusers' F32 run, where diffusers' BF16 run is 0.076 and 0.0062, and Light's DPM run (same noise draws) is 0.34 from diffusers' BF16 DPM run (no F32 DPM run to hold it to). CogVideoX-2B (`light video zai-org/CogVideoX-2b`): the sin-cos position table without RoPE, FP16 weights kept FP16 with attention on FP16 tensor cores. On the real weights at 720x480, 49 frames, 50 steps against diffusers (FP16), each stage fed diffusers' own input: prompt states 1.2e-5 from F32 (diffusers' FP16 0.0037), transformer calls 0.00009-0.001 from F32 (diffusers' FP16 0.0003-0.004), DDIM steps 0.0003, VAE decode 0.00004; Light's whole run is 0.012 (latents) and 0.001 (frames) from diffusers' F32 run, where diffusers' FP16 run is 0.061 and 0.0075. CogVideoX 1.5 (zai-org/CogVideoX1.5-5B, -5B-I2V): temporal patches of 2 frames, RoPE on the patch grid's integer positions, the front padding of the latent frames, the ofs embedding and 16 fps match diffusers on tiny weights (text and image to video); on the real 1.5-5B weights at 1360x768, 17 frames, 25 steps, the transformer calls are 0.003-0.031 from F32 (diffusers' BF16 0.009-0.054) and the DDIM steps 0.002, fed diffusers' inputs. The VAE decodes in diffusers' tiles (enable_tiling: 240x360-pixel tiles, `-vae-tiling`, on by itself when the whole decode would not fit or is too large for cuDNN, as at 1360x768): 5e-7 from diffusers' tiled decode on tiny weights, 0.0002 from its F32 tiled decode on the real 1.5-5B at 1360x768. Light's whole 1.5 run (25 steps, tiled decode) with T5 and the transformer at F32 is 0.00012 (latents) and 6.5e-6 (frames) from diffusers' F32 run; with the BF16 weights it is 0.10 and 0.015, about as far as diffusers' own BF16 run (0.097 and 0.012), so it misses the bar the other CogVideoX runs meet (half that distance). CogVideoX1.5-5B-I2V on the real weights at 1360x768, 17 frames, 25 steps, tiled decode, from a generated first frame, each stage fed diffusers' own input: VAE encoder 0.0017 from F32 (diffusers' BF16 0.0066), the image frame's latents 0.0039 from those of diffusers' F32 encode (diffusers' BF16 latents 0.022 from them, so Light's are 0.022 from diffusers' BF16 ones, over that check's fixed 0.02 bar), transformer calls with the ofs embedding 0.003-0.036 from F32 (diffusers' BF16 0.010-0.052), DDIM steps 0.002, tiled VAE decode 0.00015; Light's whole run with the BF16 weights is 0.038 (latents) and 0.0014 (frames) from diffusers' F32 run, where diffusers' BF16 run is 0.057 and 0.0035: the frames meet the half-distance bar, the latents do not (bar 0.029); with the transformer at F32 the calls are 2e-6 to 7e-6 from diffusers' F32 and the whole run 1.2e-5 (latents) and 4e-7 (frames). |
| PAN 2 (world model video) | ✅ Verified | Text and image to video (`light video IFM/PAN2`, `-image`). Real weights vs diffusers (832 x 480, 33 frames, 30 steps, BF16): token ids equal, the prompt states as close to F32 as diffusers' own BF16, one transformer call within 1 % (text to video) and 1.8 % (image to video), the first-frame conditioning within 1.1 %, the clips from the same noise 1.2 % off on average. The guardrail is not ported; FastPAN2 needs its sparse attention. |
| HunyuanVideo 1.5 (480p T2V, I2V, distilled and step-distilled; 720p super-resolution) | ✅ Verified | Text and image to video (`light video hunyuanvideo-1.5`, `-variant`, `-image`; quoted text in the prompt goes through the ByT5 glyph encoder). Defaults follow the release: 480p_t2v (480p_i2v with `-image`), 50 steps, 121 frames, and the super-resolution stage on (`-sr auto|720p|1080p|off`; the release-layout weights of tencent/HunyuanVideo-1.5). `-rewrite MODEL` expands the prompt with a chat model, using the release's own rewriter instructions, which are fetched at run time and not shipped. Super-resolution on real weights (480p_t2v, guidance 6, 50 steps, 61 frames, then 720p_sr_distilled, 6 steps, to 1280 x 720), checked against the release's SR loop with diffusers' model: the upsampler is 8.6e-7 from the reference's F32 path; each teacher-forced SR update is 1.4 to 3.1 % off (bar 10 %); a free SR run on the reference's base latents ends 2.3 % off (bar 15 %). Light takes 5.3 s a guided base step and about 9 s an SR step, against diffusers' 9.6 s and 20 s. With the same noise, Light's whole clip looks as good as the reference's, faces and hands included. The poor people in earlier clips came from their settings (distilled, 30 steps, short prompt, no SR). Real weights vs diffusers (848 x 480, 33 frames; 480p_t2v_distilled 20 steps, 480p_i2v_step_distilled 12 meanflow steps): token and glyph ids equal; with F32 weights each teacher-forced step's update within 1.2e-4 (T2V) and 4.3e-4 (I2V) of diffusers' F32 step, the prompt states 1.5e-6, SigLIP 1.3e-4, the first-frame latent 1.5e-4, the whole F32 T2V run 0.7 % off, and Light's decoder on diffusers' latents 8e-5. With BF16 weights Light stays near F32 (final latents 4.5 % from diffusers' F32 run for T2V, 0.2 % for I2V) while diffusers' own BF16 run is 15.8 % and 1.5 % away, so the checks against diffusers' BF16 run miss their bars: T2V final latents 0.157 (bar 0.15), one teacher-forced update 0.108 (bar 0.1), SigLIP states 0.185 (bar 0.05; diffusers' BF16 SigLIP is 0.185 from its F32). Left: the 1080p super-resolution stage and the 720p variants on real weights; the sparse-attention variant (not ported). |
| Vidu S3 Editing Mini, Avatar Mini (video editing, talking avatar) | ✅ Verified | Edits a video from a text prompt and up to two reference images; Avatar Mini makes a portrait speak a voice track (DAC + wav2vec2 audio). Real Editing Mini against Vidu's own code: decoded video 1.5 %, last backbone chunk 4.6 %, last refined chunk 7 % (bars 8 %). Taken from Vidu's history chunk by chunk, backbone chunks are 1.2 to 2.1 % and refiner chunks about 1 %; the chunk-4 outlier comes from a step that amplifies a 1 % state difference, and Vidu against itself peaks there too. T5Gemma 9B at F32 matches Vidu's F32 encoder to 1.8e-5. |
| Video files | Done | AVI and GIF in pure Go, MP4 through ffmpeg. |
| Virtual try-on (klein 4B, OmniTry, CatVTON, Leffa, OOTDiffusion, FitDiT) | Done | `light tryon` with a clothes parser; all six match their code on tiny weights. CatVTON tops use its own mask maker's recipe on the parser's labels (`-mask-style catvton`, matched to a re-implementation on a drawn label map; `simple` is the old mask). Leffa also takes a DensePose map you supply; FitDiT needs a DWPose image of the person (`-pose`). CatVTON, Leffa and OOTDiffusion (hd and dc) also match their official code on real weights (image 1.2e-2, 3.4e-3 and 6e-4 relative RMS at 768x1024, faster per step than the official code). CatVTON with `-part top` on a 16 GB RTX 5060 Ti: 2.8 s a step at 768x1024 (142 s for 50 steps). |
| StableVITON try-on | Done | `light tryon -model stableviton -densepose <map>` (CC BY-NC-SA 4.0); matches its code on tiny weights. |
| Try-on LoRAs (klein base 9B, Qwen-Image-Edit) | Done | `light tryon -model klein9b-fal` / `klein9b-avisw` (one file) and `qwen-edit-tryon` (FoxBaze's, on the first Qwen-Image-Edit) with their cards' settings; every LoRA tensor name maps. The first Qwen-Image-Edit's pipeline (one image) matches diffusers on tiny weights. |
| IDM-VTON (try-on on SDXL) | ✅ Verified | `light tryon -model idm-vton -densepose <map>` (the same DensePose map as Leffa and StableVITON; Light has no DensePose model); matches IDM-VTON's code on tiny weights. Non-commercial. Real weights match IDM-VTON's code at 768x1024, 10 steps: latents 3e-4, image 1.4e-4 relative RMS; 1.31 s / step on an A40 (official 1.42). |
| Video try-on (CatV2TON) | Done | `light tryon -model catv2ton`: video in, video out, a clothes mask per frame; matches its code on tiny weights (CPU and WebGPU), with and without AdaCN. The DensePose video (`-densepose`) is yours to supply. |
| BiRefNet cut-outs | ✅ Verified | `light matte` makes transparent or white-background product shots. |
| RMBG-2.0 cut-outs | ✅ Verified | `light matte -matte briaai/RMBG-2.0`: BiRefNet with RMBG's own patch order and Pillow pipeline; on the real weights the mattes match Bria's code to 2 / 255 at most (CPU and CUDA). Weights non-commercial. |
| Idol, TripoSplat (image to 3D Gaussians) | ✅ Verified | Match their release code. |
| TRELLIS-image-large (image to 3D) | ✅ Verified | Gaussians and meshes match the release code. |
| FLiTo (apple/FLiTo, one-step image to 3D Gaussians) | ✅ Verified | `light flito`; every stage matches the release's own code on the real weights (F32): preprocessing, image tokens, the generator step, the voxel and structure decoders (the same occupied cells), and the degree-3 Gaussians, all within 6e-5. Also verified on the real weights: the SDF mesh (`-mesh`, MeshDecoder_v2 and FlexiCubes, on the Gaussians' cells and on the fine-tuned voxel decoder's: the same cells, features within 7e-6, about 700k faces each, all but 2 to 8 matching the release's), and flito_4step_mfinit, flito_4step_dmdinit and flito_teacher_fm with their samplers (`-ckpt`: every step within 3e-5; whole runs as close as the release's own run moves for a 3e-7 change of its noise). Done on tiny weights against the release's code: the mesh's vertex colours and `-decontaminate`. Research licence. |
| TRELLIS.2 (image to textured 3D mesh) | Done | `light trellis2` matches TRELLIS.2's own code on tiny weights (CPU and WebGPU); vertex PBR colours instead of its baked-texture GLB. |
| Pixal3D (image to textured 3D mesh, pixel-aligned TRELLIS.2) | ✅ Verified | `light pixal3d` matches Pixal3D's own inference.py --fov on TencentARC/Pixal3D (1024_cascade, CUDA): DINOv3 tokens, NAF features and the projected features within 0.2 %, each flow teacher-forced within 1.3 %, voxels IoU 0.99 to 1.0, mesh counts within 0.01 %, PBR values 7e-4; also tested on tiny weights, CPU and WebGPU. The camera field of view is a flag (MoGe-2 estimation not ported); vertex PBR colours as for TRELLIS.2. |
| Direct3D-V3 (refines an aligned coarse mesh from an image into a detailed SDF mesh) | ✅ Verified | `light direct3d -coarse <mesh> <image>` matches Direct3D-V3's own code on wushuang98/Direct3D-V3-1.1 (F32, 512 and 1024 stages, CUDA): BiRefNet matte within 0.51 / 255 on average, the encoder pixels exact, DINOv3 features within 3e-6, the voxel patches identical (17598 and 74281), each SparseDiT call teacher-forced within 9e-7 relative RMS, sparse marching cubes identical (9.2M faces at 1024), hole filling identical at 512; at 1024 the same 2911 fill triangles, 5 of them in another vertex or emit order (CUDA float ties), so that check fails strictly. A whole 512 stage from the same noise: SDF within 6e-6, mesh 1196190 / 2393268 against 1196188 / 2393264, Chamfer 0.0016 (under a voxel). Speed on an NVIDIA A40: 140 s for the 512 stage (release 102 s); a 1024 SparseDiT call 50 s (release about 25 s). Not ported: VecShape (the coarse mesh), the Qwen-Image normal / clay image prep, 1.1's albedo texture model; pyfqmr simplification is Light's quadric decimation. MIT. |
| AniGen (image to rigged 3D) | ✅ Verified | Matches the release code. |
| Mundus Dev (speridlabs/mundus-dev, text, photos or a panorama to a 3D Gaussian-splat world) | Not ported (licence) | The Mundus Dev Open Weights License Agreement covers the weights, the architecture and the release's code alike; a translation of that code is a Derivative, which may only be distributed noncommercially, with the agreement, under the same terms, so a port cannot sit under Light's Apache 2.0. The pipeline also bundles FLUX.1 Fill dev (FLUX.1 dev Non-Commercial License), the OneReward transformer (CC BY-NC 4.0), DiFix (NVIDIA and Stability AI Community terms) and MoGe-3. Weights: internal, evaluation and research use; outputs may be used commercially only while the user and affiliates have under USD 5M annual revenue and run the model on their own systems; hosting it as a service or API, embedding it in a product for others or distributing it commercially needs a commercial licence; no military, surveillance or biometric use, no training of models that replace it. |
| LoopMap (structure from motion) | Done | `light loopmap` turns photos of one scene into cameras and a point cloud; tested against LoopMap's code on tiny weights. |
| NeDO (learned cloth solver) | ✅ Verified | `light nedo` drops and drapes cloth with its learned solver; matches NeDO's code with its released checkpoint. |
| MeshFM (per-point 3D shape features) | ✅ Verified | `light meshfm` matches MeshFM's own code on the released meshfm.pth (models/meshfm_real_test.go, scripts/verify/ref_meshfm_real.py; Stanford bunny, 100k surface points, CPU F32): sampling draws, voxel and plane cells exact; each stage teacher-forced within 2.8e-5 of a range of 13.9 (point features), the UNet planes 7.6e-7, the triplane 6.1e-7 of 0.14; the free run to the 105k query features within 5.8e-7 of 0.26. With its own sampler draws (Light's generator) the per-vertex features are cosine 0.9987 on average (min 0.989) from the release's extract_features. On 2 CPU threads it is 2.5x slower than PyTorch on one (encode 135 s against 53 s for the whole run), peak memory 2.2 GB against 2.4 GB; not run on a GPU with these weights. Its repo has no licence yet. |
| MotionBricks (motion in-betweening, SOMA human and Unitree G1) | ✅ Verified | `light motion` fills gaps in a SOMA BVH or G1 robot CSV; matches MotionBricks' own code on the real checkpoints (CPU and CUDA); no GLB out yet. |

### 1.4 Vision

| Model | Status | Notes |
|-------|--------|-------|
| DINOv2, DINOv3 | ✅ Verified | Checked inside Depth-Anything, TRELLIS and Idol. |
| CLIP, SigLIP | ✅ Verified | Zero-shot classification matches transformers. |
| SegFormer (clothes parser) | Done | Matches transformers on tiny weights. |
| Depth-Anything V2 | ✅ Verified | V2-Small matches transformers. |
| SAM | ✅ Verified | sam-vit-base masks match transformers. |
| WeVisOne-VL 2B / 4B (detection, grounding, OCR, segmentation) | ✅ Verified | `light ground`: boxes and points from the Qwen3-VL reply, an alpha matte per `<OBJ>` from the pixel decoder, as JSON (`-mask-png` for PNGs). Matches the release's code on tiny weights (CPU and WebGPU) and the real 2B's engine in F32 on CUDA: segmentation and matting replies equal, mattes within 1e-4 (IoU 0.9997); a detection reply equal but for one coordinate token (522 vs 523).; the real 4B: detection, segmentation, matting and OCR replies equal, mattes equal (IoU 1.0). |
| LocateAnything-3B (box and point grounding) | ✅ Verified | `light ground nvidia/LocateAnything-3B <image> -task detection -query person,car` prints boxes / points as JSON; MoonViT, the Qwen2.5 decoder and parallel box decoding (fast, slow, hybrid) match the release code on tiny weights; on the real 3B in F32 on CUDA the slow-mode replies equal the release worker's, hybrid mode differs in two parallel-decoded coordinates (by 2 and 5 of 1000). Non-commercial. |
| LeNet-5 | Done | Trains to 98% on MNIST. |
| AlexNet | Done | Trains in `examples/21_train_alexnet`. |
| VGG 11, 13, 16, 19 | Done | Runs on CPU and CUDA. |
| ResNet (CIFAR 20 to 56, ResNet9) | Done | Trains on CIFAR-10. |
| ResNet 18 to 152 | ✅ Verified | torchvision weights match PyTorch. |
| MobileNetV2 | ✅ Verified | Pretrained weights match the reference. |
| ViT-B/16, L/16, H/14 | ✅ Verified | Pretrained weights match the reference. |
| torchvision ResNet, ResNeXt, Wide ResNet | ✅ Verified | Loads torchvision .pth files (`light classify -model resnet50 -weights <file>`); real resnet50 logits match torchvision (2e-7). |
| torchvision VGG (with and without BN), AlexNet | Done | Tiny weights match torchvision; legacy (pre-1.6) .pth files load. |
| torchvision DenseNet 121 to 201 | Done | Old "norm.1" key names too; tiny weights match torchvision. |
| torchvision MobileNet v2 / v3, MNASNet | ✅ Verified | Real mobilenet_v3_large logits match torchvision (5e-7); others on tiny weights. |
| torchvision EfficientNet B0 to B7, V2 S / M / L | ✅ Verified | Real efficientnet_b0 logits match torchvision (3e-7); others on tiny weights. |
| torchvision RegNet X / Y, ShuffleNet v2, SqueezeNet | Done | Tiny weights match torchvision. |
| torchvision GoogLeNet, Inception v3 | Done | Tiny weights match torchvision (transform_input included). |
| torchvision ConvNeXt, ViT, Swin v1 / v2, MaxViT | ✅ Verified | Real convnext_tiny, vit_b_16, swin_t and maxvit_t logits match torchvision (1e-7 to 7e-7); ViT SWAG sizes from the position embedding. |
| torchvision R3D-18, MC3-18, R(2+1)D-18 (video) | ✅ Verified | `light classify -model r3d_18 -weights <file> <video>`: Kinetics-400 top-k of the first 16 frames at 15 fps (ffmpeg); Conv3d with BatchNorm3d folded, the three conv builders and their downsample strides from the kernel shapes; VideoClassification preset (resize without antialiasing, crop, Kinetics mean / std) within one uint8 level of torchvision. Real weights on a UCF-101 clip: logits within 4e-7 to 6e-7 relative RMS of torchvision on its preprocessed clip, same top-5 from Light's own decoding. |
| torchvision S3D (video) | ✅ Verified | `light classify -model s3d -weights <file> <video>` (224 crop of a 256 x 256 resize); separable 3-D convolutions, SepInceptionBlock3D, MaxPool3d as two MaxPool2d passes, the (2, 7, 7) average pool sliding over longer clips. Real weights on a UCF-101 clip: logits within 3.9e-7 relative RMS of torchvision, the preprocessed clip bit-exact, same top-5. |
| torchvision Swin3D T / S / B (video) | ✅ Verified | `light classify -model swin3d_t -weights <file> <video>` (shorter side resized to 256, 224 crop, ImageNet mean / std); 3-D shifted window attention with the window shrinking (and the shift dropping) on axes that fit in one window, the bias of a shrunk window taken from the full window's index as torchvision does, patch merging per frame. Real weights on a UCF-101 clip: logits within 4.9e-7 to 9.4e-7 relative RMS of torchvision, same top-5 from Light's own decoding. |
| torchvision MViT v1 B, v2 S (video) | ✅ Verified | `light classify -model mvit_v2_s -weights <file> <video>` (16 frames of 224 x 224: the clip size the weights were built for); pooling attention (depthwise Conv3d as per-channel taps + LayerNorm on q, k, v, the class token passed through), the 16-block stride schedule, v1's absolute positions, v2's decomposed relative positions and residual pooling. Real weights on a UCF-101 clip: logits within 9.7e-7 (v2_s) and 1.5e-6 (v1_b) relative RMS of torchvision, same top-5 from Light's own decoding. |
| torchvision RAFT large / small (optical flow) | ✅ Verified | `light flow -model raft_large -weights <file> frame1 frame2 -o flow.png` (-npy / -flo for the raw flow, -iters, default 12); OpticalFlow preset, instance / batch norm encoders, all-pairs correlation pyramid and its bilinear lookup, ConvGRU updates, convex (large) or bilinear (small) upsampling; sizes that are not multiples of 8 replicate-padded; flow_to_image colours. Real weights on two UCF-101 frame pairs (1 and 4 frames apart at 15 fps): flow within 5e-7 to 1.8e-5 relative RMS of torchvision (end-point error under 3e-5 px mean, 3.4e-4 px max, 12 and 32 updates), flow_to_image within one level. |
| torchvision ImageNet presets | Done | Resize, crop and mean / std of each weights enum, tensor and PIL paths match torchvision transforms; ImageNet labels and top-k. |
| torchvision FCN, DeepLab v3, LRASPP (ResNet-50 / 101, MobileNet v3 Large) | Done | `light segment -model deeplabv3_resnet50 -weights <file>`: class map, per-class mask PNGs and JSON (VOC labels); dilated backbones, aux heads ignored; real deeplabv3_resnet50, fcn_resnet50 and lraspp_mobilenet_v3_large logits match torchvision (8e-5 to 2.4e-4), argmax on every pixel. |
| torchvision Faster R-CNN, Mask R-CNN (ResNet-50 FPN v1 / v2), RetinaNet (v1 / v2), FCOS | Done | `light detect -model maskrcnn_resnet50_fpn -weights <file>`: JSON with COCO names, mask PNGs; GeneralizedRCNNTransform and postprocess (pasted masks); old checkpoint key layouts; real fasterrcnn_resnet50_fpn, maskrcnn_resnet50_fpn_v2, retinanet_resnet50_fpn_v2 and fcos_resnet50_fpn find every torchvision detection scoring 0.3 or more (boxes within 0.5 px). |
| torchvision SSD300 VGG16, SSDlite320 MobileNet v3, Keypoint R-CNN, Faster R-CNN MobileNet v3 FPN / 320 FPN | ✅ Verified | `light detect -model ssd300_vgg16` etc.; DefaultBoxGenerator, L2Norm, fixed-size transform, bicubic heatmaps_to_keypoints (keypoints in the JSON), COCO_V1's FrozenBatchNorm eps 0; tiny weights match torchvision (exact detection sets, keypoints to 1e-6); the released .pth files match torchvision on CPU (every detection over 0.3 found with boxes within 0.5 px and equal scores; Keypoint R-CNN's keypoints within 1.5 px on photos of people). |
| torchvision detection ops | Done | Dilated / grouped Conv2d, RoI Align (aligned, sampling), MultiScaleRoIAlign, NMS and batched NMS (torchvision's tie order), BoxCoder, anchors: CPU and WebGPU, match torchvision.ops. |
| YOLOv5 (n to x) | Done | Runs on CPU and CUDA, not checked on real weights. |
| FSRCNN, ESPCN (x2, x3, x4) | ✅ Verified | `light upscale -model fsrcnn-x2`: luma through the net, chroma bicubic, as yjn870's scripts; `-bench` times 1080p frames. Released fsrcnn_x2 / x3 / x4 and espcn_x3 match yjn870's test.py within one grey level (CPU and CUDA). 1080p on an RTX 4090: FSRCNN x2 34 ms, ESPCN x3 7.7 ms (budget 2 ms). FSRCNN x2 1080p on an Intel iGPU (WebGPU): about 95 ms replayed with the tiled conv (was 1376), memory-bound. |
| Real-ESRGAN compact (realesr-animevideov3, realesr-general-x4v3) | ✅ Verified | SRVGGNetCompact, PReLU or ReLU, `light upscale`; both released files match Real-ESRGAN's class within one grey level (CPU and CUDA). RTX 4090: animevideov3 44 ms from 960x540, 175 ms from 1080p; general-x4v3 84 ms from 960x540. realesr-animevideov3 960x540 on an Intel iGPU: about 0.43 s replayed; 1080p does not fit in its memory. |
| Temporal upscaler: TecoGAN / FRVSR (FRNet, 4x) | ✅ Verified | `light upscale -model tecogan-bd <frames> <out>`: warps its last output onto each new frame (FNet motion or the renderer's own, `ops.WarpBilinear` on CPU, CUDA and WebGPU) and refines it; `-warmup 5` runs frames 5..1 first, as TecoGAN-PyTorch's test pads. All four released checkpoints match its test script on Vid4 (models/temporal_upscale_real_test.go, scripts/verify/ref_tecogan_real.py; CPU): one step teacher-forced within 4e-6 (motion) and 6e-5 (output); every 8-bit frame of the free run at least 77.6 dB PSNR from the release's (tecogan-bd 81.7, frvsr-bd 84.8, tecogan-bi 84.9, frvsr-bi 86.9 dB over all frames), so the Vid4 Y-PSNR to the ground truth is the release's to 3 decimals (25.855, 26.966, 24.954, 26.334 dB). Not real time yet: full-size, 160x96 to 640x384 takes 12 ms, 320x180 to 720p 26 ms and 480x270 to 1080p 64 ms a frame on an RTX 5060 Ti 16 GB (WebGPU); on 2 CPU threads 3 s and 29 s. CUDA (the tiny check matches there too; the warp kernel equals the CPU's bit for bit) runs Light's own F32 convolution kernels with the ReLU / leaky / shuffle / residual epilogues and the sub-pixel convs' end padding fused: 8.7, 27.2 and 56.9 ms a frame with random full-size weights, from 12.6, 40.8 and 90.3 ms on cuDNN's F32 kernels with separate epilogues, measured back to back on an otherwise idle card (output within 1.2e-7 of the old path's). |
| Kandinsky ImageSR 2.0 (one-step diffusion super-resolution, x1 / x2 / x4) | ✅ Verified | `light upscale -model kandinsky-imagesr -scale 4 -creativity 4`: the baked Kandinsky 5 DiT (4B, zero-text conditioning and modulation baked per timestep), FLUX VAE, 1024-pixel tiles with Hann blending, creativity 0 to 8. Real weights vs kandinsky-image-sr 1.2 on three generated images (x4 one tile, x2 two tiles, x1 padded), each against the release's F32 run: with BF16 weights the teacher-forced transformer step is 0.46 to 0.67 % off (the release's BF16 run 0.69 to 1.16 %), the VAE encode and decode within 3.4e-5, the whole image 0.12 to 0.34 % off (the release's BF16 run 0.70 to 2.3 %); 38.4 to 51.1 dB PSNR from the release's BF16 output, as close as its F32 run is. With F32 weights the step is within 0.08 % and the whole image 69 to 86 dB from F32. RTX 4090: 1.96 s per tile with BF16 weights (the release 0.68 s; Light's F32 VAE decode is 0.88 s of it), 18.2 GB on the device (the release 11.8 GB peak). Tiny weights (baked and unbaked transformers, the whole pipeline) match the release on CPU. |
| Kandinsky 6.0 VSR (video super-resolution, 2 PiFlow steps) | ✅ Verified | `light upscale -model kandinsky-6-vsr -vsr-scale 2.25 in.mp4 out.mp4` (a video or a folder of frames): the 64-channel causal K-VAE (decoded one latent frame at a time, which the causal caches make equal to the release's segments), the x2 / x4 latent upscalers, the 1.7B text-free DiT with NABLA attention (top-cdf block mask OR the sliding-tile prior, as the compiled flex kernel runs it; eager flex attention ignores the block mask and is dense), PiFlow, 512-pixel tiles with Hann blending, x2.25 by a bilinear pre-upscale. Real weights vs diffusers' Kandinsky6SRPipeline on 25 generated frames at 256x256, teacher-forced against its F32 run (Light F32): encode 5.4e-7 relative (diffusers' BF16 run 7.4e-3), latent upscaler 6.4e-7 (2.8e-3), transformer steps 1.5e-6 and 1.8e-6 (7.1e-3, 8.3e-3), NABLA masks identical over 11.2M block pairs per step (96.4 % kept; diffusers' BF16 run differs in about 1600), PiFlow steps within 4e-7, decode 6e-7 (5.2e-3); the whole x2 run 73.6 dB PSNR from F32 (diffusers' BF16 run 47.6 dB), x2.25 (4 tiles) 51.1 dB from diffusers' BF16 output. NVIDIA A40: x2 36.5 s and x2.25 143 s (diffusers BF16 5.3 s and 20.9 s, with NABLA as masked SDPA), 35 GB peak on the device with F32 weights, 33 GB with BF16 transformer storage, which does not change the time (diffusers 26 GB allocated at peak). Tiny weights (every stage, NABLA masks, the whole x2.25 run) match diffusers on CPU and WebGPU. |
| Fast style transfer with conditional instance norm | Done | One network, N styles switched or blended by mixing gamma / beta (`light stylize -model cin -styles a,b -mix 0.3`); kewellcjj's 19-style .model matches its TransformerNet within one grey level (one style and a blend; CPU and CUDA); 55 ms per 1080p frame on an RTX 4090; on an RTX 5060 Ti 16 GB 202 ms on CUDA (4.9 GB), 161 ms on WebGPU and 125 ms replayed (6.6 GB). pytorch/examples' saved_models (torch 0.4 .pth files) load and candy.pth matches its TransformerNet (1.5e-6 relative, CPU). 1080p on an Intel iGPU: about 0.75 s replayed (was 16.7 s). |
| AdaIN style transfer | ✅ Verified | Any style image, several blended (`light stylize -model adain -style s.png`); the released vgg_normalised.pth and decoder.pth match pytorch-AdaIN's style_transfer within one grey level (alpha 1 and 0.6, CPU and CUDA); 77 ms per 1080p frame on an RTX 4090, 343 ms on an RTX 5060 Ti 16 GB (CUDA, 5.8 GB); WebGPU on that card runs out of memory at 1080p (720p: 185 ms, 114 ms replayed, 11 GB). |
| Florence-2 (base, large) | ✅ Verified | `light vision`: captions, object boxes as JSON, OCR, phrase grounding, region tasks and polygons; real base and large match transformers (logits 3e-6, boxes within 1 px); beam search as the checkpoints configure it (3 beams, no_repeat 3, early stopping), real base equal to transformers' 3-beam answers on all 11 tasks on CPU and CUDA. |
| Mirage (Cactus-Compute/mirage, 54M) | ✅ Verified | `light vision -model mirage`: scene, objects with boxes and masks, regions, OCR'd text lines, relations and events as JSON, or a filled `-form`; matches a numpy transcription of swedishembedded/brain's port on tiny weights (CPU and WebGPU), and the real weights against the crate's own `brain mirage` command (commit 4d3432d34, the FP32 checkpoint, CPU) on four photos (COCO's two cats, scikit-image's astronaut and coffee, a generated shop sign with text): the describe JSON with bitmap and with polygon masks is the same (scene, objects, boxes, scores, every mask pixel and vertex, regions, text lines, relations, events, reasoning), the form probabilities within 1.9e-6 (`TestMirageRealMatchesCrate`, `scripts/verify/ref_mirage_real.py`), and the tokenizer gives the crate's golden encodings. Both sides read the same RGB pixels there: a JPEG decoded by each side's own decoder (Go's image/jpeg, the crate's and Pillow's all differ by a few levels) moved one mask border by a few pixels and a score by 0.001. One describe on 2 vCPUs, load included: 14-21 s, the crate's command 34-64 s. |
| Moondream 2 | ✅ Verified | `light vision -model moondream -task caption` (or query, detect, point) and `light run moondream -image x.png "question"`; tiny weights match the repo's own code on CPU and WebGPU; the real vikhyatk/moondream2 gives the repo's own greedy captions (short, normal), query answer, boxes and points exactly, F32 on the CPU and on CUDA (`scripts/verify/ref_moondream_real.py`; the five tasks in 25 s on an L4, model loads included). One 640x480 photo (9 crops) on 2 vCPUs, F32: the repo's own code encodes it (vision plus the image prefill) in 167-177 s at 1 thread; Light in 265 s at 2 threads (vision 199 s, prefill 66 s; it was 310 s, and 360 s at 1 thread), the matmul's 4 x 3 tiles now also taking the row-major attention products, with summation that does not depend on the row count. |

### 1.5 Time series

| Model | Status | Notes |
|-------|--------|-------|
| TimesFM 2.5, 2.0 | ✅ Verified | Point and quantile forecasts, horizons past one output patch, every 2.5 forecasting flag; timesfm-2.5-200m (official code) and timesfm-2.0-500m (transformers) match to 1e-6 relative on CPU and CUDA (128 steps, two series). `light forecast` reads CSV / JSON, `models.LoadTimesFM` + `Forecast` as a library. |

---

## 2. Features

### Core types

- [x] `dtype.DType` enum + `Size()` / `IsFloat()` / `IsInt()` / `IsSigned()` / `IsQuantized()` / `BlockElems()` / `BlockBytes()` / `ByteSize()` / `String()` / `Valid()`
- [x] `dtype.Numeric` constraint and `dtype.Of[T]()`
- [x] `dtype.Half` / `dtype.BFloat16` software conversion (round-trip, subnormals, NaN/Inf; CPU BF16 rounds to nearest even, bit-identical to CUDA and torch)
- [x] `dtype.F8E4M3` + `dtype.Float8` conversion (fn encoding: RNE, saturate to ±448, NaN 0x7F; every code round-trips)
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

- [x] MatMul 2-D (CPU F32/F64/F16/BF16/I32/I64; CUDA cuBLAS Sgemm/Dgemm + `GemmEx` for F16/BF16 with the transposed-weight fast path and plain layout; auto-contiguifies strided operands)
- [x] CPU F32 matmul: AVX2/FMA Go-assembly `Dot` / `Axpy` and a 4 × 3 register-tiled `simd.MatTB` (112 GFLOP/s on one core), parallel over output columns, or over 128-row blocks of A when A outgrows the caches (`internal/parallel`); on arm64 NEON assembly (`Dot`, `Axpy`, 4 × 4 `MatTB` tiles with the generic arm64 bits, BF16 / F16 widening, the polynomial exp / sigmoid / tanh; checked only in the macOS CI job), pure Go elsewhere; F32 inference attention on AVX2 runs fused (`ops.SDPAFused`: q·kᵀ, softmax and probabilities × values per 16-query block in cache, no score tensor) with the bits of the materialised path
- [x] CPU vector transcendentals: AVX2 polynomial `simd.Exp` / `ExpSum` / `Sigmoid` / `SiLU` / `Erf` / `GELUErf` / `GELUTanh` (1–5 ulp, 13–30× scalar `math` per core) in F32 exp / sigmoid / silu / gelu / gelu_erf / erf, softmax, log-softmax, decode attention and the causal-conv SiLU; float64 fallback off AVX2
- [x] Batched MatMul (CPU F32/F64/F16/BF16, parallel over batches; CUDA `cublasGemmStridedBatched(Ex)` F32/F16/BF16)
- [x] Mixed-precision MatMul (`matmul_mixed`: F32×{BF16,F16}→F32, BF16×BF16→BF16, F16×F16→F16; F32 accumulate via `cublasGemmEx`; CPU reference kernel)
- [x] **MoE grouped GEMM** (`ops.MoEGemm`, Candle `moe_gemm` contract: stacked (E, N, K) expert weights, expert-sorted (token, slot) pairs, optional routing weights, per-token or per-pair input rows; CUDA tiled kernel over all experts in one launch, CPU reference; F32/BF16/F16) + `ops.MoERoute` (top-k, `norm_topk_prob`, expert sort on device) + `ops.MoERouteFromIDs` (explicit selections, custom routers) + `ops.MoECombine` + `nn.SparseMoE` (router → gate/up grouped GEMM → act ⊙ up → down grouped GEMM, routing-weighted sum; optional `Router` hook and `RouterF32`), matches the per-expert index_select/index_add loop to 1e-5
- [x] **Quantized MoE grouped GEMM** (`ops.MoEGemmQ`: F32 activations × GGUF Q4_0/Q5_0/Q8_0/Q4_K/Q5_K/Q6_K expert stacks (E, N, K), fused dequant CUDA kernels in `moe_gguf.cu`, dequant + MoEGemm reference elsewhere; `nn.SparseMoE` runs quantized experts; GGUF `qwen3moe` loader fuses `ffn_gate_exps`/`ffn_up_exps` at the byte level) + `quant.Quantize` encoders for Q4_0/Q5_0/Q8_0
- [x] **4-bit MoE experts** (`ops.MoEInt4`: only the experts the routing uses are dequantized into compact stacks in the shared weight scratch, then the grouped MoEGemm)
- [x] **FP8 MatMul** (`ops.MatMulF8`: E4M3 × E4M3 with per-tensor scales → F32/BF16/F16; CUDA via cuBLASLt TN GEMM on tensor cores, K % 16 == 0, skipped with an explanation below compute capability 8.9; CPU reference; `ops.QuantizeF8` amax/448 quantiser; `nn.Linear` runs F8 weights with `WScale`)
- [x] **FP8 block-scaled weights** (`ops.DequantizeF8Block`, `ops.MatMulF8Block`; fused CUDA `fp8_block_gemv` for M ≤ 8 and one-pass `fp8_block_dequant` for prefill, decoding E4M3 without FP8 hardware (sm_80); `nn.Linear.WBlockScale`; weights stay 1 byte / param, expansion into a reused scratch buffer)
- [x] **FP8 weights widened inside the matmul** (`ops.MatMulF8W` / `MatMulF8PerTensor`: CPU `matmul_w8` (F16C row decode, ≈ BF16 W16 speed, 9-12x the dequantize + GEMM path at M = 1), WebGPU `gemv8` / `matmul8`, CUDA fused GEMV or reused scratch; `nn.Linear` weight-only FP8 no longer casts the whole weight per call; routed FP8 experts via `ops.MoEF8`, DeepSeek-V4.1 engram rows via the same row decoder)
- [x] **Native FP8 and NVFP4 GEMMs** (`ops.QuantAct`, `nn.SetNativeFP`, `light video / image -native-fp`, off by default): activations rounded on the device to E4M3 or NVFP4, cuBLASLt on the codes with cached plans, F32 out; `light convert -format nvfp4` and `light video -nvfp4` for MiniMax-H3 and Wan transformers (NVIDIA's own nvidia/MiniMax-H3-NVFP4 release loads as is). CUDA matches the CPU reference kernels on an RTX 5060 Ti; there rounding and the native GEMM together are 2.9 to 3.4x as fast as the widened GEMM for FP8 and 5.0 to 6.6x for NVFP4. Real MiniMax-H3 clips on an RTX PRO 6000 (1344x768, 5 s, 4-step Turbo LoRA): 11.9 s a step in BF16, 10.4 FP8 native, 9.5 NVFP4 native; same-seed clips are sound but not the same pictures, and small label text can break (`docs/desktop-checks.md`, 8)
- [x] Int8 weight MatMul (`ops.MatMulInt8`, per-column scales; CPU + CUDA F32 activations)
- [x] Einsum (`ops.Einsum`, general CPU; CUDA F32 fully on-device: diagonals via `tensor.AsStrided`, N-ary pairwise contraction, batched matmul; F64 on CUDA falls back to host)

### Shape / layout ops

- [x] Cast (all dtype pairs on CPU; CUDA every dtype ↔ F32 kernel, other pairs hop through F32; WebGPU F32/U32/I32/I64 and F32 ↔ BF16 / F16 with round-to-nearest-even)
- [x] Concat / Stack (all dtypes, all three devices)
- [x] Split / Chunk (`ops/split.go`)
- [x] IndexSelect, Gather, ScatterAdd, Scatter (set), IndexAdd, SliceScatter, SliceAssign (CPU + CUDA; gather/scatter/scatter_add/index_add at F32/F64/I32/I64/BF16/F16, CUDA accumulations atomic)
- [x] Pad, Flip, Roll (CPU + CUDA F32)
- [x] Cumsum / Cumprod (CPU + CUDA F32)
- [x] Tril / Triu, mask ops, Where (CPU + CUDA)
- [x] Sort / TopK (CPU all; CUDA bitonic kernels F32/F64/I32/I64, bit-identical tie order; TopK = sort + narrow on CUDA)
- [x] Linspace / Meshgrid / Eye (`tensor/constructors.go`)
- [x] Unfold, PixelShuffle / PixelUnshuffle, ReplicationPad2d (device-agnostic compositions)
- [x] ReflectionPad2d (CPU + WebGPU kernel, composed elsewhere)

### Normalization & activations

- [x] Softmax / LogSoftmax (fused, block reduction; CUDA F32/F64 + BF16 softmax; CPU BF16 via F32)
- [x] LayerNorm, RMSNorm (fused; CUDA F32 + BF16; CPU BF16 via F32 with one rounding)
- [x] GroupNorm (CUDA F32 + BF16; CPU F32/F64) — SD 1.5
- [x] InstanceNorm2d (`ops.InstanceNorm`, `nn.InstanceNorm2d`)
- [x] PReLU (`ops.PReLU`, per-channel or shared; CPU + WebGPU kernel, composed elsewhere)
- [x] BatchNorm2d train (native CUDA stats + apply + backward) and eval (composed)
- [x] Dropout (train-mode inverted, CPU + CUDA)
- [x] GELU tanh-approx (WebGPU clamps the tanh argument to ±15: Intel's D3D12 `tanh` returns NaN for large inputs) + exact-erf `ops.GeluErf` (BERT, Falcon; CUDA F32/F64/BF16/F16), GeGLU fused (CUDA), ReLU6 (composed), Softplus (torch threshold 20; CUDA F32)
- [x] Candle-parity op batch (CPU + CUDA kernels with parity tests): `Sign`, `Erf`, `Recip`, `Sqr`, `Mish`, `HardSwish`, `HardSigmoid`, `Clamp`, `ELU`, `LeakyReLU`, `PowScalar`, `Affine`, `RoundTo`, `Maximum`/`Minimum` (broadcast), compare/where on F64/I32/I64/U8/BF16 CUDA, `RoPEInterleaved` (GPT-J), `RoPETHD`, `Unfold`, `PixelShuffle`/`PixelUnshuffle`, `ReplicationPad2d`, `ConvTranspose1d/2d` (stride/padding/output_padding/dilation/groups), `UpsampleBilinear2d`

### Convolution & pooling

- [x] Conv1d (CPU + CUDA F32 forward; no backward), causal depthwise Conv1d with carried state (`ops.CausalConv1dDepthwise`, CPU + CUDA F32)
- [x] Conv2d (cuDNN on CUDA incl. BF16; forward + backward; grouped / depthwise). F32 forward on CUDA runs Light's own kernels (`conv_igemm_f32_*`: implicit GEMM, 64 x 256, 96 x 128 or 128 x 128 tiles, true F32 FMA, 9 to 12 TFLOP/s on an RTX 5060 Ti against cuDNN's 4 to 9 on the video VAE and upscaler layers, about even on a 512-channel 128 x 128 SD VAE layer (cuDNN 6 % faster); `conv_smallc_f32` for 1 to 4 output channels, 2 to 4x cuDNN's) with bias, activation, pixel shuffle, residual and extra end padding in the epilogue (`ops.Conv2dFused`, `ops.Conv3dFused`; on cuDNN's path one epilogue kernel, bit for bit the separate ops). BF16 / F16 on 8.0 and newer run Light's tensor-core kernels (`conv_igemm_{bf16,f16}_*`: the same implicit GEMM on mma.sync m16n8k16, F32 accumulation, the same fused epilogues, output rounded once or kept F32 with `ConvFusion.OutF32` for 16-bit convolutions between F32 activations, as `nn.Conv2d`'s mixed precision and the Wan VAE's BF16 path use), 16 or more output channels (cuDNN for fewer, its 16-bit RGB heads being faster, and on Turing): 34 to 40 TFLOP/s on an RTX 5060 Ti against cuDNN 16-bit's 13 to 41 (faster on every 2-D and 3-D layer timed up to 256 channels, 1.3 to 1.6x on the 96- and 192-channel Wan layers; about even on 512 channels, 9 % slower on Wan's 384 at 60 x 104), every value within one unit in the last place of the F32 result rounded once, and closer to F32 than cuDNN's 16-bit. `LIGHT_CONV_IMPL=cudnn` keeps cuDNN; `LIGHT_CONV_TF32=1` (approximate: TF32 inputs, ~4e-3 off on a Wan VAE decode) uses cuDNN's TF32 tensor cores for F32
- [x] Modulated deformable Conv2d (`ops.DeformConv2d`, torchvision's deform_conv2d; host gather + GEMM; within 2.9e-6)
- [x] Conv3d (CPU, WebGPU, CUDA forward: Light's F32, BF16 and F16 kernels as Conv2d's, with the causal front padding inside). A Wan2.1 VAE decode of 9 frames at 480 x 832 (random weights) takes 3.2 s on an RTX 5060 Ti in F32, from 5.9 s on cuDNN (video within 1.7e-5 of cuDNN's), and 1.24 s with BF16 convolutions, from 1.58 s on cuDNN's with separate bias, cast and residual passes (video 3.1e-2 of its range from F32's, from 4.2e-2). SD / Flux VAE decodes at 1024 x 1024 in F16 mixed precision: 435 / 444 ms, from 464 / 459 (F32: 0.99 s)
- [x] ConvTranspose1d / 2d (`ops.ConvTranspose2d`, `nn.ConvTranspose2d`; CUDA `conv_transpose.cu`; matches `F.conv_transpose2d`)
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
- [x] Ring KV cache + split-K single-query decode attention (`ops.KVRingWrite`, `ops.AttnDecode`; CPU + CUDA F32)
- [x] Multi-head latent attention (DeepSeek MLA, latent-only KV cache)
- [x] Gated delta rule (`ops.GatedDeltaRule`: recurrent + chunked forms, carried state, in-kernel q/k L2 norm; CPU, CUDA recurrent + chunked prefill kernel)
- [x] Lightning attention (MiniMax, chunked block algorithm from existing ops)
- [x] TransformerBlock (pre-norm)
- [x] BF16 inference path (weights, activations, KV cache, LM head; norms stay F32; BF16 Linear + bias rounds once); the Llama family's unfused attention (prompts under the flash threshold) keeps scores, softmax and the value product in F32 as SDPA does (Qwen2.5-7B prefill logits 1.5 % off F32 instead of 15 to 30 %; `LlamaConfig.BF16Scores` opts out)
- [x] Speculative decoding (`models.SpecGreedy` with an MTP draft head; output equals greedy)
- [x] Qwen3.5 / 3.8 MTP head and speculative decoding (`models.Qwen35.Speculate`; `-spec off|auto|1|2|3` on `run` and `serve`, `/set spec`, `light bench -spec`), off by default; head = reference on tiny checkpoints, F32 output equals plain decoding on Qwen3.5-0.8B (CPU); CUDA not run yet
- [x] Block-diffusion decoding (`Llama.ForwardDiffusion`, `GenerateDiffusion`)
- [x] MoE expert streaming (`nn.ExpertStream`, `LIGHT_EXPERT_SLOTS`): only N experts per layer resident, read from the mmapped checkpoint on demand (LRU), token-chunked prefill, next-layer router prediction + background prefetch; Qwen2 / Qwen3-MoE loaders; GLM-5.3, DeepSeek-V4.1, Kimi K3.1 through `nn.ExpertCache` (per-expert weights, same knob; tiny streamed = resident bitwise). 4-bit MLX experts stream into packed 4-bit slots (`NewExpertStreamQ4`, ops.MoEInt4), mispredicted prefetches dropped. Qwen3-30B-A3B (61 GB BF16) on a 50 GB Colab CPU with 16 of 128 experts per layer resident: coherent greedy text, 90 % of prefetched experts used, 13.3 s/token (disk-bound)
- [x] Energy-based decoding (Energraft: candidate refinement through autograd with frozen linears)
- [x] BF16 tensor-core flash attention (`ops.FlashAttentionBF16`, CUDA mma.sync, head dim 128, (B, S, H, D) in place; 35 TFLOPS on the L4)
- [x] Kimi delta attention (`ops.KimiDeltaRule`, per-channel decay; host)
- [x] SDPA query chunking above 256 MB of scores (bit-identical; long-sequence attention on WebGPU / CPU)
- [x] `audio`: WAV decoder / 16-bit writer, resampler, `audio.LogMel` (Whisper), `audio.LogMelFrames` (any length) + `audio.MelFilterBank` (slaney, matches transformers' `mel_filter_bank`)
- [x] `models.CausalLM` interface; `Llama.Embed` + `Llama.ForwardEmbeds` for multimodal front ends

### Autograd

- [x] `Function` / `Context` / `FunctionNode` (PyTorch-style dynamic DAG), reverse-mode `Backward`, `GradCheck`
- [x] Functions: Add, Sub, Mul, Div, Neg, MatMul (batched), ReLU, ReLU6, Sigmoid, Tanh, SiLU, GELU, Sum, Mean, AxisSum, AxisMean, Reshape, Transpose, Permute, Contiguous, IndexSelect, LayerNorm, RMSNorm, Softmax, LogSoftmax, CrossEntropyLoss, Conv2d, Conv2dGrouped, MaxPool2d, AvgPool2d, AdaptiveAvgPool2d, BatchNorm2d, Dropout
- [x] Also differentiable: `Exp`, `Log`, `Abs`, `Sqr`, `ELU`, `LeakyReLU`, `Mish`, `HardSwish`, `HardSigmoid`, `Clamp`, `Maximum`, `Minimum` (grad to the winner), `PReLU`, `Narrow`, `Concat`; losses `MSELoss`, `NLLLoss`, `BCEWithLogitsLoss`, `HuberLoss` (all grad-checked)
- [x] `nn.LayerNorm` / `nn.RMSNorm` route through autograd only when a gradient is wanted (fixed; had silently broken training through norms)

### NN modules

- [x] `nn.Module`, `nn.Sequential`, `nn.Linear` (+ `Tied`, `Uninit`, `WithDType`, placeholders; F32/F64/BF16/F16/F8E4M3 (per-tensor or block-scaled)/GGUF/int4 weights), `nn.Embedding` (incl. quantized tables, `NewEmbeddingFromWeight`)
- [x] `nn.ReLU` / `SiLU` / `Sigmoid` / `Tanh`, ELU, LeakyReLU, Mish, HardSwish, HardSigmoid, GELU, ReLU6, PReLU, SwiGLU modules (all with gradients)
- [x] `nn.LayerNorm`, `nn.RMSNorm`, `nn.GroupNorm`, `nn.InstanceNorm2d`, `nn.BatchNorm2d`, `nn.Dropout`
- [x] `nn.Conv2d` / `GroupedConv2d` / `DepthwiseConv2d` / `ConvTranspose2d` / `MaxPool2d` / `AvgPool2d` / `AdaptiveAvgPool2d` / `Flatten`
- [x] `nn.SelfAttention`, `nn.MultiHeadAttention`, `nn.CrossAttention`, `nn.SDPA`, `nn.TransformerBlock`
- [x] `nn.LSTM` / `nn.GRU` (torch layout, match torch to 1e-5 on CPU + CUDA, trainable)
- [x] `nn.SparseMoE` (dense, GGUF-quantized and 4-bit experts; lazy construction for GGUF loads)
- [x] `nn.VarMap` (Candle VarMap): named tensor set, `Save` to safetensors/npz, `Load` in place from safetensors/npz/pth with shape checks, `Prefixed` views; `nn.ReadCheckpoint` dispatches on extension

### Loaders

- [x] safetensors single-file + **sharded** (`model.safetensors.index.json`; reads HF Python cache layout `refs/<rev>` + `snapshots/<sha>/`), read + write, direct-to-device, `F8_E4M3`
- [x] GGUF (read + minimal write; all 12 GGML dtypes, plus the fermion-fv5 fork's FV5 / FV5B); llama / qwen2 / qwen3 / mistral / qwen3moe via `LoadLlamaGGUF`, `qwen35`, `muse-glimmer`, Moshi; `LoadChatModelGGUF` dispatch on `general.architecture`
- [x] NumPy `.npy` / `.npz` read + write (`light/npy`: all NumPy numeric dtypes, Fortran order, stored or deflated members, lazy `Npz.Get`)
- [x] PyTorch `.pth` / `.pt` / `.bin` (`light/pth`: pickle VM for protocols 2–5, `_rebuild_tensor_v2` / `_rebuild_parameter` / `_rebuild_from_type_v2`, strided and offset views gathered contiguous, state dicts, checkpoint dicts by key, pickled `nn.Module` trees flattened to dotted names)
- [x] GPTQ (gptq / gptq_v2, ordered groups and act-order `desc_act`) and AWQ (GEMM) 4-bit checkpoints, converted once at load to Light's `quant.Int4` layout; real Qwen2.5-0.5B (GPTQ, AWQ) and TinyLlama (act-order GPTQ) match their dequantized weights on CPU and CUDA (F32, BF16); all-zero exporter biases dropped
- [x] Fine-grained FP8 checkpoints (`quantization_config.quant_method: fp8`, 128 × 128 `weight_scale_inv`)
- [x] HF Hub downloader (`hub.Download`, `hub.DownloadModelSafetensors`, `hub.ListFiles`, `DownloadWithProgress` / `DownloadTo`; `.part` resume with Range; local checkpoint directories; `HF_TOKEN` / `HF_ENDPOINT`)
- [x] MNIST, CIFAR-10 (`light/data`) + augmentation (`RandomCropPad`, `RandomHorizontalFlip`, `NormalizeCIFAR10`)

### Tokenizers

- [x] BPE byte-level (GPT-2 / Llama-3 / Qwen), special tokens from `added_tokens` (+ `lstrip` / `rstrip`); `Split` pre-tokenizers with `Removed` + `invert` (GPT-4o / Phi-4)
- [x] BPE SentencePiece-style (Llama-2 / Mistral / Phi-3: Prepend `▁` normalizer, rune-level merges, `<0xNN>` byte fallback) — auto-detected from `tokenizer.json`; ids identical to HF on Phi-3.5
- [x] Mistral Tekken (`tokenizer.LoadTekken`, tekken.json; v15's right-aligned digit groups) with the v15 chat template (`chattemplate.MistralV15`, reasoning effort); ids equal mistral-common 2.0.0rc1 on the full Mistral 5 vocabulary and on chat requests
- [x] CLIP tokenizer (SD 1.5)
- [x] WordPiece + BERT normalizer + `[CLS]`/`[SEP]` post-processor (exact match vs HF on bge-small)
- [x] Unigram / SentencePiece (Viterbi, byte fallback); raw SentencePiece `.model` protobuf (`tokenizer.LoadSentencePieceModel`, verified vs the sentencepiece package)
- [x] Marian tokenizer (`tokenizer.LoadMarian`: source / target .spm through vocab.json, `>>xx<<` codes) and the RWKV World vocabulary (`tokenizer.LoadRWKVWorld`: greedy longest byte match, as TRIE_TOKENIZER)
- [x] `tokenizer.Load` / `tokenizer.Parse` dispatch on `tokenizer.json` model type
- [x] **GGUF-metadata tokenizer** (`tokenizer.LoadGGUF` / `FromGGUFMeta`): `llama` (SentencePiece: score-ranked merges, `▁` prefix, byte fallback) and `gpt2` (byte-level BPE with llama.cpp's per-family pre-tokenizer regex chains for `tokenizer.ggml.pre` = default / llama-bpe / qwen2 / qwen35 / gpt-4o / llama4 / gpt-2 / deepseek-llm / deepseek-coder / falcon / starcoder-family / chatglm / poro …, `ignore_merges`), control + user-defined tokens as specials, BOS/EOS/EOT/add_bos; identical ids to llama.cpp on all 46 cases of its 10 vocab fixtures
- [x] `models.BOSTokenID` from `tokenizer.json` post_processor; `models.EOSTokenIDs` from generation_config / config
- [x] **Chat templates (Jinja2 subset)**: pure-Go Jinja engine (`internal/jinja`: whitespace control incl. trim_blocks/lstrip_blocks, if/for/set/namespace/macro/filter/with, loop.*, break/continue, Python-semantics values, str/dict/list methods, builtin filters/tests, transformers' `tojson`) + `chattemplate` (HF `chat_template.jinja` / `tokenizer_config.json` / GGUF `tokenizer.chat_template`, `raise_exception`, `strftime_now`, special tokens). The engine renders prompts with the model's own template and falls back to the hand-ported family template. Byte-identical to transformers 5.21 `apply_chat_template` on 242 renders of 11 templates (Qwen2.5, Qwen3, Llama-3.2, Phi-3.5, Phi-4-mini, Gemma 2/3, Mistral v0.3, SmolLM2/3, DeepSeek-R1-Distill) and to jinja2 3.1.6 on 98 engine cases (`scripts/verify/ref_chat_templates.py`, `ref_jinja_cases.py`)

### Quantization

- [x] Dequant Q4_0 / Q4_1 / Q5_0 / Q5_1 / Q8_0 / Q8_1 / Q2_K–Q8_K (CPU + CUDA parity; WebGPU Q4_0 / Q5_0 / Q8_0 / Q4_K / Q6_K)
- [x] Quantize Q4_0 / Q5_0 / Q8_0 (`quant.Quantize`, ggml reference rounding; round-trip tested)
- [x] Int8 per-column weight quant (`quant.QuantizeInt8PerColumn`) + int8 × F32 matmul
- [x] Block-scaled FP8 for any loader using the shared helper (ragged edge blocks and non-FP8 devices widened on the host), FP4 / MXFP4 experts with E8M0 scales widened at load (DeepSeek-V4.1, Kimi K3.1), GPTQ / AWQ for Gemma 4
- [x] **NVFP4 experts** (Model Optimizer checkpoints, `ops.MoENVFP4`): E2M1 codes, FP8 scales per 16 values and a per-tensor scale stay 4-bit on the device (or pinned host RAM when the card is full); CUDA decode GEMV, a fused decode pair (gate / up with SwiGLU, down with the routing-weighted sum) and BF16 tensor-core tiles for prefill (parity tests pass on an RTX 5060 Ti), CPU and WebGPU reference kernels; `light bench -preset basalt` runs Basalt's community preset
- [x] **INT8 W8A8 GEMM** (`ops.MatMulW8A8`): activations quantised per row to int8 on the device, int8 × int8 → int32 through `cublasGemmEx(CUBLAS_COMPUTE_32I)` (tensor-core IMMA), row × column scale epilogue; Go reference on other devices (bit-exact int32 path); 88–93 TOPS at M ≥ 512 vs 41–44 TFLOPS for BF16 cuBLAS on the RTX 5060 Ti
- [x] **GGUF quantized inference**: `ops.MatMulQ` (fused dequant-matmul CUDA kernels for Q4_0 / Q5_0 / Q8_0 / Q4_K / Q5_K / Q6_K; dequant+matmul fallback for the rest; tensor-core prefill for the same six and GPTQ / AWQ 4-bit on compute capability 8.0+ (`matmul_q_tc.cu`: weight tiles decoded to BF16 / F16 in shared memory, mma.sync m16n8k16, F32 accumulation, the weight never expanded in device memory): by default for `MatMulQMixed` (Mixed16 linears, 8 to 1024 rows) and BF16 activations on 4-bit weights (9 to 512 rows), with the rounding of the routes they replace; for F32 activations opt-in (`LIGHT_QUANT_TC=1`, `ops.QuantPrefillF16`) at F16 with a power-of-two row scale, approximate: 2.3e-4 relative RMS and 3.9e-4 max over the output's max from the F32 product on random weights, within the 16-bit matmul bars but over the 2e-4 that `TestCUDAMatMulQParity` and `TestFluxGGUFMatchesDequantized` hold the F32 routes to. RTX 5060 Ti, Q4_K 11008 x 4096: 0.33 ms from 2 to 64 rows (F32 routes 1.1 to 2 ms), 3.0 ms at 1024 rows (dequant + cuBLAS F32 7.9 ms, dequant + cuBLAS BF16 3.8 ms), about 30 TFLOP/s against cuBLAS BF16's 42 on the expanded weight; Q6_K and Q8_0 20 to 25 TFLOP/s. A random-weight Llama-2-7B-shaped 4-layer stack prefills 2.1 to 4.1x faster with it (Q4_K: 5623 to 14629 tok/s at 512 tokens; 4-bit g128: 5837 to 14374), logits 2e-5 to 3e-4 (relative RMS) from the F32 route), `nn.Linear` accepts quantized weights, `models.LoadLlamaGGUF` (Q/K un-permute for llama arch, `rope_freqs` factors). Qwen2-0.5B Q8_0 / Q4_K_M and Llama-3.2-1B Q4_K_M match transformers greedy; logits within quant noise
- [x] **Quantized CPU kernels**: GGUF `matmul_q` and `moe_gemm_q` for every GGUF type (Q2_K..Q8_K, Q4_1 / Q5_1 / Q8_1; rows decode to `quant.Dequantize`'s floats bit for bit, which match gguf-py's; Q5_K 4096 x 4096 at 1 thread: 2.8 ms vs 34 ms for dequant + GEMM at M = 1, 23 vs 56-70 ms at M = 64) and GPTQ / AWQ `int4_gemv` keep weights quantized; AVX2 row decoders for Q2_K..Q6_K, Q4_0 / Q5_0 / Q8_0 (`kernels/cpu/qdecode_amd64.s`, bit-identical to the Go decoders, 5–9× faster per row) feed 48-row tiles into `simd.MatTB`; GGUF tied heads stay quantized (`MatMulQFusedOn`)
- [x] Quantized embedding lookup: `IndexSelect` on every GGUF block format and the narrow fixed-width dtypes (byte-row gather, CPU + CUDA + WebGPU); `nn.Embedding` with a quantized table dequantizes only the gathered rows; `LoadLlamaGGUF` keeps `token_embd` quantized (tied head via `ops.MatMulQFused`)
- [x] Tokenizer from GGUF metadata (`tokenizer.LoadGGUF`)
- [x] **MLX affine quantization + LoRA** (`quant.FromMLX` keeps 4-bit codes packed as `quant.Int4`, other widths expanded, an untied embedding kept packed (rows expanded on lookup); stacked `switch_mlp` experts packed or streamed; `nn.LoRA` side path from edge0 / PEFT / mlx-lm adapters, `LIGHT_LORA`)
- [x] **GPTQ / AWQ 4-bit** (`quant.Int4` canonical layout, `quant.FromGPTQ` incl. act-order `Perm`, `quant.FromAWQ`; `ops.DequantizeInt4`, `ops.MatMulInt4` with fused CUDA `int4_gemv` for ≤ 8 rows, the tensor-core kernel above (BF16 activations up to 512 rows; F32 with `LIGHT_QUANT_TC=1`) and dequant-into-scratch + GEMM otherwise; CPU and WebGPU kernels; 4-bit MoE experts)
- [x] FP8 E4M3 tensor-core GEMM (cuBLASLt) + safetensors `F8_E4M3` load/save; blockwise (DeepSeek / Qwen `weight_scale_inv`) scales with fused kernels

### Backends

- [x] **CUDA**: default build; PTX modules built with NVRTC 13.0 (`scripts/nvrtc_ptx.py`, no nvcc or host compiler needed; loads on CUDA 13.0 drivers) or `scripts/build_ptx.sh` (compute_80), embedded and JIT-compiled by the driver; minimum GPU compute capability 7.5: on 7.x (Turing, e.g. T4) the loader takes each module's compute_75 build from `kernels/cuda/ptx/sm75.zip` instead (written by `nvrtc_ptx.py --all`; 8.0 and newer load the compute_80 PTX unchanged), except the BF16 / F16 flash attention, the Hopper attention kernel and NVFP4, which use cp.async and the m16n8k16 tensor-core mma and report that they need 8.0; older GPUs get an error naming 7.5. The compute_75 set runs on a T4 (CUDA 13.0 driver): the ops CUDA tests, the tiny Flux, Wan, Wan 2.2, Helios, LTX-2 and HunyuanVideo 1.5 pipelines and the tiny Wan, MiniMax-H3, Mamba and RWKV models match their references there, and tiny BF16 LLMs (Qwen3.5, a Llama-type) run on cuBLAS BF16 (logits within 3e-3 and 5e-3 of F32). On 7.x a BF16 cuDNN convolution runs as F32 (cuDNN has none in BF16 there), the F32 flash attention at head dim 128 (86 KiB of shared memory, Turing allows 64) gives way to the cuBLAS attention, and the int8 GEMM pads N to a multiple of 16 where Turing's IMMA refuses it; models whose BF16 path uses the BF16 flash attention (Wan, SD mixed precision, MiniMax-H3 in BF16) stop there with the 8.0 error; cuBLAS / cuBLASLt / cuDNN bindings; driver-context binding per thread (`cudart.ensureContext`) and module-load retry; caching allocator; weight-sized temporaries reuse one scratch buffer per device / dtype. `-tags nocuda` opts out; `CGO_ENABLED=0` picks the CPU-only build automatically
- [x] CUDA graph decode: the engine captures a model's single-token step once (`models.DecodeGraph`; position, KV append slot and attention length read on the device via `ops.KVAppend` / `ops.DecodeAttention`) and replays it per token, one upload and one launch; Llama-family, Qwen3.5 and Qwen4 opt in (Qwen4 through its device step: n-gram lookup, indexer keys and sparse block picks on the device; on tiny weights the graph matches eager decoding on an RTX 5060 Ti, real weights not yet run), others decode eagerly; a failed capture rolls back (cache length and views, stream, meta slots recorded during it) so eager decoding after it matches `LIGHT_CUDA_GRAPHS=0`, which disables graphs
- [x] CUDA kernels for the ops that lacked them: Mamba-1's selective scan and RWKV v5 / v6 WKV (one launch per prompt, state carried between calls and updated in place for decode), `roi_align`, 3-D neighbourhood attention, PReLU, reflection pad, bilinear backward warp (`ops.WarpBilinear`), dilated convolutions through cuDNN, F16 conv2d / GroupNorm / softmax / nearest upsampling / pad for half-precision VAEs, strided input for unary kernels; parity tests `TestMambaScan`, `TestWKV`, `TestBackendGapsVision`, `TestBackendGapsCUDAHalf` (pass on an RTX 5060 Ti)
- [x] **CPU**: AVX2/FMA SIMD (CPUID + XGETBV detection), multithreaded matmuls, quantized kernels (see above); BF16 rmsnorm / layernorm / rope / softmax via F32
- [x] **Metal** (macOS arm64, `device.Metal(0)`, no cgo; `device.Auto` picks it there, `LIGHT_METAL=off` turns it off): F32 core kernels, 16-bit weight matmul, gather / concat / pad / upsample / where / compare on any dtype width, conv1d / conv3d, Gated DeltaNet's short conv and delta rule, strided Assign; the CPU runs the rest in place (counted per op; `LIGHT_METAL_TRACE=1` prints each). Phase 1's parity tests pass in CI on GitHub's macOS arm64 runner (Apple Paravirtual device). Phase 2's new kernel tests and tiny-model runs on Metal (Ministral, Qwen3.5, Apertus, Wan transformer and VAE, Flux pipeline, Whisper, Vocos) are written but not yet confirmed by a CI run. No speed measured
- [x] **WebGPU** in every build without cgo (`-tags nowebgpu` opts out): `internal/wgpudev` (WGSL shaders in `kernels/webgpu`) over `internal/gpu` / `internal/ffi` (vendored from gfx; run-time library loading via Windows syscall / purego); wgpu-native loaded from `$LIGHT_WGPU_LIB`, next to the executable, `~/.cache/light/wgpu/` (`scripts/fetch-wgpu.sh`) or the system path; cross-builds for Linux / macOS without cgo
- [x] WebGPU LLM inference: `rope` / `rope_i` / `rope_scaled`, `int4_dequant` / `int4_gemv` (GPTQ / AWQ), GGUF `matmul_q` fused GEMV / `dequant` / quantized gather for Q4_0 / Q5_0 / Q8_0 / Q4_K / Q6_K; Llama-family checkpoints in F32, GPTQ / AWQ and GGUF match the CPU (Qwen2.5-0.5B, TinyLlama GPTQ act-order) on Intel integrated graphics over D3D12; `-device webgpu` in the engine and CLI
- [x] **16-bit weight storage under F32 compute (`w16`)** on the CPU and WebGPU: `ops.MatMulW16` (weight widened exactly inside the matmul), weights allocated at 16 bits during load (`nn.WithWeightStorage16`), WebGPU embeddings over the buffer cap kept in host memory; the CLI default on both (lossless for 16-bit checkpoints)
- [x] WebGPU dispatch batching: one open encoder / compute pass, submit every 256 dispatches (`$LIGHT_WGPU_BATCH`) or before host-ordered work; per-dispatch uniforms in a 1 MB ring uploaded once per submit
- [x] Done: WebGPU per-frame replay and engine interop (package `realtime`): `Record` a fixed-shape forward once, `Plan.Run` re-encodes it into one submit with no allocation, bind group or parameter work (dead zero fills dropped); an engine's device (`UseDevice` / `DeviceHandles`), buffers (`WrapBuffer`, `BufferHandle`) and textures (`UnpackTexture` / `PackTexture`, copy-free) as tensor input and output, packed RGBA8 pack / unpack; replay bit-equal to eager on a small conv net (`realtime` tests), `examples/44_realtime_replay -bench` and `light upscale -bench N -replay` time eager vs replay (Intel iGPU, 1080p: host 3.6 ms eager vs 0.44 ms replayed for the example net, 226 vs 6 ms for FSRCNN x2; GPU time unchanged); a lost device (driver reset) returns `gpu.ErrDeviceLost` instead of aborting
- [x] WebGPU tiled Conv2d (`kernels/webgpu/conv_tiled.go`): generated WGSL per kernel size and tile, input patch and weights staged in workgroup memory, 4 pixels x 4 or 8 channels per thread, vec4 loads and stores; `ops.Conv2dFused` fuses bias, ReLU / PReLU / LeakyReLU, pixel shuffle and a residual, and reads through a nearest upsample and reflection pad; stride-s ConvTranspose2d runs as s² phase convs; the old kernels stay as fallback (`LIGHT_CONV_NAIVE=1`); 1.4 to 1.6 TFLOPS on 3x3 convs of 32 to 128 channels on the Intel iGPU (was about 50 GFLOPS)
- [x] WebGPU matmul and attention speed (`matmul_tiled.go`, `attention_tiled.go`): register-tiled matmul (64 x 128 tiles, vec4 loads, F32 / BF16 / F16 weights), tiled flash attention (32 query rows a workgroup, head size up to 64); long attention calls split into dispatches sized from a measured first one; device loss checked after every wait, natively and in the browser; the old kernels stay selectable (`LIGHT_WEBGPU_MATMUL=old`, `LIGHT_WEBGPU_ATTN=old`). On the Intel iGPU at 4096 tokens: matmul 1.0 to 1.4 TFLOPS natively (D3D12), 0.7 to 0.9 in Chrome; attention 0.74 to 0.82 natively, 0.67 to 0.72 in Chrome (was about 0.03)
- [x] WebGPU approximate 16-bit maths (`approx_f16.go`, `shader-f16`, requested only when the device has it): matmul and attention with f16 loads, workgroup memory and arithmetic, softmax in F32; sums in f16 per 32-term tile (default), all in f16, or in F32; opt-in only (`webgpu.SetApproxF16`, `LIGHT_WEBGPU_F16=tile|half|f32`) for F16-weight `ops.MatMulW16` and F32 `ops.FlashAttention`; F32 stays the default. Intel iGPU, 4096 tokens, width 1024 to 2048: the matmul 1.3 to 1.6x faster than F32 in Chrome (0.9x at 1024 -> 1024) and 1.1 to 1.7x on native Vulkan, 0.4 to 0.5 % of the result's RMS off (half sums 5 to 10 %, F32 sums 0.2 % but no faster than F32); attention no faster than F32 (Chrome 0.97 to 1.03x, native Vulkan 0.67x), 0.2 to 0.6 % off. Sums past 65504 stay finite with tile or F32 sums; inputs past it give infinity. D3D12 in wgpu-native has no shader-f16 (Vulkan has)

### Engine, CLI and API

- [x] Chat engine (`engine/`): catalog of HF-cache + GGUF models (chat, STT, embedding, speech, pytorch kinds), chat templates (the model's own Jinja `chat_template`, else built-in ChatML, Llama-3, Phi-3, Phi-4, Mistral, Gemma, RWKV; checked on real weights through Model.PromptIDs and Generate against transformers' apply_chat_template and greedy decoding: Qwen2.5-0.5B-Instruct in F32, one turn and a multi-turn chat with a system prompt; TinyLlama-1.1B-Chat, OLMo-2-0425-1B-Instruct, SmolLM2-1.7B-Instruct (multi-turn) and stablelm-2-zephyr-1_6b with 16-bit weights; every prompt id and greedy reply token equal, 24 to 32 tokens; Llama tokenizers saved with legacy false tokenize as transformers does), streaming generation, diffusion-LM streaming, MTP speculative decoding for greedy requests
- [x] OpenAI-compatible API: `/v1/models`, `/v1/chat/completions`, `/v1/audio/transcriptions` (Whisper and IndicWhisper, Qwen3-ASR, Parakeet, Canary-Qwen, IndicConformer, Kyutai STT, TinyASR), `/v1/audio/speech` (Kokoro, Parler-TTS, Veena, IndicF5, indic-speak, Breeze TTS 2; `light serve -tts`), `/v1/embeddings` (EmbeddingGemma 2, BERT, RoBERTa, ModernBERT, Qwen3-Embedding, Nemotron 3.5 Embed; optional named `prompt`), `light embed`, speech-to-speech `/v1/audio/conversations` (Moshi); speech slot releases the chat model; requests load only `-model` / `-tts` and fully cached models (Hub offline after start; `-allow-download` lifts it, 403 otherwise)
- [x] **`light` CLI** (package `cli`, `cmd/light` is a three-line main over `cli.Main`; `cli.Describe()` / `light commands -json` list every command with its arguments and typed flags; `light video`'s Wan / LTX-2 / MiniMax-H3 flag sets tagged by variant; replaces `cmd/light-serve`): interactive shell with `/` commands (`/model`, `/list`, `/pull`, `/info`, `/rm`, `/clear`, `/system`, `/set temp|top-p|top-k|max-tokens|seed|device|dtype`, `/verbose`, `/serve [addr|stop]`, `/unload`, `/bench`, `/perf`, `/help`, `/exit`; unique prefixes, `"""` multi-line, Ctrl-C stops a reply); subcommands `list` (`-json`), `pull <org/repo> [file ...]`, `run <model> [prompt]` (shell or one-shot / stdin), `info`, `rm`, `serve`, `bench`, `perf`. Device defaults to CUDA when built in, else the CPU (F32 for safetensors ≤ 6 GB); GOGC 25
- [x] Image step progress: `ImageOptions.OnStep(step, total)` fires once per denoising step for FLUX.1, FLUX.2, FLUX 3, Qwen-Image 2.1 and Z-Image (the pipelines' `OnStep` callbacks and `DefaultSteps()`)
- [x] `light image [flags] <org/repo>` without a prompt: an interactive session — the pipeline loads once (text encoder + transformer kept resident unless `-keep-loaded=false`), each line is a prompt; `/seed /steps /size /guidance /o /help /q`, outputs `image_001.png`, … never overwriting; out-of-memory reported with the FP8 / `-encoder-device cpu` hint
- [x] `light image -batch prompts.csv [flags] <org/repo>` (2026-12-11): an image for every row with one model load; the columns `o`, `seed`, `width`, `height`, `steps`, `guidance` set those (empty: the flags' values) and every other column is a part of the prompt, joined in column order with `-batch-sep` (default `, `); without a header row all columns are parts of the prompt; images without an `o` are numbered from `-o`; a failing row is reported and the others still run. Tiny SD 1.5 on the CPU: each row's image is the one-shot run's, byte for byte; not run on a real model
- [x] `light video -batch clips.csv [flags] <MiniMax-H3>` (2026-12-11): a clip for every row; columns `o`, `seed`, `width`, `height`, `frames`, `seconds`, `image`, `last-image`, `ref` set those and every other column is a part of the prompt (as `light image -batch`); the text encoder stays loaded between clips (the vision tower and audio encoder are freed after each). `-seconds` (5 to 15) in place of `-frames`; the default clip is now the longest the model makes, 345 frames (14.4 s; was 124), since 360 rounds up to 362 frames, past its 15 s. Tiny pipeline on the CPU: each row's clip is the single run's, byte for byte; not run on the real weights. `ref`: a row's reference images and .wav files separated by `;`, in place of the `-ref` flags; in every row or in none, since ref2va runs its own transformer; files, counts and keyframe mixes are checked before a model loads. Tiny pipeline: each referenced row's clip is the single run's, byte for byte; not run on the real weights
- [x] `light video [flags] <MiniMax-H3>` without a prompt: an interactive session, as `light image`'s (pipeline loaded once, the text encoder kept between clips; `/seed N|random /seconds /frames /size /image /lastimage /noimage /o /show /help /q`, `\` continuation and `"""` blocks; clips numbered from `-o`; a clip that runs out of memory leaves the session running). `-native-fp` on CUDA turns on `-bf16` (activations F32 otherwise: 79 s a step against 12.8 s on the RTX 5060 Ti); the host AdaLN rows of the last 12 schedules are cached in `~/.cache/light/minimax-h3-adaln` (`LIGHT_H3_ADALN_CACHE` moves it)
- [x] `light image` memory: pinned double-buffered host→device uploads (`tensor.UploadHtoD`); `-host-cache` / `Residency` HostCached swap mode (checkpoints in pinned host RAM, each model uploaded for its phase) for FLUX.1 / FLUX.2 / FLUX 3 / Z-Image / Qwen-Image 2.1; a session falls back to it (else to loading in turn) on out-of-memory with one notice; VAE decode frees intermediates, tiles (`LIGHT_VAE_TILED`) when memory is short and retries after out-of-memory — CUDA parts unverified (no Colab L4)
- [x] `light image -rewrite <chat model>` / session `/rewrite on|off|MODEL`: the prompt expanded first by any chat model Light runs with the pipeline's official rewriter instruction (FLUX.2 upsampling T2I / I2I, Qwen-Image's English polisher + suffix, Z-Image's enhancer; FLUX.2's for FLUX 3, a generic one elsewhere), greedy, printed, cached per prompt; the chat model is loaded and freed around each rewrite (`-rewrite-keep` keeps it), so the prompt cache keys on the final text — tiny chat model end to end
- [x] FLUX.2 text encoder trimmed to the deepest layer used (no LM head), `-stream-encoder` / `Residency` StreamedEncoder (transformer resident, encoder layers uploaded per prompt from pinned host memory), session picks it from free device memory; prompt-embedding cache; `-text-layers` — CUDA unverified
- [x] Z-Image and FLUX 3 Image Klein: the same trimmed text encoder (Z-Image: up to its second-to-last layer, 35 of 36; FLUX 3: up to layer 32 of Qwen3-VL's 36, no vision tower), `-stream-encoder` / StreamedEncoder with the session's free-memory pick and degrade chain, prompt-embedding cache; FLUX 3 `-text-layers`; FP8 encoder converter covers both — tiny-verified, CUDA unverified; the converter writes only those layers too (no LM head; config keeps the real layer count + `light_kept_layers`, so final-norm handling is unchanged; a too-deep request errors; `--layers N` / `--no-trim`)
- [x] `light image` session commands: `/lora FILE[:S]` / `/lora` / `/nolora [NAME]` swap FLUX.1 / FLUX.2 LoRAs on the loaded transformer (resident, streamed or per-image; prompt cache kept), `/image last|FILE` / `/noimage` / `/strength S` (reference or init image), `/show`, `\` and `"""` multi-line prompts, fixed `/seed N` vs `/seed random` (SD seed 0 now deterministic), `-out` = `-o`, "step 1 + warm-up" timing; every session image = its one-shot run (tiny)
- [x] **`light convert`** (package `convert`): a pipeline's transformer / text encoder cast to weight-only FP8 in Go (float8_e4m3fn linear weights, optional per-tensor scales, 4 GB shards, one tensor in memory, only the component fetched): bit-identical to the PyTorch scripts (`scripts/verify/make_*_fp8_real.py`) on the tiny fixtures and on the real FLUX.2 klein-4B transformer (169 tensors, 7.2 GB → 3.6 GB in 50 s, 1.2 GB of host memory). `light convert -list` and `light image -fp8` / `engine.ImageOptions.FP8` find converted weights under `$LIGHT_CONVERTED_DIRS`, else `<library>/converted`, `<library>/checkpoints` and `~/ck`, matched by the source they record (never by architecture alone when they name another repo). klein-4B at 512² from FP8 transformer + FP8 encoder: the same image sequential, host-cached, with the encoder streamed and with the blocks streamed
- [x] `light idol <image>`: image of an object → 3DGS `.ply` + input crop + turntable preview (`splat.Render`, CPU EWA splatting)
- [x] `light triposplat <image>`: VAST-AI/TripoSplat → save_ply-layout `.ply`, optional `.splat`, input crop, turntable
- [x] `light upscale` / `light stylize` `-bench N`: N frames back to back at 1920x1080 after warm-up, ms per frame against the 2 ms / 16 ms budgets, host vs device time, WebGPU dispatches and clears per frame
- [x] Per-host performance table (`~/.cache/light/perf.json`, `$LIGHT_PERF_FILE`): per host (CPU, RAM, OS, GPU names per device kind) and model × device: dtype, load time, host RAM and GPU memory growth, prompt length, prefill and decode tok/s; filled by every load / reply and by `light bench`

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

Current table (127 registered ops): the CPU and WebGPU columns come from
`CGO_ENABLED=0 go run ./scripts/opmatrix -md`; the CUDA column from the last
CUDA build plus the CUDA registrations added since. Rows list the dtypes with
a registered kernel per device.

**Not gaps:** `adaptive_avgpool2d` and `batchnorm_eval` are composed from
other ops on the CPU and CUDA; `dequant` is WebGPU-only (the CPU and CUDA
decode inside their quantized matmuls). On CUDA, F32 `einsum` and `lpnorm`
run on the device through other kernels, and FP8 weights use the fused
dequantize + GEMM path instead of `matmul_w8`.

**CUDA:** every op the CPU has runs on the device: the recurrent mixers
(`mamba_scan`, `rwkv_wkv`), `roi_align`, `neighborhood_attn3d`, `prelu`,
`reflection_pad2d` and dilated `conv2d` (cuDNN) no longer round-trip through
the host or compose; F16 covers a half-precision diffusion VAE (`conv2d`,
`groupnorm`, `softmax`, `upsample_nearest`, `pad`), and unary kernels take
strided views (gathered on the device first).

**WebGPU:** every op has a kernel. Activations are F32 (no F16 / BF16 / F64
arithmetic; 16-bit and FP8 weights are widened inside the matmuls); compare
and logical ops also take integer and U8 tensors.

| Op | CPU | CUDA | WebGPU |
|----|-----|------|--------|
| `abs` | F16 BF16 F32 F64 U8 I8 I32 I64 | F16 F32 F64 | F32 |
| `adamw_update` | F32 | F32 | F32 |
| `adaptive_avgpool2d` | — | — | F32 |
| `add` | F16 BF16 F32 F64 U8 I8 I32 I64 | F16 BF16 F32 F64 I32 I64 | F32 |
| `affine` | F16 BF16 F32 F64 | F16 BF16 F32 F64 | F32 |
| `all` | U8 | U8 | U8 |
| `any` | U8 | U8 | U8 |
| `argmax` | F32 F64 I32 I64 | F32 | F32 I32 I64 |
| `argmin` | F32 F64 I32 I64 | F32 | F32 I32 I64 |
| `attn_decode` | F32 | F32 | F32 |
| `avgpool2d` | F32 F64 | F32 | F32 |
| `batchnorm_eval` | — | — | F32 |
| `cast` | F16 BF16 F32 F64 U8 U16 U32 I8 I16 I32 I64 U64 F8E4M3 | F16 BF16 F32 F64 U8 U16 U32 I8 I16 I32 I64 U64 F8E4M3 | F16 BF16 F32 U32 I32 I64 |
| `causal_conv1d_depthwise` | F32 | F32 | F32 |
| `ceil` | F16 BF16 F32 F64 | F32 F64 | F32 |
| `clamp` | F16 BF16 F32 F64 | F16 BF16 F32 F64 | F32 |
| `concat` | F16 BF16 F32 F64 U8 U16 U32 I8 I16 I32 I64 U64 | F16 BF16 F32 F64 U8 U16 U32 I8 I16 I32 I64 U64 | F32 F64 U32 I32 I64 U64 |
| `conv1d` | F32 F64 | F32 | F32 |
| `conv2d` | F32 F64 | F16 BF16 F32 | F32 |
| `conv3d` | F16 BF16 F32 F64 | F16 BF16 F32 | F32 |
| `conv_transpose2d` | F32 F64 | BF16 F32 | F32 |
| `cos` | F16 BF16 F32 F64 | F16 F32 F64 | F32 |
| `cumprod` | F32 F64 I32 I64 | F32 | F32 I32 I64 |
| `cumsum` | F32 F64 I32 I64 | F32 | F32 I32 I64 |
| `dequant` | — | — | Q4_0 Q4_K Q5_0 Q6_K Q8_0 |
| `div` | F16 BF16 F32 F64 U8 I8 I32 I64 | F16 BF16 F32 F64 | F32 |
| `dropout` | F32 F64 | F32 | F32 |
| `einsum` | F32 F64 | — | F32 |
| `elu` | F16 BF16 F32 F64 | F16 BF16 F32 F64 | F32 |
| `eq` | F16 BF16 F32 F64 U8 U16 U32 I8 I16 I32 I64 U64 | BF16 F32 F64 U8 I32 I64 | F32 U8 U32 I32 I64 |
| `erf` | F16 BF16 F32 F64 | F16 BF16 F32 F64 | F32 |
| `exp` | F16 BF16 F32 F64 | F16 BF16 F32 F64 | F32 |
| `flash_attention` | F32 F64 | F32 | F32 |
| `flip` | F32 F64 U8 I8 I32 I64 | F32 | F32 |
| `floor` | F16 BF16 F32 F64 | F32 F64 | F32 |
| `fp8_block_dequant` | BF16 F32 | BF16 F32 | BF16 F32 |
| `fp8_block_gemv` | BF16 F32 | BF16 F32 | F32 |
| `gated_delta_rule` | F32 | F32 | F32 |
| `gather` | F16 BF16 F32 F64 I32 I64 | F16 BF16 F32 F64 I32 I64 | F32 |
| `ge` | F16 BF16 F32 F64 U8 U16 U32 I8 I16 I32 I64 U64 | BF16 F32 F64 U8 I32 I64 | F32 U8 U32 I32 I64 |
| `geglu` | BF16 F32 | BF16 F32 | F32 |
| `gelu` | F16 BF16 F32 F64 | BF16 F32 F64 | F32 |
| `gelu_erf` | F16 BF16 F32 F64 | F16 BF16 F32 F64 | F32 |
| `groupnorm` | F32 F64 | F16 BF16 F32 | F32 |
| `gt` | F16 BF16 F32 F64 U8 U16 U32 I8 I16 I32 I64 U64 | BF16 F32 F64 U8 I32 I64 | F32 U8 U32 I32 I64 |
| `hard_sigmoid` | F16 BF16 F32 F64 | F16 BF16 F32 F64 | F32 |
| `hard_swish` | F16 BF16 F32 F64 | F16 BF16 F32 F64 | F32 |
| `im2col1d` | F32 | F32 | F32 |
| `index_add` | F16 BF16 F32 F64 I32 I64 | F16 BF16 F32 F64 I32 I64 | F32 |
| `index_select` | F16 BF16 F32 F64 U8 U16 U32 I8 I16 I32 I64 U64 F8E4M3 Q2_K Q3_K Q4_0 Q4_1 Q4_K Q5_0 Q5_1 Q5_K Q6_K Q8_0 Q8_1 Q8_K | F16 BF16 F32 U8 U16 U32 I8 I16 U64 F8E4M3 Q2_K Q3_K Q4_0 Q4_1 Q4_K Q5_0 Q5_1 Q5_K Q6_K Q8_0 Q8_1 Q8_K | F16 BF16 F32 F64 U32 I32 I64 U64 Q4_0 Q4_K Q5_0 Q6_K Q8_0 |
| `int4_dequant` | BF16 F32 | BF16 F32 | F32 |
| `int4_gemv` | F32 | BF16 F32 | F32 |
| `int4_matmul_tc` | — | BF16 F32 | — |
| `kv_ring_write` | F32 | F32 | F32 |
| `l2norm` | F32 F64 | F32 F64 | F32 |
| `layernorm` | BF16 F32 F64 | BF16 F32 | F32 |
| `le` | F16 BF16 F32 F64 U8 U16 U32 I8 I16 I32 I64 U64 | BF16 F32 F64 U8 I32 I64 | F32 U8 U32 I32 I64 |
| `leaky_relu` | F16 BF16 F32 F64 | F16 BF16 F32 F64 | F32 |
| `log` | F16 BF16 F32 F64 | F16 BF16 F32 F64 | F32 |
| `logical_and` | U8 | U8 | U8 |
| `logical_not` | U8 | U8 | U8 |
| `logical_or` | U8 | U8 | U8 |
| `logsoftmax` | F32 F64 | F32 | F32 |
| `lpnorm` | F32 F64 | — | F32 |
| `lt` | F16 BF16 F32 F64 U8 U16 U32 I8 I16 I32 I64 U64 | BF16 F32 F64 U8 I32 I64 | F32 U8 U32 I32 I64 |
| `mamba2_conv` | F32 | F32 | F32 |
| `mamba2_scan` | F32 | F32 | F32 |
| `mamba_scan` | F32 | F32 | F32 |
| `matmul` | F16 BF16 F32 F64 I32 I64 | F16 BF16 F32 F64 | F32 |
| `matmul_batched` | F16 BF16 F32 F64 | F16 BF16 F32 | F32 |
| `matmul_f8` | F16 BF16 F32 | F16 BF16 F32 | F32 |
| `matmul_int8` | F32 | F32 | F32 |
| `matmul_mixed` | F16 BF16 F32 | F16 BF16 F32 | F32 |
| `matmul_q` | Q2_K Q3_K Q4_0 Q4_1 Q4_K Q5_0 Q5_1 Q5_K Q6_K Q8_0 Q8_1 Q8_K FV5 FV5B | Q4_0 Q4_K Q5_0 Q5_K Q6_K Q8_0 | Q4_0 Q4_K Q5_0 Q6_K Q8_0 |
| `matmul_q_tc` | — | Q4_0 Q4_K Q5_0 Q5_K Q6_K Q8_0 | — |
| `matmul_w16` | F16 BF16 | F16 BF16 | F16 BF16 |
| `matmul_w8` | F8E4M3 | — | F8E4M3 |
| `max` | F32 F64 I32 I64 | F32 F64 | F32 |
| `maximum` | F16 BF16 F32 F64 U8 I8 I32 I64 | BF16 F32 F64 I32 I64 | F32 |
| `maxpool2d` | F32 F64 | F32 | F32 |
| `mean` | F32 F64 | F32 F64 | F32 |
| `min` | F32 F64 I32 I64 | F32 F64 | F32 |
| `minimum` | F16 BF16 F32 F64 U8 I8 I32 I64 | BF16 F32 F64 I32 I64 | F32 |
| `mish` | F16 BF16 F32 F64 | F16 BF16 F32 F64 | F32 |
| `moe_gemm` | F16 BF16 F32 | F16 BF16 F32 | F32 |
| `moe_gemm_q` | Q2_K Q3_K Q4_0 Q4_1 Q4_K Q5_0 Q5_1 Q5_K Q6_K Q8_0 Q8_1 Q8_K FV5 FV5B | Q4_0 Q4_K Q5_0 Q5_K Q6_K Q8_0 | Q4_0 Q4_K Q5_0 Q6_K Q8_0 |
| `mul` | F16 BF16 F32 F64 U8 I8 I32 I64 | F16 BF16 F32 F64 | F32 |
| `ne` | F16 BF16 F32 F64 U8 U16 U32 I8 I16 I32 I64 U64 | BF16 F32 F64 U8 I32 I64 | F32 U8 U32 I32 I64 |
| `neg` | F16 BF16 F32 F64 U8 I8 I32 I64 | F16 BF16 F32 F64 | F32 |
| `neighborhood_attn3d` | F32 | F32 | F32 |
| `pad` | F32 F64 U8 I8 I32 I64 | F16 BF16 F32 | F32 |
| `pow` | F16 BF16 F32 F64 U8 I8 I32 I64 | F32 F64 | F32 |
| `powf` | F16 BF16 F32 F64 | F16 BF16 F32 F64 | F32 |
| `prelu` | F32 F64 | F32 | F32 |
| `prod` | F32 F64 I32 I64 | F32 F64 | F32 |
| `recip` | F16 BF16 F32 F64 | F16 BF16 F32 F64 | F32 |
| `reflection_pad2d` | F32 F64 | F32 | F32 |
| `relu` | F16 BF16 F32 F64 | F16 BF16 F32 F64 | F32 |
| `rmsnorm` | BF16 F32 F64 | BF16 F32 | F32 |
| `roi_align` | F32 | F32 | F32 |
| `roll` | F32 F64 U8 I8 I32 I64 | F32 | F32 |
| `rope` | BF16 F32 F64 | BF16 F32 | F32 |
| `rope_i` | BF16 F32 F64 | BF16 F32 F64 | F32 |
| `rope_scaled` | BF16 F32 F64 | BF16 F32 | F32 |
| `round` | F16 BF16 F32 F64 | F32 F64 | F32 |
| `rwkv_wkv` | F32 | F32 | F32 |
| `scatter` | F16 BF16 F32 F64 I32 I64 | F16 BF16 F32 F64 I32 I64 | F32 |
| `scatter_add` | F16 BF16 F32 F64 I32 I64 | F16 BF16 F32 F64 I32 I64 | F32 |
| `sigmoid` | F16 BF16 F32 F64 | F16 BF16 F32 F64 | F32 |
| `sign` | F16 BF16 F32 F64 U8 I8 I32 I64 | F16 BF16 F32 F64 I32 I64 | F32 |
| `silu` | F16 BF16 F32 F64 | F16 BF16 F32 F64 | F32 |
| `sin` | F16 BF16 F32 F64 | F16 F32 F64 | F32 |
| `softmax` | BF16 F32 F64 | F16 BF16 F32 F64 | F32 |
| `softplus` | F16 BF16 F32 F64 | F32 | F32 |
| `sort` | F32 F64 I32 I64 | F32 F64 I32 I64 | F32 I32 I64 |
| `sqr` | F16 BF16 F32 F64 | F16 BF16 F32 F64 | F32 |
| `sqrt` | F16 BF16 F32 F64 | F16 BF16 F32 F64 | F32 |
| `sub` | F16 BF16 F32 F64 U8 I8 I32 I64 | F16 BF16 F32 F64 | F32 |
| `sum` | F16 BF16 F32 F64 I32 I64 | F32 F64 | F32 |
| `tan` | F16 BF16 F32 F64 | F32 F64 | F32 |
| `tanh` | F16 BF16 F32 F64 | F16 BF16 F32 F64 | F32 |
| `topk` | F32 F64 I32 I64 | F32 | F32 |
| `tril` | F32 F64 | F32 | F32 |
| `triu` | F32 F64 | F32 | F32 |
| `upsample_bilinear2d` | F32 F64 | BF16 F32 | F32 |
| `upsample_nearest` | F32 F64 | F16 BF16 F32 | F32 |
| `where` | F16 BF16 F32 F64 U8 I8 I32 I64 | BF16 F32 F64 U8 I32 I64 | F32 U32 I32 I64 |

---

## 4. Light vs Candle

Reference: Hugging Face Candle 0.11.0 plus `main` at e3e84bd. Candle is still the HF Rust framework; it
has not been renamed or superseded.

Legend: ✅ have · ⚠️ partial · ❌ missing · — not applicable.

### 4.1 Headline

| Area | Candle 0.11 | Light | Gap |
|------|-------------|-------|-----|
| Backends | CPU, CUDA (cuBLAS, optional cuDNN, NCCL multi-GPU, cuTile JIT), Metal, WASM-CPU. WGPU is an open PR, not merged | CPU (AVX2/FMA, multithreaded), CUDA (cuBLAS, cuBLASLt, cuDNN), WebGPU (merged, no cgo, F32 activations, LLMs incl. GPTQ / AWQ / GGUF) | Metal ⚠️ (native backend, F32 activations, checked in CI only, no speed yet); WebGPU is ours only. NCCL (multi-GPU collectives) is irrelevant on one GPU. cuTile is a Python/Rust tile DSL with no Go frontend: not applicable; our equivalent is NVRTC/nvcc → PTX |
| DTypes | U8 U32 I16 I32 I64 BF16 F16 F32 F64 F8E4M3 (+ storage-only F6/F4/F8E8M0) | F16 BF16 F32 F64 F8E4M3 U8 I8 I16 U16 U32 I32 U64 I64 (CPU); CUDA compute F32/F64 broad, BF16 + F16 GEMM/elementwise, F8E4M3 cast + GEMM | none: F8E4M3 landed with a cuBLASLt FP8 GEMM, which Candle lacks |
| Core ops | ~45 op families, all three backends | 113 registered ops (§3); the few without a CUDA kernel are lowered (einsum F64, lpnorm, topk) | small |
| Fused attention | FA2 + FA3 (CUDA), Metal SDPA, CPU flash-attn, paged | FlashAttention CUDA tiled (D≤256) + CPU; split-K decode attention over ring caches | ⚠️ no paged, no varlen |
| Linear attention / scans | (mamba, rwkv modules) | Gated delta rule (CPU + CUDA chunked), lightning attention, Mamba selective scan and RWKV v5 / v6 WKV (CPU, CUDA, WebGPU) | — |
| **Quantized inference** | GGUF Q4_0…Q8_K matmul on CPU/CUDA/Metal, MMVQ/MMQ fast kernels, quantized MoE, quantized embeddings | GGUF dequant for all 12 types; fused dequant-matmul Q4_0/Q5_0/Q8_0/Q4_K/Q5_K/Q6_K on CUDA (v1 kernels), AVX2 CPU kernels, WebGPU GEMV; quantized MoE and embeddings; GPTQ / AWQ 4-bit; FP8 per-tensor and blockwise; int8 per-column | ⚠️ CUDA kernel speed (MMVQ/MMQ); Light ahead on GPTQ / AWQ / FP8 |
| MoE | fused `moe_gemm` (f16/bf16/GGUF, CUDA) | ✅ `ops.MoEGemm` F32/BF16/F16 + `ops.MoEGemmQ` GGUF + `ops.MoEInt4`, `MoERoute` / `MoERouteFromIDs`, `nn.SparseMoE` with custom routers (DeepSeek V2 / V3) | WMMA tensor-core tiles are a perf item |
| Models | ~110 modules (see §4.4) | see §1 | large, by design |
| Audio | whisper, encodec, mimi, dac, snac, metavoice, parler_tts, csm | Whisper, IndicWhisper, Qwen3-ASR, Parakeet, Canary-Qwen, IndicConformer, Cohere Transcribe 2 and Kyutai STT (STT), Mimi codec (streaming), Moshi speech-to-speech LM (real time on an L4), Kokoro-82M TTS, Parler-TTS + DAC decoder, EnCodec and SNAC codecs, Vocos, Veena, IndicF5, indic-speak, Breeze TTS 2, Caramel-2, NeuTTS Mini 1 | metavoice / csm TTS, the DAC encoder |
| Training | tape autograd, SGD (no momentum), AdamW, 5 losses; no schedulers; 2 examples | dynamic DAG autograd, SGD+momentum, AdamW, CosineLR, 10+ training examples, 90% CIFAR recipe | Light ahead (but LLM fine-tune blocked, see §4.6) |
| ONNX | candle-onnx, ~80 ops | ❌ | ecosystem |
| Tokenizers | `tokenizers` crate (everything) + GGUF-metadata tokenizer | BPE byte-level, BPE SentencePiece, WordPiece, Unigram, raw SentencePiece `.model`, CLIP, GGUF-metadata tokenizer (llama.cpp-exact), Jinja chat templates (byte-identical to transformers) | none |
| Product surface | examples | engine + OpenAI API + `light` CLI | Light-only |

### 4.2 Core ops, per family

| Family | Candle | Light | Notes |
|--------|--------|-------|-------|
| Unary: exp log sin cos tanh neg sqrt abs floor ceil round relu silu gelu gelu_erf sigmoid | ✅ | ✅ | |
| recip, sqr, sign, erf, elu, powf (scalar), clamp, round_to, affine | ✅ | ✅ (fused CPU + CUDA kernels F32/F64/BF16; sign also I32/I64; `RoundTo` composed) | plus mish, hard_swish, hard_sigmoid, leaky_relu, softplus |
| Binary add sub mul div + broadcast | ✅ | ✅ | |
| maximum / minimum (elementwise) | ✅ | ✅ (broadcast; F32/F64/BF16/I32/I64; autograd routes grad to the winner) | |
| Compare eq ne lt le gt ge → U8 | ✅ | ✅ (CUDA F32/F64/I32/I64/U8/BF16; where likewise) | widened |
| Reduce sum min max argmin argmax (+ mean var logsumexp norm) | ✅ | ✅ (var, logsumexp composed) | |
| where, index_select, gather, scatter_add | ✅ | ✅ | |
| scatter / scatter_set / index_add / slice_scatter / slice_assign | ✅ | ✅ (gather/scatter/scatter_add/index_add on CPU + CUDA for F32/F64/I32/I64/BF16/F16) | |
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
| VarBuilder (safetensors mmap, sharded, npz, pth, varmap save/load) | ✅ | ✅ safetensors + sharded, `npy` (npy/npz read+write), `pth` (torch.save zip), `nn.VarMap` save/load |
| Optimizers: SGD, AdamW | ✅ | ✅ + momentum + CosineLR |
| Losses: nll, cross_entropy, mse, bce_with_logits, huber | ✅ | ✅ all five (autograd, grad-checked) |
| pixel_shuffle/unshuffle, replication_pad2d | ✅ | ✅ (`ops.PixelShuffle/PixelUnshuffle/ReplicationPad2d`) |

### 4.4 Models

Candle's `candle-transformers/src/models` (Dec 2026) by group; details per model in §1.

| Group | Light ✅ | Partial ⚠️ | Missing ❌ |
|-------|---------|------------|-----------|
| LLMs (dense) | llama, mistral, phi3 (+ Phi-4-mini), phi-1/2, gemma v1 / 2 / 3 / 4, qwen2, qwen3, deepseek2, falcon, glm4, granite, starcoder2, mpt, stable_lm, olmo 2, smol (SmolLM3) | — | chatglm, codegeex4, persimmon, olmo (v1), helium, lfm2, llama2_c |
| LLMs (MoE / recurrent) | qwen3_moe, mixtral, mamba, rwkv v5 / v6 | qwen2_moe (loaders not wired), granitemoehybrid (no Mamba layers), mamba2 (Nemotron-H only) | rwkv v7, based, recurrent_gemma |
| GGUF | llama / qwen2 / qwen3 / mistral / qwen3moe, qwen35, muse-glimmer, moshi | — | the other Candle quantized modules |
| Encoders | bert, roberta, modernbert, embedding_gemma2, qwen3 and nemotron 3.5 embedders, t5 (encoder), marian (encoder-decoder) | xlm-roberta (loads as roberta, unchecked) | distilbert, jina / nomic bert, deberta, stella, nvembed, colpali |
| Vision | resnet, vgg, vit, dinov2, convnext, efficientnet, SAM, depth-anything (+ mobilenetv2, yolov5) | segformer (tiny weights only) | beit, eva2, mobileone, fastvit, hiera, repvgg, trocr |
| Multimodal | llava (1.5, NeXT), paligemma (1, 2), pixtral, moondream (2), clip, siglip, qwen3_vl | — | blip, paddleocr_vl, voxtral |
| Diffusion | flux, stable_diffusion (1.5, XL), mmdit (SD3), z_image | SD 2.x (tiny weights only) | wuerstchen |
| Audio | whisper, mimi, moshi, parler_tts, dac (decoder), encodec, snac (+ qwen3_asr) | kokoro (+ misaki G2P) | metavoice, csm |

Light-only: Qwen3.5, LFM3, Spark-X, Muse Glimmer, Mellum, Nemotron, MiMo (+ MTP), MiniMax-Text-01, SDAR, Qwen3-ASR, EmbeddingGemma 2, Ministral 3.

### 4.5 Quantization and precision

| | Candle | Light |
|--|--------|-------|
| GGUF read / write | ✅ / ✅ | ✅ / minimal |
| GGML dtypes | F32 F16 BF16 Q4_0 Q4_1 Q5_0 Q5_1 Q8_0 Q8_1 Q2K–Q8K (no IQ/TQ) | same set (no IQ/TQ) |
| Quantized matmul CPU | f32 + f16, NEON/AVX-512 repacked kernels | ✅ AVX2 row decoders + tiled SIMD matmul for Q4_0 / Q5_0 / Q8_0 / Q4_K / Q6_K; dequant + matmul for the rest |
| Quantized matmul CUDA | dequant, MMVQ (gemv), MMQ (gemm) for Q4_0…Q8_0, Q2K–Q6K; bf16/f16/f32 activations | ⚠️ fused dequant-matmul for Q4_0/Q5_0/Q8_0/Q4_K/Q5_K/Q6_K (F32 activations), v1 kernel; others dequant+cuBLAS |
| GGUF model loader | 19 quantized model modules | ✅ `LoadLlamaGGUF` (llama / qwen2 / qwen3 / mistral / qwen3moe), `LoadQwen35GGUF`, `LoadMuseGlimmerGGUF`, `LoadMoshiGGUF` |
| Quantized embedding, quantized MoE | ✅ | ✅ both (GGUF table stays in block format; only gathered rows are dequantized; tied LM head reuses the quantized storage) |
| Tokenizer from GGUF metadata | ✅ | ✅ `tokenizer.LoadGGUF` (matches llama.cpp ids on its vocab fixtures) |
| safetensors int8 / fp8 / GPTQ / AWQ | ❌ | ✅ int8 per-column; `F8_E4M3` per-tensor and 128 × 128 blockwise scales with fused kernels; GPTQ (incl. act-order) and AWQ 4-bit incl. MoE experts |
| BF16 LLM path | ✅ | ✅ |
| F8E4M3 | dtype + cast | ✅ dtype + cast (CPU/CUDA, RNE + saturate) + FP8 GEMM (cuBLASLt, F32/BF16/F16 out) + `QuantizeF8` |

### 4.6 Training

Light is ahead on everything except breadth of backward ops. Candle: tape autograd; backward for conv1d/2d, conv_transpose2d, pools, upsample_nearest, index ops, cat/narrow, reductions; no backward for fused norms, rope, sdpa, flash-attn, quantized matmul, MoE; SGD without momentum; no schedulers; two training examples. Light: dynamic DAG, 30+ differentiable functions incl. fused LayerNorm/RMSNorm, BatchNorm2d train mode, AdamW, momentum SGD, CosineLR, ten training examples. The gaps that block LLM fine-tuning are listed in ROADMAP.md §5 (on hold).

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
| MiniMax-H3 + AnyFlow 2.0 (NVFP4, `-native-fp`) | 768×448, 5 s clip, 4 steps | 33 B | about 2 min 10 s a clip (56 s first step, AdaLN rows cached) | `light video -nvfp4 -native-fp -lora sfumato-ai/AnyFlow2-H3-safetensors/anyflow2_h3_t2va_33b_4step_bf16.safetensors` |

### Image generation against diffusers and PyTorch (RTX 5060 Ti)

Tables, method and notes are in `docs/image-bench.md`. Where it ended:

| What | Light | Reference |
|------|-------|-----------|
| Single ops at FLUX.1's 1024² geometry (GEMM F32 / BF16, attention F32 / BF16, norms, activations, 3x3 conv F32 / BF16) | at most 7 % behind on any row (BF16 conv 2.56 ms), ahead on most (F32 GEMM 9 to 18 %) | PyTorch 2.11; Candle is behind on every row |
| FLUX.2 klein 4B, 512², F32 compute from BF16 weights | 1.29 s / step, image within 0.0001 mean of diffusers | diffusers 1.20 to 1.24 s / step |
| FLUX.2 klein 4B, 512², Mixed16 (BF16 tensor cores) | 0.44 s / step (0.49 s from the FP8 folder) | |
| Z-Image-Turbo, 512² | 0.50 s / step, Δ 0.026 | |
| FLUX.1 schnell Q4_K_S GGUF, 512², Mixed16 | 1.11 s / step, Δ 0.033 | |

What the pass changed: F32 attention through batched cuBLAS GEMMs (2.5x the flash kernel), BF16 flash attention retiled (6.50 → 5.38 ms), cuDNN convolution plans cached per shape, GGUF and FP8 weights on the Mixed16 path, the widened-weight scratch not zeroed. Open: the 1024² full-generation tables against diffusers and Candle need a Colab rerun (1024² benchmarks take this host down); the remaining F32 gap is the collections the caching pool forces to get activations back.

### Laptop: Core Ultra 7 356H CPU and Intel integrated graphics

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

### The ten-model list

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

CUDA decode after the per-token overhead pass (`desktop/cuda`: uninitialised op outputs, no repeat_kv, in-place kᵀ, device-side argmax / top-k sampling, allocation-pressure GC): Qwen3.5-0.8B 120, Qwen3.5-2B 86, Coder-3B 54, gemma-3-1b 93, gemma-4-E2B 57, Llama-3.2-3B 60, DeepSeek-R1-1.5B 87, Phi-4-mini 47, granite-4.0-micro 41, Ministral-3-3B 49 tok/s; Llama-3.2-1B 144.

GGUF decode on CUDA (`desktop/cuda`: lane-cooperative M = 1 kernels for Q4_K / Q5_K / Q6_K, dequant + cuBLAS for prompts of ≥ 8 rows, prefill timed after a device sync): Qwen2-0.5B Q4_K_M 145 tok/s (was 49), Q8_0 153 (61), Llama-3.2-1B Q4_K_M 222 (14; its BF16 runs 147); prefill 1.1–1.8k tok/s.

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
