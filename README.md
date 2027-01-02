# Light

Light is a Go port of [Hugging Face Candle](https://github.com/huggingface/candle):
a tensor library and model runtime for machine learning with CPU, CUDA and
WebGPU backends, a PyTorch-style autograd, loaders for safetensors / GGUF / npz /
PyTorch checkpoints, HF-compatible tokenizers, and ports of the transformer,
vision, diffusion and speech models that Candle ships and many more, checked
against the reference implementation (most on real weights; `STATUS.md` marks
which).

It also includes an inference engine for chat, speech-to-text, embeddings
and full-duplex speech-to-speech (Moshi), with a command-line tool
(`cmd/light`: pull, chat, and an OpenAI-compatible HTTP API).

## Made with Light

Every picture below was made by Light itself, on real released weights.

![Text-to-image results from six models run by Light](docs/assets/gallery.jpg)

Light is checked against each model's reference code from the same noise. Here
is SD 3.5 Large Turbo, 4 steps, from the same seed:

![The same SD 3.5 Large Turbo image from diffusers and from Light, practically identical](docs/assets/parity-sd35.jpg)

Virtual try-on (OOTDiffusion, half-body model) and video with sound
(MiniMax-H3, 1344x768, 124 frames, every 20th frame shown):

![OOTDiffusion try-on: a person, a T-shirt, and Light's result](docs/assets/tryon-ootd.jpg)

![Frames from a MiniMax-H3 video of a baker opening his shop and slicing bread](docs/assets/video-minimax-h3.jpg)

## What is in the box

About 175 models; [`STATUS.md`](STATUS.md) lists each one and what it was
verified against.

| Models | |
|---|---|
| **Language** | • Llama 3.x, Mistral, Mixtral<br>• Qwen2 to Qwen4 (dense, MoE, Gated DeltaNet)<br>• DeepSeek-V2 / V3 / V4.1, GLM-4 / 5.3, Kimi K3.1<br>• Phi-1 to Phi-4, Gemma 1 to 4<br>• Nemotron, Nemotron-H, Nemotron Dory 2.0, MiniMax-Text-01<br>• RWKV, Mamba; diffusion LMs (SDAR, LLaDA, Dream) |
| **Vision-language** | • Qwen3-VL, LLaVA 1.5 / 1.6<br>• PaliGemma 1 / 2, Pixtral, Gemma 4<br>• Muse Glimmer 1.5 (images and video), Florence-2, Moondream 2, WeVisOne-VL<br>• Inkling-2-Mini, Mistral 5 Nano |
| **Speech and audio** | • Speech to text: Whisper, Qwen3-ASR, Parakeet, Canary-Qwen, IndicWhisper, IndicConformer, Cohere Transcribe 2, Kyutai STT (streaming)<br>• Text to speech: Kokoro, Parler-TTS, Veena, Breeze TTS 2, Caramel-2, NeuTTS Mini 1<br>• Spoken chat: Moshi, GLM-4-Voice, Kimi-Audio, Qwen2.5-Omni, Qwen3-Omni<br>• Music: ACE Music V1 Flash (songs with vocals), DeFormer (12-stem separation)<br>• Codecs: SNAC, EnCodec, Mimi |
| **Images** | • Stable Diffusion 1.5 / SDXL / SD3.5<br>• FLUX.1 / FLUX.2 / FLUX 3 Klein, Z-Image<br>• Qwen-Image and its editors, HiDream-O1, Krea 2<br>• Ideogram 4, GLM-Image, Ming-Image<br>• Autoregressive and masked: BitDance, Lumina-DiMOO, NextStep-1.1, Emu3.5-Image<br>• img2img, inpainting, ControlNet, IP-Adapter, LoRAs<br>• Virtual try-on, background removal |
| **Video** | • Wan 2.1 / 2.2, LTX-2 / 2.3 / 2.5, Helios<br>• MiniMax-H3 and Kandinsky 6, with sound<br>• PAN 2 world model, CogVideoX (2B, 5B, 1.5)<br>• Streaming video restyle |
| **3D and motion** | • TRELLIS, TRELLIS.2, Pixal3D, AniGen, FLiTo<br>• Idol, TripoSplat<br>• MotionBricks, NeDO cloth |
| **Vision** | • DINOv2 / v3, CLIP, SigLIP, SAM<br>• Depth-Anything V2, YOLOv5<br>• torchvision classifiers, video classifiers, RAFT flow, segmenters and detectors<br>• Super-resolution |
| **Embeddings** | • BERT, RoBERTa, ModernBERT<br>• Qwen3-Embedding, EmbeddingGemma 2, Nemotron Embed |

| Runtime, engine and CLI | |
|---|---|
| **Tensors** | • 12 dtypes (F32 / F64 / F16 / BF16 / FP8, integers, bool) plus GGUF block formats<br>• Views, broadcasting, reductions, indexing, sorting, scans |
| **Backends** | • Every op on the CPU (AVX2, multithreaded) and CUDA, with parity tests<br>• cuBLAS / cuBLASLt / cuDNN where they help<br>• WebGPU without cgo for LLM inference |
| **Quantization** | • GGUF kept quantized, fused dequant-matmul kernels<br>• GPTQ / AWQ 4-bit, FP8 and NVFP4 weights |
| **Formats** | • safetensors (sharded, FP8, GPTQ / AWQ), GGUF<br>• `.npy` / `.npz`, PyTorch `.pth` / `.bin`<br>• Hugging Face Hub downloads with resume |
| **Tokenizers** | • Hugging Face `tokenizer.json` (BPE, byte-level, SentencePiece-BPE, Unigram)<br>• SentencePiece `.model`, tiktoken, GGUF vocabularies |
| **Autograd and training** | • Define-by-run graph (`autograd/`)<br>• Optimizers and training-loop examples (`training/`) |
| **`light` command** | • Chat (`light run`), pull, image, video, tts, transcribe, voice and 3D commands<br>• Interactive mode where it helps |
| **HTTP API** | • OpenAI-compatible `/v1/chat/completions`, `/v1/audio/transcriptions`, `/v1/embeddings`, `/v1/audio/conversations`<br>• Streaming and chat templates |

Documentation: [`STATUS.md`](STATUS.md) (what works: models, features, kernel
matrix, comparison with Candle) and [`ROADMAP.md`](ROADMAP.md) (open work).
The dated record of changes and their evidence is the git log.

## Requirements

- Go 1.26+
- For CUDA: an NVIDIA driver and the CUDA toolkit (cuBLAS, cuDNN) at
  `/usr/local/cuda` or `CUDA_PATH`. Kernels are shipped as PTX
  (`kernels/cuda/ptx/`, compiled for `compute_80`, plus a `compute_75` set
  for Turing GPUs such as the T4, untested there) and JIT-compiled by the
  driver on first use, so `nvcc` is only needed to rebuild them
  (`scripts/build_ptx.sh`). Everything builds without CUDA with `-tags nocuda`,
  and with cgo disabled (`CGO_ENABLED=0`) the CPU-only build is picked automatically.
- Python with `transformers`/`torch` only for regenerating reference numbers
  (`scripts/verify/`), never at runtime.

The reference machine is a single 16 GB RTX 5060 Ti; every test that needs
more than a few GB is gated behind `LIGHT_HEAVY_TESTS=1`.

## Quickstart

```bash
go test ./tensor ./ops ./nn            # CPU + CUDA parity suites
git submodule update --init testdata/full   # large test fixtures (~410 MB, light-testdata);
                                             # without them, the tests that need them skip

go run ./examples/25_gpt2_pretrained   # real GPT-2 weights, greedy decode
go run ./examples/41_whisper           # speech-to-text on the test clip

# The light CLI: download, chat, serve
go install github.com/sushvibez/light/cmd/light@latest   # needs CUDA headers with cgo;
# without CUDA: CGO_ENABLED=0 go install ...  or  go install -tags nocuda ...
# (from a clone: go install ./cmd/light)
light pull Qwen/Qwen2.5-0.5B-Instruct  # or: light pull <org/repo-GGUF> <file.gguf>
light list                             # models in your HF cache / GGUF dir
light run qwen2.5-0.5b-instruct        # interactive chat (/help for commands)
light run qwen2.5-0.5b-instruct "Why is the sky blue?"
light serve -addr :8129                # OpenAI-compatible API
curl localhost:8129/v1/models

light help                             # every command, one line each
light image -h                         # a command's usage and flags, by group
light help image models                # a topic page: pipelines, batch, fp8, memory, ...
light image -help-all                  # everything at once, every flag in full

```

Models are pulled from the Hugging Face Hub into the standard
`~/.cache/huggingface/hub` layout (`HF_TOKEN` is honoured for gated repos);
GGUF files are picked up from `~/.cache/light/gguf` or `LIGHT_GGUF_DIR`.

## Verification bar

A model counts as ported when its top-5 next-token logits match the
transformers (or upstream) implementation on a ≥15-token prompt with real
weights, greedy continuations agree, and the CPU and CUDA paths agree with
each other. Codecs and encoders are checked on codes, embeddings and
decoded signals; the per-model numbers and the scripts that produced them
live next to the tests. Checkpoints that only fit the card quantized get
their reference from `scripts/colab/light_reference.ipynb` and are checked
as GGUF against `models/testdata/refs/*.json`.

## License

Apache License 2.0 — see [`LICENSE`](LICENSE). Third-party attributions,
including Candle (Apache-2.0 / MIT), are listed in [`NOTICE`](NOTICE).
Model weights are downloaded from their publishers under their own licenses.
