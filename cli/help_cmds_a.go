package cli

import "flag"

// The help (cli/help.go) of the chat, text, audio and tool commands: their
// flag groups and one-line flag help. The flags' full help stays in each
// command's own file (light help <command> flags).

func init() {
	// models and chat
	addHelp("list", &cmdHelp{section: "models and chat", summary: "list the models on disk"})
	addHelp("pull", &cmdHelp{section: "models and chat", summary: "download a model from the Hugging Face Hub"})
	addHelp("info", &cmdHelp{section: "models and chat", summary: "show a model's architecture and files"})
	addHelp("rm", &cmdHelp{section: "models and chat", summary: "delete a model from disk",
		groups: []flagGroup{{groupCommon, "y"}}})
	addHelp("run", &cmdHelp{
		section: "models and chat",
		summary: "chat in the terminal, or answer one prompt",
		groups: []flagGroup{
			{"sampling", "system temp top-k top-p max-tokens effort no-think loops spec"},
			{"attachments", "audio video video-sound"},
			{"speech out", "speak speak-first speaker"},
		},
		short: map[string]string{
			"audio":   "attach a WAV to the prompt (Qwen Omni, Kimi-Audio, Haru; repeatable for Omni)",
			"dtype":   "weights: f32, bf16, w16 (16-bit under F32 compute) or q8_0 (default: bf16 GPU, w16 CPU)",
			"image":   "attach an image (PNG, JPEG, GIF) to the prompt; repeatable (vision models)",
			"speaker": "voice for -speak (Qwen2.5-Omni: Chelsie, Ethan; Qwen3-Omni: ethan, ...; Haru: a WAV)",
			"spec":    "speculative decoding with the checkpoint's draft head: off, auto or 1 to 3 drafts a step",
			"video":   "attach a video (ffmpeg reads it) to the prompt; repeatable (Muse Glimmer 1.5, Qwen3-Omni)",
		},
	})
	addHelp("serve", &cmdHelp{
		section: "models and chat",
		summary: "serve models through an OpenAI-compatible HTTP API",
		groups:  []flagGroup{{"server", "addr allow-download spec tts tts-device"}},
		short: map[string]string{
			"dtype": "weights: f32, bf16, w16 (16-bit under F32 compute) or q8_0 (default: bf16 GPU, w16 CPU)",
			"spec":  "speculative decoding with the checkpoint's draft head: off, auto or 1 to 3 drafts a step",
			"tts":   "text-to-speech model for /v1/audio/speech (hexgrad/Kokoro-82M or a Parler-TTS repo)",
		},
	})
	addHelp("embed", &cmdHelp{
		section: "models and chat",
		summary: "sentence embeddings: vectors, JSON or a similarity matrix",
		desc:    "Sentence embeddings (Qwen3-Embedding, ModernBERT, RoBERTa, BERT, Nemotron 3.5 Embed,\nEmbeddingGemma 2): vectors, JSON or a similarity matrix.",
		groups:  []flagGroup{{"embedding", "dim instruct prefix sim"}},
		short: map[string]string{
			"dim":    "keep the first N dimensions and re-normalise (Matryoshka models)",
			"dtype":  "weights of the decoder embedders (Qwen3, Nemotron, EmbeddingGemma): bf16 or f32",
			"model":  "embedding repo, folder or catalog id (default: the first embedding model on disk)",
			"prompt": "a named prompt of the model's sentence-transformers config in front of every text, e.g. query",
		},
	})

	// text
	addHelp("translate", &cmdHelp{
		section: "text",
		summary: "translate text with a Marian model (Helsinki-NLP/opus-mt-*)",
		groups:  []flagGroup{{"decoding", "beams length-penalty max-length"}},
	})
	addHelp("energraft", &cmdHelp{
		section: "text",
		summary: "continue a prompt with Energraft-EBT, an energy-based LM",
		groups:  []flagGroup{{groupCommon, "max-tokens"}},
	})
	addHelp("forecast", &cmdHelp{
		section: "text",
		summary: "forecast time series from CSV / JSON with TimesFM",
		groups: []flagGroup{
			{"forecast", "horizon context quantiles freq rows"},
			{"post-processing", "no-continuous-quantiles no-fix-crossing no-flip no-normalize no-positive"},
		},
		short: map[string]string{
			"freq": "TimesFM 2.0 frequency: 0 high (daily or finer), 1 medium (weekly, monthly), 2 low",
		},
	})

	// image
	addHelp("jeveration", &cmdHelp{
		section: "image",
		summary: "single-pass 512px text-to-image (CPU / WebGPU)",
		groups:  []flagGroup{{groupModel, "clip clip-tokenizer tatitok"}, {groupSpeed, "convert no-convert"}},
		short: map[string]string{
			"convert": "only write the converted 16-bit snapshot (~4.8 GB, written on first use otherwise)",
		},
	})
	addHelp("restyle", &cmdHelp{
		section: "image",
		summary: "restyle game frames (or a video) with few-step image-to-image",
		desc:    "Restyle game frames with few-step image-to-image (SDXL-Turbo, SD-Turbo, LCM-LoRA), live style\nLoRAs and a depth ControlNet; -model streamdiffusionv2 restyles a video chunk by chunk.",
		groups: []flagGroup{
			{"style and control", "depth controlnet control-scale sampler tiny-vae tiny-vae-repo"},
			{"video (streamdiffusionv2)", "wan noise-scale no-batch cache sinks adapt-sink"},
		},
		short: map[string]string{
			"controlnet":                    "depth ControlNet repo (default with -depth: the SDXL or SD 1.5 depth ControlNet)",
			"dtype":                         "f32, bf16 or f16 (CUDA) convolutions and matmuls (default: f16 on CUDA, f32 on the CPU)",
			"lora":                          "a style LoRA as file=weight (repeatable); a name with lcm switches the sampler to LCM",
			"model":                         "pipeline repo or folder (sdxl-turbo, sd-turbo, any SD with an LCM-LoRA; streamdiffusionv2)",
			"tiny-vae":                      "use the tiny autoencoder (TAESD / TAESDXL): much faster, a little less detail",
			"streamdiffusionv2/model":       "streamdiffusionv2 (1.3B, 2 steps) or streamdiffusionv2-14b (1 step)",
			"streamdiffusionv2/transformer": "the causal generator's model.pt (default: downloaded from the release)",
			"streamdiffusionv2/wan":         "Wan2.1 repo for UMT5, tokenizer, VAE and DiT config (default: the 1.3B or 14B T2V)",
			"streamdiffusionv2/no-batch":    "run each step of a chunk in turn instead of the stream batch (no lag)",
			"streamdiffusionv2/bench":       "time this many 4-frame chunks and report ms per chunk and frame; no output",
		},
		variants: []helpVariant{{"streamdiffusionv2", "restyle a video chunk by chunk (StreamDiffusionV2)", func() *flag.FlagSet {
			return captureFlags(func() error { return cmdRestyleVideo(nil) })
		}}},
	})

	// video
	addHelp("world", &cmdHelp{
		section: "video",
		summary: "Matrix-Game 4.0: re-render a low-poly game as realistic video",
		groups: []flagGroup{
			{"scene and control", "scene control lowpoly lowpoly-frames render-only sink"},
			{groupModel, "base"},
		},
		short: map[string]string{
			"base": "folder with the UMT5 encoder, Wan2.2 VAE and tokenizer (default: downloaded, 14 GB)",
		},
	})

	// audio and speech
	addHelp("tts", &cmdHelp{
		section: "audio and speech",
		summary: "text-to-speech into a WAV (Kokoro, Parler-TTS, IndicF5, ...)",
		desc:    "Text-to-speech into a WAV: Kokoro-82M English by default, other models with -repo\n(light help tts about). No text: an interactive session.",
		groups: []flagGroup{
			{"voice", "voices description style speed phonemes"},
			{"voice cloning", "ref ref-audio ref-text"},
			{"sampling", "best-of greedy"},
			{groupAdvanced, "v"},
		},
		short: map[string]string{
			"best-of":     "Caramel-2: draw 1 to 4 candidates and keep the one the scorer rates best (default 4)",
			"cfg":         "Breeze TTS 2: guidance of the -description instruction (0 or 1: none; the card suggests 4)",
			"description": "Parler-TTS: the voice, in words (Indic Parler-TTS also knows named speakers)",
			"lang":        "Kokoro: en-us or en-gb; auto picks en-gb for the b* voices",
			"ref-audio":   "IndicF5: a WAV of the voice to clone (up to 15 s; default: the model card's clip)",
			"stream":      "Caramel-2: write the audio as it is generated (-o - writes the WAV to stdout)",
			"style":       "indic-speak: a style or emotion; Caramel-2: the tone (normal, happy, serious, ...)",
			"voice":       "a voice from -voices, a .pt voice pack, or several averaged (af_bella,af_sky)",
		},
	})
	addHelp("music", &cmdHelp{
		section: "audio and speech",
		summary: "a song with vocals from a caption and lyrics (ACE Music)",
		groups: []flagGroup{
			{"song", "lyrics lyrics-file bpm key time-signature"},
			{"pipeline", "draft no-score whole lm"},
			{groupAdvanced, "v"},
		},
		short: map[string]string{
			"lm": "language model weights: bf16 (lm/) or fp8 (the release's lm-fp8/, about half the memory)",
		},
	})
	addHelp("transcribe", &cmdHelp{
		section: "audio and speech",
		summary: "speech-to-text of WAV files (Parakeet, Whisper, Qwen3-ASR, ...)",
		desc:    "Speech-to-text of WAV files (Parakeet, Canary-Qwen, IndicConformer, Whisper, IndicWhisper,\nQwen3-ASR, Cohere Transcribe 2, Kyutai STT; light help transcribe about).",
		groups:  []flagGroup{{"decoding", "decoder mode max-tokens timestamps align"}},
		short: map[string]string{
			"align":    "Cohere Transcribe 2: time the words of this text (forced alignment) instead of transcribing",
			"dtype":    "f32 weights (Cohere, Canary-Qwen, Qwen3-ASR; default 16-bit); Kyutai STT: f32 or q8",
			"language": "spoken language code (IndicConformer: required; Whisper / Qwen3-ASR: optional)",
			"model":    "speech-to-text repo or folder (light help transcribe about lists them)",
			"stream":   "Kyutai STT: print the text as it is decided, feeding the file 80 ms at a time",
		},
	})
	addHelp("separate", &cmdHelp{
		section: "audio and speech",
		summary: "split songs into stems (DeFormer, Stem Fission)",
		groups:  []flagGroup{{"separation", "stems variant overlap quality"}},
		short: map[string]string{
			"ckpt":  "DeFormer checkpoint of the release: deformer_paper(_adv).pt, deformer_s.pt or deformer_m.pt",
			"model": "facebook/DeFormer or facebook/stem-fission, a local copy, or a DeFormer checkpoint file",
		},
	})
	addHelp("isolate", &cmdHelp{
		section: "audio and speech",
		summary: "keep the voice of recordings, drop noise, music and room",
		groups:  []flagGroup{{"isolation", "policy rest"}},
	})
	addHelp("voice", &cmdHelp{
		section: "audio and speech",
		summary: "spoken chat: speech-to-text, a chat model, then speech",
		groups: []flagGroup{
			{"chat", "chat system temp max-tokens"},
			{"speech", "stt stt-device tts tts-device description record play"},
		},
		short: map[string]string{
			"description": "Parler-TTS voice description (default: a calm, clear female speaker)",
			"dtype":       "weights: f32, bf16, w16 (16-bit under F32 compute) or q8_0 (default: bf16 GPU, w16 CPU)",
			"record":      "command that records one turn into {out}, e.g. arecord, sox or ffmpeg (light help voice flags)",
		},
	})
	addHelp("glm4-voice", &cmdHelp{
		section: "audio and speech",
		summary: "end-to-end spoken chat with GLM-4-Voice",
		groups: []flagGroup{
			{"sampling", "temp top-p max-tokens"},
			{"pipeline", "lm decoder offline cuda-phase"},
		},
		short: map[string]string{
			"offline": "decode each reply in one pass once complete instead of streaming it",
		},
	})
	addHelp("duplex", &cmdHelp{
		section: "audio and speech",
		summary: "turn-taking decisions of a voice conversation (Duplex v0)",
		groups:  []flagGroup{{groupCommon, "own probs"}},
		short: map[string]string{
			"own":    "the agent's own output audio (WAV; default: the input's second channel, else silence)",
			"stream": "run frame by frame as a live session does (prints each non-WAIT frame as decided)",
		},
	})

	// tools
	addHelp("convert", &cmdHelp{
		section: "tools",
		summary: "cast a pipeline's weights to FP8 / NVFP4 / GGUF",
		desc:    "Cast a pipeline's transformer / text encoder to FP8 weights (half the 16-bit size), NVFP4 or a\nGGUF encoder, for light image -fp8 and light video.",
		groups:  []flagGroup{{"conversion", "component format scale gguf force delete-source"}, {"text encoder", "layers no-trim"}},
		short: map[string]string{
			"layers":        "text encoder: keep only its first N layers (default: the ones the pipeline reads, no LM head)",
			"component":     "what to convert: transformer, text-encoder, transformer-ref (MiniMax-H3) or all",
			"delete-source": "Hub repos: convert file by file, deleting each source file from the Hub cache once done",
			"format":        "fp8 (1 byte a weight) or nvfp4 (0.56 bytes a weight: MiniMax-H3 and Wan transformers)",
			"gguf":          "text-encoder only: write a GGUF encoder instead of FP8: q8_0, q5_0, q4_0 (or f32)",
			"list":          "list the converted weights in the converted folders and stop",
			"o":             "output folder for one component (default: the library's converted/ folder, which -fp8 searches)",
			"scale":         "per-tensor scales: on, off (a plain cast) or auto (plain for FLUX transformers)",
		},
	})
	addHelp("bench", &cmdHelp{
		section: "tools",
		summary: "measure load, memory, prefill and decode on each device",
		groups:  []flagGroup{{"benchmark", "preset depths tokens fixtures spec drafters"}},
		short: map[string]string{
			"preset": "basalt: Basalt's community preset (its decode fixtures, then prefill at -depths)",
			"spec":   "compare speculative with plain decoding: comma-separated run -spec settings (auto,1,2,3)",
		},
	})
	addHelp("perf", &cmdHelp{section: "tools", summary: "this host's measured performance table"})
	addHelp("commands", &cmdHelp{section: "tools", summary: "every command with its flags (JSON for Light Studio)"})
}
