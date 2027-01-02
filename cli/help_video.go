package cli

import "flag"

// The help of light video (cli/help.go): one flag set per pipeline, each a
// topic (light help video ltx2); light video -h lists them. The flags' full
// help stays in cli/video*.go.

func init() {
	addHelp("video", &cmdHelp{
		section:  "video",
		summary:  "text / image to video (Wan, LTX-2, MiniMax-H3, Helios, ...)",
		desc:     "Text (or image) to video into an .mp4 / .avi / .gif; some pipelines with sound.\nThe repo picks the pipeline, and the pipeline its flags.",
		usage:    "usage: light video [flags] <org/repo or folder> <prompt>\n       light video -batch clips.csv [flags] <org/repo or folder>   (LTX-2, MiniMax-H3)",
		overview: true,
		variants: []helpVariant{
			{"wan", "Wan2.1 / Wan2.2 (T2V, TI2V, A14B T2V and I2V) and FastWan", func() *flag.FlagSet {
				return captureFlags(func() error { return cmdVideo(nil) })
			}},
			{"ltx2", "LTX-2: video with sound", func() *flag.FlagSet { return newLTX2Flags().fs }},
			{"minimax-h3", "MiniMax-H3: video with a stereo soundtrack (licence: no EU/UK/KR/US)", func() *flag.FlagSet { return newMiniMaxH3Flags().fs }},
			{"kandinsky6", "Kandinsky 6.0: text or first frame to video, with sound", func() *flag.FlagSet { return newKandinsky6Flags().fs }},
			{"pan2", "PAN 2: text or first frame to video", func() *flag.FlagSet { return newPAN2Flags().fs }},
			{"vidu-s3", "Vidu S3 Editing Mini: edit a video; Avatar Mini: talking image", func() *flag.FlagSet { return newViduS3Flags().fs }},
			{"helios", "Helios: long videos, 33 frames at a time", func() *flag.FlagSet { return newHeliosFlags().fs }},
			{"hunyuanvideo-1.5", "HunyuanVideo 1.5: text or image to video", func() *flag.FlagSet { return newHV15Flags().fs }},
			{"skyreels-v2", "SkyReels-V2: long videos by diffusion forcing", func() *flag.FlagSet { return newSkyReelsFlags().fs }},
			{"cogvideox", "CogVideoX: text or first frame to video", func() *flag.FlagSet { return newCogVideoXFlags().fs }},
		},
		groups: []flagGroup{
			{groupCommon, "resolution no-audio"},
			{"inputs and references", "last-image keyframe image-crf ref ref-size audio video prompt-file input-noise skip-first-chunk"},
			{"guidance and schedule", "guidance2 shift euler-shift lightning schedule scheduler dynamic-cfg audio-guidance audio-stg " +
				"stg stg-blocks rescale modality distilled video-shift audio-shift motion-speed max-sequence-length addnoise fps-cond"},
			{"upscale and refine", "upscale upscaler upscale-hff upscale-steps upsampler temporal-upscale temporal-upsampler adain " +
				"dfr dfr-no-temporal sr sr-repo sr-steps save-pre-sr"},
			{"long video", "max-seconds min-seconds base-frames overlap causal-block ar-step latent-history"},
			{"VAE and decoding", "vae vae-decoder vae-tiling decoder-steps decoder-tiles tone-map no-tiling"},
			{"prompt rewrite", "rewrite rewrite-device rewrite-only"},
			{groupModel, "variant wan-vae wav2vec"},
			{groupSpeed, "attn8 ff-rows host-adaln separate-cfg"},
		},
		short: map[string]string{
			// Wan
			"wan/bf16":        "BF16 weights, BF16 tensor-core compute on CUDA, ~5x faster (default F32; A14B always BF16)",
			"wan/euler-shift": "flow-match Euler on Wan2.2-Lightning's schedule at this shift instead of UniPC",
			"wan/guidance":    "CFG scale (<= 1: none); A14B: the high-noise expert's (default 4 T2V, 3.5 I2V, else 5)",
			"wan/lightning":   "A14B: 4 steps without guidance with lightx2v's Wan2.2-Lightning LoRAs (downloaded, ~1.2 GB)",
			"wan/lora":        "a Wan LoRA (.safetensors) for the transformer (A14B: the high-noise expert)",
			"wan/shift":       "scheduler flow shift (default the pipeline's; the Wan repo: 12 T2V-A14B, 5 I2V-A14B)",
			"wan/steps":       "denoising steps (default the model's: 40 A14B, 3 FastWan, else 50)",
			"wan/stream":      "DiT blocks streamed per step: auto (CUDA, when they do not fit), off, or N kept resident",
			"wan/transformer": "folder replacing the pipeline's transformer/ (A14B: high-noise expert), e.g. an FP8 folder",
			"wan/vae":         "VAE convolution precision: f32, bf16 (2.2x faster on CUDA) or auto (bf16 on CUDA)",
			"native-fp":       "CUDA: FP8 / NVFP4 weights on the FP8 / FP4 tensor cores: faster, less exact",
			// LTX-2
			"ltx2/adain":              "with -upscale / -temporal-upscale: AdaIN of the upsampled latents to stage 1 (0: off)",
			"ltx2/batch":              "a JSON-lines file, one clip a line (prompt, o, image, seed, ...): many clips, one load",
			"ltx2/decoder-tiles":      "LTX-2.5: the diffusion decoder in overlapping tiles: on, or HxWxF/SHxSWxSF (less memory)",
			"ltx2/dfr":                "LTX-2.5's DFR recipe: keyframe slots, half size, 2x upsample, temporal refine (2x frames)",
			"ltx2/distilled":          "the distilled transformer's 8-step schedule without guidance (default for distilled repos)",
			"ltx2/encoder-device":     "Gemma text encoder + connectors device (27 GB BF16): auto (GPU with 40 GiB free), cpu, gpu",
			"ltx2/guidance":           "CFG scale (0: LTX-2's defaults, 3 with audio 7, STG, modality, rescale; <= 1: none)",
			"ltx2/image-crf":          "re-compress -image / -keyframe as one H.264 frame at this CRF first (-1: auto; 0: none)",
			"ltx2/keyframe":           "index:image-or-video[:strength], repeatable: the clip passes through it at that frame",
			"ltx2/motion-speed":       "motion speed against real time (0.2: 5x slow motion); audio and playback stay at -fps",
			"ltx2/o":                  "output .mp4 / .mkv / .mov with the soundtrack (ffmpeg), .avi or .gif; also <name>.wav",
			"ltx2/stream":             "DiT blocks streamed per step: auto (CUDA, when they do not fit), off, or N kept resident",
			"ltx2/temporal-upsampler": "with -temporal-upscale: temporal upsampler folder (default the pipeline's)",
			"ltx2/temporal-upscale":   "two stages in time: half the frames at half -fps, 2x temporal upsampler, 3-step refine",
			"ltx2/transformer":        "folder replacing the pipeline's transformer/ (a distilled or FP8 one)",
			"ltx2/upscale":            "two stages: half -width x -height, 2x latent upsampler, then a 3-step refine at full size",
			"ltx2/vae-decoder":        "LTX-2.5: decode with the VAE's convolutional decoder instead of the diffusion decoder",
			// MiniMax-H3
			"minimax-h3/attn8":          "CUDA, -bf16: 8-bit DiT self-attention, ~1.2x faster, slightly different clip: drafts, previews",
			"minimax-h3/batch":          "a CSV of clips, one a row, on one load (columns: light help video flags)",
			"minimax-h3/ff-rows":        "rows the DiT feed-forward runs at a time: less memory, same result (0: auto; -1: never)",
			"minimax-h3/fp8":            "use the converted FP8 text encoder and transformer (light convert -list)",
			"minimax-h3/frames":         "frames at 24 fps, rounded up to 17n + 5: 124 (5.2 s) to 345 (14.4 s, the default)",
			"minimax-h3/host-adaln":     "keep the AdaLN projections (~13B parameters) off the device, computed once on the CPU",
			"minimax-h3/lora":           "DiT LoRA <file or org/repo/file>[:strength]; repeatable; few-step ones set steps and schedule",
			"minimax-h3/nvfp4":          "use the NVFP4-converted transformer (about half the FP8 one) and the FP8 text encoder",
			"minimax-h3/o":              "output .mp4 / .mkv / .mov with the stereo soundtrack (ffmpeg); .avi / .gif get a .wav",
			"minimax-h3/ref":            "ref2va reference image (up to 9) or .wav (up to 3), in the model's order; repeatable",
			"minimax-h3/ref-size":       "short edge -ref images are resized to, a multiple of 32 (0: 768 AnyFlow, else 2048)",
			"minimax-h3/schedule":       "sigma schedule: uniform, simple or pi (default: the few-step -lora's, else uniform)",
			"minimax-h3/seconds":        "clip length in seconds, 5 to 15, in place of -frames",
			"minimax-h3/steps":          "sigma grid points, terminal 0 included (a few-step -lora sets its own unless given)",
			"minimax-h3/stream":         "stream the DiT blocks per step, keeping this many resident (-1: as many as fit on CUDA)",
			"minimax-h3/stream-encoder": "stream the conditioner's layers through the device, about two at a time",
			"minimax-h3/text-encoder":   "folder or org/repo/folder replacing text_encoder/ (an FP8 one stays at 8 bits)",
			"minimax-h3/transformer":    "folder or org/repo/folder replacing transformer/ (an FP8 one stays at 8 bits)",
			"minimax-h3/upscale":        "upscale the latents with Steppe-H3-Video before decoding: 2x, fps or 2x-fps",
			"minimax-h3/upscaler":       "Steppe-H3-Video file or org/repo/file: the 4-step model or the 30-step base",
			"minimax-h3/width":          "width in pixels, a multiple of 32 (default: 768 short edge, the keyframe's aspect or 16:9)",
			// Vidu S3
			"vidu-s3/audio": "Avatar Mini: the voice track -image speaks; the video is as long as it (or -duration)",
			// Helios
			"helios/input-noise":      "noise mixed into -image or -video (default 0.111 to 0.135; more: more motion)",
			"helios/skip-first-chunk": "remember the first frame of the second chunk instead of the input's (too still a start)",
			"helios/steps":            "denoising steps per 33 frames (default Base 50; Mid 20, Distilled 2 per stage; or a,b,c)",
			"helios/stream":           "DiT blocks streamed per step: auto (CUDA, when they do not fit), off, or N kept resident",
			"helios/transformer":      "folder or .safetensors replacing the pipeline's transformer/, e.g. an FP8 one",
			// HunyuanVideo 1.5
			"hunyuanvideo-1.5/rewrite": "expand the prompt with this chat model first, with the release's rewriter instructions",
			"hunyuanvideo-1.5/sr":      "super-resolution stage: auto, 720p, 1080p or off (33 GB of weights on first use)",
			"hunyuanvideo-1.5/variant": "with the name hunyuanvideo-1.5: 480p_t2v (default), 720p_t2v, 480p_i2v, ... distilled",
			// SkyReels-V2
			"skyreels-v2/ar-step":        "asynchronous diffusion forcing: steps each causal block lags the one before (0: none)",
			"skyreels-v2/frames":         "frames, 1 + 4k (97: 4 s at 24 fps); past -base-frames extended window by window",
			"skyreels-v2/latent-history": "extend as diffusers does (history latents as they are) instead of as Skywork's release",
			// CogVideoX
			"cogvideox/image":       "first frame for image to video with a CogVideoX I2V model (the 5B-I2V takes 720x480 only)",
			"cogvideox/vae-tiling":  "VAE decode in overlapping tiles: on, off, or auto (when the whole decode does not fit)",
			"cogvideox/bf16":        "on a GPU, keep T5 and the transformer 16-bit as stored, as diffusers runs them; false: F32",
			"cogvideox/frames":      "frames, 4k + 1 (default the model's: 49; 81 for CogVideoX 1.5)",
			"cogvideox/dynamic-cfg": "guidance ramped up over the steps (use_dynamic_cfg), as CogVideo's 5B demo runs it",
		},
		topics: []helpTopic{
			{name: "precision", summary: "FP8, NVFP4, BF16 and 8-bit attention across the pipelines", text: videoPrecisionHelp},
		},
	})
}

const videoPrecisionHelp = `Weights and compute, per pipeline (light help video <pipeline> for the flags):

  -bf16        16-bit weights; on CUDA BF16 tensor-core compute (Wan: ~5x faster; default F32; A14B always)
  -transformer a converted FP8 folder in place of transformer/ (Wan, LTX-2, MiniMax-H3, Helios)
  -fp8         MiniMax-H3: the converted FP8 text encoder and transformer (light convert -list)
  -nvfp4       MiniMax-H3: the NVFP4 transformer (light convert -format nvfp4), about half the FP8 one
  -native-fp   CUDA: FP8 / NVFP4 weights on the FP8 / FP4 tensor cores instead of widening to BF16
  -attn8       MiniMax-H3, CUDA with -bf16: the DiT's self-attention in 8 bits (SageAttention-style:
               INT8 q.k, FP8 P.V on RTX 40 / Hopper / Blackwell); about 1.2x faster attention on an
               RTX 50, the clip differs slightly (25.5 dB PSNR against BF16 attention): for drafts
  -vae         Wan: VAE convolutions in f32, bf16 or auto

light help video flags shows every flag of every pipeline in full.`
