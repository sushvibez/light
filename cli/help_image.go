package cli

// The help of light image (cli/help.go): its flag groups, one-line flag
// help and topic pages. The flags' full help stays in cli/image.go.

func init() {
	addHelp("image", &cmdHelp{
		section: "image",
		summary: "generate or edit an image (FLUX.2, Z-Image, Qwen-Image, SDXL, ...)",
		desc: "Generate or edit an image into a PNG (the pipelines: light help image models).\n" +
			"No prompt: an interactive session on one model load; -batch: a CSV of prompts.",
		groups: []flagGroup{
			{"editing and control", "garment pair-lora control controlnet control-scale ip-image ip-adapter ip-encoder ip-scale"},
			{"guidance and schedule", "true-cfg shift no-shift-terminal skip-layers text-layers min-area output-resolution no-t5"},
			{"prompt rewrite", "rewrite rewrite-device rewrite-keep"},
		},
		short: map[string]string{
			"batch":             "a CSV: one image a row, one model load; per-row image, mask, strength (light help image batch)",
			"control":           "ControlNet conditioning image, one per -controlnet (SD 1.5 / SDXL / FLUX.1; repeatable)",
			"controlnet":        "ControlNet repo (SD 1.5 / SDXL ControlNetModel, FLUX.1 FluxControlNetModel; repeatable)",
			"encoder-device":    "text encoder device (default: cpu with webgpu, else -device)",
			"fp8":               "use the pipeline's converted FP8 weights from light convert (light help image fp8)",
			"garment":           "FLUX.1 Fill with -pair-lora (OmniTry): the garment image; -image is the person",
			"guidance":          "guidance scale (default: the pipeline's; light help image guidance)",
			"height":            "image height in pixels (default: the pipeline's, or the first reference image's)",
			"width":             "image width in pixels (default: the pipeline's, or the first reference image's)",
			"host-cache":        "hold both models in host memory, upload each for its phase (light help image memory)",
			"image":             "reference image (editing) or init image (image-to-image); repeatable (light help image editing)",
			"ip-adapter":        "IP-Adapter weights: a .safetensors file or org/repo/path (default: the pipeline's usual one)",
			"ip-encoder":        "the IP-Adapter's CLIP vision encoder, a folder or org/repo/path (default: beside the adapter)",
			"keep-loaded":       "hold the text encoder and transformer together (default: in turn, half the peak memory)",
			"lora":              "transformer LoRA <file or org/repo[/file]>[:strength]; repeatable (light help image lora)",
			"mask":              "inpainting mask, white = repaint; needs -image (SD 1.5 / SDXL, FLUX.1 Fill)",
			"min-area":          "MiniMax-H3-Image: the fewest pixels generated (default 2048x2048); smaller sizes resize down",
			"mixed16":           "FLUX.1 / FLUX.2 / FLUX 3: BF16 tensor-core compute for the transformer (CUDA, 16-bit weights)",
			"native-fp":         "CUDA: FP8 / NVFP4 weights on the FP8 / FP4 tensor cores: faster, less exact",
			"negative":          "negative prompt (SD3 / SD3.5 / Krea 2 guidance; FLUX.1 / Qwen-Image 2.1 with -true-cfg)",
			"no-shift-terminal": "Qwen-Image 2.1 / Qwen-Image-Edit: drop the last-step stretch, as 4- and 8-step LoRAs need",
			"no-t5":             "SD3 / SD3.5: run without the T5-XXL text encoder (saves ~9.5 GB, less prompt adherence)",
			"output-resolution": "Qwen-Image 2.1: the side of the square area of the references and the size (default 1024)",
			"rewrite":           "expand each prompt with this chat model first, with the pipeline's rewriter instruction",
			"rewrite-keep":      "keep the -rewrite chat model loaded between prompts",
			"seed":              "noise seed (a session without -seed draws a new one for each image and prints it)",
			"shift":             "Qwen-Image-Edit: one time shift at every size (few-step Lightning LoRAs: 3)",
			"skip-layers":       "SD3.5: skip-layer guidance blocks (e.g. 7,8,9); MOSS-Image: its skipped blocks (none: off)",
			"stream":            "keep the transformer blocks on the host and upload each per step (light help image memory)",
			"stream-encoder":    "run the text encoder layer by layer beside the loaded transformer (light help image memory)",
			"text-encoder":      "load the text encoder from this folder, FP8 folder or .gguf (light help image fp8)",
			"text-layers":       "FLUX.2 / FLUX 3: the text encoder hidden-state layers to condition on, comma-separated",
			"transformer":       "load the transformer from this folder or .safetensors file (light help image fp8)",
			"true-cfg":          "true CFG scale: a second pass on -negative, twice the cost (FLUX.1, Qwen-Image)",
		},
		topics: []helpTopic{
			{name: "models", summary: "the pipelines, their licences and quirks", text: imageModelsHelp,
				flags: "width height steps"},
			{name: "editing", summary: "reference images, image-to-image, inpainting, ControlNet, IP-Adapter, try-on",
				text:  imageEditingHelp,
				flags: "image strength mask control controlnet control-scale ip-image ip-adapter ip-encoder ip-scale garment pair-lora"},
			{name: "guidance", summary: "guidance, true CFG, schedules and per-pipeline knobs",
				text:  "Guidance and the schedule differ by pipeline; each flag below says where it applies.",
				flags: "guidance negative true-cfg shift no-shift-terminal skip-layers text-layers min-area output-resolution no-t5 seed"},
			{name: "batch", summary: "the -batch CSV columns", text: imageBatchHelp, flags: "batch batch-sep"},
			{name: "memory", summary: "fitting a pipeline on the card: in turn, host cache, streaming",
				text:  imageMemoryHelp,
				flags: "keep-loaded host-cache stream stream-encoder device encoder-device f32"},
			{name: "fp8", summary: "FP8 / GGUF weights: -fp8, -transformer, -text-encoder, -native-fp",
				text:  imageFP8Help,
				flags: "fp8 transformer text-encoder native-fp mixed16 f32"},
			{name: "lora", summary: "LoRA adapters and prompt rewriting",
				text:  "LoRAs apply to the transformer as a side path, whatever its weight format; a session adds and\nremoves them with /lora and /nolora. -rewrite expands each prompt with a chat model first.",
				flags: "lora rewrite rewrite-device rewrite-keep"},
		},
	})
}

const imageModelsHelp = `Pipelines light image runs (the repo's model_index.json picks one):

  Flux2KleinPipeline       FLUX.2 klein: text-to-image and editing
  Flux2Pipeline            FLUX.2 [dev]: text-to-image and editing
  ZImagePipeline           Z-Image / Turbo
  FluxPipeline             FLUX.1
  FluxFillPipeline         FLUX.1 Fill: -image + -mask
  StableDiffusionPipeline  SD 1.5, and StableDiffusionXLPipeline (SDXL); DDIM, with their inpainting
                           checkpoints (-mask) and ControlNets (-controlnet / -control)
  QwenImage21Pipeline      Qwen-Image 2.1, RGBA; Qwen Research License, non-commercial
  FLUX 3 Image Klein       modular; give a full scene caption
  StableDiffusion3Pipeline SD3 Medium, SD3.5 Large / Large Turbo / Medium; Stability AI Community License
  Krea2Pipeline            Krea-2-Turbo, Krea-2-Raw; Krea 2 Community License
  MiniMaxH3ImagePipeline   MiniMax-H3-Image, 6 steps; its license excludes the EU, UK, South Korea and the US
  Ming-Image-0.2-Design    text to image, RGBA, 12 steps; the prompt may be the name of a text or JSON file
  GlmImagePipeline         zai-org/GLM-Image, MIT: text to image, and editing with any number of -image
                           files; put a text to draw in quotes; 50 steps; a 9B decoder, then a 7B
                           transformer, loaded in turn
  MOSSImagePipeline        OpenMOSS-Team/MOSS-Image-SFT and -Base, Apache 2.0: text to image, 50 steps at
                           1024x1024, guidance 3 against the empty prompt with block 22 skipped,
                           -skip-layers to change that, none for plain guidance; a seed gives the
                           release's noise
  Ideogram4Pipeline        ideogram-ai/ideogram-4-fp8, gated; Ideogram non-commercial licence; text to
                           image, 48 steps at 2048x2048 with two 9.3B transformers, so -stream on 16 GB cards
  PixelGen                 pixel space, no VAE, Apache 2.0: BiliSakura/PixelGen-diffusers/PixelGen-XL-16-256
                           takes an ImageNet class id or name as the prompt, 256 x 256;
                           .../PixelGen-XXL-16-512-t2i takes text, 512 x 512
  QwenImageEditPlusPipeline Qwen-Image-Edit-2509 / 2511, Apache 2.0: 1 to 3 -image files and an
                           instruction; QwenImageEditPipeline, the first Qwen-Image-Edit: one -image;
                           true CFG 4 by default; a 20B transformer, so -stream on cards under about 48 GB;
                           lightx2v/Qwen-Image-Edit-2511-Lightning's 4-step LoRA, about 10 times faster:
                           -lora lightx2v/Qwen-Image-Edit-2511-Lightning/Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors
                           -steps 4 -true-cfg 1 -shift 3 -no-shift-terminal`

const imageEditingHelp = `-image + -strength is image-to-image (SDEdit) everywhere but FLUX.2 / FLUX 3 / Qwen-Image 2.1 /
MiniMax-H3-Image / GLM-Image, where -image alone is a reference image; -image + -mask inpaints.`

const imageBatchHelp = `light image -batch prompts.csv [flags] <org/repo> makes an image for every row of the CSV file
with one model load (give the repo only, no prompt). Columns o, seed, width, height, steps, guidance,
image, mask and strength set those for the row (so each shot can have its own reference or init
images); every other column is a part of the prompt. The flags' help below has the details.`

const imageMemoryHelp = `By default the text encoder and the transformer load in turn (half the peak memory of holding
both). -keep-loaded holds both; -host-cache keeps both in host memory and uploads each for its phase;
-stream-encoder keeps the transformer on the card and streams the encoder layer by layer; -stream
streams the transformer blocks per step. An interactive session picks -host-cache or -stream-encoder
by itself when both models do not fit the device.`

const imageFP8Help = `light convert <repo> writes a pipeline's FP8 transformer and text encoder once (half the 16-bit
size); -fp8 then finds them in the converted folders (light convert -list). -transformer and
-text-encoder take a folder (or file) directly and win over -fp8. FP8 weights are widened inside each
matmul unless -native-fp runs them on the FP8 tensor cores.`
