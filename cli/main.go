// light is the command-line front end to the Light engine: chat with a
// model in the terminal, manage the models on disk, and serve them through
// an OpenAI-compatible API.
//
//	light                              interactive shell: chat, /model, /pull, /help …
//	light list                         models on disk (HF cache + GGUF dir)
//	light pull Qwen/Qwen2.5-0.5B-Instruct
//	light pull unsloth/Qwen3-4B-GGUF Qwen3-4B-Q4_K_M.gguf
//	light run qwen2.5-0.5b             interactive chat
//	light run qwen2.5-0.5b "Why is the sky blue?"
//	echo "Summarise: ..." | light run qwen2.5-0.5b
//	light info qwen2.5-0.5b
//	light rm qwen2.5-0.5b
//	light serve -model qwen2.5-0.5b    OpenAI-compatible API on :8129
//	light embed -model Qwen/Qwen3-Embedding-0.6B "a sentence" "another"
//	light video Wan-AI/Wan2.1-T2V-1.3B-Diffusers "a fox in the snow"
//	light tts -voice af_heart -o hello.wav "Hello from Light."
//
// Models are named by catalog id (`light list`) or any unique part of one.
//
// The command lives in this package so other front ends can reuse it:
// cmd/light is a three-line main over Main, and Light Studio renders its
// forms from Describe and runs a command by calling Main in a child of
// itself.
package cli

import (
	"fmt"
	"os"
	"runtime/debug"
)

type command struct {
	name, args, help string
	run              func(args []string) error
	pos              []Positional // the arguments after the flags, for Describe
}

var commands []command

func init() {
	commands = []command{
		{"jeveration", "[flags] <prompt>", "single-pass 512px text-to-image (CPU/WebGPU)", cmdJeveration, []Positional{{Name: "prompt", Kind: "prompt"}}},
		{"list", "[-json]", "list the models on disk", cmdList, nil},
		{"pull", "<org/repo> [file.gguf ...]", "download a model from the Hugging Face Hub", cmdPull, []Positional{{Name: "repo", Kind: "repo", Help: "org/repo on the Hugging Face Hub"}, {Name: "files", Kind: "text", Optional: true, Variadic: true, Help: "GGUF files to fetch from a GGUF repo"}}},
		{"run", "<model> [prompt]", "chat in the terminal, or answer one prompt (argument or stdin)", cmdRun, []Positional{{Name: "model", Kind: "model"}, {Name: "prompt", Kind: "prompt", Optional: true}}},
		{"info", "<model>", "show a model's architecture and files", cmdInfo, []Positional{{Name: "model", Kind: "model"}}},
		{"rm", "<model>", "delete a model from disk", cmdRm, []Positional{{Name: "model", Kind: "model"}}},
		{"embed", "-model <repo> <text> [text ...]", "sentence embeddings (Qwen3-Embedding, ModernBERT, RoBERTa, BERT, Nemotron 3.5 Embed, EmbeddingGemma 2): vectors, JSON or a similarity matrix", cmdEmbed, []Positional{{Name: "texts", Kind: "text", Optional: true, Variadic: true, Help: "texts to embed; none: one per line from stdin"}}},
		{"serve", "[-model <model>]", "serve models through an OpenAI-compatible HTTP API", cmdServe, nil},
		{"bench", "<model>", "measure load / RAM / GPU memory / prefill / decode on each device", cmdBench, []Positional{{Name: "model", Kind: "model"}}},
		{"perf", "[model]", "this host's measured performance table", cmdPerf, []Positional{{Name: "model", Kind: "model", Optional: true}}},
		{"image", "<org/repo> [prompt]", "generate or edit an image (FLUX.2 klein, Z-Image, FLUX.1) into a PNG; no prompt: an interactive session", cmdImage, []Positional{{Name: "repo", Kind: "repo", Help: "pipeline repo or folder"}, {Name: "prompt", Kind: "prompt", Optional: true, Help: "without one the command opens an interactive session"}}},
		{"restyle", "-model <repo> -lora f=w .. <in.png> [out.png]", "restyle game frames with few-step image-to-image (SDXL-Turbo, SD-Turbo, LCM-LoRA), live style LoRAs and a depth ControlNet; -bench N times 512 x 512 frames; -model streamdiffusionv2 restyles a video (in, out video) chunk by chunk", cmdRestyle, []Positional{{Name: "in", Kind: "image"}, {Name: "out", Kind: "text", Optional: true, Help: "output PNG (default: <in>_restyled.png)"}}},
		{"convert", "<org/repo or folder>", "cast a pipeline's transformer / text encoder to FP8 weights (half the 16-bit size) for `light image -fp8`", cmdConvert, []Positional{{Name: "source", Kind: "repo", Optional: true, Help: "pipeline repo or folder (not needed with -list)"}}},
		{"video", "<org/repo> <prompt>", "text(/image)-to-video (Wan2.1 / 2.2, Helios for long clips, LTX-2 and MiniMax-H3 with sound) into an .mp4 / .avi / .gif", cmdVideo, []Positional{{Name: "repo", Kind: "repo", Help: "WanPipeline, Helios, LTX2Pipeline or MiniMax-H3 repo or folder (its flags: the matching variant)"}, {Name: "prompt", Kind: "prompt"}}},
		{"tts", "[flags] [text]", "text-to-speech (Kokoro-82M English, 24 kHz; Indic Parler-TTS with -repo, 21 languages, 44.1 kHz) into a WAV; no text: an interactive session", cmdTTS, []Positional{{Name: "text", Kind: "prompt", Optional: true, Help: "without it (and with a terminal) the command opens an interactive session"}}},
		{"music", "[flags] <caption>", "a song with vocals from a caption and lyrics (ACE Music V1 Flash: plan, score, music tokens, DiT, 48 kHz stereo WAV)", cmdMusic, []Positional{{Name: "caption", Kind: "prompt", Help: "the style, e.g. \"upbeat synth-pop, female vocals\""}}},
		{"world", "[-scene castle|ancient-egypt|racing] <actions.txt | -control lowpoly.mp4> [out.mp4]", "Matrix-Game 4.0: re-render a low-poly game as realistic video, from the engine's recording or an action script played in a toy low-poly courtyard", cmdWorld, []Positional{{Name: "actions", Kind: "text", Help: "action script (keys and frames a line)"}, {Name: "out", Kind: "text", Optional: true, Help: "output video (default world.mp4)"}}},
		{"separate", "[-model facebook/DeFormer | facebook/stem-fission] [-o folder] <song.wav> [...]", "split songs into stems as float WAVs: 12 instruments with DeFormer (drums, bass, vocals, piano, guitars, wind, keys, strings, ...), vocals / drums / bass / other or vocals / reverb with Stem Fission", cmdSeparate, []Positional{{Name: "songs", Kind: "text", Variadic: true, Help: "WAV files"}}},
		{"isolate", "[-model inworld/voice-isolator-v1.5] [-policy foreground|both] [-rest] [-o folder] <clip.wav> [...]", "keep the voice of recordings, drop noise, music and room (Inworld voice isolator, 48 kHz) as float WAVs", cmdIsolate, []Positional{{Name: "clips", Kind: "text", Variadic: true, Help: "WAV files"}}},
		{"transcribe", "[-model repo] <file.wav> [...]", "speech-to-text of WAV files (Parakeet TDT 0.6B v3: English + 25 European languages; Canary-Qwen 2.5B; IndicConformer: 22 Indian languages; Whisper and IndicWhisper; Qwen3-ASR; Cohere Transcribe 2: 14 languages, word times)", cmdTranscribe, []Positional{{Name: "files", Kind: "text", Variadic: true, Help: "WAV files"}}},
		{"voice", "-chat <model> [turn ...]", "spoken chat: WAV or typed turns → speech-to-text → chat model → speech, sentence by sentence", cmdVoice, []Positional{{Name: "turns", Kind: "text", Optional: true, Variadic: true, Help: "WAV files or text, one per turn; none: read turns from stdin"}}},
		{"idol", "<image>", "one image of an object to a 3D Gaussian splat .ply (speridlabs/idol)", cmdIdol, []Positional{{Name: "image", Kind: "image"}}},
		{"triposplat", "<image>", "one image of an object to a 3D Gaussian splat .ply / .splat (VAST-AI/TripoSplat)", cmdTripoSplat, []Positional{{Name: "image", Kind: "image"}}},
		{"trellis", "<image>", "one cut-out image of an object to a 3D Gaussian splat .ply (microsoft/TRELLIS-image-large)", cmdTrellis, []Positional{{Name: "image", Kind: "image"}}},
		{"flito", "<image>", "one image of an object to 3D Gaussians with Apple's FLiTo (apple/FLiTo, research licence)", cmdFLiTo, []Positional{{Name: "image", Kind: "image"}}},
		{"trellis2", "<image>", "one image of an object to a mesh with per-vertex PBR colours, .glb / .obj / .ply (microsoft/TRELLIS.2-4B)", cmdTrellis2, []Positional{{Name: "image", Kind: "image"}}},
		{"pixal3d", "<image>", "one image of an object to a mesh with per-vertex PBR colours, .glb / .obj / .ply (TencentARC/Pixal3D, pixel-aligned TRELLIS.2)", cmdPixal3D, []Positional{{Name: "image", Kind: "image"}}},
		{"direct3d", "-coarse <mesh.obj> <image>", "refine an aligned coarse mesh into a detailed .glb / .obj / .ply from a reference image (wushuang98/Direct3D-V3-1.1, latent-free SDF diffusion)", cmdDirect3D, []Positional{{Name: "image", Kind: "image", Help: "a normal map or white clay render of the object (the release's advice), aligned with -coarse"}}},
		{"anigen", "<image>", "one image of a character or object to a rigged mesh: a GLB with a skeleton and skin weights (VAST-AI/AniGen)", cmdAniGen, []Positional{{Name: "image", Kind: "image"}}},
		{"glm4-voice", "[-text <question>] [question.wav | question] ...", "end-to-end spoken chat with GLM-4-Voice: speech (or text) in, text and a spoken WAV out, streamed; one turn per argument", cmdGLM4Voice, []Positional{{Name: "question", Kind: "text", Optional: true, Variadic: true, Help: "a WAV file with a spoken question, or a typed one; one turn each"}}},
		{"duplex", "[-own agent.wav] [-stream] <caller.wav | dialogue.wav>", "turn-taking decisions of a voice conversation with RightNow Duplex v0: per 80 ms frame WAIT, START, STOP or BACKCHANNEL from the caller's audio and the agent's own", cmdDuplex, []Positional{{Name: "audio", Kind: "text", Help: "the caller's WAV, or a two-channel WAV (caller, agent)"}}},
		{"nedo", "-weights <nedo.pt> <cloth.obj | sheet>", "simulate cloth falling and draping with NeDO, a learned solver (frames as OBJ / PLY / GLB)", cmdNeDO, []Positional{{Name: "mesh", Kind: "text", Help: "a cloth .obj (y up), or sheet for a built-in 1 m sheet"}}},
		{"motion", "-weights <dir> <clip.bvh | clip.csv>", "fill a gap in a motion clip with MotionBricks in-betweening: SOMA human BVH or Unitree G1 CSV in and out (nvidia/motionbricks)", cmdMotion, []Positional{{Name: "clip", Kind: "text", Help: "a SOMA .bvh or a G1 robot .csv; frames from -from and -to"}}},
		{"meshfm", "-weights <pth> <mesh>", "per-point 1536-dim shape features of a mesh or point cloud into an .npy (threedle/MeshFM)", cmdMeshFM, []Positional{{Name: "mesh", Kind: "text", Help: "an .obj, .ply or .xyz file"}}},
		{"dimoo", "[flags] <prompt>", "text to image, image editing, in- and outpainting, and questions about an image with Lumina-DiMOO, one masked-diffusion model over text and image tokens", cmdDiMOO, []Positional{{Name: "prompt", Kind: "prompt"}}},
		{"energraft", "<prompt>", "continue a prompt with Energraft-EBT, an energy-based LM (gradient-refined next tokens)", cmdEnergraft, []Positional{{Name: "prompt", Kind: "prompt"}}},
		{"classify", "-labels a,b <model> <image> | -model resnet50 -weights f.pth <image> | -model r3d_18 -weights f.pth <video>", "zero-shot (CLIP, SigLIP) or ImageNet (torchvision) image classification; Kinetics-400 video classification (torchvision)", cmdClassify, []Positional{{Name: "model", Kind: "repo", Optional: true, Help: "CLIP or SigLIP repo or folder (not with -model)"}, {Name: "image", Kind: "image", Help: "image (a video file with a video -model)"}}},
		{"tryon", "<person> <garment> [bottom]", "virtual try-on: the person redrawn wearing the garment (FLUX.2 klein 4B + a try-on LoRA; clothes parsed with SegFormer)", cmdTryOn, []Positional{{Name: "person", Kind: "image"}, {Name: "garment", Kind: "image"}, {Name: "bottom", Kind: "image", Optional: true}}},
		{"matte", "<image> [image ...]", "cut the main object out of images into transparent PNGs, or onto a plain background (BiRefNet)", cmdMatte, []Positional{{Name: "image", Kind: "image", Variadic: true}}},
		{"upscale", "-model fsrcnn-x2 <in> <out> | -bench N", "per-frame super-resolution (FSRCNN, ESPCN, Real-ESRGAN compact) into a PNG, temporal (TecoGAN, FRVSR) over a folder of frames, or ms per 1080p frame with -bench", cmdUpscale, []Positional{{Name: "in", Kind: "image", Optional: true}, {Name: "out", Kind: "text", Optional: true, Help: "output PNG"}}},
		{"stylize", "-model adain -style s.png <in> <out> | -model cin -styles a,b -mix 0.3", "style transfer: AdaIN with any style image, or one conditional-instance-norm network with N blendable styles; -bench for ms per 1080p frame", cmdStylize, []Positional{{Name: "in", Kind: "image", Optional: true}, {Name: "out", Kind: "text", Optional: true, Help: "output PNG"}}},
		{"depth", "<image>", "monocular relative depth into a PNG (Depth-Anything V2)", cmdDepth, []Positional{{Name: "image", Kind: "image"}}},
		{"loopmap", "<image> <image> [image ...]", "structure from motion: cameras (JSON) and a coloured point cloud (.ply) from views of one scene (LoopMap)", cmdLoopMap, []Positional{{Name: "image", Kind: "image", Variadic: true}}},
		{"vision", "-task caption|od|ocr|ground .. <image>", "captions, object boxes (JSON), OCR, phrase grounding and region tasks on an image (Florence-2); scene, objects, masks, text and forms as JSON (-model mirage); captions, answers, boxes and points (Moondream 2)", cmdVision, []Positional{{Name: "image", Kind: "image"}}},
		{"ground", "<model> <image>", "detection, grounding, pointing, counting and OCR boxes, and alpha mattes per instance, as JSON (WeVisOne-VL, LocateAnything)", cmdGround, []Positional{{Name: "model", Kind: "model", Help: "tencent/WeVisOne-VL-2B or -4B, pulled, nvidia/LocateAnything-3B, or a folder"}, {Name: "image", Kind: "image"}}},
		{"translate", "[-model repo] [-beams N] [text ...]", "translate text with a Marian model (Helsinki-NLP/opus-mt-*, beam search as transformers): sentences as arguments or stdin lines", cmdTranslate, []Positional{{Name: "texts", Kind: "text", Optional: true, Variadic: true, Help: "sentences to translate; none: one per line from stdin"}}},
		{"forecast", "-horizon N [-quantiles] [-json] [file]", "forecast time series from CSV / JSON (stdin or a file) with TimesFM 2.5 / 2.0: point and quantile forecasts", cmdForecast, []Positional{{Name: "file", Kind: "text", Optional: true, Help: "a CSV or JSON file of series (default: stdin)"}}},
		{"segment", "-point x,y | -box .. <image> | -model deeplabv3_resnet50 -weights f.pth <image>", "promptable segmentation into a mask PNG + overlay (SAM), or semantic classes (torchvision FCN, DeepLab v3, LRASPP)", cmdSegment, []Positional{{Name: "image", Kind: "image"}}},
		{"detect", "-model maskrcnn_resnet50_fpn -weights f.pth <image>", "COCO object detection as JSON (+ mask PNGs, keypoints): torchvision Faster / Mask / Keypoint R-CNN, RetinaNet, FCOS, SSD, SSDlite", cmdDetect, []Positional{{Name: "image", Kind: "image"}}},
		{"flow", "-model raft_large -weights f.pth <frame1> <frame2>", "optical flow between two frames as a colour PNG (+ .npy / .flo): torchvision RAFT large / small", cmdFlow, []Positional{{Name: "frame1", Kind: "image"}, {Name: "frame2", Kind: "image"}}},
		{"commands", "[-json]", "every command with its flags (JSON: what Light Studio builds its forms from)", cmdCommands, nil},
	}
}

func usage() {
	fmt.Fprintln(os.Stderr, "usage: light                      interactive shell (/help inside)\n       light <command> [arguments]\n\ncommands:")
	for _, c := range commands {
		fmt.Fprintf(os.Stderr, "  %-6s %-30s %s\n", c.name, c.args, c.help)
	}
	fmt.Fprintln(os.Stderr, "\nRun `light <command> -h` for a command's flags.")
}

// Main runs the command line args (without the program name) and returns
// the process exit code.
func Main(args []string) int {
	// Model weights are long-lived, pointer-free buffers on the Go heap; the
	// default GOGC=100 lets the heap grow to twice them before collecting
	// (a 2 GB model ran at ~4.5 GB). Marking them costs almost nothing, so
	// collect at 25 % growth instead ($GOGC still overrides).
	if os.Getenv("GOGC") == "" {
		debug.SetGCPercent(25)
	}
	installDownloadProgress()
	if len(args) == 0 {
		if st, err := os.Stdin.Stat(); err == nil && st.Mode()&os.ModeCharDevice != 0 {
			if err := cmdShell(); err != nil {
				fmt.Fprintln(os.Stderr, "light:", err)
				return 1
			}
			return 0
		}
	}
	if len(args) < 1 || args[0] == "-h" || args[0] == "--help" || args[0] == "help" {
		usage()
		if len(args) < 1 {
			return 2
		}
		return 0
	}
	for _, c := range commands {
		if c.name == args[0] {
			if err := c.run(expandHomeArgs(args[1:])); err != nil {
				fmt.Fprintln(os.Stderr, "light "+c.name+":", err)
				return 1
			}
			return 0
		}
	}
	fmt.Fprintf(os.Stderr, "light: unknown command %q\n\n", args[0])
	usage()
	return 2
}
