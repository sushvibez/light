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
//	light video Wan-AI/Wan2.1-T2V-1.3B-Diffusers "a fox in the snow"
//
// Models are named by catalog id (`light list`) or any unique part of one.
package main

import (
	"fmt"
	"os"
	"runtime/debug"
)

type command struct {
	name, args, help string
	run              func(args []string) error
}

var commands []command

func init() {
	commands = []command{
		{"jeveration", "[flags] <prompt>", "single-pass 512px text-to-image (CPU/WebGPU)", cmdJeveration},
		{"list", "[-json]", "list the models on disk", cmdList},
		{"pull", "<org/repo> [file.gguf ...]", "download a model from the Hugging Face Hub", cmdPull},
		{"run", "<model> [prompt]", "chat in the terminal, or answer one prompt (argument or stdin)", cmdRun},
		{"info", "<model>", "show a model's architecture and files", cmdInfo},
		{"rm", "<model>", "delete a model from disk", cmdRm},
		{"serve", "[-model <model>]", "serve models through an OpenAI-compatible HTTP API", cmdServe},
		{"bench", "<model>", "measure load / RAM / GPU memory / prefill / decode on each device", cmdBench},
		{"perf", "[model]", "this host's measured performance table", cmdPerf},
		{"image", "<org/repo> [prompt]", "generate or edit an image (FLUX.2 klein, Z-Image, FLUX.1) into a PNG; no prompt: an interactive session", cmdImage},
		{"video", "<org/repo> <prompt>", "text-to-video (Wan2.1 T2V) into an .mp4 / .avi / .gif", cmdVideo},
		{"idol", "<image>", "one image of an object to a 3D Gaussian splat .ply (speridlabs/idol)", cmdIdol},
		{"triposplat", "<image>", "one image of an object to a 3D Gaussian splat .ply / .splat (VAST-AI/TripoSplat)", cmdTripoSplat},
		{"trellis", "<image>", "one cut-out image of an object to a 3D Gaussian splat .ply (microsoft/TRELLIS-image-large)", cmdTrellis},
		{"energraft", "<prompt>", "continue a prompt with Energraft-EBT, an energy-based LM (gradient-refined next tokens)", cmdEnergraft},
		{"classify", "-labels a,b <model> <image>", "zero-shot image classification (CLIP, SigLIP)", cmdClassify},
		{"depth", "<image>", "monocular relative depth into a PNG (Depth-Anything V2)", cmdDepth},
		{"segment", "-point x,y | -box .. <image>", "promptable segmentation into a mask PNG + overlay (SAM)", cmdSegment},
	}
}

func usage() {
	fmt.Fprintln(os.Stderr, "usage: light                      interactive shell (/help inside)\n       light <command> [arguments]\n\ncommands:")
	for _, c := range commands {
		fmt.Fprintf(os.Stderr, "  %-6s %-30s %s\n", c.name, c.args, c.help)
	}
	fmt.Fprintln(os.Stderr, "\nRun `light <command> -h` for a command's flags.")
}

func main() {
	// Model weights are long-lived, pointer-free buffers on the Go heap; the
	// default GOGC=100 lets the heap grow to twice them before collecting
	// (a 2 GB model ran at ~4.5 GB). Marking them costs almost nothing, so
	// collect at 25 % growth instead ($GOGC still overrides).
	if os.Getenv("GOGC") == "" {
		debug.SetGCPercent(25)
	}
	if len(os.Args) == 1 {
		if st, err := os.Stdin.Stat(); err == nil && st.Mode()&os.ModeCharDevice != 0 {
			if err := cmdShell(); err != nil {
				fmt.Fprintln(os.Stderr, "light:", err)
				os.Exit(1)
			}
			return
		}
	}
	if len(os.Args) < 2 || os.Args[1] == "-h" || os.Args[1] == "--help" || os.Args[1] == "help" {
		usage()
		if len(os.Args) < 2 {
			os.Exit(2)
		}
		return
	}
	for _, c := range commands {
		if c.name == os.Args[1] {
			if err := c.run(os.Args[2:]); err != nil {
				fmt.Fprintln(os.Stderr, "light "+c.name+":", err)
				os.Exit(1)
			}
			return
		}
	}
	fmt.Fprintf(os.Stderr, "light: unknown command %q\n\n", os.Args[1])
	usage()
	os.Exit(2)
}
