package cli

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"os/signal"
	"time"

	"github.com/sushvibez/light/diffusion"
	"github.com/sushvibez/light/engine"
)

func cmdJeveration(args []string) error {
	fs := flag.NewFlagSet("jeveration", flag.ContinueOnError)
	weights := fs.String("weights", "", "override generator folder (default: pinned Hugging Face cache snapshot)")
	backbone := fs.String("backbone", "", "override Qwen3.5-4B folder (default: pinned cache snapshot)")
	tok := fs.String("tatitok", "", "override TA-TiTok folder (default: pinned cache snapshot)")
	clip := fs.String("clip", "", "override OpenCLIP weights folder (default: pinned cache snapshot)")
	clipTok := fs.String("clip-tokenizer", "", "override CLIP vocab/merges folder (default: pinned OpenAI cache snapshot)")
	dev := fs.String("device", "cpu", "cpu (AVX2/FMA) or webgpu")
	out := fs.String("o", "jeveration.png", "output PNG")
	seed := fs.Uint64("seed", 0, "reproducible Go random seed (not torch-compatible)")
	f32 := fs.Bool("f32", false, "F32 weight storage instead of 16-bit (BF16 backbone, F16 decoder / CLIP)")
	convert := fs.Bool("convert", false, "only write the converted snapshot (aligned 16-bit safetensors, ~4.8 GB under ~/.cache/light/jeveration or $LIGHT_JEVERATION_CACHE; otherwise written on first use) and print its folder")
	noConvert := fs.Bool("no-convert", false, "read the released checkpoints instead of the converted snapshot")
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	if *convert {
		dir, err := diffusion.ConvertJeveration(context.Background(), diffusion.JeverationOptions{Weights: *weights, Tokenizer: *tok, CLIP: *clip, CLIPTokenizer: *clipTok, Backbone: *backbone})
		if err != nil {
			return err
		}
		return json.NewEncoder(os.Stdout).Encode(map[string]any{"converted": dir})
	}
	if fs.NArg() != 1 {
		return fmt.Errorf("usage: light jeveration [flags] PROMPT (model folders default to the Hugging Face cache)")
	}
	d, err := engine.PickDevice(*dev)
	if err != nil {
		return err
	}
	// Ctrl-C cancels between phases (load, decision, decode).
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	started := time.Now()
	res, err := diffusion.GenerateJeveration(ctx, diffusion.JeverationOptions{Weights: *weights, Backbone: *backbone, Tokenizer: *tok, CLIP: *clip, CLIPTokenizer: *clipTok, Device: d, Storage16: !*f32, NoConvert: *noConvert, Progress: func(s string) {
		fmt.Fprintf(os.Stderr, "jeveration: %s (%.1f s, RSS %.0f MiB)\n", s, time.Since(started).Seconds(), float64(processRSS())/(1<<20))
	}}, fs.Arg(0), *seed)
	if err != nil {
		return err
	}
	tm := res.Timings
	if err = res.Image.SavePNG(*out); err != nil {
		return err
	}
	return json.NewEncoder(os.Stdout).Encode(map[string]any{"output": *out, "device": d.String(), "convert_s": tm.Convert.Seconds(), "generator_load_s": tm.GeneratorLoad.Seconds(), "decision_s": tm.Decision.Seconds(), "decoder_load_s": tm.DecoderLoad.Seconds(), "decode_s": tm.Decode.Seconds()})
}
