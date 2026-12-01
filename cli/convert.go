package cli

import (
	"errors"
	"flag"
	"fmt"
	"os"
	"strings"
	"time"

	"light/convert"
)

// cmdConvert casts a pipeline's transformer and / or text encoder to
// weight-only FP8 folders, which `light image -fp8` (or -transformer /
// -text-encoder) then loads in place of the 16-bit ones.
//
//	light convert black-forest-labs/FLUX.2-klein-4B
//	light convert -component all Tongyi-MAI/Z-Image-Turbo
//	light convert -list
func cmdConvert(args []string) error {
	fs := flag.NewFlagSet("convert", flag.ContinueOnError)
	component := fs.String("component", "transformer", "what to convert: transformer, text-encoder (FLUX.2 / FLUX 3 / Z-Image: their Qwen3 / Mistral encoders) or all")
	out := fs.String("o", "", "output folder for one component (default: <model library>/converted/<org>--<name>-<component>-fp8, which -fp8 searches)")
	scale := fs.String("scale", "auto", "per-tensor scales (the largest weight maps to FP8's 448): on, off (a plain cast) or auto (plain for FLUX.1 / FLUX.2 transformers, as their community FP8 files are; scaled otherwise)")
	rev := fs.String("revision", "main", "Hub branch, tag or commit")
	force := fs.Bool("force", false, "replace the weights of an earlier conversion in the output folder")
	list := fs.Bool("list", false, "list the converted weights in the converted folders ($LIGHT_CONVERTED_DIRS, else the library's converted/ and checkpoints/ and ~/ck) and stop")
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, "usage: light convert [flags] <org/repo or folder>\n       light convert -list\n\nCasts a diffusers pipeline's transformer and / or text encoder to weight-only\nFP8 (float8_e4m3fn linear weights, the rest as stored): half the 16-bit size.\nOnly the component's files are downloaded. `light image -fp8 <repo> ...` uses\nthe result.\n\nflags:")
		fs.PrintDefaults()
	}
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	if *list {
		return listConverted()
	}
	if fs.NArg() != 1 {
		fs.Usage()
		return errors.New("need a pipeline repo or folder")
	}
	src := fs.Arg(0)
	var comps []string
	switch strings.ReplaceAll(*component, "-", "_") {
	case "transformer":
		comps = []string{convert.Transformer}
	case "text_encoder":
		comps = []string{convert.TextEncoder}
	case "all":
		comps = []string{convert.Transformer, convert.TextEncoder}
	default:
		return fmt.Errorf("-component %q: transformer, text-encoder or all", *component)
	}
	if *out != "" && len(comps) > 1 {
		return errors.New("-o names one folder: convert one -component at a time")
	}
	for _, c := range comps {
		o := convert.Options{Source: src, Revision: *rev, Component: c, Out: *out, Scale: *scale, Force: *force}
		if o.Out == "" {
			o.Out = convert.DefaultOut(src, c)
		}
		label := strings.ReplaceAll(c, "_", " ")
		fmt.Fprintf(os.Stderr, "%s of %s -> %s\n", label, src, o.Out)
		var lastDL time.Time
		o.Download = func(file string, done, total int64) {
			if now := time.Now(); done == total || now.Sub(lastDL) > 200*time.Millisecond {
				lastDL = now
				fmt.Fprintf(os.Stderr, "\rdownloading %s  %s / %s   ", file, gb(done), gb(total))
				if done == total {
					fmt.Fprintln(os.Stderr)
				}
			}
		}
		t0 := time.Now()
		var last time.Time
		o.Progress = func(done, total int64) {
			if now := time.Now(); done == total || now.Sub(last) > 200*time.Millisecond {
				last = now
				fmt.Fprintf(os.Stderr, "\rconverting  %3.0f%%  %s / %s   ", 100*float64(done)/float64(max(total, 1)), gb(done), gb(total))
			}
		}
		res, err := convert.FP8(o)
		fmt.Fprintln(os.Stderr)
		if err != nil {
			return err
		}
		kind := "plain cast"
		if res.Scaled {
			kind = "per-tensor scales"
		}
		fmt.Printf("%s: %.2fB of %.2fB parameters in FP8 (%s), %s -> %s in %d file(s), relative RMS weight error %.3g, %s\n",
			label, float64(res.ParamsFP8)/1e9, float64(res.Params)/1e9, kind, gb(res.InBytes), gb(res.OutBytes), len(res.Files), res.RelErr,
			time.Since(t0).Round(100*time.Millisecond))
	}
	fmt.Printf("use: light image -fp8 %s \"<prompt>\"\n", src)
	return nil
}

func listConverted() error {
	dirs := convert.Dirs()
	found := convert.Find(dirs)
	if len(found) == 0 {
		fmt.Printf("no converted weights in %s\n", strings.Join(dirs, ", "))
		return nil
	}
	for _, f := range found {
		kind := "plain"
		if f.Scaled {
			kind = "scaled"
		}
		src := f.Source
		if src == "" {
			src = "(source not recorded: matched to a pipeline by its config)"
		}
		fmt.Printf("%-13s %8s  fp8 %-6s  %s\n              from %s\n", strings.ReplaceAll(f.Component, "_", " "), gb(f.Bytes), kind, f.Path, src)
	}
	return nil
}
