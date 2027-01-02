package cli

import (
	"errors"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"github.com/sushvibez/light/convert"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/models"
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
	component := fs.String("component", "transformer", "what to convert: transformer, text-encoder (FLUX.2 / FLUX 3 / Z-Image / Qwen-Image 2.1 / Krea 2 / MiniMax-H3 / Ming-Image: their language models; of MiniMax-H3's only the 50 layers it reads, the embedding and the vision tower; of Ming-Image's not the vision tower), transformer-ref (MiniMax-H3's ref2va DiT) or all (transformer and text encoder)")
	format := fs.String("format", "fp8", "fp8 (1 byte a weight) or nvfp4 (4-bit codes and an 8-bit scale per 16 weights, 0.56 bytes a weight: the transformers of MiniMax-H3 and Wan; light video -nvfp4 uses the result)")
	out := fs.String("o", "", "output folder for one component (default: <model library>/converted/<org>--<name>-<component>-fp8, which -fp8 searches)")
	scale := fs.String("scale", "auto", "per-tensor scales (the largest weight maps to FP8's 448): on, off (a plain cast) or auto (plain for FLUX.1 / FLUX.2 transformers, as their community FP8 files are; scaled otherwise)")
	rev := fs.String("revision", "main", "Hub branch, tag or commit")
	force := fs.Bool("force", false, "replace the weights of an earlier conversion in the output folder")
	del := fs.Bool("delete-source", false, "Hub repos: fetch and convert the component's weight files one at a time and DELETE each from the Hub cache once converted, the ones that were already there included, so the disk needs the result plus one file. An interrupted conversion goes on where it stopped (run the same command again)")
	ggufQ := fs.String("gguf", "", "text-encoder only: write a quantized GGUF encoder instead of FP8: q8_0, q5_0, q4_0 (or f32); -o names the file (default <library>/converted/<org>--<name>-text-encoder-<q>.gguf); `light image -text-encoder <file>` loads it")
	layers := fs.Int("layers", 0, "text encoder: write only its first N decoder layers (default: the ones the pipeline reads, with no LM head: FLUX.2 klein 27, FLUX.2 dev 30, FLUX 3 32, Z-Image all but the last, MiniMax-H3 50; the others all); a deeper -text-layers is then an error")
	noTrim := fs.Bool("no-trim", false, "text encoder: write all its decoder layers (e.g. to use the folder as a chat model)")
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
	case "transformer_ref":
		comps = []string{convert.TransformerRef}
	case "all":
		comps = []string{convert.Transformer, convert.TextEncoder}
	default:
		return fmt.Errorf("-component %q: transformer, text-encoder, transformer-ref or all", *component)
	}
	if *out != "" && len(comps) > 1 {
		return errors.New("-o names one folder: convert one -component at a time")
	}
	if *ggufQ != "" {
		if len(comps) != 1 || comps[0] != convert.TextEncoder {
			return errors.New("-gguf converts the text encoder: pass -component text-encoder")
		}
		return convertEncoderGGUF(src, *rev, *ggufQ, *out)
	}
	fm := convert.FormatFP8
	switch strings.ToLower(*format) {
	case "", "fp8":
	case "nvfp4":
		fm = convert.FormatNVFP4
		if len(comps) > 1 || comps[0] == convert.TextEncoder {
			return errors.New("-format nvfp4 converts a transformer; convert the text encoder to FP8")
		}
	default:
		return fmt.Errorf("-format %q: fp8 or nvfp4", *format)
	}
	keep := *layers
	switch {
	case *noTrim && keep != 0:
		return errors.New("-layers or -no-trim, not both")
	case *noTrim:
		keep = -1
	case keep < 0:
		return fmt.Errorf("-layers %d: a count of decoder layers", keep)
	}
	if keep != 0 && !slices.Contains(comps, convert.TextEncoder) {
		return errors.New("-layers / -no-trim are for -component text-encoder or all")
	}
	cmd, pick := "image", "-fp8"
	for _, c := range comps {
		o := convert.Options{Source: src, Revision: *rev, Component: c, Out: *out, Scale: *scale, Format: fm, Force: *force, DeleteSource: *del}
		if c == convert.TextEncoder {
			o.Layers = keep
		}
		if o.Out == "" {
			o.Out = convert.DefaultOutFormat(src, c, fm)
			if c == convert.TextEncoder {
				o.Out = convert.DefaultOut(convert.TextEncoderRepo(src), c)
			}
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
		if res != nil && strings.HasPrefix(res.Pipeline, "MiniMaxH3") && !strings.HasPrefix(res.Pipeline, "MiniMaxH3Image") {
			cmd = "video"
		}
		fmt.Fprintln(os.Stderr)
		if err != nil {
			return err
		}
		kind, bits := "plain cast", "FP8"
		if res.Scaled {
			kind = "per-tensor scales"
		}
		if fm == convert.FormatNVFP4 {
			kind, bits, pick = "a scale per 16 weights", "NVFP4", "-nvfp4"
			if cmd != "video" || !strings.HasPrefix(res.Pipeline, "MiniMaxH3") { // -nvfp4 is MiniMax-H3 video's
				pick = "-transformer " + o.Out
			}
			if res.Pipeline == "" || strings.HasPrefix(res.Pipeline, "Wan") {
				cmd = "video"
			}
		}
		if res.Layers > 0 {
			label += fmt.Sprintf(" (its first %d layers)", res.Layers)
		}
		fmt.Printf("%s: %.2fB of %.2fB parameters in %s (%s), %s -> %s in %d file(s), relative RMS weight error %.3g, %s\n",
			label, float64(res.ParamsFP8)/1e9, float64(res.Params)/1e9, bits, kind, gb(res.InBytes), gb(res.OutBytes), len(res.Files), res.RelErr,
			time.Since(t0).Round(100*time.Millisecond))
	}
	fmt.Printf("use: light %s %s %s \"<prompt>\"\n", cmd, pick, src)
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
		bits := "fp8"
		if f.Format == convert.FormatNVFP4 {
			bits, kind = "nvfp4", ""
		}
		fmt.Printf("%-13s %8s  %s %-6s  %s\n              from %s\n", strings.ReplaceAll(f.Component, "_", " "), gb(f.Bytes), bits, kind, f.Path, src)
	}
	return nil
}

// convertEncoderGGUF writes a pipeline's text encoder as a quantized GGUF
// (models.WriteEncoderGGUF).
func convertEncoderGGUF(src, rev, q, out string) error {
	dt, ok := map[string]dtype.DType{"q8_0": dtype.Q8_0, "q5_0": dtype.Q5_0, "q4_0": dtype.Q4_0, "f32": dtype.F32}[strings.ToLower(q)]
	if !ok {
		return fmt.Errorf("-gguf %q: q8_0, q5_0, q4_0 or f32", q)
	}
	if out == "" {
		out = strings.TrimSuffix(convert.DefaultOut(src, convert.TextEncoder), "-fp8") + "-" + strings.ToLower(q) + ".gguf"
	}
	dir := src
	if st, err := os.Stat(src); err != nil || !st.IsDir() {
		files, err := hub.ListFiles(src, rev)
		if err != nil {
			return err
		}
		for _, f := range files {
			if !strings.HasPrefix(f.Name, "text_encoder/") || strings.HasSuffix(f.Name, ".bin") {
				continue
			}
			fmt.Fprintf(os.Stderr, "downloading %s\n", f.Name)
			p, err := hub.Download(src, rev, f.Name)
			if err != nil {
				return err
			}
			dir = filepath.Dir(p)
		}
	} else {
		dir = filepath.Join(src, "text_encoder")
	}
	if st, err := os.Stat(dir); err != nil || !st.IsDir() || dir == src {
		return fmt.Errorf("%s has no text_encoder folder (-gguf: not for Ming-Image, whose experts stay at FP8)", src)
	}
	if err := os.MkdirAll(filepath.Dir(out), 0o755); err != nil {
		return err
	}
	f, err := os.Create(out)
	if err != nil {
		return err
	}
	t0 := time.Now()
	err = models.WriteEncoderGGUF(dir, f, dt, func(done, total int) {
		fmt.Fprintf(os.Stderr, "\rquantizing %d / %d tensors", done, total)
	})
	fmt.Fprintln(os.Stderr)
	if cerr := f.Close(); err == nil {
		err = cerr
	}
	if err != nil {
		os.Remove(out)
		return err
	}
	st, _ := os.Stat(out)
	fmt.Printf("text encoder of %s -> %s (%s, %s) in %s\n", src, out, strings.ToUpper(q), gb(st.Size()), time.Since(t0).Round(100*time.Millisecond))
	fmt.Printf("use: light image -text-encoder %s %s \"<prompt>\"\n", out, src)
	return nil
}
