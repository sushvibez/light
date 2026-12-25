package cli

import (
	"errors"
	"flag"
	"fmt"
	"os"
	"strings"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/diffusion"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/engine"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/nn"
)

// cmdDiMOO runs Lumina-DiMOO (Alpha-VLLM/Lumina-DiMOO, Apache 2.0), one
// masked-diffusion model for text to image, image editing, in- and
// outpainting, and questions about an image, as the release's inference
// scripts do.
func cmdDiMOO(args []string) error {
	fs := flag.NewFlagSet("dimoo", flag.ContinueOnError)
	dev := fs.String("device", "", "cpu, webgpu or gpu (default: CUDA when present, else cpu)")
	repo := fs.String("model", "Alpha-VLLM/Lumina-DiMOO", "the release: a Hub repo or a folder")
	out := fs.String("o", "dimoo.png", "output PNG")
	img := fs.String("image", "", "an input image: edited by the prompt, painted with -paint, or asked about with -ask")
	ask := fs.Bool("ask", false, "answer the prompt as a question about -image (text out) instead of making an image")
	paint := fs.String("paint", "", "with -image: inpaint (redraw a centred rectangle of -mask-h x -mask-w of the image's sides) or outpaint (redraw all but it)")
	maskH := fs.Float64("mask-h", 1, "-paint: the rectangle's height as a fraction of the image's")
	maskW := fs.Float64("mask-w", 0.2, "-paint: the rectangle's width as a fraction of the image's")
	editType := fs.String("edit-type", "edit", "with -image: the release's task (edit, canny_pred, depth_pred, hed_pred, openpose_pred, canny_control, depth_control, subject_driven, multi_view_<view>); its system prompt")
	width := fs.Int("width", 1024, "text to image: width in pixels (a multiple of 16)")
	height := fs.Int("height", 1024, "text to image: height in pixels (a multiple of 16)")
	steps := fs.Int("steps", 64, "image: denoising steps; -ask: steps over the answer")
	cfg := fs.Float64("cfg", -1, "text guidance (default: 4 for text to image and painting, 2.5 for editing, 0 for -ask)")
	cfgImg := fs.Float64("cfg-image", 4, "editing: image guidance")
	temp := fs.Float64("temperature", 1, "image: sampling temperature (0: greedy); -ask is greedy")
	seed := fs.Uint("seed", 0, "noise seed (PyTorch's CPU generator after torch.manual_seed, so the release on the CPU makes the same image); 0 draws one")
	genLen := fs.Int("max-tokens", 256, "-ask: answer canvas length (a multiple of -block)")
	block := fs.Int("block", 64, "-ask: semi-autoregressive block length")
	f32 := fs.Bool("f32", false, "keep F32 weights (default: 16-bit weight storage, F32 compute)")
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, "usage: light dimoo [flags] <prompt>\n\nLumina-DiMOO, a discrete diffusion model over text and image tokens (8B LLaDA + a VQ image tokenizer):\n  light dimoo \"a red fox in the snow\"                  text to image\n  light dimoo -image in.png \"make the sky purple\"     edit an image\n  light dimoo -image in.png -paint inpainting \"a cat\" redraw a centred band\n  light dimoo -image in.png -ask \"what is shown?\"      a text answer\n\nflags:")
		fs.PrintDefaults()
	}
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	if fs.NArg() < 1 {
		fs.Usage()
		return errors.New("want a prompt")
	}
	prompt := strings.Join(fs.Args(), " ")
	if (*ask || *paint != "") && *img == "" {
		return errors.New("-ask and -paint need -image")
	}
	if *paint != "" && *paint != "inpainting" && *paint != "outpainting" {
		return fmt.Errorf("-paint %q: inpainting or outpainting", *paint)
	}
	d, err := engine.PickDevice(*dev)
	if err != nil {
		return err
	}
	t0 := time.Now()
	tk, err := models.LoadDiMOOTokenizer(*repo)
	if err != nil {
		return err
	}
	vq, err := models.LoadDiMOOVQ(*repo, d)
	if err != nil {
		return err
	}
	var lm *models.Llama
	load := func() error {
		var err error
		lm, err = models.LoadLLaDA(*repo, d, dtype.F32)
		return err
	}
	if *f32 {
		err = nn.WithDefaultWeightStorage(load)
	} else if err = nn.WithWeightStorage16(dtype.BF16, load); err == nil {
		_, err = models.StoreWeights16(lm, dtype.BF16)
	}
	if err != nil {
		return err
	}
	tok := models.DiMOOReleaseTokens()
	m, err := models.NewDiMOOModel(lm, tok)
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "loaded %s in %.1f s on %v\n", *repo, time.Since(t0).Seconds(), d)
	t1 := time.Now()

	if *ask {
		in, err := engine.LoadImage(*img)
		if err != nil {
			return err
		}
		rgb, w, h := models.DiMOOCrop(in, 1024)
		image, gh, gw, err := vq.EncodeImage(rgbImage(rgb, w, h), tok)
		if err != nil {
			return err
		}
		c := *cfg
		if c < 0 {
			c = 0
		}
		q, _ := models.DiMOOPrompts(models.DiMOOSystemUnderstand, prompt)
		seq, cs := models.DiMOOUnderstandSequence(models.DiMOOEncode(tk, q), image, gh, gw, *genLen, tok)
		gen, err := m.GenerateText(seq, cs, models.DiMOOTextOpts{GenLength: *genLen, BlockLength: *block, Steps: *steps,
			CFG: c, StopAtEOS: true})
		if err != nil {
			return err
		}
		var ids []int32
		for _, t := range gen {
			if t < 126080 || t > 126345 { // skip_special_tokens: the release's special tokens are 126080..126345
				ids = append(ids, int32(t))
			}
		}
		fmt.Println(strings.TrimSpace(tk.Decode(ids)))
		fmt.Fprintf(os.Stderr, "answered in %.1f s\n", time.Since(t1).Seconds())
		return nil
	}

	if *seed == 0 {
		*seed = uint(time.Now().UnixNano()%0x7fffffff) + 1
		fmt.Fprintf(os.Stderr, "seed %d\n", *seed)
	}
	o := models.DiMOOImageOpts{Steps: *steps, Temperature: *temp, Seed: uint32(*seed), CFGImage: *cfgImg}
	o.OnStep = func(i int, _ []int64) {
		fmt.Fprintf(os.Stderr, "step %d/%d  %.1f s\n", i+1, *steps, time.Since(t1).Seconds())
	}
	var (
		seq, unText, unImg []int64
		codeStart, gh, gw  int
	)
	switch {
	case *img != "" && *paint == "":
		in, err := engine.LoadImage(*img)
		if err != nil {
			return err
		}
		rgb, w, h := models.DiMOOCrop(in, 512)
		image, ih, iw, err := vq.EncodeImage(rgbImage(rgb, w, h), tok)
		if err != nil {
			return err
		}
		gh, gw = ih, iw
		c, u := models.DiMOOEditPrompt(*editType, prompt)
		seq, unText, unImg, codeStart = models.DiMOOI2ISequences(models.DiMOOEncode(tk, c), models.DiMOOEncode(tk, u), image, gh, gw, tok)
		o.CFG = 2.5
	default:
		c, u := models.DiMOOPrompts(models.DiMOOSystemT2I, prompt)
		ids := models.DiMOOEncode(tk, c)
		unText = models.DiMOOEncode(tk, u)
		var canvas []int64
		if *paint != "" {
			in, err := engine.LoadImage(*img)
			if err != nil {
				return err
			}
			if canvas, gh, gw, err = vq.PaintTokens(in, *maskH, *maskW, *paint == "outpainting", tok); err != nil {
				return err
			}
		} else {
			if *width%vq.Scale != 0 || *height%vq.Scale != 0 {
				return fmt.Errorf("-width and -height must be multiples of %d", vq.Scale)
			}
			gh, gw = *height/vq.Scale, *width/vq.Scale
		}
		seq = append(ids, models.DiMOOImageCanvas(gh, gw, canvas, tok)...)
		codeStart = len(ids) + 2
		o.CFG = 4
	}
	if *cfg >= 0 {
		o.CFG = *cfg
	}
	fmt.Fprintf(os.Stderr, "%d x %d codes (%d x %d pixels), %d tokens\n", gw, gh, gw*vq.Scale, gh*vq.Scale, len(seq))
	codes, err := m.GenerateImage(seq, codeStart, unText, unImg, o)
	if err != nil {
		return err
	}
	px, err := vq.Decode(codes, gh, gw)
	if err != nil {
		return err
	}
	if px, err = px.To(device.CPU()); err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "generated in %.1f s\n", time.Since(t1).Seconds())
	return diffusion.Image{Pixels: px}.SavePNG(*out)
}
