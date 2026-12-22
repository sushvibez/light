package cli

import (
	"flag"
	"fmt"
	"image"
	"math"
	"os"
	"path/filepath"
	"strconv"

	"github.com/sushvibez/light/engine"
	"github.com/sushvibez/light/models"
)

// tryonLoRAModel is a try-on LoRA on a pipeline Light runs as it is, with
// its model card's settings.
type tryonLoRAModel struct {
	repo, lora string
	prompt     string // the card's template, %s the subject
	steps      int
	guidance   float64 // klein: classifier-free guidance; Qwen-Image-Edit: true CFG
	maxGarment int
	qwen       bool // one picture: the person over a row of garments
}

// tryonLoRAModels are the try-on LoRAs in `light tryon -model`.
//
// klein9b-fal: fal's LoRA (Apache 2.0) on FLUX.2 klein base 9B (FLUX
// Non-Commercial License: comparison only): the person as photographed and
// [person, top, bottom] as the references, "TRYON <person>. Replace the
// outfit with <top> and <bottom> as shown in the reference images. The final
// image is a full body shot.", 28 steps at guidance 2.5. klein9b-avisw is
// avisw's copy (the same file, sha256 f98a3c22...).
//
// qwen-edit-tryon: FoxBaze's Try_On_Qwen_Edit_Lora_Alpha (Apache 2.0) on
// the first Qwen-Image-Edit (Apache 2.0). Its ComfyUI workflow stitches the
// garments in a row (each to the first one's height), puts the person on
// top (the row scaled to the person's width), stretches that to one of
// Qwen's resolutions (832x1248 there), and samples 30 Euler steps at CFG 2.5
// with shift 3 (no terminal stretch); no Lightning LoRA.
var tryonLoRAModels = map[string]tryonLoRAModel{
	"klein9b-fal": {repo: "black-forest-labs/FLUX.2-klein-base-9B", lora: "fal/flux-klein-9b-virtual-tryon-lora/flux-klein-tryon.safetensors",
		prompt: "TRYON a full-body photo of a %s. Replace the outfit with the top and bottom as shown in the reference images. The final image is a full body shot.",
		steps:  28, guidance: 2.5, maxGarment: 2},
	"klein9b-avisw": {repo: "black-forest-labs/FLUX.2-klein-base-9B", lora: "avisw/flux-klein-9b-virtual-tryon-lora/flux-klein-tryon.safetensors",
		prompt: "TRYON a full-body photo of a %s. Replace the outfit with the top and bottom as shown in the reference images. The final image is a full body shot.",
		steps:  28, guidance: 2.5, maxGarment: 2},
	"qwen-edit-tryon": {repo: "Qwen/Qwen-Image-Edit", lora: "FoxBaze/Try_On_Qwen_Edit_Lora_Alpha/Try_On_Qwen_Edit_Lora.safetensors",
		prompt: "Style the %s in the top of the image, with every article of clothing on the bottom",
		steps:  30, guidance: 2.5, maxGarment: 4, qwen: true},
}

// qwenEditSizes are the resolutions Qwen recommends (FoxBaze's card).
var qwenEditSizes = [][2]int{{672, 1568}, {688, 1504}, {720, 1456}, {752, 1392}, {800, 1328}, {832, 1248}, {880, 1184}, {944, 1104},
	{1024, 1024}, {1104, 944}, {1184, 880}, {1248, 832}, {1328, 800}, {1392, 752}, {1456, 720}, {1504, 688}, {1568, 672}}

// qwenTryOnSize is the recommended resolution nearest w x h's aspect ratio.
func qwenTryOnSize(w, h int) (int, int) {
	best, bd := qwenEditSizes[0], math.Inf(1)
	for _, s := range qwenEditSizes {
		if d := math.Abs(math.Log(float64(s[0])/float64(s[1])) - math.Log(float64(w)/float64(h))); d < bd {
			best, bd = s, d
		}
	}
	return best[0], best[1]
}

// tryonLoRAArgs checks the flags for one of tryonLoRAModels (set: the
// flags given) and returns the person and garment paths.
func tryonLoRAArgs(fs *flag.FlagSet, name string, m tryonLoRAModel, set map[string]bool) (string, []string, error) {
	for _, n := range []string{"weights", "class", "parser", "mask", "grow", "agnostic", "part", "length", "mask-style", "densepose", "ref-once", "pose", "clip"} {
		if set[n] {
			return "", nil, fmt.Errorf("-%s is not for -model %s (the person goes in as photographed)", n, name)
		}
	}
	if m.qwen && set["size"] {
		return "", nil, fmt.Errorf("-size is not for -model %s (the output is the recommended Qwen resolution nearest the person's shape)", name)
	}
	if n := fs.NArg() - 1; n < 1 || n > m.maxGarment {
		fs.Usage()
		return "", nil, fmt.Errorf("-model %s: a person and 1 to %d garments", name, m.maxGarment)
	}
	return fs.Arg(0), fs.Args()[1:], nil
}

// tryOnLoRA runs a try-on LoRA of tryonLoRAModels through light image.
// transformer, if set, replaces the pipeline's (light image -transformer).
func tryOnLoRA(m tryonLoRAModel, person string, garments []string, repo, lora, transformer, prompt, out, dev, seed string, size, steps int, guidance float64) error {
	tmp, err := os.MkdirTemp("", "light-tryon")
	if err != nil {
		return err
	}
	defer os.RemoveAll(tmp)
	im, err := tryonLoRAImageArgs(m, person, garments, out, dev, seed, size, steps, guidance, tmp)
	if err != nil {
		return err
	}
	if transformer != "" {
		im = append(im, "-transformer", transformer)
	}
	return cmdImage(append(im, "-lora", lora, repo, prompt))
}

// tryonLoRAImageArgs are light image's flags for m (the card's steps and
// guidance unless given): klein's three references at the person's shape
// (size its longer side), or Qwen's stitched picture, written to tmp.
func tryonLoRAImageArgs(m tryonLoRAModel, person string, garments []string, out, dev, seed string, size, steps int, guidance float64, tmp string) ([]string, error) {
	if steps == 0 {
		steps = m.steps
	}
	if guidance == 0 {
		guidance = m.guidance
	}
	img, err := engine.LoadImage(person)
	if err != nil {
		return nil, err
	}
	b := img.Bounds()
	g := strconv.FormatFloat(guidance, 'g', -1, 64)
	var im []string
	if m.qwen {
		gs := make([]image.Image, len(garments))
		for i, f := range garments {
			if gs[i], err = engine.LoadImage(f); err != nil {
				return nil, err
			}
		}
		W, H := qwenTryOnSize(b.Dx(), b.Dy())
		pic := filepath.Join(tmp, "stitched.png")
		if err := writePNG(pic, tryonStitch(img, gs, W, H)); err != nil {
			return nil, err
		}
		im = []string{"-image", pic, "-width", strconv.Itoa(W), "-height", strconv.Itoa(H), "-true-cfg", g, "-shift", "3", "-no-shift-terminal"}
	} else {
		top, bottom := garments[0], garments[0] // one garment: the whole outfit, in both slots
		if len(garments) == 2 {
			bottom = garments[1]
		}
		ow, oh := fitSize(b.Dx(), b.Dy(), size)
		im = []string{"-image", person, "-image", top, "-image", bottom, "-width", strconv.Itoa(ow), "-height", strconv.Itoa(oh), "-guidance", g}
	}
	im = append(im, "-o", out, "-steps", strconv.Itoa(steps))
	if dev != "" {
		im = append(im, "-device", dev)
	}
	if seed != "" {
		im = append(im, "-seed", seed)
	}
	return im, nil
}

// tryonStitch is the FoxBaze workflow's picture: the garments side by side
// (each scaled to the first one's height), under the person (the row scaled
// to the person's width), the whole stretched to W x H. Lanczos throughout
// (the workflow's last stretch is nearest-exact).
func tryonStitch(person image.Image, garments []image.Image, W, H int) image.Image {
	type pic struct {
		rgb  []uint8
		w, h int
	}
	scale := func(p pic, w, h int) pic {
		w, h = max(1, w), max(1, h)
		if w == p.w && h == p.h {
			return p
		}
		return pic{models.ResizeRGBLanczos(p.rgb, p.w, p.h, w, h), w, h}
	}
	load := func(img image.Image) pic { rgb, w, h := models.ImageRGB(img); return pic{rgb, w, h} }
	// side by side (right) or one under the other (down), b scaled to fit a
	place := func(a, b pic, right bool) pic {
		var out pic
		if right {
			b = scale(b, int(float64(a.h)*float64(b.w)/float64(b.h)), a.h)
			out = pic{make([]uint8, 3*(a.w+b.w)*a.h), a.w + b.w, a.h}
			for y := range a.h {
				copy(out.rgb[3*y*out.w:], a.rgb[3*y*a.w:3*(y+1)*a.w])
				copy(out.rgb[3*(y*out.w+a.w):], b.rgb[3*y*b.w:3*(y+1)*b.w])
			}
			return out
		}
		b = scale(b, a.w, int(float64(a.w)*float64(b.h)/float64(b.w)))
		out = pic{append(append(make([]uint8, 0, 3*a.w*(a.h+b.h)), a.rgb...), b.rgb...), a.w, a.h + b.h}
		return out
	}
	row := load(garments[0])
	for _, g := range garments[1:] {
		row = place(row, load(g), true)
	}
	all := scale(place(load(person), row, false), W, H)
	out := image.NewRGBA(image.Rect(0, 0, W, H))
	for i := range W * H {
		copy(out.Pix[4*i:4*i+3], all.rgb[3*i:3*i+3])
		out.Pix[4*i+3] = 255
	}
	return out
}
