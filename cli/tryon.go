package cli

import (
	"flag"
	"fmt"
	"image"
	"image/color"
	"image/png"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"light/engine"
	"light/models"
)

// Try-on defaults: FLUX.2 klein 4B (Apache 2.0) with xocialize's try-on
// LoRA (Apache 2.0, trained on Pexels photos), its trigger prompt, and the
// clothes parser it was trained with (NVIDIA's SegFormer licence: research
// use only; -mask replaces it).
const (
	tryonRepo   = "black-forest-labs/FLUX.2-klein-4B"
	tryonLoRA   = "xocialize/tryon-FLUX.2-klein-4B-lora/tryon-klein-4b.safetensors"
	tryonParser = "mattmdjaga/segformer_b2_clothes"
	tryonPrompt = "TRYON a full-body photo of a person. Replace the outfit with the top and bottom as shown in the reference images. The final image is a full body shot."
)

// tryonClothes are the segformer_b2_clothes classes greyed out: upper
// clothes, skirt, pants, dress, belt, scarf.
var tryonClothes = map[string]bool{"Upper-clothes": true, "Skirt": true, "Pants": true, "Dress": true, "Belt": true, "Scarf": true}

// cmdTryOn dresses a person in a garment (or a top and a bottom): the
// person's clothes are greyed out (clothing-agnostic, as the LoRA was
// trained), then FLUX.2 klein edits with the LoRA from the references
// [person, top, bottom].
func cmdTryOn(args []string) error {
	fs := flag.NewFlagSet("tryon", flag.ContinueOnError)
	dev := fs.String("device", "", "cpu, webgpu or gpu (default: CUDA when present, else cpu)")
	out := fs.String("o", "tryon.png", "output PNG")
	repo := fs.String("repo", tryonRepo, "FLUX.2 klein pipeline")
	lora := fs.String("lora", tryonLoRA, "try-on LoRA <file or org/repo/file>[:strength]")
	prompt := fs.String("prompt", tryonPrompt, "the edit prompt (the LoRA's trigger first)")
	parser := fs.String("parser", tryonParser, "clothes parser (SegformerForSemanticSegmentation repo or folder; research use only)")
	mask := fs.String("mask", "", "your own clothes mask (white = clothes to replace) instead of the parser")
	grow := fs.Int("grow", 0, "pixels to widen the clothes mask by (default: 1% of the image's shorter side)")
	keep := fs.String("agnostic", "", "also write the clothing-agnostic person here")
	size := fs.Int("size", 1024, "the output's longer side (multiples of 16; the person's aspect ratio)")
	steps := fs.Int("steps", 0, "denoising steps (default: the pipeline's)")
	seed := fs.String("seed", "", "noise seed (default: random)")
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, "usage: light tryon [flags] <person> <garment> | <person> <top> <bottom>\n\nVirtual try-on with FLUX.2 klein 4B and a try-on LoRA. The person's clothes are\ngreyed out (a clothes parser, or -mask), then the person is redrawn wearing the\ngarment: one garment (a dress, or a full outfit) goes in both reference slots;\notherwise a top and a bottom. Garments are product photos on a plain background.\n\nflags:")
		fs.PrintDefaults()
	}
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	if fs.NArg() != 2 && fs.NArg() != 3 {
		fs.Usage()
		return fmt.Errorf("want a person and one or two garments")
	}
	person, top, bottom := fs.Arg(0), fs.Arg(1), fs.Arg(1)
	if fs.NArg() == 3 {
		bottom = fs.Arg(2)
	}
	img, err := engine.LoadImage(person)
	if err != nil {
		return err
	}
	b := img.Bounds()
	w, h := b.Dx(), b.Dy()
	var clothes []bool
	if *mask != "" {
		m, err := engine.LoadImage(*mask)
		if err != nil {
			return err
		}
		if m.Bounds().Dx() != w || m.Bounds().Dy() != h {
			return fmt.Errorf("-mask is %dx%d, the person %dx%d", m.Bounds().Dx(), m.Bounds().Dy(), w, h)
		}
		clothes = make([]bool, w*h)
		mb := m.Bounds()
		for y := range h {
			for x := range w {
				g := color.GrayModel.Convert(m.At(mb.Min.X+x, mb.Min.Y+y)).(color.Gray)
				clothes[y*w+x] = g.Y >= 128
			}
		}
	} else {
		d, err := engine.PickDevice(*dev)
		if err != nil {
			return err
		}
		dir, err := visionSnapshot(*parser)
		if err != nil {
			return err
		}
		t0 := time.Now()
		seg, err := models.LoadSegformer(dir, d)
		if err != nil {
			return err
		}
		labels, _, _, err := seg.Predict(img)
		if err != nil {
			return err
		}
		clothes = make([]bool, w*h)
		found := 0
		for i, l := range labels {
			if int(l) < len(seg.Labels) && tryonClothes[seg.Labels[l]] {
				clothes[i] = true
				found++
			}
		}
		fmt.Fprintf(os.Stderr, "clothes parsed in %.1f s: %.0f%% of the picture\n", time.Since(t0).Seconds(), 100*float64(found)/float64(w*h))
		if found == 0 {
			return fmt.Errorf("no clothes found on the person (give -mask)")
		}
	}
	r := *grow
	if r == 0 {
		r = max(2, min(w, h)/100)
	}
	clothes = dilate(clothes, w, h, r)
	agn := image.NewRGBA(image.Rect(0, 0, w, h))
	grey := color.RGBA{128, 128, 128, 255}
	for y := range h {
		for x := range w {
			if clothes[y*w+x] {
				agn.SetRGBA(x, y, grey)
			} else {
				agn.Set(x, y, img.At(b.Min.X+x, b.Min.Y+y))
			}
		}
	}
	agnPath := *keep
	if agnPath == "" {
		tmp, err := os.MkdirTemp("", "light-tryon")
		if err != nil {
			return err
		}
		defer os.RemoveAll(tmp)
		agnPath = filepath.Join(tmp, "person.png")
	}
	if err := writePNG(agnPath, agn); err != nil {
		return err
	}
	ow, oh := fitSize(w, h, *size)
	im := []string{"-o", *out, "-lora", *lora, "-image", agnPath, "-image", top, "-image", bottom,
		"-width", strconv.Itoa(ow), "-height", strconv.Itoa(oh)}
	if *dev != "" {
		im = append(im, "-device", *dev)
	}
	if *steps > 0 {
		im = append(im, "-steps", strconv.Itoa(*steps))
	}
	if *seed != "" {
		im = append(im, "-seed", *seed)
	}
	return cmdImage(append(im, *repo, *prompt))
}

// fitSize scales w x h so the longer side is size, both multiples of 16.
func fitSize(w, h, size int) (int, int) {
	s := float64(size) / float64(max(w, h))
	r := func(v int) int { return max(16, int(float64(v)*s/16+0.5)*16) }
	return r(w), r(h)
}

// dilate widens a mask by r pixels (a square neighbourhood, in two passes).
func dilate(m []bool, w, h, r int) []bool {
	tmp, out := make([]bool, len(m)), make([]bool, len(m))
	for y := range h {
		for x := range w {
			for dx := -r; dx <= r; dx++ {
				if xx := x + dx; xx >= 0 && xx < w && m[y*w+xx] {
					tmp[y*w+x] = true
					break
				}
			}
		}
	}
	for y := range h {
		for x := range w {
			for dy := -r; dy <= r; dy++ {
				if yy := y + dy; yy >= 0 && yy < h && tmp[yy*w+x] {
					out[y*w+x] = true
					break
				}
			}
		}
	}
	return out
}

func writePNG(path string, img image.Image) error {
	if dir := filepath.Dir(path); dir != "." && !strings.HasPrefix(dir, "..") {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return err
		}
	}
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	if err := png.Encode(f, img); err != nil {
		f.Close()
		return err
	}
	return f.Close()
}
