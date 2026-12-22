package cli

import (
	"flag"
	"fmt"
	"image"
	"image/color"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/sushvibez/light/diffusion"
	"github.com/sushvibez/light/engine"
	"github.com/sushvibez/light/models"
)

func cmdMatte(args []string) error {
	fs := flag.NewFlagSet("matte", flag.ContinueOnError)
	dev := fs.String("device", "", "cpu, webgpu or gpu (default: CUDA when present, else cpu)")
	out := fs.String("o", "", "output PNG for one image (default: <image name>_cutout.png beside it)")
	dir := fs.String("dir", "", "folder for the outputs (several images; created if missing)")
	weights := fs.String("matte", "ZhengPeng7/BiRefNet", "BiRefNet weights: a repo or folder with model.safetensors or birefnet.safetensors, or a .safetensors file (ZhengPeng7/BiRefNet: MIT; briaai/RMBG-2.0: gated, CC BY-NC 4.0, non-commercial use only; a name with RMBG gets its pipeline)")
	bg := fs.String("bg", "", "fill the background with a colour (white, black or #rrggbb) for an opaque picture, e.g. a marketplace white background (default: transparent)")
	crop := fs.Float64("crop", -1, "crop to the object (alpha above one half) with this margin, a fraction of its larger side (e.g. 0.05; default: keep the image's size)")
	square := fs.Bool("square", false, "with -crop: pad the crop to a square, the object centred")
	mask := fs.Bool("mask", false, "also write the matte itself as a grayscale <name>_mask.png")
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, "usage: light matte [flags] <image> [image ...]\n\nCuts the main object out of each image with BiRefNet or RMBG-2.0 (-matte briaai/RMBG-2.0), 1024 x 1024 input:\nan RGBA PNG with the background transparent, or filled with -bg. The model loads once for all images.\n\nflags:")
		fs.PrintDefaults()
	}
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	if fs.NArg() == 0 {
		fs.Usage()
		return fmt.Errorf("want at least one image")
	}
	if *out != "" && fs.NArg() > 1 {
		return fmt.Errorf("-o names one output: use -dir for %d images", fs.NArg())
	}
	if *square && *crop < 0 {
		return fmt.Errorf("-square needs -crop")
	}
	var fill *color.NRGBA
	if *bg != "" {
		c, err := parseColour(*bg)
		if err != nil {
			return err
		}
		fill = &c
	}
	if *dir != "" {
		if err := os.MkdirAll(*dir, 0o755); err != nil {
			return err
		}
	}
	d, err := engine.PickDevice(*dev)
	if err != nil {
		return err
	}
	path, err := diffusion.MattePath(*weights)
	if err != nil {
		return err
	}
	t0 := time.Now()
	m, err := models.LoadBiRefNet(path, d)
	if err != nil {
		return err
	}
	name := "BiRefNet"
	if m.RMBG {
		name = "RMBG-2.0 (BiRefNet; weights for non-commercial use only)"
	}
	fmt.Fprintf(os.Stderr, "loaded %s in %.1f s on %v\n", name, time.Since(t0).Seconds(), d)
	for _, in := range fs.Args() {
		img, err := engine.LoadImage(in)
		if err != nil {
			return err
		}
		t1 := time.Now()
		cut, alpha, err := matteImage(m, img)
		if err != nil {
			return fmt.Errorf("%s: %w", in, err)
		}
		res := image.Image(cut)
		if *crop >= 0 {
			r, ok := alphaBounds(alpha, cut.Bounds().Dx(), cut.Bounds().Dy(), *crop, *square)
			if !ok {
				fmt.Fprintf(os.Stderr, "%s: no object found; not cropped\n", in)
			} else {
				cut = cropNRGBA(cut, r)
				alpha = cropAlpha(alpha, res.Bounds().Dx(), r)
				res = cut
			}
		}
		if fill != nil {
			res = flatten(cut, *fill)
		}
		name := *out
		if name == "" {
			base := strings.TrimSuffix(filepath.Base(in), ext(in)) + "_cutout.png"
			if *dir != "" {
				name = filepath.Join(*dir, base)
			} else {
				name = filepath.Join(filepath.Dir(in), base)
			}
		}
		if err := savePNG(name, res); err != nil {
			return err
		}
		if *mask {
			g := image.NewGray(cut.Bounds())
			copy(g.Pix, alpha)
			mn := strings.TrimSuffix(name, ext(name))
			mn = strings.TrimSuffix(mn, "_cutout") + "_mask.png"
			if err := savePNG(mn, g); err != nil {
				return err
			}
		}
		fmt.Fprintf(os.Stderr, "%s -> %s (%dx%d) in %.2f s\n", in, name, res.Bounds().Dx(), res.Bounds().Dy(), time.Since(t1).Seconds())
	}
	return nil
}

// matteImage runs BiRefNet on img at its own size: the cut-out (straight
// alpha) and the alpha plane, row-major.
func matteImage(m *models.BiRefNet, img image.Image) (*image.NRGBA, []uint8, error) {
	b := img.Bounds()
	w, h := b.Dx(), b.Dy()
	if w == 0 || h == 0 {
		return nil, nil, fmt.Errorf("empty image")
	}
	rgb := make([]float32, 3*w*h)
	out := image.NewNRGBA(image.Rect(0, 0, w, h))
	for y := range h {
		for x := range w {
			c := color.NRGBAModel.Convert(img.At(b.Min.X+x, b.Min.Y+y)).(color.NRGBA)
			i := y*w + x
			rgb[i], rgb[w*h+i], rgb[2*w*h+i] = float32(c.R)/255, float32(c.G)/255, float32(c.B)/255
			o := out.Pix[4*i : 4*i+4]
			o[0], o[1], o[2] = c.R, c.G, c.B
		}
	}
	a, err := m.RemoveBackground(rgb, w, h)
	if err != nil {
		return nil, nil, err
	}
	for i, v := range a {
		out.Pix[4*i+3] = v
	}
	return out, a, nil
}

// alphaBounds is the box around alpha > 127 grown by margin x its larger
// side on every edge (square: then grown to a square about its centre); it
// may reach outside the image, which cropNRGBA fills with transparency.
func alphaBounds(alpha []uint8, w, h int, margin float64, square bool) (image.Rectangle, bool) {
	x0, y0, x1, y1 := w, h, -1, -1
	for y := range h {
		for x := range w {
			if alpha[y*w+x] > 127 {
				x0, y0 = min(x0, x), min(y0, y)
				x1, y1 = max(x1, x), max(y1, y)
			}
		}
	}
	if x1 < 0 {
		return image.Rectangle{}, false
	}
	bw, bh := x1-x0+1, y1-y0+1
	p := int(margin*float64(max(bw, bh)) + 0.5)
	r := image.Rect(x0-p, y0-p, x1+1+p, y1+1+p)
	if square {
		s := max(r.Dx(), r.Dy())
		cx, cy := (r.Min.X+r.Max.X)/2, (r.Min.Y+r.Max.Y)/2
		r = image.Rect(cx-s/2, cy-s/2, cx-s/2+s, cy-s/2+s)
	}
	return r, true
}

// cropNRGBA copies r out of src; pixels outside src are transparent.
func cropNRGBA(src *image.NRGBA, r image.Rectangle) *image.NRGBA {
	dst := image.NewNRGBA(image.Rect(0, 0, r.Dx(), r.Dy()))
	sb := src.Bounds()
	for y := r.Min.Y; y < r.Max.Y; y++ {
		if y < sb.Min.Y || y >= sb.Max.Y {
			continue
		}
		x0, x1 := max(r.Min.X, sb.Min.X), min(r.Max.X, sb.Max.X)
		if x0 >= x1 {
			continue
		}
		copy(dst.Pix[dst.PixOffset(x0-r.Min.X, y-r.Min.Y):], src.Pix[src.PixOffset(x0, y):src.PixOffset(x1, y)])
	}
	return dst
}

func cropAlpha(a []uint8, w int, r image.Rectangle) []uint8 {
	h := len(a) / w
	out := make([]uint8, r.Dx()*r.Dy())
	for y := r.Min.Y; y < r.Max.Y; y++ {
		for x := r.Min.X; x < r.Max.X; x++ {
			if x >= 0 && x < w && y >= 0 && y < h {
				out[(y-r.Min.Y)*r.Dx()+x-r.Min.X] = a[y*w+x]
			}
		}
	}
	return out
}

// flatten composites the cut-out over an opaque colour.
func flatten(src *image.NRGBA, c color.NRGBA) *image.NRGBA {
	dst := image.NewNRGBA(src.Bounds())
	for i := 0; i < len(src.Pix); i += 4 {
		a := int(src.Pix[i+3])
		for k, b := range [3]uint8{c.R, c.G, c.B} {
			dst.Pix[i+k] = uint8((int(src.Pix[i+k])*a + int(b)*(255-a) + 127) / 255)
		}
		dst.Pix[i+3] = 255
	}
	return dst
}

func parseColour(s string) (color.NRGBA, error) {
	switch strings.ToLower(s) {
	case "white":
		return color.NRGBA{255, 255, 255, 255}, nil
	case "black":
		return color.NRGBA{0, 0, 0, 255}, nil
	}
	h := strings.TrimPrefix(s, "#")
	if len(h) != 6 {
		return color.NRGBA{}, fmt.Errorf("-bg %q: want white, black or #rrggbb", s)
	}
	v, err := strconv.ParseUint(h, 16, 32)
	if err != nil {
		return color.NRGBA{}, fmt.Errorf("-bg %q: want white, black or #rrggbb", s)
	}
	return color.NRGBA{uint8(v >> 16), uint8(v >> 8), uint8(v), 255}, nil
}
