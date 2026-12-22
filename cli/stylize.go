package cli

import (
	"flag"
	"fmt"
	"image"
	"os"
	"strconv"
	"strings"
	"time"

	"github.com/sushvibez/light/engine"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/tensor"
)

// cmdStylize is multi-style transfer (ROADMAP 1.4 #4): AdaIN with any style
// image, or one conditional-instance-norm network with N learned styles;
// -bench times 1080p frames against a 16 ms frame budget.
func cmdStylize(args []string) error {
	fs := flag.NewFlagSet("stylize", flag.ContinueOnError)
	dev := fs.String("device", "", "cpu, webgpu or gpu (default: CUDA when present, else cpu)")
	model := fs.String("model", "adain", "adain (any style image) or cin (one network, N learned styles: conditional instance norm)")
	style := fs.String("style", "", "adain: style image(s), comma-separated to blend")
	styles := fs.String("styles", "0", "cin: style index or indices, comma-separated to blend")
	mix := fs.Float64("mix", 0.5, "with two styles: the second one's weight (the first gets 1 - mix)")
	blend := fs.String("blend", "", "with more than two styles: one weight per style, comma-separated")
	alpha := fs.Float64("alpha", 1, "adain: stylization strength, 0 (content) to 1")
	weights := fs.String("weights", "", "cin: the TransformerNet state dict (kewellcjj/pytorch-multiple-style-transfer .model, or a pytorch/examples .pth)")
	vgg := fs.String("vgg", "vgg_normalised.pth", "adain: the VGG encoder (pytorch-AdaIN release)")
	decoder := fs.String("decoder", "decoder.pth", "adain: the decoder (pytorch-AdaIN release)")
	size := fs.Int("size", 0, "resize images so the shorter side is this (Pillow bicubic; 0: as they are; pytorch-AdaIN's test.py uses 512, bilinear)")
	bench := fs.Int("bench", 0, "time N frames back to back on a synthetic frame (-bench-size) after warm-up, instead of stylizing an image")
	benchSize := fs.String("bench-size", "1920x1080", "input frame size for -bench, WxH")
	replay := fs.Bool("replay", false, "with -bench on webgpu: also record the forward once (realtime.Record) and time replayed frames (one submit, no per-op host work)")
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, "usage: light stylize -model adain -style s.png [flags] <in.png> <out.png>\n       light stylize -model cin -weights styles.model -styles 2,5 -mix 0.3 <in.png> <out.png>\n       light stylize -model cin -weights styles.model -bench 50 -device webgpu\n\nStyle transfer. adain: Huang and Belongie's AdaIN (naoto0804/pytorch-AdaIN weights), any\nstyle image at run time, several blended by their feature statistics. cin: Johnson's fast\nstyle network with conditional instance norm (Dumoulin et al.), one network for N styles,\nswitched or blended by mixing each norm's gamma and beta. With -bench, times frames on\nthe device and prints ms per frame against a 16 ms frame budget.\n\nflags:")
		fs.PrintDefaults()
	}
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	if *bench == 0 && fs.NArg() != 2 {
		fs.Usage()
		return fmt.Errorf("want an input and an output image (or -bench N)")
	}
	d, err := engine.PickDevice(*dev)
	if err != nil {
		return err
	}
	mixWeights := func(n int) ([]float64, error) {
		switch {
		case *blend != "":
			var w []float64
			for _, s := range strings.Split(*blend, ",") {
				v, err := strconv.ParseFloat(strings.TrimSpace(s), 64)
				if err != nil {
					return nil, fmt.Errorf("-blend: %w", err)
				}
				w = append(w, v)
			}
			if len(w) != n {
				return nil, fmt.Errorf("-blend has %d weights for %d styles", len(w), n)
			}
			return w, nil
		case n == 1:
			return []float64{1}, nil
		case n == 2:
			return []float64{1 - *mix, *mix}, nil
		}
		return nil, fmt.Errorf("%d styles: give -blend with one weight each", n)
	}
	load := func(p string) (image.Image, error) {
		img, err := engine.LoadImage(p)
		if err != nil || *size <= 0 {
			return img, err
		}
		return resizeShort(img, *size), nil
	}
	var forward func(*tensor.Tensor) (*tensor.Tensor, error)
	var stylize func(image.Image) (*image.RGBA, error)
	t0 := time.Now()
	unit := true // the network's input range: [0, 1] (adain) or [0, 255] (cin)
	switch *model {
	case "cin":
		if *weights == "" {
			return fmt.Errorf("-model cin needs -weights")
		}
		n, err := models.LoadStyleNet(*weights, d)
		if err != nil {
			return err
		}
		var idx []int
		for _, s := range strings.Split(*styles, ",") {
			i, err := strconv.Atoi(strings.TrimSpace(s))
			if err != nil || i < 0 || i >= n.Styles {
				return fmt.Errorf("-styles %q: want indices 0..%d", s, n.Styles-1)
			}
			idx = append(idx, i)
		}
		w, err := mixWeights(len(idx))
		if err != nil {
			return err
		}
		vec := make([]float64, n.Styles)
		for i, s := range idx {
			vec[s] += w[i]
		}
		if err := n.SetMix(vec); err != nil {
			return err
		}
		fmt.Fprintf(os.Stderr, "cin: %d styles, mix %v, loaded in %.2f s on %v\n", n.Styles, vec, time.Since(t0).Seconds(), d)
		forward, stylize, unit = n.Forward, n.StylizeImage, false
	case "adain":
		a, err := models.LoadAdaIN(*vgg, *decoder, d)
		if err != nil {
			return err
		}
		a.Alpha = *alpha
		var sts []*tensor.Tensor
		if *style != "" {
			for _, p := range strings.Split(*style, ",") {
				img, err := load(strings.TrimSpace(p))
				if err != nil {
					return err
				}
				x, err := a.ImageTensor(img)
				if err != nil {
					return err
				}
				sts = append(sts, x)
			}
		} else if *bench > 0 {
			x, err := randomFrame(3, 256, 256, 1, d)
			if err != nil {
				return err
			}
			sts = append(sts, x)
		} else {
			return fmt.Errorf("-model adain needs -style")
		}
		w, err := mixWeights(len(sts))
		if err != nil {
			return err
		}
		if err := a.SetStyles(sts, w); err != nil {
			return err
		}
		fmt.Fprintf(os.Stderr, "adain: %d style(s), weights %v, alpha %g, loaded in %.2f s on %v\n", len(sts), w, *alpha, time.Since(t0).Seconds(), d)
		forward, stylize = a.Forward, a.StylizeImage
	default:
		return fmt.Errorf("-model %q: want adain or cin", *model)
	}
	if *bench > 0 {
		w, h, err := parseSize(*benchSize)
		if err != nil {
			return err
		}
		scale := float32(1)
		if !unit {
			scale = 255
		}
		x, err := randomFrame(3, h, w, scale, d)
		if err != nil {
			return err
		}
		desc := fmt.Sprintf("stylize %s, %dx%d", *model, w, h)
		if err := benchFrames(desc, d, *bench, 16, func() (*tensor.Tensor, error) { return forward(x) }); err != nil || !*replay {
			return err
		}
		return benchReplay(desc, d, *bench, 16, func() (*tensor.Tensor, error) { return forward(x) })
	}
	img, err := load(fs.Arg(0))
	if err != nil {
		return err
	}
	t1 := time.Now()
	out, err := stylize(img)
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "%dx%d in %.3f s\n", out.Bounds().Dx(), out.Bounds().Dy(), time.Since(t1).Seconds())
	if err := writePNG(fs.Arg(1), out); err != nil {
		return err
	}
	fmt.Println(fs.Arg(1))
	return nil
}

// resizeShort resizes img so its shorter side is n (Pillow bicubic).
func resizeShort(img image.Image, n int) image.Image {
	rgb, w, h := models.ImageRGB(img)
	ow, oh := n, n
	if w < h {
		oh = (h*n + w/2) / w
	} else {
		ow = (w*n + h/2) / h
	}
	px := models.PILBicubicRGB(rgb, w, h, ow, oh)
	dst := image.NewRGBA(image.Rect(0, 0, ow, oh))
	for i := range ow * oh {
		copy(dst.Pix[i*4:i*4+3], px[i*3:i*3+3])
		dst.Pix[i*4+3] = 255
	}
	return dst
}
