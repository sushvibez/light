package cli

import (
	"flag"
	"fmt"
	"image"
	"image/png"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/sushvibez/light/engine"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/video"
)

// visionSnapshot returns a local folder for a transformers vision model:
// repo itself when it is a directory, else the Hub snapshot with its
// configs, tokenizer files and safetensors (pytorch_model.bin only when
// the repo has no safetensors; never .h5 / .msgpack).
func visionSnapshot(repo string) (string, error) {
	if st, err := os.Stat(repo); err == nil && st.IsDir() {
		return repo, nil
	}
	files, err := hub.ListFiles(repo, "main")
	if err != nil {
		return "", err
	}
	hasST := false
	for _, f := range files {
		hasST = hasST || (!strings.Contains(f.Name, "/") && strings.HasSuffix(f.Name, ".safetensors"))
	}
	dir := ""
	for _, f := range files {
		n := f.Name
		if strings.Contains(n, "/") {
			continue
		}
		if !(strings.HasSuffix(n, ".json") || strings.HasSuffix(n, ".txt") || strings.HasSuffix(n, ".model") ||
			strings.HasSuffix(n, ".safetensors") || (!hasST && n == "pytorch_model.bin")) {
			continue
		}
		p, err := hub.Download(repo, "main", n)
		if err != nil {
			return "", fmt.Errorf("%s: %w", n, err)
		}
		dir = filepath.Dir(p)
	}
	if dir == "" {
		return "", fmt.Errorf("%s: no model files", repo)
	}
	return dir, nil
}

// cmdClassify is zero-shot image classification with CLIP or SigLIP.
func cmdClassify(args []string) error {
	fs := flag.NewFlagSet("classify", flag.ContinueOnError)
	dev := fs.String("device", "", "cpu, webgpu or gpu (default: CUDA when present, else cpu)")
	labels := fs.String("labels", "", "comma-separated candidate labels (zero-shot CLIP / SigLIP)")
	tmpl := fs.String("template", "This is a photo of {}.", "text template; {} takes each label")
	arch := fs.String("model", "", "torchvision architecture (resnet50, vit_b_16, ...; see -list); the image is then the only argument")
	weights := fs.String("weights", "", "torchvision state_dict (.pth or .safetensors) for -model")
	topk := fs.Int("k", 5, "classes to print for -model")
	heads := fs.Int("heads", 0, "attention heads per layer for a -model ViT with a non-standard width (0: from the architecture)")
	list := fs.Bool("list", false, "list the torchvision architectures and weights presets, then exit")
	nFrames := fs.Int("frames", 16, "frames of the clip for a -model video classifier (r3d_18, mc3_18, r2plus1d_18, s3d)")
	fps := fs.Float64("fps", 15, "frame rate the clip is sampled at for a video classifier (0: the source's frames)")
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, "usage: light classify -labels cat,dog,car [flags] <model> <image>\n       light classify -model resnet50 -weights resnet50-11ad3fa6.pth [flags] <image>\n\nZero-shot image classification with a CLIP (e.g. openai/clip-vit-base-patch32) or SigLIP\n(google/siglip-base-patch16-224) model: a Hub repo or a folder. Prints each label's\nprobability (CLIP: softmax over the labels; SigLIP: an independent sigmoid) and logit.\n\nWith -model, an ImageNet classifier from torchvision's catalogue (ResNet, VGG, DenseNet,\nMobileNet, EfficientNet, RegNet, ConvNeXt, ViT, Swin, MaxViT, ...) and its state_dict as\ndownloaded from download.pytorch.org: the preset (resize, crop, mean / std) is the one of\nthe weights enum the file name matches. Prints the top -k classes.\n\nWith a video -model (r3d_18, mc3_18, r2plus1d_18, s3d) the input is a video file (decoded\nwith ffmpeg): its first -frames frames at -fps go through VideoClassification's preset and\nthe top -k of the 400 Kinetics classes are printed.\n\nflags:")
		fs.PrintDefaults()
	}
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	if *list {
		for _, a := range models.TVArchs() {
			fmt.Println(a)
			for _, w := range models.TVWeightsFor(a) {
				def := ""
				if w.Default {
					def = " (default)"
				}
				t := w.Transform
				fmt.Printf("  %-28s %-40s crop %d resize %d acc@1 %.2f%s\n", w.Name, w.File(), t.Crop, t.Resize, w.Acc1, def)
			}
		}
		for _, a := range models.TVVideoArchs() {
			fmt.Println(a, "(video, Kinetics-400)")
			for _, w := range models.TVVideoWeightsFor(a) {
				t := w.Transform
				fmt.Printf("  %-28s %-40s crop %dx%d resize %dx%d acc@1 %.2f (default)\n", w.Name, w.File(), t.Crop[0], t.Crop[1], t.Resize[0], t.Resize[1], w.Acc1)
			}
		}
		return nil
	}
	if *arch != "" && models.IsTVVideoArch(*arch) {
		if fs.NArg() != 1 || *weights == "" {
			fs.Usage()
			return fmt.Errorf("want -weights and a video with -model %s", *arch)
		}
		d, err := engine.PickDevice(*dev)
		if err != nil {
			return err
		}
		frames, err := video.ReadFrames(fs.Arg(0), *fps, *nFrames)
		if err != nil {
			return err
		}
		t0 := time.Now()
		c, err := models.LoadTorchvisionVideo(*arch, *weights, d)
		if err != nil {
			return err
		}
		t1 := time.Now()
		res, err := c.Classify(frames, *topk)
		if err != nil {
			return err
		}
		fmt.Fprintf(os.Stderr, "%s (%s, %d frames): loaded in %.1f s, classified in %.2f s on %v\n", *arch, c.Weights.Name,
			len(frames), t1.Sub(t0).Seconds(), time.Since(t1).Seconds(), d)
		for _, r := range res {
			fmt.Printf("%4d %-30s %8.4f  (logit %.4f)\n", r.Class, r.Label, r.Prob, r.Logit)
		}
		return nil
	}
	if *arch != "" {
		if fs.NArg() != 1 || *weights == "" {
			fs.Usage()
			return fmt.Errorf("want -weights and an image with -model")
		}
		d, err := engine.PickDevice(*dev)
		if err != nil {
			return err
		}
		img, err := engine.LoadImage(fs.Arg(0))
		if err != nil {
			return err
		}
		t0 := time.Now()
		c, err := models.LoadTorchvisionWith(*arch, *weights, d, models.TVOptions{Heads: *heads})
		if err != nil {
			return err
		}
		t1 := time.Now()
		res, err := c.Classify(img, *topk)
		if err != nil {
			return err
		}
		preset := "the default ImageNet preset"
		if c.Weights.Name != "" {
			preset = c.Weights.Name
		}
		fmt.Fprintf(os.Stderr, "%s (%s): loaded in %.1f s, classified in %.2f s on %v\n", *arch, preset,
			t1.Sub(t0).Seconds(), time.Since(t1).Seconds(), d)
		for _, r := range res {
			fmt.Printf("%4d %-30s %8.4f  (logit %.4f)\n", r.Class, r.Label, r.Prob, r.Logit)
		}
		return nil
	}
	if fs.NArg() != 2 || *labels == "" {
		fs.Usage()
		return fmt.Errorf("want -labels, a model and an image (or -model, -weights and an image)")
	}
	var ls []string
	for _, l := range strings.Split(*labels, ",") {
		if l = strings.TrimSpace(l); l != "" {
			ls = append(ls, l)
		}
	}
	d, err := engine.PickDevice(*dev)
	if err != nil {
		return err
	}
	img, err := engine.LoadImage(fs.Arg(1))
	if err != nil {
		return err
	}
	dir, err := visionSnapshot(fs.Arg(0))
	if err != nil {
		return err
	}
	t0 := time.Now()
	z, err := models.LoadZeroShot(dir, d)
	if err != nil {
		return err
	}
	t1 := time.Now()
	res, err := z.Classify(img, ls, *tmpl)
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "loaded in %.1f s, classified in %.2f s on %v\n", t1.Sub(t0).Seconds(), time.Since(t1).Seconds(), d)
	for _, r := range res {
		fmt.Printf("%-30s %8.4f  (logit %.4f)\n", r.Label, r.Prob, r.Logit)
	}
	return nil
}

// cmdDepth is monocular relative depth with Depth-Anything.
func cmdDepth(args []string) error {
	fs := flag.NewFlagSet("depth", flag.ContinueOnError)
	dev := fs.String("device", "", "cpu, webgpu or gpu (default: CUDA when present, else cpu)")
	out := fs.String("o", "", "output PNG (default: <image name>_depth.png)")
	model := fs.String("model", "depth-anything/Depth-Anything-V2-Small-hf", "a DepthAnythingForDepthEstimation repo or folder")
	deep := fs.Bool("16bit", false, "write a 16-bit PNG spanning min..max (default: 8-bit, depth·255/max as the HF pipeline)")
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, "usage: light depth [flags] <image>\n\nRelative depth (brighter is nearer) with Depth-Anything V2 (transformers layout) into a grayscale PNG\nat the image's size.\n\nflags:")
		fs.PrintDefaults()
	}
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	if fs.NArg() != 1 {
		fs.Usage()
		return fmt.Errorf("want one image")
	}
	in := fs.Arg(0)
	if *out == "" {
		*out = strings.TrimSuffix(in, ext(in)) + "_depth.png"
	}
	d, err := engine.PickDevice(*dev)
	if err != nil {
		return err
	}
	img, err := engine.LoadImage(in)
	if err != nil {
		return err
	}
	dir, err := visionSnapshot(*model)
	if err != nil {
		return err
	}
	t0 := time.Now()
	m, err := models.LoadDepthAnything(dir, d)
	if err != nil {
		return err
	}
	t1 := time.Now()
	depth, w, h, err := m.Predict(img)
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "loaded in %.1f s, depth in %.2f s on %v\n", t1.Sub(t0).Seconds(), time.Since(t1).Seconds(), d)
	var pic image.Image
	if *deep {
		g := image.NewGray16(image.Rect(0, 0, w, h))
		for i, v := range models.DepthGray16(depth) {
			g.Pix[2*i], g.Pix[2*i+1] = uint8(v>>8), uint8(v)
		}
		pic = g
	} else {
		g := image.NewGray(image.Rect(0, 0, w, h))
		copy(g.Pix, models.DepthGray(depth))
		pic = g
	}
	f, err := os.Create(*out)
	if err != nil {
		return err
	}
	if err := png.Encode(f, pic); err != nil {
		f.Close()
		return err
	}
	if err := f.Close(); err != nil {
		return err
	}
	fmt.Println(*out)
	return nil
}

// pointList is a repeatable -point / -neg flag of "x,y" pairs.
type pointList [][2]float64

func (p *pointList) String() string { return fmt.Sprint(*p) }
func (p *pointList) Set(s string) error {
	v, err := parseFloats(s, 2)
	if err != nil {
		return err
	}
	*p = append(*p, [2]float64{v[0], v[1]})
	return nil
}

func parseFloats(s string, n int) ([]float64, error) {
	parts := strings.Split(s, ",")
	if len(parts) != n {
		return nil, fmt.Errorf("%q: want %d comma-separated numbers", s, n)
	}
	out := make([]float64, n)
	for i, p := range parts {
		v, err := strconv.ParseFloat(strings.TrimSpace(p), 64)
		if err != nil {
			return nil, fmt.Errorf("%q: %w", s, err)
		}
		out[i] = v
	}
	return out, nil
}

// cmdSegment is promptable segmentation with SAM.
func cmdSegment(args []string) error {
	fs := flag.NewFlagSet("segment", flag.ContinueOnError)
	dev := fs.String("device", "", "cpu, webgpu or gpu (default: CUDA when present, else cpu)")
	model := fs.String("model", "facebook/sam-vit-base", "a SamModel repo or folder")
	out := fs.String("o", "", "mask PNG (default: <image name>_mask.png); the overlay goes next to it as <name>_overlay.png")
	var pos, neg pointList
	fs.Var(&pos, "point", "a foreground point x,y in image pixels (repeatable)")
	fs.Var(&neg, "neg", "a background point x,y (repeatable)")
	box := fs.String("box", "", "a box x1,y1,x2,y2 in image pixels")
	single := fs.Bool("single", false, "one mask (multimask_output=False) instead of the best of three by predicted IoU")
	weights := fs.String("weights", "", "torchvision semantic segmentation: the state_dict for -model "+strings.Join(models.TVSegArchs(), ", "))
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, "usage: light segment -point x,y [-neg x,y] [-box x1,y1,x2,y2] [flags] <image>\n       light segment -model deeplabv3_resnet50 -weights deeplabv3_resnet50_coco-cd0a2569.pth [-o out.json] <image>\n\nPromptable segmentation with SAM (transformers SamModel, e.g. facebook/sam-vit-base): writes the\nmask as a black-and-white PNG and an overlay on the image.\n\nWith -weights, semantic segmentation with torchvision's FCN, DeepLab v3 or LRASPP (Pascal VOC\nclasses): a colour class map PNG, a mask PNG per class present and JSON with each class's share\nof the pixels.\n\nflags:")
		fs.PrintDefaults()
	}
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	if *weights != "" {
		if fs.NArg() != 1 {
			fs.Usage()
			return fmt.Errorf("want an image")
		}
		return segmentTorchvision(*model, *weights, *dev, fs.Arg(0), *out)
	}
	if fs.NArg() != 1 || (len(pos)+len(neg) == 0 && *box == "") {
		fs.Usage()
		return fmt.Errorf("want an image and at least one -point, -neg or -box")
	}
	in := fs.Arg(0)
	if *out == "" {
		*out = strings.TrimSuffix(in, ext(in)) + "_mask.png"
	}
	var pr models.SAMPrompt
	for _, p := range pos {
		pr.Points, pr.Labels = append(pr.Points, p), append(pr.Labels, 1)
	}
	for _, p := range neg {
		pr.Points, pr.Labels = append(pr.Points, p), append(pr.Labels, 0)
	}
	if *box != "" {
		v, err := parseFloats(*box, 4)
		if err != nil {
			return err
		}
		pr.Box = &[4]float64{v[0], v[1], v[2], v[3]}
	}
	d, err := engine.PickDevice(*dev)
	if err != nil {
		return err
	}
	img, err := engine.LoadImage(in)
	if err != nil {
		return err
	}
	dir, err := visionSnapshot(*model)
	if err != nil {
		return err
	}
	t0 := time.Now()
	m, err := models.LoadSAM(dir, d)
	if err != nil {
		return err
	}
	t1 := time.Now()
	im, err := m.EncodeImage(img)
	if err != nil {
		return err
	}
	t2 := time.Now()
	res, err := m.Segment(im, pr, !*single)
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "loaded in %.1f s, image encoded in %.2f s, masks in %.2f s on %v\n",
		t1.Sub(t0).Seconds(), t2.Sub(t1).Seconds(), time.Since(t2).Seconds(), d)
	best := 0
	for i, s := range res.IoU {
		if s > res.IoU[best] {
			best = i
		}
	}
	fmt.Printf("predicted IoU %v, writing mask %d\n", res.IoU, best)
	w, h := res.W, res.H
	mask := image.NewGray(image.Rect(0, 0, w, h))
	ov := image.NewRGBA(image.Rect(0, 0, w, h))
	b := img.Bounds()
	area := 0
	for y := range h {
		for x := range w {
			r, g, bl, _ := img.At(b.Min.X+x, b.Min.Y+y).RGBA()
			c := [3]float64{float64(r >> 8), float64(g >> 8), float64(bl >> 8)}
			if res.Masks[(best*h+y)*w+x] > 0 {
				mask.Pix[y*w+x] = 255
				area++
				for i, t := range [3]float64{30, 144, 255} {
					c[i] = 0.45*c[i] + 0.55*t
				}
			}
			i := (y*w + x) * 4
			ov.Pix[i], ov.Pix[i+1], ov.Pix[i+2], ov.Pix[i+3] = uint8(c[0]), uint8(c[1]), uint8(c[2]), 255
		}
	}
	mark := func(px, py float64, col [3]uint8) {
		for d := -4; d <= 4; d++ {
			for _, q := range [][2]int{{int(px) + d, int(py)}, {int(px), int(py) + d}} {
				if q[0] >= 0 && q[0] < w && q[1] >= 0 && q[1] < h {
					i := (q[1]*w + q[0]) * 4
					ov.Pix[i], ov.Pix[i+1], ov.Pix[i+2] = col[0], col[1], col[2]
				}
			}
		}
	}
	for i, p := range pr.Points {
		col := [3]uint8{0, 255, 0}
		if pr.Labels[i] == 0 {
			col = [3]uint8{255, 0, 0}
		}
		mark(p[0], p[1], col)
	}
	if bx := pr.Box; bx != nil {
		for x := int(bx[0]); x <= int(bx[2]); x++ {
			for _, y := range []int{int(bx[1]), int(bx[3])} {
				if x >= 0 && x < w && y >= 0 && y < h {
					i := (y*w + x) * 4
					ov.Pix[i], ov.Pix[i+1], ov.Pix[i+2] = 255, 220, 0
				}
			}
		}
		for y := int(bx[1]); y <= int(bx[3]); y++ {
			for _, x := range []int{int(bx[0]), int(bx[2])} {
				if x >= 0 && x < w && y >= 0 && y < h {
					i := (y*w + x) * 4
					ov.Pix[i], ov.Pix[i+1], ov.Pix[i+2] = 255, 220, 0
				}
			}
		}
	}
	over := strings.TrimSuffix(*out, ".png")
	over = strings.TrimSuffix(over, "_mask") + "_overlay.png"
	for _, f := range []struct {
		path string
		pic  image.Image
	}{{*out, mask}, {over, ov}} {
		fh, err := os.Create(f.path)
		if err != nil {
			return err
		}
		if err := png.Encode(fh, f.pic); err != nil {
			fh.Close()
			return err
		}
		if err := fh.Close(); err != nil {
			return err
		}
	}
	fmt.Printf("%s (%d of %d pixels), %s\n", *out, area, w*h, over)
	return nil
}
