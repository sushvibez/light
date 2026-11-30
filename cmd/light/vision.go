package main

import (
	"flag"
	"fmt"
	"image"
	"image/png"
	"os"
	"path/filepath"
	"strings"
	"time"

	"light/engine"
	"light/hub"
	"light/models"
)

// visionSnapshot returns a local folder for a transformers vision model:
// repo itself when it is a directory, else the Hub snapshot with its
// configs, tokenizer files and safetensors (no .bin / .h5 / .msgpack).
func visionSnapshot(repo string) (string, error) {
	if st, err := os.Stat(repo); err == nil && st.IsDir() {
		return repo, nil
	}
	files, err := hub.ListFiles(repo, "main")
	if err != nil {
		return "", err
	}
	dir := ""
	for _, f := range files {
		n := f.Name
		if strings.Contains(n, "/") {
			continue
		}
		if !(strings.HasSuffix(n, ".json") || strings.HasSuffix(n, ".txt") || strings.HasSuffix(n, ".model") ||
			strings.HasSuffix(n, ".safetensors")) {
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
	labels := fs.String("labels", "", "comma-separated candidate labels (required)")
	tmpl := fs.String("template", "This is a photo of {}.", "text template; {} takes each label")
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, "usage: light classify -labels cat,dog,car [flags] <model> <image>\n\nZero-shot image classification with a CLIP (e.g. openai/clip-vit-base-patch32) or SigLIP\n(google/siglip-base-patch16-224) model: a Hub repo or a folder. Prints each label's\nprobability (CLIP: softmax over the labels; SigLIP: an independent sigmoid) and logit.\n\nflags:")
		fs.PrintDefaults()
	}
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() != 2 || *labels == "" {
		fs.Usage()
		return fmt.Errorf("want -labels, a model and an image")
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
	if err := fs.Parse(args); err != nil {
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
