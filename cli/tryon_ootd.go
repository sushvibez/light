package cli

import (
	"fmt"
	"image"
	"math"
	"os"
	"strconv"
	"time"

	"github.com/sushvibez/light/engine"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/tensor"
)

// tryOnOOTD runs OOTDiffusion (model ootd: the half-body hd weights; ootd-dc:
// the full-body dc weights, the category from -part: top upperbody, bottom
// lowerbody, none dress) on the person with clothes (true: repaint) at 3:4,
// size pixels tall (default 1024; the person is centre-cropped to 3:4, the
// garment fitted on white), and writes the PNG. OOTDiffusion's own masks
// come from OpenPose arms and a human parser; Light's clothes parser (or
// -mask) stands in.
func tryOnOOTD(person image.Image, garmentPath string, clothes []bool, model, part, repo, clip, out, dev string, size, steps int, guidance float64, seed string) error {
	d, err := engine.PickDevice(dev)
	if err != nil {
		return err
	}
	garment, err := engine.LoadImage(garmentPath)
	if err != nil {
		return err
	}
	var sd uint64
	if seed != "" {
		if sd, err = strconv.ParseUint(seed, 10, 64); err != nil {
			return fmt.Errorf("-seed %q: %w", seed, err)
		}
	} else {
		sd = uint64(time.Now().UnixNano())
	}
	variant, category := "hd", ""
	if model == "ootd-dc" {
		variant, category = "dc", map[string]string{"top": "upperbody", "bottom": "lowerbody", "": "dress"}[part]
	}
	H := size / 8 * 8
	W := H * 3 / 4 / 8 * 8
	t0 := time.Now()
	m, err := models.LoadOOTD(models.OOTDLoadOptions{Repo: repo, Model: variant, ImageEncoder: clip}, d)
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "loaded OOTDiffusion (%s) in %.1f s\n", variant, time.Since(t0).Seconds())
	t1 := time.Now()
	img, err := m.Generate(models.OOTDOptions{Person: person, Garment: garment, Mask: clothes, Category: category,
		Width: W, Height: H, Steps: steps, Guidance: float32(guidance), Seed: sd,
		OnStep: stepPrinter("")})
	fmt.Fprintln(os.Stderr)
	if err != nil {
		return err
	}
	pix := tensor.MustSlice[float32](img)
	im := image.NewRGBA(image.Rect(0, 0, W, H))
	for i := range W * H {
		for ch := range 3 {
			im.Pix[4*i+ch] = uint8(math.Round(float64(pix[3*i+ch]) * 255))
		}
		im.Pix[4*i+3] = 255
	}
	if err := writePNG(out, im); err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "generated in %.1f s; wrote %s\n", time.Since(t1).Seconds(), out)
	return nil
}
