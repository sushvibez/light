package cli

import (
	"errors"
	"fmt"
	"image"
	"os"
	"strings"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/diffusion"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/engine"
)

// runHiDreamO1 is light image for HiDream-O1-Image and -Dev: text to
// image, or editing / subject-driven generation from the -image files, at
// the trained size closest to -width x -height (default 2048 x 2048; one
// reference image: its shape at about 2048²). The Dev model (its repo name
// has -Dev) samples 28 steps without CFG; the full model 50 UniPC steps at
// CFG 5.
func runHiDreamO1(repo, prompt string, refs []string, d device.Device, out string, w, h, steps int, guidance, shift float64, seed uint64, f32 bool) error {
	if prompt == "" {
		return errors.New("HiDream-O1-Image: give a prompt (no interactive session yet)")
	}
	var imgs []image.Image
	for _, r := range refs {
		im, err := engine.LoadImageUpright(r)
		if err != nil {
			return err
		}
		imgs = append(imgs, im)
	}
	wdt := dtype.BF16
	if f32 || d.Kind() == device.KindCPU {
		wdt = dtype.F32
	}
	t0 := time.Now()
	p, err := diffusion.LoadHiDreamO1(repo, "", d, wdt)
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "loaded %s in %.1f s\n", repo, time.Since(t0).Seconds())
	name := strings.ToLower(strings.TrimRight(repo, "/"))
	o := diffusion.HiDreamO1Options{Prompt: prompt, Refs: imgs, Width: w, Height: h, Steps: steps,
		Guidance: guidance, Shift: shift, Seed: seed, KeepAspect: len(imgs) == 1 && w == 0 && h == 0,
		Dev: strings.Contains(name, "-dev")}
	t1 := time.Now()
	last := t1
	o.OnStep = func(i, n int) { // i counts from 1 here
		now := time.Now()
		fmt.Fprintf(os.Stderr, "step %d/%d  %.1f s\n", i, n, now.Sub(last).Seconds())
		last = now
	}
	img, err := p.Generate(o)
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "generated in %.1f s\n", time.Since(t1).Seconds())
	return writePNG(out, img)
}
