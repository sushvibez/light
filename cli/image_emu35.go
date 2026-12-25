package cli

import (
	"errors"
	"fmt"
	"image"
	"os"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/diffusion"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/engine"
)

// runEmu35 is light image for Emu3.5-Image and Emu3.5: text to image at
// -width x -height (rounded to 16; default 1168 x 880), or any to image
// from the -image files (the output takes the last one's token grid), one
// token at a time with guidance (default 5, 3 with images; the release
// suggests 2 for Emu3.5).
func runEmu35(repo, prompt string, refs []string, d device.Device, out string, w, h int, guidance float64, seed uint64, f32 bool) error {
	if prompt == "" {
		return errors.New("Emu3.5: give a prompt (no interactive session yet)")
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
	p, err := diffusion.LoadEmu35(repo, "", d, wdt)
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "loaded %s in %.1f s\n", repo, time.Since(t0).Seconds())
	t1 := time.Now()
	last, lastN := t1, 0
	r := diffusion.Emu35Request{Prompt: prompt, Refs: imgs, Width: w, Height: h, Guidance: guidance, Seed: seed,
		OnToken: func(n, total int) {
			if n%256 == 0 {
				now := time.Now()
				fmt.Fprintf(os.Stderr, "token %d (image about %d)  %.3f s/token\n", n, total, now.Sub(last).Seconds()/float64(n-lastN))
				last, lastN = now, n
			}
		}}
	img, err := p.Generate(r)
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "generated in %.1f s\n", time.Since(t1).Seconds())
	return writePNG(out, img)
}
