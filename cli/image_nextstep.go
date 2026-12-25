package cli

import (
	"errors"
	"fmt"
	"os"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/diffusion"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/engine"
	"github.com/sushvibez/light/models"
)

// runNextStep is light image for NextStep-1.1 (text to image, default
// 512 x 512) and NextStep-1-Large-Edit (-image: the reference, cropped as
// its card does to the closest of its aspect ratios at about 512² pixels,
// or max(-width, -height)², which should be a multiple of 256 for sides in
// whole tokens; the output takes the crop's size). -steps, -guidance, -shift and -negative
// replace the release's card settings (1.1: 28 steps, CFG 7.5, shift 1;
// Edit: 50 steps, CFG 7.5, image CFG 2, shift 3.2).
func runNextStep(repo, prompt, negative string, refs []string, d device.Device, out string, w, h, steps int, guidance, shift float64, seed uint64, f32 bool) error {
	if prompt == "" {
		return errors.New("NextStep: give a prompt (no interactive session yet)")
	}
	if len(refs) > 1 {
		return errors.New("NextStep: one -image at most")
	}
	wdt := dtype.BF16
	if f32 || d.Kind() == device.KindCPU {
		wdt = dtype.F32
	}
	o := diffusion.NextStepOptions{Prompt: prompt, Width: w, Height: h, Steps: steps, Guidance: guidance, Shift: shift, Seed: seed}
	if negative != "" {
		o.Negative = &negative
	}
	if len(refs) == 1 {
		im, err := engine.LoadImageUpright(refs[0])
		if err != nil {
			return err
		}
		size := 512
		if w != 0 || h != 0 {
			size = max(w, h)
		}
		rgb, rw, rh, err := models.NextStepCrop(im, size)
		if err != nil {
			return err
		}
		o.Ref = rgbImage(rgb, rw, rh)
		o.Width, o.Height = 0, 0 // the output takes the crop's size
	}
	t0 := time.Now()
	p, err := diffusion.LoadNextStep(repo, d, wdt)
	if err != nil {
		return err
	}
	if len(refs) == 1 && !p.Edit {
		fmt.Fprintln(os.Stderr, "note: -image with a text-to-image release (NextStep-1-Large-Edit is the editing one)")
	}
	fmt.Fprintf(os.Stderr, "loaded %s in %.1f s\n", repo, time.Since(t0).Seconds())
	t1 := time.Now()
	last, lastI := t1, 0
	o.OnStep = func(i, n int) {
		if i == n || i%64 == 0 {
			now := time.Now()
			fmt.Fprintf(os.Stderr, "token %d/%d  %.2f s/token\n", i, n, now.Sub(last).Seconds()/float64(i-lastI))
			last, lastI = now, i
		}
	}
	img, err := p.Generate(o)
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "generated in %.1f s\n", time.Since(t1).Seconds())
	return writePNG(out, img)
}
