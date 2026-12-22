package cli

import (
	"errors"
	"fmt"
	"os"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/diffusion"
	"github.com/sushvibez/light/tensor"
)

// runPixelGen is light image for PixelGen (BiliSakura/PixelGen-diffusers):
// PixelGen-XL-16-256 makes a 256 x 256 ImageNet class (the prompt is a
// class id or name, e.g. "golden retriever"); PixelGen-XXL-16-512-t2i a
// 512 x 512 image from text. The size is fixed by the checkpoint.
func runPixelGen(repo, prompt, negative string, d device.Device, out string, steps int, guidance float64, seed uint64, s16 bool) error {
	if prompt == "" {
		return errors.New("PixelGen: give a prompt (a class id or name for PixelGen-XL; no interactive session yet)")
	}
	t0 := time.Now()
	p, err := diffusion.LoadPixelGen(repo, d, diffusion.PixelGenLoadOptions{Storage16: s16})
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "opened %s in %.1f s\n", repo, time.Since(t0).Seconds())
	o := diffusion.PixelGenOptions{Steps: steps, Guidance: guidance, Seed: seed}
	if p.Transformer.Text {
		o.Prompt, o.NegativePrompt = prompt, negative
	} else {
		c, err := p.ResolveClass(prompt)
		if err != nil {
			return err
		}
		o.Class = c
		fmt.Fprintf(os.Stderr, "class %d: %s\n", c, p.Labels[c])
	}
	t1 := time.Now()
	o.OnStep = func(i int, t float32, _ *tensor.Tensor) {
		fmt.Fprintf(os.Stderr, "step %d at t %.3f  %.1f s\n", i+1, t, time.Since(t1).Seconds())
	}
	img, err := p.Generate(o)
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "generated in %.1f s\n", time.Since(t1).Seconds())
	return diffusion.Image{Pixels: img}.SavePNG(out)
}
