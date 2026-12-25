package cli

import (
	"errors"
	"fmt"
	"os"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/diffusion"
	"github.com/sushvibez/light/dtype"
)

// runBitDance is light image for BitDance-14B-64x / -16x: text to image at
// one of the release's sizes (default 1024 x 1024), -steps head sampling
// steps per token patch (default 50), -guidance classifier-free guidance
// (default 7.5).
func runBitDance(repo, prompt string, d device.Device, out string, w, h, steps int, guidance float64, seed uint64, f32 bool) error {
	if prompt == "" {
		return errors.New("BitDance: give a prompt (no interactive session yet)")
	}
	wdt := dtype.BF16
	if f32 || d.Kind() == device.KindCPU {
		wdt = dtype.F32
	}
	t0 := time.Now()
	p, err := diffusion.LoadBitDance(repo, d, wdt)
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "loaded %s in %.1f s (%d tokens per step)\n", repo, time.Since(t0).Seconds(), p.P)
	t1 := time.Now()
	last, lastI := t1, 0
	o := diffusion.BitDanceOptions{Prompt: prompt, Width: w, Height: h, Steps: steps, Guidance: guidance, Seed: seed,
		OnStep: func(i, n int) {
			if i == n || i%8 == 0 {
				now := time.Now()
				fmt.Fprintf(os.Stderr, "step %d/%d  %.2f s/step\n", i, n, now.Sub(last).Seconds()/float64(i-lastI))
				last, lastI = now, i
			}
		}}
	img, err := p.Generate(o)
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "generated in %.1f s\n", time.Since(t1).Seconds())
	return writePNG(out, img)
}
