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

// runTwinFlow is light image for TwinFlow-Qwen-Image (inclusionAI/TwinFlow):
// text to image in 2 steps by default (-steps 4 for the repo's other
// config), 1024 x 1024 unless -width / -height, no CFG.
func runTwinFlow(repo, prompt string, d device.Device, out string, w, h, steps int, seed uint64, s16, stream bool) error {
	if prompt == "" {
		return errors.New("TwinFlow: give a prompt (no interactive session yet)")
	}
	t0 := time.Now()
	p, err := diffusion.LoadTwinFlowQwenImage(repo, d, diffusion.TwinFlowLoadOptions{Storage16: s16, Stream: stream})
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "opened %s in %.1f s\n", repo, time.Since(t0).Seconds())
	t1 := time.Now()
	res, err := p.Generate(diffusion.TwinFlowOptions{Prompt: prompt, Width: w, Height: h, Steps: steps, Seed: seed,
		OnStep: func(i int, t float32, _ *tensor.Tensor) {
			fmt.Fprintf(os.Stderr, "step %d at t %.3f  %.1f s\n", i+1, t, time.Since(t1).Seconds())
		}})
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "generated in %.1f s (text encoder, transformer load, steps, decode)\n", time.Since(t1).Seconds())
	return diffusion.Image{Pixels: res.Image}.SavePNG(out)
}
