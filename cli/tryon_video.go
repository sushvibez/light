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
	"github.com/sushvibez/light/video"
)

// catv2tonArgs are `light tryon -model catv2ton`'s inputs.
type catv2tonArgs struct {
	person, garment, densepose, weights, parser, out, dev, seed string
	grow, steps, frames, slice, overlap                         int
	fps, guidance                                               float64
	repaint, noAdaCN                                            bool
}

// tryOnCatV2TON runs CatV2TON on a person video: its frames centre-cropped
// to the weights' size, each frame's clothes found by the SegFormer parser
// (dilated by -grow), the DensePose video when given, and writes the
// try-on video.
func tryOnCatV2TON(a catv2tonArgs) error {
	W, H, err := models.CatV2TONSize(a.weights)
	if err != nil {
		return err
	}
	d, err := engine.PickDevice(a.dev)
	if err != nil {
		return err
	}
	var sd uint64
	if a.seed != "" {
		if sd, err = strconv.ParseUint(a.seed, 10, 64); err != nil {
			return fmt.Errorf("-seed %q: %w", a.seed, err)
		}
	} else {
		sd = uint64(time.Now().UnixNano())
	}
	raw, err := video.ReadFrames(a.person, a.fps, a.frames)
	if err != nil {
		return err
	}
	if len(raw) < 8 {
		return fmt.Errorf("catv2ton: %d frames; it needs at least 8", len(raw))
	}
	frames := make([]image.Image, len(raw))
	for i, f := range raw {
		frames[i] = models.CatV2TONCrop(f, W, H)
	}
	var pose []image.Image
	if a.densepose != "" {
		p, err := video.ReadFrames(a.densepose, a.fps, len(frames))
		if err != nil {
			return err
		}
		if len(p) < len(frames) {
			return fmt.Errorf("-densepose: %d frames for %d", len(p), len(frames))
		}
		pose = make([]image.Image, len(frames))
		for i := range frames {
			pose[i] = models.CatV2TONCrop(p[i], W, H)
		}
	} else {
		fmt.Fprintln(os.Stderr, "no -densepose: CatV2TON runs without its PoseNet (lower quality)")
	}
	garment, err := engine.LoadImage(a.garment)
	if err != nil {
		return err
	}
	// The clothes masks, frame by frame.
	dir, err := visionSnapshot(a.parser)
	if err != nil {
		return err
	}
	t0 := time.Now()
	seg, err := models.LoadSegformer(dir, d)
	if err != nil {
		return err
	}
	r := a.grow
	if r == 0 {
		r = max(2, min(W, H)/100)
	}
	masks := make([][]bool, len(frames))
	for i, f := range frames {
		labels, _, _, err := seg.Predict(f)
		if err != nil {
			return err
		}
		m := make([]bool, W*H)
		for p, l := range labels {
			if int(l) < len(seg.Labels) && tryonClothes[seg.Labels[l]] {
				m[p] = true
			}
		}
		masks[i] = dilate(m, W, H, r)
	}
	fmt.Fprintf(os.Stderr, "clothes parsed in %.1f s (%d frames)\n", time.Since(t0).Seconds(), len(frames))
	t1 := time.Now()
	weights := a.weights
	if weights == "" {
		weights = "512-64K"
	}
	m, err := models.LoadCatV2TON(models.CatV2TONLoadOptions{Version: weights, NoPose: pose == nil}, d)
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "loaded CatV2TON (%s) in %.1f s\n", weights, time.Since(t1).Seconds())
	t2 := time.Now()
	res, err := m.Generate(models.CatV2TONOptions{Frames: frames, Masks: masks, Pose: pose, Garment: garment,
		Steps: a.steps, Guidance: float32(a.guidance), SliceFrames: a.slice, PreFrames: a.overlap, NoAdaCN: a.noAdaCN,
		Repaint: a.repaint, Seed: sd,
		OnStep: func() func(c, i, n int) {
			last := time.Now()
			return func(c, i, n int) {
				now := time.Now()
				fmt.Fprintf(os.Stderr, "clip %d step %d/%d  %.1f s\n", c+1, i+1, n, now.Sub(last).Seconds())
				last = now
			}
		}()})
	fmt.Fprintln(os.Stderr)
	if err != nil {
		return err
	}
	pix := tensor.MustSlice[float32](res.Video)
	out := make([]image.Image, len(frames))
	for t := range out {
		im := image.NewRGBA(image.Rect(0, 0, W, H))
		for i := range W * H {
			for ch := range 3 {
				im.Pix[4*i+ch] = uint8(math.Round(float64(max(0, min(1, pix[(t*W*H+i)*3+ch]))) * 255))
			}
			im.Pix[4*i+3] = 255
		}
		out[t] = im
	}
	if err := video.Save(a.out, out, a.fps); err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "generated %d frames in %d clips in %.1f s; wrote %s\n", len(out), res.Clips, time.Since(t2).Seconds(), a.out)
	return nil
}
