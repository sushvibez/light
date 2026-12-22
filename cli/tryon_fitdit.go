package cli

import (
	"fmt"
	"image"
	"math"
	"os"
	"strconv"
	"time"

	"github.com/sushvibez/light/diffusion"
	"github.com/sushvibez/light/engine"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/tensor"
)

// FitDiT (CC BY-NC-SA 4.0: non-commercial use only; gated on the Hub).
const fitditRepo = "BoyuanJiang/FitDiT"

// fitditPad is FitDiT's demo pad_and_resize: img fitted inside w x h
// (Lanczos), centred on a pad-coloured canvas; returns the canvas as RGB
// bytes and the left / top padding.
func fitditPad(img image.Image, w, h int, pad uint8) ([]uint8, int, int) {
	rgb, iw, ih := models.ImageRGB(img)
	rw, rh := w, int(math.Round(float64(ih)*float64(w)/float64(iw)))
	if float64(w)/float64(iw) >= float64(h)/float64(ih) {
		rw, rh = int(math.Round(float64(iw)*float64(h)/float64(ih))), h
	}
	rw, rh = max(1, min(w, rw)), max(1, min(h, rh))
	rs := models.ResizeRGBLanczos(rgb, iw, ih, rw, rh)
	px, py := (w-rw+1)/2, (h-rh+1)/2
	out := make([]uint8, 3*w*h)
	for i := range out {
		out[i] = pad
	}
	for y := range rh {
		copy(out[3*((py+y)*w+px):3*((py+y)*w+px+rw)], rs[3*y*rw:3*(y+1)*rw])
	}
	return out, px, py
}

func rgbImage(rgb []uint8, w, h int) *image.RGBA {
	im := image.NewRGBA(image.Rect(0, 0, w, h))
	for i := range w * h {
		copy(im.Pix[4*i:4*i+3], rgb[3*i:3*i+3])
		im.Pix[4*i+3] = 255
	}
	return im
}

// tryOnFitDiT runs FitDiT as its demo does: the person, garment, mask and
// pose image padded to 3:4 at size pixels tall (768 x 1024, 1152 x 1536
// or 1536 x 2048 are FitDiT's resolutions), then the try-on unpadded and
// resized back to the person's size. The pose image is DWPose's skeleton
// of the person (FitDiT's preprocess/dwpose), which Light does not make;
// clothes is the area to repaint (FitDiT's own mask comes from its human
// parser and the DWPose keypoints, a relaxed box around the garment area).
func tryOnFitDiT(person image.Image, garmentPath, posePath string, clothes []bool, repo, out, dev string, size, steps int, guidance float64, seed string) error {
	if posePath == "" {
		return fmt.Errorf("-model fitdit needs -pose: the person's DWPose skeleton image (FitDiT's preprocess/dwpose renders it; Light cannot)")
	}
	d, err := engine.PickDevice(dev)
	if err != nil {
		return err
	}
	garment, err := engine.LoadImage(garmentPath)
	if err != nil {
		return err
	}
	pose, err := engine.LoadImage(posePath)
	if err != nil {
		return err
	}
	pb := person.Bounds()
	pw, ph := pb.Dx(), pb.Dy()
	if pose.Bounds().Dx()*ph != pose.Bounds().Dy()*pw {
		fmt.Fprintf(os.Stderr, "warning: the pose image (%dx%d) is not the person's shape (%dx%d)\n", pose.Bounds().Dx(), pose.Bounds().Dy(), pw, ph)
	}
	var sd uint64
	if seed != "" {
		if sd, err = strconv.ParseUint(seed, 10, 64); err != nil {
			return fmt.Errorf("-seed %q: %w", seed, err)
		}
	} else {
		sd = uint64(time.Now().UnixNano())
	}
	H := max(16, size/16*16)
	W := max(16, H*3/4/16*16)
	prgb, padX, padY := fitditPad(person, W, H, 255)
	grgb, _, _ := fitditPad(garment, W, H, 255)
	posergb, _, _ := fitditPad(pose, W, H, 0)
	mimg := image.NewGray(image.Rect(0, 0, pw, ph))
	for i, c := range clothes {
		if c {
			mimg.Pix[i] = 255
		}
	}
	mrgb, _, _ := fitditPad(mimg, W, H, 0)
	mask := make([]float32, W*H)
	for i := range mask {
		mask[i] = float32(mrgb[3*i]) / 255
	}
	t0 := time.Now()
	p, err := diffusion.LoadFitDiT(repo, d, diffusion.FitDiTLoadOptions{Storage16: true})
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "loaded FitDiT in %.1f s\n", time.Since(t0).Seconds())
	t1 := time.Now()
	res, err := p.Generate(diffusion.FitDiTOptions{Person: rgbImage(prgb, W, H), Garment: rgbImage(grgb, W, H),
		Pose: rgbImage(posergb, W, H), Mask: mask, Width: W, Height: H, Steps: steps, Guidance: float32(guidance), Seed: sd,
		OnStep: stepPrinter("")})
	fmt.Fprintln(os.Stderr)
	if err != nil {
		return err
	}
	pix := tensor.MustSlice[float32](res.Image) // (1, 3, H, W)
	full := make([]uint8, 3*W*H)
	for c := range 3 {
		for i := range W * H {
			full[3*i+c] = uint8(math.Round(float64(pix[c*W*H+i]) * 255))
		}
	}
	// unpad_and_resize: crop the padding, back to the person's size.
	cw, ch := W-2*padX, H-2*padY
	crop := make([]uint8, 3*cw*ch)
	for y := range ch {
		copy(crop[3*y*cw:3*(y+1)*cw], full[3*((padY+y)*W+padX):3*((padY+y)*W+padX+cw)])
	}
	if err := writePNG(out, rgbImage(models.ResizeRGBLanczos(crop, cw, ch, pw, ph), pw, ph)); err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "generated in %.1f s; wrote %s\n", time.Since(t1).Seconds(), out)
	return nil
}
