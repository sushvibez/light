package cli

import (
	"flag"
	"fmt"
	"image"
	"math"
	"os"
	"strconv"
	"time"

	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/engine"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/tensor"
)

// idmVTONFlags are the flags only -model idm-vton takes (it shares
// -densepose with leffa and stableviton, -repo with ootd and fitdit).
type idmVTONFlags struct {
	desc *string
	bf16 *bool
}

func addIDMVTONFlags(fs *flag.FlagSet) idmVTONFlags {
	return idmVTONFlags{
		desc: fs.String("desc", "a garment", "idm-vton: the garment's description (prompts \"model is wearing <desc>\" and \"a photo of <desc>\")"),
		bf16: fs.Bool("bf16", false, "idm-vton: the two UNets in BF16; stableviton: the UNet, its spatial encoder and warp blocks in BF16 (half the memory; F32 by default)"),
	}
}

// check refuses the idm-vton flags for the other models (-bf16 is shared
// with stableviton); idm-vton needs -densepose.
func (f idmVTONFlags) check(fs *flag.FlagSet, on, stableviton bool, densepose string) error {
	set := map[string]bool{}
	fs.Visit(func(fl *flag.Flag) { set[fl.Name] = true })
	if set["desc"] && !on {
		return fmt.Errorf("-desc is for -model idm-vton")
	}
	if set["bf16"] && !on && !stableviton {
		return fmt.Errorf("-bf16 is for -model idm-vton and stableviton")
	}
	// cmdTryOn refuses the other models' flags (-weights, -ref-once, -clip,
	// -pose, StableVITON's) for idm-vton.
	if on && densepose == "" {
		return fmt.Errorf("-model idm-vton needs -densepose: a DensePose map of the person (IDM-VTON's demo renders detectron2's DensePose R50-FPN, dp_segm; Light has no DensePose model)")
	}
	return nil
}

// crop34 is the centred 3:4 crop box of a w x h picture (the demo's
// "auto-crop").
func crop34(w, h int) image.Rectangle {
	tw, th := min(w, h*3/4), min(h, w*4/3)
	x0, y0 := (w-tw)/2, (h-th)/2
	return image.Rect(x0, y0, x0+tw, y0+th)
}

func cropImage(img image.Image, r image.Rectangle) image.Image {
	b := img.Bounds()
	out := image.NewRGBA(image.Rect(0, 0, r.Dx(), r.Dy()))
	for y := range r.Dy() {
		for x := range r.Dx() {
			out.Set(x, y, img.At(b.Min.X+r.Min.X+x, b.Min.Y+r.Min.Y+y))
		}
	}
	return out
}

// tryOnIDMVTON runs IDM-VTON on the person with clothes (true: repaint):
// the person, mask and pose map centre-cropped to 3:4, size pixels tall
// (default 1024: IDM-VTON's 768 x 1024), the garment stretched to that size
// as the demo does; writes the PNG.
func tryOnIDMVTON(person image.Image, garmentPath, densePath string, clothes []bool, f idmVTONFlags, repo, out, dev string, size, steps int, guidance float64, seed string) error {
	pose, err := engine.LoadImage(densePath)
	if err != nil {
		return err
	}
	pb := person.Bounds()
	w, h := pb.Dx(), pb.Dy()
	if pose.Bounds().Dx() != w || pose.Bounds().Dy() != h {
		return fmt.Errorf("-densepose is %dx%d, the person %dx%d", pose.Bounds().Dx(), pose.Bounds().Dy(), w, h)
	}
	garment, err := engine.LoadImage(garmentPath)
	if err != nil {
		return err
	}
	r := crop34(w, h)
	mask := make([]bool, r.Dx()*r.Dy())
	for y := range r.Dy() {
		copy(mask[y*r.Dx():(y+1)*r.Dx()], clothes[(r.Min.Y+y)*w+r.Min.X:(r.Min.Y+y)*w+r.Max.X])
	}
	d, err := engine.PickDevice(dev)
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
	H := size / 8 * 8
	W := H * 3 / 4 / 8 * 8
	wdt := dtype.F32
	if *f.bf16 {
		wdt = dtype.BF16
	}
	t0 := time.Now()
	m, err := models.LoadIDMVTON(models.IDMVTONLoadOptions{Repo: repo, DType: wdt}, d)
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "loaded IDM-VTON in %.1f s\n", time.Since(t0).Seconds())
	t1 := time.Now()
	res, err := m.Generate(models.IDMVTONOptions{Person: cropImage(person, r), Garment: garment, Pose: cropImage(pose, r), Mask: mask,
		Description: *f.desc, Width: W, Height: H, Steps: steps, Guidance: float32(guidance), Seed: sd,
		OnStep: stepPrinter("")})
	fmt.Fprintln(os.Stderr)
	if err != nil {
		return err
	}
	pix := tensor.MustSlice[float32](res.Image)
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
