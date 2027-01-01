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

// stableVITONOpts are light tryon's flags for -model stableviton.
type stableVITONOpts struct {
	ckpt, vae *string
	repaint   *bool
	bf16      *bool // -bf16, shared with idm-vton (addIDMVTONFlags)
	sizeSet   bool
}

func stableVITONFlags(fs *flag.FlagSet) *stableVITONOpts {
	return &stableVITONOpts{
		ckpt:    fs.String("ckpt", "", "stableviton: VITONHD.ckpt (default: download rlawjdghek/StableVITON, 10 GB)"),
		vae:     fs.String("vae", "", "stableviton: an AutoencoderKL checkpoint in ldm naming to use instead of the one in -ckpt (VITONHD_VAE_finetuning.ckpt)"),
		repaint: fs.Bool("repaint", false, "stableviton and catv2ton: keep the person's pixels outside the clothes mask (catv2ton: pasted through the softened mask, frame by frame)"),
	}
}

// check rejects StableVITON's flags with other models and other models'
// flags with StableVITON, which needs -densepose (shared with Leffa).
func (o *stableVITONOpts) check(fs *flag.FlagSet, on bool, densepose string) error {
	set := map[string]bool{}
	fs.Visit(func(f *flag.Flag) { set[f.Name] = true })
	o.sizeSet = set["size"]
	for _, n := range []string{"ckpt", "vae", "repaint"} {
		if set[n] && !on {
			if n == "repaint" {
				return fmt.Errorf("-repaint is for -model stableviton and catv2ton")
			}
			return fmt.Errorf("-%s is for -model stableviton", n)
		}
	}
	if !on {
		return nil
	}
	for _, n := range []string{"weights", "ref-once", "clip", "part", "length"} {
		if set[n] {
			return fmt.Errorf("-%s is not for -model stableviton", n)
		}
	}
	if densepose == "" {
		return fmt.Errorf("-model stableviton needs -densepose: the person's DensePose map as VITON-HD renders it (Light has no DensePose model)")
	}
	return nil
}

// tryOnStableVITON runs StableVITON on the person, its clothing-agnostic
// version (clothes grey) and the clothes mask (true: repaint) with the
// DensePose map, at 3:4 (VITON-HD's 384 x 512 by default; -size sets the
// height, multiples of 64), and writes the PNG. The images are resized to
// that size, so a 3:4 photo keeps its proportions.
func tryOnStableVITON(person, agnostic image.Image, clothes []bool, garmentPath, densePath string, o *stableVITONOpts, out, dev string, size, steps int, guidance float64, seed string) error {
	d, err := engine.PickDevice(dev)
	if err != nil {
		return err
	}
	garment, err := engine.LoadImage(garmentPath)
	if err != nil {
		return err
	}
	dp, err := engine.LoadImage(densePath)
	if err != nil {
		return err
	}
	pb, db := person.Bounds(), dp.Bounds()
	if db.Dx() != pb.Dx() || db.Dy() != pb.Dy() {
		return fmt.Errorf("-densepose is %dx%d, the person %dx%d", db.Dx(), db.Dy(), pb.Dx(), pb.Dy())
	}
	var sd uint64
	if seed != "" {
		if sd, err = strconv.ParseUint(seed, 10, 64); err != nil {
			return fmt.Errorf("-seed %q: %w", seed, err)
		}
	} else {
		sd = uint64(time.Now().UnixNano())
	}
	if !o.sizeSet {
		size = 512
	}
	H := max(64, size/64*64)
	W := max(64, H*3/4/64*64)
	t0 := time.Now()
	wdt := dtype.F32
	if o.bf16 != nil && *o.bf16 {
		wdt = dtype.BF16
	}
	m, err := models.LoadStableVITON(models.StableVITONLoadOptions{Path: *o.ckpt, VAE: *o.vae, DType: wdt}, d)
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "loaded StableVITON in %.1f s\n", time.Since(t0).Seconds())
	t1 := time.Now()
	res, err := m.Generate(models.StableVITONOptions{Person: person, Agnostic: agnostic, Mask: clothes, DensePose: dp, Garment: garment,
		Width: W, Height: H, Steps: steps, Guidance: float32(guidance), Seed: sd, Repaint: *o.repaint,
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
