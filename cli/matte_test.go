package cli

import (
	"github.com/sushvibez/light/internal/testfix"
	"github.com/sushvibez/light/internal/testtmp"
	"image"
	"image/color"
	"image/png"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestMatteHelpers(t *testing.T) {
	w, h := 10, 8
	a := make([]uint8, w*h)
	for y := 2; y <= 4; y++ {
		for x := 3; x <= 6; x++ {
			a[y*w+x] = 255
		}
	}
	r, ok := alphaBounds(a, w, h, 0, false)
	if !ok || r != image.Rect(3, 2, 7, 5) {
		t.Errorf("bounds %v %v", r, ok)
	}
	if r, _ = alphaBounds(a, w, h, 0.25, true); r.Dx() != r.Dy() || r.Dx() != 6 {
		t.Errorf("square bounds %v", r)
	}
	if _, ok := alphaBounds(make([]uint8, w*h), w, h, 0, false); ok {
		t.Error("found an object in an empty matte")
	}
	src := image.NewNRGBA(image.Rect(0, 0, 2, 1))
	copy(src.Pix, []uint8{200, 0, 0, 255, 0, 0, 200, 0})
	f := flatten(src, color.NRGBA{255, 255, 255, 255})
	if got := f.Pix; got[0] != 200 || got[3] != 255 || got[4] != 255 || got[6] != 255 || got[7] != 255 {
		t.Errorf("flatten %v", got)
	}
	c := cropNRGBA(src, image.Rect(-1, 0, 2, 2))
	if c.Bounds().Dx() != 3 || c.Pix[3] != 0 || c.Pix[4] != 200 {
		t.Errorf("crop %v", c.Pix)
	}
	if _, err := parseColour("#12ab"); err == nil {
		t.Error("short colour accepted")
	}
	if v, _ := parseColour("#12ab34"); v != (color.NRGBA{0x12, 0xab, 0x34, 255}) {
		t.Errorf("colour %v", v)
	}
}

// TestMatteCommandTiny runs light matte on the tiny BiRefNet: a cut-out at
// the image's size, the white-background and square-crop forms, the mask.
func TestMatteCommandTiny(t *testing.T) {
	testfix.Need(t)
	dir := testtmp.Dir(t)
	in := filepath.Join(dir, "pic.png")
	src := image.NewNRGBA(image.Rect(0, 0, 48, 40))
	for y := range 40 {
		for x := range 48 {
			src.Set(x, y, color.NRGBA{uint8(5 * x), uint8(6 * y), 120, 255})
		}
	}
	if err := savePNG(in, src); err != nil {
		t.Fatal(err)
	}
	w := testfix.Path("../models/testdata/birefnet-tiny/birefnet.safetensors")
	read := func(p string) image.Image {
		t.Helper()
		f, err := os.Open(p)
		if err != nil {
			t.Fatal(err)
		}
		defer f.Close()
		im, err := png.Decode(f)
		if err != nil {
			t.Fatal(err)
		}
		return im
	}
	if log, err := captureStderr(t, func() error { return cmdMatte([]string{"-device", "cpu", "-matte", w, "-mask", in}) }); err != nil {
		t.Fatalf("%v\n%s", err, log)
	}
	cut := read(filepath.Join(dir, "pic_cutout.png"))
	if _, ok := cut.(*image.NRGBA); !ok || cut.Bounds().Dx() != 48 || cut.Bounds().Dy() != 40 {
		t.Errorf("cut-out %T %v", cut, cut.Bounds())
	}
	if m := read(filepath.Join(dir, "pic_mask.png")); m.Bounds().Dx() != 48 {
		t.Errorf("mask %v", m.Bounds())
	}
	o := filepath.Join(dir, "white.png")
	log, err := captureStderr(t, func() error {
		return cmdMatte([]string{"-device", "cpu", "-matte", w, "-bg", "white", "-crop", "0.1", "-square", "-o", o, in})
	})
	if err != nil {
		t.Fatalf("%v\n%s", err, log)
	}
	im := read(o)
	// The tiny model's random matte may hold no object; then nothing is cropped.
	if b := im.Bounds(); !strings.Contains(log, "no object") && b.Dx() != b.Dy() {
		t.Errorf("square crop %v", b)
	}
	if _, _, _, a := im.At(0, 0).RGBA(); a != 0xffff {
		t.Errorf("white background not opaque: alpha %d", a)
	}
	if err := cmdMatte([]string{"-o", o, in, in}); err == nil || !strings.Contains(err.Error(), "-dir") {
		t.Errorf("-o with two images: %v", err)
	}
}
