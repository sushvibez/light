package models

import (
	"bytes"
	"image"
	"math/rand/v2"
	"testing"
)

// TestRGBBytes compares rgbBytes' loops for the decoders' types with the one
// over the Image interface, on sub-images large enough for several cores.
func TestRGBBytes(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	fill := func(ps ...[]uint8) {
		for _, p := range ps {
			for i := range p {
				p[i] = uint8(rng.Uint32())
			}
		}
	}
	full, sub := image.Rect(0, 0, 211, 190), image.Rect(3, 5, 202, 188)
	rgba, nrgba := image.NewRGBA(full), image.NewNRGBA(full)
	fill(rgba.Pix, nrgba.Pix)
	for i := 3; i < len(nrgba.Pix); i += 8 {
		nrgba.Pix[i] = 255
	}
	ycc := image.NewYCbCr(full, image.YCbCrSubsampleRatio420)
	fill(ycc.Y, ycc.Cb, ycc.Cr)
	for _, img := range []image.Image{rgba.SubImage(sub), nrgba.SubImage(sub), ycc.SubImage(sub)} {
		got, w, h := rgbBytes(img)
		want, _, _ := rgbBytes(struct{ image.Image }{img}) // hides the type
		if w != sub.Dx() || h != sub.Dy() || !bytes.Equal(got, want) {
			t.Errorf("%T: %d x %d, the bytes differ from the plain loop's", img, w, h)
		}
	}
}
