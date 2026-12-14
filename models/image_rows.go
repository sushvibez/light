package models

import (
	"image"
	"image/color"
	"runtime"
	"sync"
)

// overRows runs f over the rows [0, h) of a picture w wide, in bands on
// several cores when the picture is large.
func overRows(w, h int, f func(y0, y1 int)) {
	n := min(runtime.GOMAXPROCS(0), 16, h)
	if n < 2 || w*h < 1<<14 {
		f(0, h)
		return
	}
	var wg sync.WaitGroup
	for i := range n {
		wg.Add(1)
		go func() {
			defer wg.Done()
			f(i*h/n, (i+1)*h/n)
		}()
	}
	wg.Wait()
}

// rgbBytes returns img as row-major RGB bytes: the top 8 bits of what its
// colours' RGBA method gives.
func rgbBytes(img image.Image) ([]uint8, int, int) {
	b := img.Bounds()
	w, h := b.Dx(), b.Dy()
	out := make([]uint8, w*h*3)
	// The decoders' usual types without an interface call a pixel, and on
	// several cores: their At only reads, which another type need not promise.
	switch m := img.(type) {
	case *image.RGBA:
		overRows(w, h, func(y0, y1 int) {
			for y := y0; y < y1; y++ {
				src, dst := m.Pix[m.PixOffset(b.Min.X, b.Min.Y+y):], out[y*w*3:(y+1)*w*3]
				for x := range w {
					s, d := src[4*x:4*x+3:4*x+3], dst[3*x:3*x+3:3*x+3]
					d[0], d[1], d[2] = s[0], s[1], s[2]
				}
			}
		})
	case *image.NRGBA:
		overRows(w, h, func(y0, y1 int) {
			for y := y0; y < y1; y++ {
				src, dst := m.Pix[m.PixOffset(b.Min.X, b.Min.Y+y):], out[y*w*3:(y+1)*w*3]
				for x := range w {
					s, d := src[4*x:4*x+4:4*x+4], dst[3*x:3*x+3:3*x+3]
					if s[3] == 255 {
						d[0], d[1], d[2] = s[0], s[1], s[2]
						continue
					}
					r, g, bl, _ := color.NRGBA{R: s[0], G: s[1], B: s[2], A: s[3]}.RGBA()
					d[0], d[1], d[2] = uint8(r>>8), uint8(g>>8), uint8(bl>>8)
				}
			}
		})
	case *image.YCbCr:
		overRows(w, h, func(y0, y1 int) {
			for y := y0; y < y1; y++ {
				dst := out[y*w*3 : (y+1)*w*3]
				for x := range w {
					r, g, bl, _ := m.YCbCrAt(b.Min.X+x, b.Min.Y+y).RGBA()
					dst[3*x], dst[3*x+1], dst[3*x+2] = uint8(r>>8), uint8(g>>8), uint8(bl>>8)
				}
			}
		})
	default:
		for y := range h {
			for x := range w {
				r, g, bl, _ := img.At(b.Min.X+x, b.Min.Y+y).RGBA()
				i := (y*w + x) * 3
				out[i], out[i+1], out[i+2] = uint8(r>>8), uint8(g>>8), uint8(bl>>8)
			}
		}
	}
	return out, w, h
}
