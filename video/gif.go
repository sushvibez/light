package video

import (
	"fmt"
	"image"
	"image/color"
	"image/draw"
	"image/gif"
	"io"
	"math"
	"sort"
)

// GIF collects frames as an animated GIF (looping forever), each
// Floyd-Steinberg dithered to its own median-cut palette (256 colours), and writes it
// on Close. Delays are in 1/100 s, rounded so the average rate is fps.
type GIF struct {
	w      io.Writer
	closer io.Closer
	fps    float64
	anim   gif.GIF
	done   bool
}

// NewGIF starts an animated GIF at fps on w.
func NewGIF(w io.Writer, fps float64) *GIF {
	return &GIF{w: w, fps: fps}
}

// AddFrame quantizes img as the next frame (all frames share the first
// frame's size).
func (g *GIF) AddFrame(img image.Image) error {
	if len(g.anim.Image) > 0 {
		b := g.anim.Image[0].Bounds()
		if err := checkSize(img, b.Dx(), b.Dy()); err != nil {
			return err
		}
	}
	b := img.Bounds()
	p := image.NewPaletted(image.Rect(0, 0, b.Dx(), b.Dy()), medianCut(img))
	draw.FloydSteinberg.Draw(p, p.Rect, img, b.Min)
	i := float64(len(g.anim.Image))
	g.anim.Image = append(g.anim.Image, p)
	g.anim.Delay = append(g.anim.Delay, int(math.Round(100*(i+1)/g.fps)-math.Round(100*i/g.fps)))
	return nil
}

// Close encodes the animation and closes the file Create opened.
func (g *GIF) Close() error {
	if g.done {
		return fmt.Errorf("video: GIF already closed")
	}
	g.done = true
	var err error
	if len(g.anim.Image) == 0 {
		err = fmt.Errorf("video: GIF has no frames")
	} else {
		err = gif.EncodeAll(g.w, &g.anim)
	}
	if g.closer != nil {
		if cerr := g.closer.Close(); err == nil {
			err = cerr
		}
	}
	return err
}

// medianCut is a 256-colour palette for img: the pixels (a sample of at
// most 1<<16) split at the median of their widest channel until there are
// 256 boxes, each box's mean a colour.
func medianCut(img image.Image) color.Palette {
	b := img.Bounds()
	stride := max(1, b.Dx()*b.Dy()/(1<<16))
	var px [][3]uint8
	for i := 0; i < b.Dx()*b.Dy(); i += stride {
		r, g, bl, _ := img.At(b.Min.X+i%b.Dx(), b.Min.Y+i/b.Dx()).RGBA()
		px = append(px, [3]uint8{uint8(r >> 8), uint8(g >> 8), uint8(bl >> 8)})
	}
	boxes := [][][3]uint8{px}
	for len(boxes) < 256 {
		best, bc, br := -1, 0, 0 // the box with the widest channel range
		for i, bx := range boxes {
			if len(bx) < 2 {
				continue
			}
			for c := range 3 {
				lo, hi := uint8(255), uint8(0)
				for _, p := range bx {
					lo, hi = min(lo, p[c]), max(hi, p[c])
				}
				if r := int(hi) - int(lo); r > br {
					best, bc, br = i, c, r
				}
			}
		}
		if best < 0 {
			break
		}
		bx := boxes[best]
		sort.Slice(bx, func(i, j int) bool { return bx[i][bc] < bx[j][bc] })
		m := len(bx) / 2
		boxes[best] = bx[:m]
		boxes = append(boxes, bx[m:])
	}
	pal := make(color.Palette, 0, 256)
	for _, bx := range boxes {
		var s [3]int
		for _, p := range bx {
			for c := range 3 {
				s[c] += int(p[c])
			}
		}
		n := max(1, len(bx))
		pal = append(pal, color.RGBA{uint8((s[0] + n/2) / n), uint8((s[1] + n/2) / n), uint8((s[2] + n/2) / n), 255})
	}
	return pal
}
