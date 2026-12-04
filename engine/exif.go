package engine

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"image"
	"image/draw"
	"os"
)

// LoadImageUpright is LoadImage with a JPEG's EXIF orientation applied, as
// diffusers' load_image does: a phone's photo comes out the way it is shown.
func LoadImageUpright(path string) (image.Image, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	img, format, err := image.Decode(bytes.NewReader(b))
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	if format == "jpeg" {
		img = orient(img, jpegOrientation(b))
	}
	return img, nil
}

// jpegOrientation is the EXIF orientation (1 to 8) of a JPEG file, 1 when
// there is none.
func jpegOrientation(b []byte) int {
	for p := 2; p+4 <= len(b) && b[p] == 0xff; {
		marker, n := b[p+1], int(binary.BigEndian.Uint16(b[p+2:]))
		if marker == 0xda || n < 2 || p+2+n > len(b) { // the scan: no header after it
			return 1
		}
		seg := b[p+4 : p+2+n]
		if tiff, ok := bytes.CutPrefix(seg, []byte("Exif\x00\x00")); marker == 0xe1 && ok {
			return tiffOrientation(tiff)
		}
		p += 2 + n
	}
	return 1
}

func tiffOrientation(t []byte) int {
	if len(t) < 8 {
		return 1
	}
	var bo binary.ByteOrder = binary.LittleEndian
	if t[0] == 'M' {
		bo = binary.BigEndian
	}
	ifd := uint64(bo.Uint32(t[4:]))
	if ifd+2 > uint64(len(t)) {
		return 1
	}
	e := t[ifd+2:]
	for range bo.Uint16(t[ifd:]) {
		if len(e) < 12 {
			return 1
		}
		if bo.Uint16(e) == 0x0112 {
			if o := int(bo.Uint16(e[8:])); o >= 1 && o <= 8 {
				return o
			}
			return 1
		}
		e = e[12:]
	}
	return 1
}

// orient turns and mirrors an image stored with EXIF orientation o.
func orient(img image.Image, o int) image.Image {
	if o <= 1 {
		return img
	}
	b := img.Bounds()
	w, h := b.Dx(), b.Dy()
	src := image.NewRGBA(image.Rect(0, 0, w, h))
	draw.Draw(src, src.Bounds(), img, b.Min, draw.Src)
	W, H := w, h
	if o >= 5 {
		W, H = h, w
	}
	dst := image.NewRGBA(image.Rect(0, 0, W, H))
	for y := range H {
		for x := range W {
			sx, sy := x, y
			if o >= 5 {
				sx, sy = y, x
			}
			if o == 2 || o == 3 || o == 7 || o == 8 {
				sx = w - 1 - sx
			}
			if o == 3 || o == 4 || o == 6 || o == 7 {
				sy = h - 1 - sy
			}
			copy(dst.Pix[dst.PixOffset(x, y):][:4], src.Pix[src.PixOffset(sx, sy):][:4])
		}
	}
	return dst
}
