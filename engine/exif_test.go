package engine

import (
	"bytes"
	"encoding/binary"
	"github.com/sushvibez/light/internal/testtmp"
	"image"
	"image/color"
	"image/jpeg"
	"os"
	"path/filepath"
	"testing"
)

// Each EXIF orientation puts the stored corners where Pillow's
// ImageOps.exif_transpose does (a 3 x 2 image holding 0 1 2 / 3 4 5).
func TestOrient(t *testing.T) {
	img := image.NewGray(image.Rect(0, 0, 3, 2))
	for i := range img.Pix {
		img.Pix[i] = uint8(i)
	}
	for o, want := range map[int][]int{
		1: {0, 1, 2, 3, 4, 5}, 2: {2, 1, 0, 5, 4, 3}, 3: {5, 4, 3, 2, 1, 0}, 4: {3, 4, 5, 0, 1, 2},
		5: {0, 3, 1, 4, 2, 5}, 6: {3, 0, 4, 1, 5, 2}, 7: {5, 2, 4, 1, 3, 0}, 8: {2, 5, 1, 4, 0, 3},
	} {
		g := orient(img, o)
		w := 3
		if o >= 5 {
			w = 2
		}
		if b := g.Bounds(); b.Dx() != w || b.Dy() != 6/w {
			t.Errorf("orientation %d: %v", o, b)
			continue
		}
		for i, v := range want {
			if c := color.GrayModel.Convert(g.At(i%w, i/w)).(color.Gray); int(c.Y) != v {
				t.Errorf("orientation %d: pixel %d is %d, want %d", o, i, c.Y, v)
			}
		}
	}
}

func TestLoadImageUpright(t *testing.T) {
	var buf bytes.Buffer
	if err := jpeg.Encode(&buf, image.NewGray(image.Rect(0, 0, 48, 16)), nil); err != nil {
		t.Fatal(err)
	}
	plain := buf.Bytes()
	for _, bo := range []binary.AppendByteOrder{binary.LittleEndian, binary.BigEndian} {
		tiff := []byte("II")
		if bo == binary.AppendByteOrder(binary.BigEndian) {
			tiff = []byte("MM")
		}
		tiff = bo.AppendUint32(bo.AppendUint16(tiff, 42), 8)
		tiff = bo.AppendUint16(tiff, 1)
		tiff = bo.AppendUint32(bo.AppendUint16(bo.AppendUint16(tiff, 0x0112), 3), 1)
		tiff = bo.AppendUint32(bo.AppendUint16(bo.AppendUint16(tiff, 6), 0), 0)
		seg := append([]byte("Exif\x00\x00"), tiff...)
		file := append([]byte{0xff, 0xd8, 0xff, 0xe1}, binary.BigEndian.AppendUint16(nil, uint16(len(seg)+2))...)
		file = append(append(file, seg...), plain[2:]...)
		path := filepath.Join(testtmp.Dir(t), "a.jpg")
		if err := os.WriteFile(path, file, 0o644); err != nil {
			t.Fatal(err)
		}
		img, err := LoadImageUpright(path)
		if err != nil {
			t.Fatal(err)
		}
		if b := img.Bounds(); b.Dx() != 16 || b.Dy() != 48 {
			t.Errorf("%v: %v", bo, b)
		}
		for n := range file[:60] { // a cut or damaged header must not panic
			jpegOrientation(file[:n])
		}
	}
	if o := jpegOrientation(plain); o != 1 {
		t.Errorf("no EXIF: %d", o)
	}
}
