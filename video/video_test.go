package video

import (
	"bytes"
	"encoding/binary"
	"image"
	"image/color"
	"image/gif"
	"image/jpeg"
	"math"
	"os"
	"path/filepath"
	"testing"
)

// testFrames is n frames of a smooth gradient with a square moving across.
func testFrames(n, w, h int) []image.Image {
	var out []image.Image
	for i := range n {
		im := image.NewRGBA(image.Rect(0, 0, w, h))
		for y := range h {
			for x := range w {
				c := color.RGBA{uint8(255 * x / w), uint8(255 * y / h), uint8(40 * i), 255}
				if x >= 4+3*i && x < 14+3*i && y >= 4 && y < 14 {
					c = color.RGBA{250, 250, 30, 255}
				}
				im.Set(x, y, c)
			}
		}
		out = append(out, im)
	}
	return out
}

// meanDiff is the mean absolute 8-bit channel difference of a and b.
func meanDiff(a, b image.Image) float64 {
	r := a.Bounds()
	s := 0.0
	for y := r.Min.Y; y < r.Max.Y; y++ {
		for x := r.Min.X; x < r.Max.X; x++ {
			r1, g1, b1, _ := a.At(x, y).RGBA()
			r2, g2, b2, _ := b.At(x-r.Min.X+b.Bounds().Min.X, y-r.Min.Y+b.Bounds().Min.Y).RGBA()
			for _, d := range [][2]uint32{{r1, r2}, {g1, g2}, {b1, b2}} {
				s += math.Abs(float64(d[0]>>8) - float64(d[1]>>8))
			}
		}
	}
	return s / float64(3*r.Dx()*r.Dy())
}

// The AVI parses back: RIFF / hdrl / strl headers with the frame count, size
// and rate, a movi list whose 00dc chunks the idx1 entries point at, and
// JPEGs that decode to the frames.
func TestAVIRoundTrip(t *testing.T) {
	const n, w, h = 6, 64, 48
	frames := testFrames(n, w, h)
	path := filepath.Join(t.TempDir(), "clip.avi")
	if err := Save(path, frames, 16); err != nil {
		t.Fatal(err)
	}
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	u32 := func(off int) uint32 { return binary.LittleEndian.Uint32(b[off:]) }
	fcc := func(off int) string { return string(b[off : off+4]) }
	if fcc(0) != "RIFF" || fcc(8) != "AVI " || int(u32(4)) != len(b)-8 {
		t.Fatalf("RIFF header: %q %q size %d of %d", fcc(0), fcc(8), u32(4), len(b))
	}
	if fcc(12) != "LIST" || fcc(20) != "hdrl" || fcc(24) != "avih" || fcc(100) != "strh" || fcc(108) != "vids" || fcc(112) != "MJPG" || fcc(164) != "strf" {
		t.Fatal("hdrl layout")
	}
	if u32(32) != 62500 || u32(48) != n || u32(64) != w || u32(68) != h || u32(128) != 1 || u32(132) != 16 || u32(140) != n {
		t.Fatalf("avih / strh: µs %d frames %d %dx%d scale %d rate %d length %d", u32(32), u32(48), u32(64), u32(68), u32(128), u32(132), u32(140))
	}
	movi := 12 + 8 + int(u32(16)) // after hdrl
	if fcc(movi) != "LIST" || fcc(movi+8) != "movi" {
		t.Fatalf("no movi list at %d", movi)
	}
	idx := movi + 8 + int(u32(movi+4))
	if fcc(idx) != "idx1" || int(u32(idx+4)) != 16*n || idx+8+16*n != len(b) {
		t.Fatalf("idx1 at %d: %q, %d bytes", idx, fcc(idx), u32(idx+4))
	}
	for i := range n {
		e := idx + 8 + 16*i
		off, size := movi+8+int(u32(e+8)), int(u32(e+12))
		if fcc(e) != "00dc" || u32(e+4) != 0x10 || fcc(off) != "00dc" || int(u32(off+4)) != size {
			t.Fatalf("frame %d: index entry / chunk mismatch", i)
		}
		img, err := jpeg.Decode(bytes.NewReader(b[off+8 : off+8+size]))
		if err != nil {
			t.Fatalf("frame %d: %v", i, err)
		}
		d := meanDiff(frames[i], img)
		t.Logf("frame %d: %d bytes, mean |diff| %.2f / 255", i, size, d)
		if d > 4 { // quality 90, 4:2:0 chroma
			t.Errorf("frame %d: mean |diff| %.2f / 255", i, d)
		}
	}
}

func TestFPSRational(t *testing.T) {
	for fps, want := range map[float64][2]uint32{16: {16, 1}, 24: {24, 1}, 29.97: {2997, 100}, 23.976: {2997, 125}, 12.5: {25, 2}} {
		if r, s := fpsRational(fps); r != want[0] || s != want[1] {
			t.Errorf("fps %v: %d/%d, want %d/%d", fps, r, s, want[0], want[1])
		}
	}
}

// The GIF decodes to the frames (dithered to 256 colours), looping, with
// delays averaging 1/fps.
func TestGIFRoundTrip(t *testing.T) {
	const n, w, h = 6, 64, 48
	frames := testFrames(n, w, h)
	path := filepath.Join(t.TempDir(), "clip.gif")
	if err := Save(path, frames, 24); err != nil {
		t.Fatal(err)
	}
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	g, err := gif.DecodeAll(f)
	if err != nil {
		t.Fatal(err)
	}
	if len(g.Image) != n || g.LoopCount != 0 || g.Config.Width != w || g.Config.Height != h {
		t.Fatalf("%d frames, loop %d, %dx%d", len(g.Image), g.LoopCount, g.Config.Width, g.Config.Height)
	}
	total := 0
	for i, im := range g.Image {
		total += g.Delay[i]
		d := meanDiff(frames[i], im)
		t.Logf("frame %d: mean |diff| %.2f / 255", i, d)
		if d > 6 {
			t.Errorf("frame %d: mean |diff| %.2f / 255", i, d)
		}
	}
	if total != 25 { // 6 frames at 24 fps: 0.25 s
		t.Errorf("delays %v sum to %d cs, want 25", g.Delay, total)
	}
}

func TestCreateErrors(t *testing.T) {
	dir := t.TempDir()
	if _, err := Create(filepath.Join(dir, "clip"), 8, 8, 16); err == nil {
		t.Error("no extension: want an error")
	}
	a, err := Create(filepath.Join(dir, "clip.avi"), 8, 8, 16)
	if err != nil {
		t.Fatal(err)
	}
	if err := a.AddFrame(image.NewRGBA(image.Rect(0, 0, 9, 8))); err == nil {
		t.Error("wrong frame size: want an error")
	}
	if err := a.Close(); err != nil {
		t.Fatal(err)
	}
}

// With ffmpeg on PATH: an H.264 MP4 of an odd-sized clip (padded to even).
func TestFFmpegMP4(t *testing.T) {
	if !HaveFFmpeg() {
		t.Skip("ffmpeg not on PATH")
	}
	path := filepath.Join(t.TempDir(), "clip.mp4")
	if err := Save(path, testFrames(6, 33, 17), 16); err != nil {
		t.Fatal(err)
	}
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if len(b) < 12 || string(b[4:8]) != "ftyp" {
		t.Fatalf("not an MP4 (%d bytes)", len(b))
	}
}

// With LIGHT_VIDEO_OUT set: clip.avi / clip.gif (and clip.mp4 with ffmpeg)
// of 24 frames, 160 x 96 at 16 fps, written there for an outside player or
// prober (ffprobe, PyAV).
func TestWriteClips(t *testing.T) {
	dir := os.Getenv("LIGHT_VIDEO_OUT")
	if dir == "" {
		t.Skip("LIGHT_VIDEO_OUT not set")
	}
	exts := []string{".avi", ".gif"}
	if HaveFFmpeg() {
		exts = append(exts, ".mp4")
	}
	for _, ext := range exts {
		if err := Save(filepath.Join(dir, "clip"+ext), testFrames(24, 160, 96), 16); err != nil {
			t.Fatal(err)
		}
	}
}
