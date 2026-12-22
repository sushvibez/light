package cli

import (
	"github.com/sushvibez/light/internal/testtmp"
	"image"
	"image/png"
	"os"
	"path/filepath"
	"testing"
)

// writeTestPNG writes a w x h gradient PNG and returns its path.
func writeTestPNG(t *testing.T, dir, name string, w, h int) string {
	t.Helper()
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for i := range w * h {
		img.Pix[i*4], img.Pix[i*4+1], img.Pix[i*4+2], img.Pix[i*4+3] = uint8(i*7), uint8(i*13), uint8(255-i*5), 255
	}
	p := filepath.Join(dir, name)
	f, err := os.Create(p)
	if err != nil {
		t.Fatal(err)
	}
	if err := png.Encode(f, img); err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	return p
}

func pngSize(t *testing.T, p string) (int, int) {
	t.Helper()
	f, err := os.Open(p)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	c, err := png.DecodeConfig(f)
	if err != nil {
		t.Fatal(err)
	}
	return c.Width, c.Height
}

// TestUpscaleStylizeCLI runs light upscale and light stylize end to end on
// the tiny reference weights (CPU): an image each, and a short -bench.
func TestUpscaleStylizeCLI(t *testing.T) {
	dir := testtmp.Dir(t)
	in := writeTestPNG(t, dir, "in.png", 12, 8)
	const td = "../models/testdata/"

	out := filepath.Join(dir, "up.png")
	if err := cmdUpscale([]string{"-device", "cpu", "-model", "fsrcnn-x2", "-weights", td + "sr-tiny/fsrcnn_x2.pth", in, out}); err != nil {
		t.Fatal(err)
	}
	if w, h := pngSize(t, out); w != 24 || h != 16 {
		t.Errorf("fsrcnn-x2: %dx%d, want 24x16", w, h)
	}
	if err := cmdUpscale([]string{"-device", "cpu", "-model", "realesr-animevideov3", "-weights", td + "sr-tiny/srvgg_x4.pth", in, out}); err != nil {
		t.Fatal(err)
	}
	if w, h := pngSize(t, out); w != 48 || h != 32 {
		t.Errorf("srvgg x4: %dx%d, want 48x32", w, h)
	}
	if err := cmdUpscale([]string{"-device", "cpu", "-model", "espcn-x2", "-weights", td + "sr-tiny/espcn_x2.pth", "-bench", "2", "-bench-size", "32x24"}); err != nil {
		t.Fatal(err)
	}

	out = filepath.Join(dir, "cin.png")
	if err := cmdStylize([]string{"-device", "cpu", "-model", "cin", "-weights", td + "cin-tiny/model.pth", "-styles", "0,2", "-mix", "0.3", in, out}); err != nil {
		t.Fatal(err)
	}
	if w, h := pngSize(t, out); w != 12 || h != 8 {
		t.Errorf("cin: %dx%d, want 12x8", w, h)
	}
	if err := cmdStylize([]string{"-device", "cpu", "-model", "cin", "-weights", td + "cin-tiny/model.pth", "-styles", "0,1,2", "-blend", "0.2,0.3,0.5", "-bench", "2", "-bench-size", "32x24"}); err != nil {
		t.Fatal(err)
	}
	// AdaIN's encoder pools three times and its last conv pads by one, so
	// the content needs about 16 rows and columns or more.
	style := writeTestPNG(t, dir, "style.png", 20, 18)
	in = writeTestPNG(t, dir, "content.png", 32, 24)
	out = filepath.Join(dir, "adain.png")
	ad := []string{"-device", "cpu", "-model", "adain", "-vgg", td + "adain-tiny/vgg.pth", "-decoder", td + "adain-tiny/decoder.pth"}
	if err := cmdStylize(append(ad, "-style", style+","+in, "-mix", "0.5", "-alpha", "0.7", in, out)); err != nil {
		t.Fatal(err)
	}
	if w, h := pngSize(t, out); w != 32 || h != 24 {
		t.Errorf("adain: %dx%d, want 32x24", w, h)
	}
	if err := cmdStylize(append(ad, "-bench", "2", "-bench-size", "40x24")); err != nil {
		t.Fatal(err)
	}
}
