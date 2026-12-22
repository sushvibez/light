package cli

import (
	"github.com/sushvibez/light/internal/testfix"
	"image"
	"path/filepath"
	"testing"

	"github.com/sushvibez/light/internal/testtmp"
)

// light image on the tiny Ideogram 4 pipeline: a one-shot run gives an
// image of the asked size, the same with -stream and -keep-loaded, another
// with -guidance 5 (at 2 steps the default schedule is 3 throughout, so
// -guidance 3 would equal it); the flags Ideogram 4 does not take are refused.
func TestImageCommandTinyIdeogram4(t *testing.T) {
	testfix.Need(t)
	var pipe = testfix.Path("../diffusion/testdata/ideogram4-tiny/pipe")
	dir := testtmp.Dir(t)
	args := []string{"-device", "cpu", "-steps", "2", "-width", "24", "-height", "32", "-seed", "0"}
	run := func(extra ...string) (image.Image, error) {
		out := filepath.Join(dir, "one.png")
		a := append(append(append([]string{}, args...), extra...), "-o", out, pipe, "a red cube on a blue table")
		if log, err := captureStderr(t, func() error { return cmdImage(a) }); err != nil {
			t.Logf("%s", log)
			return nil, err
		}
		return readPNG(t, out), nil
	}
	same := func(a, b image.Image) bool {
		if a.Bounds() != b.Bounds() {
			return false
		}
		for y := a.Bounds().Min.Y; y < a.Bounds().Max.Y; y++ {
			for x := a.Bounds().Min.X; x < a.Bounds().Max.X; x++ {
				if a.At(x, y) != b.At(x, y) {
					return false
				}
			}
		}
		return true
	}
	base, err := run()
	if err != nil {
		t.Fatal(err)
	}
	if b := base.Bounds(); b.Dx() != 24 || b.Dy() != 32 {
		t.Fatalf("image %v, want 24 x 32", b)
	}
	for _, extra := range [][]string{{"-stream"}, {"-keep-loaded"}} {
		im, err := run(extra...)
		if err != nil {
			t.Fatal(err)
		}
		if !same(im, base) {
			t.Errorf("%v gives another image", extra)
		}
	}
	if im, err := run("-guidance", "5"); err != nil {
		t.Fatal(err)
	} else if same(im, base) {
		t.Error("-guidance 5 changes nothing")
	}
	for _, bad := range [][]string{{"-negative", "blurry"}, {"-image", filepath.Join(dir, "one.png")}, {"-lora", "x.safetensors"}} {
		if _, err := run(bad...); err == nil {
			t.Errorf("%v accepted", bad)
		}
	}
}
