package cli

import (
	"path/filepath"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/internal/testtmp"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// light image on the tiny BitDance release (scripts/verify/ref_bitdance_tiny.py):
// the PNG is the release's image of the same prompt, seed, steps and
// guidance, to a level at most.
func TestImageCommandTinyBitDance(t *testing.T) {
	dir := "../diffusion/testdata/bitdance-tiny"
	ref, _, err := safetensors.LoadFiles([]string{filepath.Join(dir, "ref.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	out := filepath.Join(testtmp.Dir(t), "b.png")
	if log, err := captureStderr(t, func() error {
		return cmdImage([]string{"-device", "cpu", "-steps", "3", "-guidance", "4", "-seed", "11", "-width", "12", "-height", "8", "-o", out, dir, "a red fox in the snow"})
	}); err != nil {
		t.Fatalf("%v\n%s", err, log)
	}
	img := readPNG(t, out)
	if b := img.Bounds(); b.Dx() != 12 || b.Dy() != 8 {
		t.Fatalf("image %v, want 12 x 8", b)
	}
	want := tensor.MustSlice[float32](ref["cfg.image"])
	worst := 0
	for y := range 8 {
		for x := range 12 {
			r, g, b, _ := img.At(x, y).RGBA()
			for c, v := range []uint32{r >> 8, g >> 8, b >> 8} {
				w := int(min(max(127.5*want[(c*8+y)*12+x]+128, 0), 255))
				worst = max(worst, abs(int(v)-w))
			}
		}
	}
	if worst > 1 {
		t.Errorf("pixels differ from the release's by up to %d", worst)
	}
	if err := cmdImage([]string{"-device", "cpu", "-o", out, dir}); err == nil {
		t.Error("no error without a prompt")
	}
}
