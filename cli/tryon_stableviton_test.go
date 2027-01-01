package cli

import (
	"image"
	_ "image/png"
	"os"
	"path/filepath"
	"testing"

	"github.com/sushvibez/light/internal/testfix"
	"github.com/sushvibez/light/internal/testtmp"
)

// TestTryOnStableVITONTiny runs light tryon -model stableviton on the tiny
// checkpoint with its own mask, in F32 and with -bf16 (the BF16 pictures'
// accuracy is models.TestStableVITONTinyBF16's).
func TestTryOnStableVITONTiny(t *testing.T) {
	testfix.Need(t)
	sv := testfix.Path("../diffusion/testdata/stableviton-tiny/")
	dir := testtmp.Dir(t)
	for _, bf16 := range []bool{false, true} {
		out := filepath.Join(dir, "f32.png")
		args := []string{"-model", "stableviton", "-device", "cpu", "-ckpt", sv + "model.safetensors", "-densepose", sv + "densepose.png",
			"-mask", sv + "mask.png", "-size", "128", "-steps", "5", "-seed", "1"}
		if bf16 {
			out = filepath.Join(dir, "bf16.png")
			args = append(args, "-bf16")
		}
		args = append(args, "-o", out, sv+"person.png", sv+"garment.png")
		if err := cmdTryOn(args); err != nil {
			t.Fatalf("bf16 %v: %v", bf16, err)
		}
		f, err := os.Open(out)
		if err != nil {
			t.Fatal(err)
		}
		cfg, _, err := image.DecodeConfig(f)
		f.Close()
		if err != nil {
			t.Fatal(err)
		}
		if cfg.Width != 64 || cfg.Height != 128 {
			t.Errorf("bf16 %v: %dx%d, want 64x128", bf16, cfg.Width, cfg.Height)
		}
	}
	// -bf16 stays refused for the models that do not take it.
	if err := cmdTryOn([]string{"-model", "leffa", "-bf16", sv + "person.png", sv + "garment.png"}); err == nil {
		t.Error("-bf16 with leffa: no error")
	}
}
