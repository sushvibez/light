package cli

import (
	"github.com/sushvibez/light/internal/testfix"
	"path/filepath"
	"testing"

	"github.com/sushvibez/light/engine"
	"github.com/sushvibez/light/internal/testtmp"
)

// light tryon -model ootd and ootd-dc on the tiny OOTDiffusion pipeline
// (diffusion/testdata/ootd-tiny; models/ootd_test.go checks it against
// OOTDiffusion's code) with -mask: a 3:4 picture at -size.
func TestTryOnOOTDTiny(t *testing.T) {
	testfix.Need(t)
	var tiny = testfix.Path("../diffusion/testdata/ootd-tiny/")
	dir := testtmp.Dir(t)
	// The tiny repo has hd UNets only: dc's are a copy of them.
	dc := filepath.Join(dir, "repo")
	copyTree(t, tiny, dc)
	copyTree(t, tiny+"checkpoints/ootd/ootd_hd", filepath.Join(dc, "checkpoints", "ootd", "ootd_dc"))
	for _, c := range []struct{ model, repo string }{{"ootd", tiny}, {"ootd-dc", dc}} {
		out := filepath.Join(dir, c.model+".png")
		err := cmdTryOn([]string{"-model", c.model, "-repo", c.repo, "-clip", tiny + "clip", "-mask", tiny + "mask.png",
			"-size", "48", "-steps", "2", "-seed", "7", "-guidance", "1.5", "-device", "cpu", "-o", out,
			tiny + "person.png", tiny + "garment.png"})
		if err != nil {
			t.Fatalf("%s: %v", c.model, err)
		}
		img, err := engine.LoadImage(out)
		if err != nil {
			t.Fatal(err)
		}
		if b := img.Bounds(); b.Dx() != 32 || b.Dy() != 48 {
			t.Errorf("%s: %dx%d, want 32x48", c.model, b.Dx(), b.Dy())
		}
	}
	if err := cmdTryOn([]string{"-model", "ootd", "-part", "bottom", "a.png", "b.png"}); err == nil {
		t.Error("-model ootd -part bottom: no error")
	}
}
