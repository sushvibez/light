package cli

import (
	"bytes"
	"github.com/sushvibez/light/internal/testfix"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/sushvibez/light/internal/testtmp"
)

// light image on the tiny GLM-Image pipeline: text to image, an edit of one
// and of two images, the same image with -stream and -keep-loaded, and
// -batch rows equal to the one-shot runs; the flags it does not take are
// refused.
func TestImageCommandTinyGLMImage(t *testing.T) {
	testfix.Need(t)
	var pipe = testfix.Path("../diffusion/testdata/glm-image-tiny/pipe")
	dir := testtmp.Dir(t)
	flags := []string{"-device", "cpu", "-steps", "2", "-seed", "3"}
	defer func(w io.Writer) { imageMsg = w }(imageMsg)
	var msg bytes.Buffer
	imageMsg = &msg
	run := func(name string, extra ...string) ([]byte, error) {
		out := filepath.Join(dir, name)
		a := append(append(append([]string{}, flags...), extra...), "-o", out, pipe, `a sign that says "cat"`)
		if log, err := captureStderr(t, func() error { return cmdImage(a) }); err != nil {
			t.Logf("%s", log)
			return nil, err
		}
		return readFile(t, out), nil
	}
	size := []string{"-width", "96", "-height", "64"}
	base, err := run("a.png", size...)
	if err != nil {
		t.Fatal(err)
	}
	a := filepath.Join(dir, "a.png")
	if b := readPNG(t, a).Bounds(); b.Dx() != 96 || b.Dy() != 64 {
		t.Errorf("image %v, want 96 x 64", b)
	}
	if !strings.Contains(msg.String(), "image tokens in") {
		t.Errorf("no line about the image tokens:\n%s", msg.String())
	}
	for _, extra := range []string{"-stream", "-keep-loaded"} {
		if im, err := run("b.png", append(size, extra)...); err != nil {
			t.Fatal(err)
		} else if !bytes.Equal(im, base) {
			t.Errorf("%s gives another image", extra)
		}
	}
	edit, err := run("e.png", "-image", a)
	if err != nil {
		t.Fatal(err)
	}
	if b := readPNG(t, filepath.Join(dir, "e.png")).Bounds(); b.Dx() != 96 || b.Dy() != 64 {
		t.Errorf("the edit of a 96 x 64 image is %v", b)
	}
	if two, err := run("e2.png", "-image", a, "-image", filepath.Join(dir, "e.png")); err != nil {
		t.Fatal(err)
	} else if bytes.Equal(two, edit) {
		t.Error("the second -image changes nothing")
	}

	csv := filepath.Join(dir, "p.csv")
	os.WriteFile(csv, []byte("prompt,seed\n\"a sign that says \"\"cat\"\"\",3\na blue cube,4\n"), 0o644)
	for _, c := range []struct {
		stem string // a session numbers on past the files there are
		args []string
		want []byte
	}{{"r", size, base}, {"s", []string{"-image", a}, edit}} {
		args := append(append(append([]string{}, flags...), c.args...), "-o", filepath.Join(dir, c.stem+".png"), "-batch", csv, pipe)
		if log, err := captureStderr(t, func() error { return cmdImage(args) }); err != nil {
			t.Fatalf("%v\n%s", err, log)
		}
		if !bytes.Equal(readFile(t, filepath.Join(dir, c.stem+"_001.png")), c.want) {
			t.Errorf("-batch %v: the first row differs from the one-shot run", c.args)
		}
		if bytes.Equal(readFile(t, filepath.Join(dir, c.stem+"_002.png")), c.want) {
			t.Errorf("-batch %v: both rows give the same image", c.args)
		}
	}

	for _, bad := range [][]string{{"-negative", "blurry"}, {"-lora", "x.safetensors"}, {"-image", a, "-strength", "0.5"}, {"-image", a, "-mask", a}, {"-host-cache"}, {"-width", "100"}} {
		if _, err := run("bad.png", bad...); err == nil {
			t.Errorf("%v accepted", bad)
		}
	}
}
