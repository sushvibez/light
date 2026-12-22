package cli

import (
	"github.com/sushvibez/light/internal/testfix"
	"github.com/sushvibez/light/internal/testtmp"
	"image/png"
	"io"
	"os"
	"strings"
	"testing"
)

// runLight runs this test binary's command table in-process.
func runLight(t *testing.T, f func([]string) error, args ...string) string {
	t.Helper()
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	done := make(chan []byte)
	go func() { b, _ := io.ReadAll(r); done <- b }()
	old := os.Stdout
	os.Stdout = w
	err = f(args)
	w.Close()
	os.Stdout = old
	b := <-done
	if err != nil {
		t.Fatalf("%v: %v", args, err)
	}
	return string(b)
}

// light classify on the tiny CLIP (models/testdata/clip-tiny/clip).
func TestClassifyCommandTiny(t *testing.T) {
	testfix.Need(t)
	out := runLight(t, cmdClassify, "-device", "cpu", "-labels", "cat,dog,cot", "-template", "{}",
		testfix.Path("../models/testdata/clip-tiny/clip"), testfix.Path("../models/testdata/vision-pre/a.png"))
	t.Log("\n" + out)
	lines := strings.Split(strings.TrimSpace(out), "\n")
	if len(lines) != 3 || !strings.HasPrefix(lines[0], "dog") {
		t.Fatalf("unexpected output:\n%s", out)
	}
}

// light classify -model on the tiny torchvision ResNet (10 classes, so
// the first ten ImageNet labels).
func TestClassifyCommandTorchvisionTiny(t *testing.T) {
	testfix.Need(t)
	out := runLight(t, cmdClassify, "-device", "cpu", "-model", "resnet18", "-k", "3",
		"-weights", testfix.Path("../models/testdata/torchvision-tiny/resnet18.pth"), testfix.Path("../models/testdata/vision-pre/a.png"))
	t.Log("\n" + out)
	if lines := strings.Split(strings.TrimSpace(out), "\n"); len(lines) != 3 {
		t.Fatalf("unexpected output:\n%s", out)
	}
}

// light depth on the tiny Depth-Anything: a grayscale PNG at the image's size.
func TestDepthCommandTiny(t *testing.T) {
	testfix.Need(t)
	o := testtmp.Dir(t) + "/d.png"
	for _, deep := range []string{"-16bit=false", "-16bit"} {
		runLight(t, cmdDepth, "-device", "cpu", deep, "-o", o, "-model", testfix.Path("../models/testdata/depth-tiny/relative"),
			testfix.Path("../models/testdata/vision-pre/a.png"))
		f, err := os.Open(o)
		if err != nil {
			t.Fatal(err)
		}
		img, err := png.Decode(f)
		f.Close()
		if err != nil {
			t.Fatal(err)
		}
		if b := img.Bounds(); b.Dx() != 61 || b.Dy() != 47 {
			t.Fatalf("%s: depth PNG %v, want 61x47", deep, b)
		}
	}
}

// light segment on the tiny SAM: a mask and an overlay PNG at the image's size.
func TestSegmentCommandTiny(t *testing.T) {
	testfix.Need(t)
	dir := testtmp.Dir(t)
	out := runLight(t, cmdSegment, "-device", "cpu", "-model", testfix.Path("../models/testdata/sam-tiny"), "-point", "20,15", "-neg", "40,30",
		"-box", "5,6,50,40", "-o", dir+"/m_mask.png", testfix.Path("../models/testdata/vision-pre/a.png"))
	t.Log(out)
	for _, p := range []string{"/m_mask.png", "/m_overlay.png"} {
		f, err := os.Open(dir + p)
		if err != nil {
			t.Fatal(err)
		}
		img, err := png.Decode(f)
		f.Close()
		if err != nil {
			t.Fatal(err)
		}
		if b := img.Bounds(); b.Dx() != 61 || b.Dy() != 47 {
			t.Fatalf("%s: %v, want 61x47", p, b)
		}
	}
}
