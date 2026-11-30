package main

import (
	"image/png"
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
	old := os.Stdout
	os.Stdout = w
	err = f(args)
	w.Close()
	os.Stdout = old
	b := make([]byte, 1<<16)
	n, _ := r.Read(b)
	if err != nil {
		t.Fatalf("%v: %v", args, err)
	}
	return string(b[:n])
}

// light classify on the tiny CLIP (models/testdata/clip-tiny/clip).
func TestClassifyCommandTiny(t *testing.T) {
	out := runLight(t, cmdClassify, "-device", "cpu", "-labels", "cat,dog,cot", "-template", "{}",
		"../../models/testdata/clip-tiny/clip", "../../models/testdata/vision-pre/a.png")
	t.Log("\n" + out)
	lines := strings.Split(strings.TrimSpace(out), "\n")
	if len(lines) != 3 || !strings.HasPrefix(lines[0], "dog") {
		t.Fatalf("unexpected output:\n%s", out)
	}
}

// light depth on the tiny Depth-Anything: a grayscale PNG at the image's size.
func TestDepthCommandTiny(t *testing.T) {
	o := t.TempDir() + "/d.png"
	for _, deep := range []string{"-16bit=false", "-16bit"} {
		runLight(t, cmdDepth, "-device", "cpu", deep, "-o", o, "-model", "../../models/testdata/depth-tiny/relative",
			"../../models/testdata/vision-pre/a.png")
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
