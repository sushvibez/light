package cli

import (
	"github.com/sushvibez/light/internal/testfix"
	"path/filepath"
	"strings"
	"testing"

	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/internal/testtmp"
)

// light convert on the tiny FLUX.2 pipeline, then light image -fp8 with
// every way of holding the two models: the converted transformer and text
// encoder are found by their source, and sequential loads, both resident,
// the host-cached swap, the streamed encoder and streamed transformer
// blocks all draw the same picture from them.
func TestConvertThenImageFP8AcrossMemoryModes(t *testing.T) {
	testfix.Need(t)
	tj, err := hub.Download("black-forest-labs/FLUX.2-klein-4B", "main", "tokenizer/tokenizer.json")
	if err != nil {
		t.Skip(err)
	}
	dir := testtmp.Dir(t)
	pipe := filepath.Join(dir, "pipe")
	copyTree(t, testfix.Path("../diffusion/testdata/flux2-tiny-pipe"), pipe)
	copyTree(t, filepath.Dir(tj), filepath.Join(pipe, "tokenizer"))
	lib := filepath.Join(dir, "lib")
	t.Setenv("LIGHT_MODELS_DIR", lib)
	t.Setenv("LIGHT_CONVERTED_DIRS", filepath.Join(lib, "converted"))

	base := []string{"-device", "cpu", "-steps", "2", "-width", "64", "-height", "64", "-guidance", "3", "-text-layers", "1,2,3"}
	run := func(name string, extra ...string) (string, string) {
		out := filepath.Join(dir, name+".png")
		args := append(append(append([]string{}, base...), extra...), "-o", out, pipe, "a red cube on a blue table")
		log, err := captureStderr(t, func() error { return cmdImage(args) })
		if err != nil {
			t.Fatalf("%s: %v\n%s", name, err, log)
		}
		return out, log
	}
	_, log := run("none", "-fp8")
	if strings.Count(log, "-fp8: no converted") != 2 {
		t.Errorf("before converting, -fp8 should say both components are missing:\n%s", log)
	}

	if log, err := captureStderr(t, func() error { return cmdConvert([]string{"-component", "all", pipe}) }); err != nil {
		t.Fatalf("%v\n%s", err, log)
	}
	if err := cmdConvert([]string{"-component", "all", pipe}); err == nil || !strings.Contains(err.Error(), "-force") {
		t.Errorf("converting twice: %v", err)
	}
	if err := cmdConvert([]string{"-list"}); err != nil {
		t.Fatal(err)
	}

	ref, log := run("fp8", "-fp8")
	for _, want := range []string{"-fp8: transformer from " + lib, "-fp8: text encoder from " + lib, "matched by source"} {
		if !strings.Contains(log, want) {
			t.Errorf("no %q in:\n%s", want, log)
		}
	}
	same := func(a, b, what string) {
		t.Helper()
		x, y := readPNG(t, a), readPNG(t, b)
		if x.Bounds() != y.Bounds() {
			t.Fatalf("%s: %v vs %v", what, x.Bounds(), y.Bounds())
		}
		for py := x.Bounds().Min.Y; py < x.Bounds().Max.Y; py++ {
			for px := x.Bounds().Min.X; px < x.Bounds().Max.X; px++ {
				if x.At(px, py) != y.At(px, py) {
					t.Fatalf("%s: differs from the plain -fp8 run at (%d, %d)", what, px, py)
				}
			}
		}
	}
	// The explicit overrides name the same folders.
	explicit, _ := run("explicit", "-transformer", filepath.Join(lib, "converted", "pipe-transformer-fp8"), "-text-encoder", filepath.Join(lib, "converted", "pipe-text-encoder-fp8"))
	same(explicit, ref, "-transformer / -text-encoder")
	for _, mode := range [][]string{{"-keep-loaded"}, {"-host-cache"}, {"-stream-encoder"}, {"-stream"}, {"-stream", "-stream-encoder"}} {
		out, log := run("fp8"+strings.Join(mode, ""), append([]string{"-fp8"}, mode...)...)
		same(out, ref, strings.Join(mode, " "))
		t.Logf("%s: ok\n%s", strings.Join(mode, " "), lastLines(log, 3))
	}
	if err := cmdImage(append(append([]string{}, base...), "-fp8", "-f32", pipe, "x")); err == nil || !strings.Contains(err.Error(), "-f32") {
		t.Errorf("-fp8 -f32: %v", err)
	}
}

func lastLines(s string, n int) string {
	l := strings.Split(strings.TrimRight(s, "\n"), "\n")
	if len(l) > n {
		l = l[len(l)-n:]
	}
	return strings.Join(l, "\n")
}
