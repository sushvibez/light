package cli

import (
	"bytes"
	"github.com/sushvibez/light/internal/testfix"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/sushvibez/light/diffusion"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/internal/testtmp"
)

// -frames and -seconds for MiniMax-H3: counts on the 17n + 5 grid within
// 5 to 15 s; the default is the longest clip.
func TestH3Frames(t *testing.T) {
	for _, c := range []struct {
		frames  int
		seconds float64
		want    int
	}{{124, 0, 124}, {120, 0, 124}, {240, 0, 243}, {345, 0, 345}, {0, 5, 124}, {0, 10, 243}, {0, 15, 345}, {0, 14.9, 345}, {0, 7.5, 192}, {124, 10, 243}} {
		if got, err := h3Frames(c.frames, c.seconds); err != nil || got != c.want || got%17 != 5 {
			t.Errorf("frames %d seconds %g: %d, %v; want %d", c.frames, c.seconds, got, err, c.want)
		}
	}
	for _, c := range [][2]float64{{360, 0}, {100, 0}, {0, 4}, {0, 16}} {
		if _, err := h3Frames(int(c[0]), c[1]); err == nil {
			t.Errorf("frames %g seconds %g: no error", c[0], c[1])
		}
	}
	if f := newMiniMaxH3Flags(); *f.frames != diffusion.MiniMaxH3MaxFrames || float64(*f.frames)/diffusion.MiniMaxH3FPS > 15 {
		t.Errorf("default -frames %d", *f.frames)
	}
}

// light video -batch on the tiny MiniMax-H3 pipeline: each row's clip is
// the single run with the row's settings (seed and length from the row or,
// left empty, from the flags; the prompt joined from its columns), written
// to the row's o or numbered from -o. A row that fails is counted and the
// others still run.
func TestVideoCommandMiniMaxH3Batch(t *testing.T) {
	testfix.Need(t)
	tj, err := hub.Download("MiniMaxAI/MiniMax-H3", "main", "tokenizer/tokenizer.json")
	if err != nil {
		t.Skipf("MiniMax-H3 tokenizer: %v", err)
	}
	pipe := testfix.Path("../diffusion/testdata/minimax-h3-tiny-pipe")
	dir := testtmp.Dir(t)
	base := []string{"-device", "cpu", "-width", "64", "-height", "32", "-steps", "3", "-tokenizer", tj}
	run := func(args ...string) (string, error) {
		return captureStderr(t, func() error { return cmdVideo(append(append([]string{}, base...), args...)) })
	}
	single := func(name string, args ...string) []byte {
		t.Helper()
		out := filepath.Join(dir, name+".gif")
		if log, err := run(append(args, "-o", out, pipe, "a red fox in snow")...); err != nil {
			t.Fatalf("%s: %v\n%s", name, err, log)
		}
		return readFile(t, out)
	}
	named := filepath.Join(dir, "named.gif")
	csv := filepath.Join(dir, "clips.csv")
	os.WriteFile(csv, []byte("subject,place,seed,seconds,o\n"+
		"a red fox,in snow,3,,\n"+
		"a red fox,in snow,,,"+named+"\n"+
		"a red fox,in snow,,7,\n"), 0o644)
	out := filepath.Join(dir, "b.gif")
	log, err := run("-seed", "5", "-seconds", "5", "-batch", csv, "-batch-sep", " ", "-o", out, pipe)
	if err != nil {
		t.Fatalf("%v\n%s", err, log)
	}
	stem := strings.TrimSuffix(out, ".gif")
	if !bytes.Equal(readFile(t, stem+"_001.gif"), single("s3", "-seed", "3", "-frames", "124")) {
		t.Error("row 1 (seed 3) differs from the single run")
	}
	if !bytes.Equal(readFile(t, named), single("s5", "-seed", "5", "-frames", "124")) {
		t.Error("row 2 (the flags' seed, its own file) differs from the single run")
	}
	if !bytes.Equal(readFile(t, stem+"_002.gif"), single("s5long", "-seed", "5", "-seconds", "7")) {
		t.Error("row 3 (7 s) differs from the single run")
	}
	for _, w := range []string{"[3/3] a red fox in snow", "subject + place", "generated 175 frames"} {
		if !strings.Contains(log, w) {
			t.Errorf("batch output lacks %q:\n%s", w, log)
		}
	}

	// a row with a size the model refuses fails alone
	os.WriteFile(csv, []byte("prompt,width\na red fox in snow,\na red fox in snow,50\n"), 0o644)
	log, err = run("-seed", "3", "-frames", "124", "-batch", csv, "-o", filepath.Join(dir, "c.gif"), pipe)
	if err == nil || !strings.Contains(err.Error(), "1 of 2 clips failed") {
		t.Errorf("a failing row: %v\n%s", err, log)
	}
	if _, e := os.Stat(filepath.Join(dir, "c_001.gif")); e != nil {
		t.Error("the good row of a batch with a failing row was not written")
	}

	// errors before any model loads
	os.WriteFile(csv, []byte("prompt,seconds\nx,20\n"), 0o644)
	if _, err := run("-batch", csv, pipe); err == nil || !strings.Contains(err.Error(), "5 to 15 s") {
		t.Errorf("20 s row: %v", err)
	}
	os.WriteFile(csv, []byte("prompt,image\nx,"+filepath.Join(dir, "none.png")+"\n"), 0o644)
	if _, err := run("-batch", csv, pipe); err == nil || !strings.Contains(err.Error(), "no image file") {
		t.Errorf("missing keyframe: %v", err)
	}
	if _, err := run("-batch", csv, pipe, "a prompt"); err == nil || !strings.Contains(err.Error(), "repo only") {
		t.Errorf("-batch with a prompt: %v", err)
	}
}
