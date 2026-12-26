package cli

import (
	"bytes"
	"github.com/sushvibez/light/internal/testfix"
	"math"
	"os"
	"path/filepath"
	"slices"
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

// h3RefFiles writes reference files into dir: two images and a mono .wav.
func h3RefFiles(t *testing.T, dir string) (a, b, voice string) {
	t.Helper()
	a, b, voice = filepath.Join(dir, "a.png"), filepath.Join(dir, "b.png"), filepath.Join(dir, "voice.WAV")
	png := readFile(t, "../diffusion/testdata/minimax-h3-ref-image.png")
	for _, p := range []string{a, b} {
		if err := os.WriteFile(p, png, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	wave := make([]float32, 3200)
	for i := range wave {
		wave[i] = float32(0.3 * math.Sin(float64(i)/9))
	}
	if err := writeWAVAt(voice, wave, 16000); err != nil {
		t.Fatal(err)
	}
	return a, b, voice
}

// The ref column of light video -batch: files split at ; in order, the -ref
// flags' for a row without, and every mistake reported with its row before
// a model loads. No fixtures: the folder holds only the pipeline's class.
func TestVideoCommandMiniMaxH3BatchRefChecks(t *testing.T) {
	dir := testtmp.Dir(t)
	a, b, voice := h3RefFiles(t, dir)
	csv := filepath.Join(dir, "clips.csv")
	write := func(body string) {
		if err := os.WriteFile(csv, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	write("prompt,ref\none," + b + " ; " + voice + ";" + a + ";\ntwo,\n")
	rows, err := readH3Batch(csv, ", ", 124, 0)
	if err != nil {
		t.Fatal(err)
	}
	if ref, err := checkH3BatchRefs(rows, []string{a}, false); err != nil || !ref {
		t.Fatalf("references: %v, %v", ref, err)
	}
	if !slices.Equal(rows[0].refFiles, []string{b, voice, a}) || !slices.Equal(rows[1].refFiles, []string{a}) || rows[0].prompt != "one" {
		t.Errorf("row 1 %q %q, row 2 %q", rows[0].prompt, rows[0].refFiles, rows[1].refFiles)
	}
	refs, err := loadH3Refs(rows[0].refFiles)
	if err != nil || len(refs) != 3 || refs[0].Image == nil || refs[1].Image != nil || refs[2].Image == nil {
		t.Fatalf("loaded %d references: %v", len(refs), err)
	}
	if n := len(refs[1].Audio[0]); refs[1].SampleRate != diffusion.MiniMaxH3SampleRate || n < 6300 || n > 6500 {
		t.Errorf("the 0.2 s voice at 16 kHz loaded as %d samples at %d Hz", n, refs[1].SampleRate)
	}
	if ref, err := checkH3BatchRefs([]h3Clip{{prompt: "x"}, {prompt: "y", image: a}}, nil, false); err != nil || ref {
		t.Errorf("a batch without references: %v, %v", ref, err)
	}

	pipe := filepath.Join(dir, "pipe")
	if err := os.MkdirAll(pipe, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(pipe, "model_index.json"), []byte(`{"_class_name":"MiniMaxH3Pipeline"}`), 0o644); err != nil {
		t.Fatal(err)
	}
	for _, c := range []struct {
		name, body string
		flags      []string
		want       []string
	}{
		{"missing file", "prompt,ref\nx," + a + "\ny," + filepath.Join(dir, "none.png") + "\n", nil, []string{"row 2", `"y"`, "no reference file"}},
		{"voice alone", "prompt,ref\nx," + voice + "\n", nil, []string{"row 1", "0 image and 1 audio"}},
		{"ten images", "prompt,ref\nx," + strings.Repeat(a+";", 10) + "\n", nil, []string{"row 1", "10 image"}},
		{"four voices", "prompt,ref\nx," + a + strings.Repeat(";"+voice, 4) + "\n", nil, []string{"row 1", "4 audio"}},
		{"row keyframe", "prompt,ref,image\nx," + a + ",\ny," + a + "," + b + "\n", nil, []string{"row 2", "do not mix"}},
		{"flag keyframe", "prompt,ref\nx," + a + "\n", []string{"-last-image", b}, []string{"row 1", "do not mix"}},
		{"flag reference, row keyframe", "prompt,image\nx," + b + "\n", []string{"-ref", a}, []string{"row 1", "do not mix"}},
		{"some rows without", "prompt,ref\nx," + a + "\ny,\n", nil, []string{"row 2", "row 1 has", "split the file"}},
		{"size", "prompt,ref\nx," + a + "\n", []string{"-ref-size", "16"}, []string{"at least 32"}},
	} {
		write(c.body)
		log, err := captureStderr(t, func() error {
			return cmdVideo(append(append([]string{"-device", "cpu", "-batch", csv}, c.flags...), pipe))
		})
		if err == nil {
			t.Errorf("%s: no error", c.name)
			continue
		}
		for _, w := range c.want {
			if !strings.Contains(err.Error(), w) {
				t.Errorf("%s: %q lacks %q", c.name, err, w)
			}
		}
		if strings.Contains(log, "loaded in") {
			t.Errorf("%s: found after the pipeline loaded", c.name)
		}
	}
}

// light video -batch with references on the tiny pipeline (its transformer
// standing in for transformer_ref): each row's clip is the single run with
// the same -ref flags, byte for byte, and the cost is shown again only when
// the references change.
func TestVideoCommandMiniMaxH3BatchRef(t *testing.T) {
	testfix.Need(t)
	tj, err := hub.Download("MiniMaxAI/MiniMax-H3", "main", "tokenizer/tokenizer.json")
	if err != nil {
		t.Skipf("MiniMax-H3 tokenizer: %v", err)
	}
	pipe := testfix.Path("../diffusion/testdata/minimax-h3-tiny-pipe")
	dir := testtmp.Dir(t)
	a, _, voice := h3RefFiles(t, dir)
	run := func(args ...string) string {
		t.Helper()
		log, err := captureStderr(t, func() error {
			return cmdVideo(append([]string{"-device", "cpu", "-width", "64", "-height", "32", "-steps", "3", "-frames", "124", "-seed", "5",
				"-ref-size", "32", "-transformer", filepath.Join(pipe, "transformer"), "-tokenizer", tj}, args...))
		})
		if err != nil {
			t.Fatalf("%v\n%s", err, log)
		}
		return log
	}
	single := func(name string, args ...string) []byte {
		t.Helper()
		out := filepath.Join(dir, name+".gif")
		run(append(args, "-o", out, pipe, "a red fox")...)
		return readFile(t, out)
	}
	csv, out := filepath.Join(dir, "clips.csv"), filepath.Join(dir, "b.gif")
	if err := os.WriteFile(csv, []byte("prompt,ref\na red fox,"+a+";"+voice+"\na red fox,\na red fox,\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	log := run("-batch", csv, "-ref", a, "-o", out, pipe)
	image := single("image", "-ref", a)
	for i, want := range [][]byte{single("both", "-ref", a, "-ref", voice), image, image} {
		name := strings.TrimSuffix(out, ".gif") + []string{"_001.gif", "_002.gif", "_003.gif"}[i]
		if !bytes.Equal(readFile(t, name), want) {
			t.Errorf("row %d differs from the single run", i+1)
		}
	}
	if n := strings.Count(log, "for the image references"); n != 2 {
		t.Errorf("the cost was shown %d times, want 2:\n%s", n, log)
	}
}
