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

// light image -batch on the tiny SD 1.5 pipeline: each row's image is the
// one-shot run with the row's settings (seed, steps and size from the row
// or, left empty, from the flags), written to the row's o or numbered from
// -o; a row that fails is counted and the others still run.
func TestImageBatchTinySD(t *testing.T) {
	testfix.Need(t)
	dir := testtmp.Dir(t)
	pipe := testfix.Path("../models/testdata/sd-tiny-pipe")
	flags := []string{"-device", "cpu", "-steps", "2", "-width", "48", "-height", "32"}
	with := func(extra ...string) []string { return append(append([]string{}, flags...), extra...) }
	named := filepath.Join(dir, "named.png")
	csv := filepath.Join(dir, "p.csv")
	os.WriteFile(csv, []byte("\xef\xbb\xbfPrompt, seed, o, steps, width, place\n"+
		"a red cube,3,,,,on a blue table\n"+
		"# a comment\n"+
		"\"a green sphere, on sand\",,"+named+",3,\n"+
		",9,,,\n"+
		tinyPrompt+",5,,,64\n"), 0o644)
	out := filepath.Join(dir, "b.png")
	defer func(w io.Writer) { imageMsg = w }(imageMsg)
	var msg bytes.Buffer
	imageMsg = &msg
	if err := cmdImage(with("-seed", "7", "-o", out, "-batch", csv, "-batch-sep", " ", pipe)); err != nil {
		t.Fatalf("%v\n%s", err, msg.String())
	}
	stem := strings.TrimSuffix(out, ".png")
	for _, c := range []struct {
		got  string
		args []string
	}{
		{stem + "_001.png", with("-seed", "3", pipe, "a red cube on a blue table")},
		{named, with("-seed", "7", "-steps", "3", pipe, "a green sphere, on sand")},
		{stem + "_002.png", with("-seed", "5", "-width", "64", pipe, tinyPrompt)},
	} {
		want := oneShot(t, filepath.Join(dir, "want.png"), c.args...)
		if !bytes.Equal(readFile(t, c.got), want) {
			t.Errorf("%s differs from the one-shot run %v", filepath.Base(c.got), c.args)
		}
	}
	if !strings.Contains(msg.String(), "[3/3] "+tinyPrompt) {
		t.Errorf("no progress line for the third row:\n%s", msg.String())
	}

	// no header: the first column is the prompt; a width the pipeline
	// refuses fails that row only
	os.WriteFile(csv, []byte(tinyPrompt+"\n"+tinyPrompt+"\n"), 0o644)
	if rows, parts, err := readBatchCSV(csv, ", "); err != nil || len(rows) != 2 || rows[1].prompt != tinyPrompt || rows[0].seed != nil || parts != nil {
		t.Errorf("headerless file: %v %+v", err, rows)
	}
	// several prompt columns are joined in column order, empty cells left
	// out, with the setting columns anywhere between them; without a header
	// every column is part of the prompt
	os.WriteFile(csv, []byte("subject,seed,Style,lighting\na fox,4,watercolour,dusk\na cube,,,noon\n,5,,\n"), 0o644)
	rows, parts, err := readBatchCSV(csv, ", ")
	if err != nil || len(rows) != 2 || rows[0].prompt != "a fox, watercolour, dusk" || *rows[0].seed != 4 || rows[1].prompt != "a cube, noon" || rows[1].seed != nil || strings.Join(parts, "|") != "subject|Style|lighting" {
		t.Errorf("prompt columns: %v %+v %v", err, rows, parts)
	}
	if rows, _, _ := readBatchCSV(csv, " in "); rows[0].prompt != "a fox in watercolour in dusk" {
		t.Errorf("separator: %q", rows[0].prompt)
	}
	os.WriteFile(csv, []byte("a fox,watercolour\na cube, on sand ,\n"), 0o644)
	if rows, _, err := readBatchCSV(csv, ", "); err != nil || len(rows) != 2 || rows[0].prompt != "a fox, watercolour" || rows[1].prompt != "a cube, on sand" {
		t.Errorf("headerless columns: %v %+v", err, rows)
	}
	os.WriteFile(csv, []byte("seed,steps\n1,2\n"), 0o644)
	if _, _, err := readBatchCSV(csv, ", "); err == nil || !strings.Contains(err.Error(), "no column for the prompt") {
		t.Errorf("settings only: %v", err)
	}
	os.WriteFile(csv, []byte("prompt,width\n"+tinyPrompt+",\n"+tinyPrompt+",7\n"), 0o644)
	msg.Reset()
	err = cmdImage(with("-seed", "3", "-o", filepath.Join(dir, "c.png"), "-batch", csv, pipe))
	if err == nil || !strings.Contains(err.Error(), "1 of 2 images failed") {
		t.Errorf("a failing row: %v\n%s", err, msg.String())
	}
	if _, e := os.Stat(filepath.Join(dir, "c_001.png")); e != nil {
		t.Error("the good row of a batch with a failing row was not written")
	}

	// errors before any model loads
	os.WriteFile(csv, []byte("prompt,seed\nx,abc\n"), 0o644)
	if err := cmdImage(with("-batch", csv, pipe)); err == nil || !strings.Contains(err.Error(), "not a valid number") {
		t.Errorf("bad seed: %v", err)
	}
	if err := cmdImage(with("-batch", csv, pipe, "a prompt")); err == nil || !strings.Contains(err.Error(), "repo only") {
		t.Errorf("-batch with a prompt: %v", err)
	}
}
