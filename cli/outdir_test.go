package cli

import (
	"github.com/sushvibez/light/internal/testfix"
	"os"
	"path/filepath"
	"testing"

	"github.com/sushvibez/light/internal/testtmp"
)

// Output folders that do not exist are made: -o's, in a batch and alone, and
// the one a batch row names. A folder that cannot be made fails before
// anything loads.
func TestOutputFolderMade(t *testing.T) {
	testfix.Need(t)
	dir := testtmp.Dir(t)
	csv := filepath.Join(dir, "p.csv")
	row := filepath.Join(dir, "rows", "deep", "named.png")
	if err := os.WriteFile(csv, []byte("prompt,o\na fox,\na bear,"+row+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	var pipe = testfix.Path("../models/testdata/sd-tiny-pipe")
	args := func(out string, rest ...string) []string {
		return append([]string{"-device", "cpu", "-steps", "1", "-width", "32", "-height", "32", "-o", out}, rest...)
	}
	if err := cmdImage(args(filepath.Join(dir, "a", "b", "img.png"), "-batch", csv, pipe)); err != nil {
		t.Fatal(err)
	}
	if err := cmdImage(args(filepath.Join(dir, "one", "img.png"), pipe, "a fox")); err != nil {
		t.Fatal(err)
	}
	for _, p := range []string{filepath.Join(dir, "a", "b", "img_001.png"), row, filepath.Join(dir, "one", "img.png")} {
		if _, err := os.Stat(p); err != nil {
			t.Error(err)
		}
	}
	// csv is a file: no folder can be made under it. No such pipeline is looked up.
	if err := cmdImage(args(filepath.Join(csv, "x", "img.png"), "no/such-pipeline", "a fox")); err == nil || err.Error()[:3] != "-o:" {
		t.Errorf("a folder under a file: %v", err)
	}
}
