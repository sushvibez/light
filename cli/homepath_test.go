package cli

import (
	"path/filepath"
	"testing"
)

func TestExpandHome(t *testing.T) {
	home := filepath.FromSlash("/home/u")
	for in, want := range map[string]string{
		"~":                   home,
		"~/ck/model":          filepath.Join(home, "ck", "model"),
		`~\ck\model`:          filepath.Join(home, `ck\model`),
		"-o=~/out.png":        "-o=" + filepath.Join(home, "out.png"),
		"-o":                  "-o",
		"~user/x":             "~user/x",
		"a ~/b prompt":        "a ~/b prompt",
		"org/repo":            "org/repo",
		"-text-encoder=a/~/b": "-text-encoder=a/~/b",
	} {
		if got := expandHome(in, home); got != want {
			t.Errorf("expandHome(%q) = %q, want %q", in, got, want)
		}
	}
}
