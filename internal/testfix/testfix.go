// Package testfix finds test fixtures that live outside the main repo.
//
// Small fixtures stay next to their tests in <pkg>/testdata. Large ones live in
// the light-testdata repo, mounted as a git submodule at testdata/full with the
// same layout (testdata/full/<pkg>/testdata/...). A plain clone does not fetch
// it; tests that need it skip. Fetch it with:
//
//	git submodule update --init testdata/full
//
// LIGHT_TESTDATA overrides the location of the light-testdata checkout.
package testfix

import (
	"os"
	"path"
	"path/filepath"
	"strings"
	"sync"
	"testing"
)

var (
	once    sync.Once
	full    string // light-testdata root, "" if absent
	pkgRel  string // package dir relative to the repo root, slash-separated
	rootErr string
)

func locate() {
	cwd, err := os.Getwd()
	if err != nil {
		rootErr = err.Error()
		return
	}
	root := cwd
	for {
		if _, err := os.Stat(filepath.Join(root, "go.mod")); err == nil {
			break
		}
		parent := filepath.Dir(root)
		if parent == root {
			rootErr = "go.mod not found above " + cwd
			return
		}
		root = parent
	}
	rel, err := filepath.Rel(root, cwd)
	if err != nil {
		rootErr = err.Error()
		return
	}
	pkgRel = filepath.ToSlash(rel)
	dir := os.Getenv("LIGHT_TESTDATA")
	if dir == "" {
		dir = filepath.Join(root, "testdata", "full")
	}
	// An uninitialised submodule is an empty directory.
	if entries, err := os.ReadDir(dir); err == nil && len(entries) > 0 {
		full = dir
	}
}

// Path maps a package-relative fixture path ("testdata/x/...") to where it
// is: in place if present, otherwise in the light-testdata checkout. When
// neither has it, the in-place path is returned, so a missing file reports
// its usual name.
func Path(rel string) string {
	if _, err := os.Stat(rel); err == nil {
		return rel
	}
	once.Do(locate)
	if full == "" {
		return rel
	}
	// Path relative to the repo root, e.g. "../models/testdata/x" from cli
	// becomes "models/testdata/x".
	rootRel := path.Clean(pkgRel + "/" + filepath.ToSlash(rel))
	if strings.HasPrefix(rootRel, "../") || !strings.Contains("/"+rootRel, "/testdata/") {
		return rel
	}
	p := filepath.Join(full, filepath.FromSlash(rootRel))
	if _, err := os.Stat(p); err != nil {
		return rel
	}
	if strings.HasSuffix(rel, "/") {
		p += string(filepath.Separator)
	}
	return p
}

// Need skips the test when the large fixtures are not available.
func Need(tb testing.TB) {
	tb.Helper()
	once.Do(locate)
	if full == "" {
		tb.Skip("needs the large fixtures: git submodule update --init testdata/full (or set LIGHT_TESTDATA)")
	}
}

// Available reports whether the large fixtures are checked out.
func Available() bool {
	once.Do(locate)
	return full != ""
}
