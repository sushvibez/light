package models

import (
	"os"
	"path/filepath"
	"slices"
	"testing"
)

// TestIndexedFiles: a folder with a shard index keeps the shards it names
// (not a single-file copy beside them); without an index, or with one
// that names none of the files, every file stays.
func TestIndexedFiles(t *testing.T) {
	dir := t.TempDir()
	write := func(name, body string) string {
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
		return p
	}
	a, b, one := write("m-00001-of-00002.safetensors", ""), write("m-00002-of-00002.safetensors", ""), write("m.safetensors", "")
	all := []string{a, b, one}
	if got := IndexedFiles(dir, all); !slices.Equal(got, all) {
		t.Errorf("no index: %v, want %v", got, all)
	}
	write("m.safetensors.index.json", `{"weight_map": {"x": "m-00001-of-00002.safetensors", "y": "m-00002-of-00002.safetensors", "z": "m-00002-of-00002.safetensors"}}`)
	if got := IndexedFiles(dir, all); !slices.Equal(got, []string{a, b}) {
		t.Errorf("with the index: %v, want the two shards", got)
	}
	write("m.safetensors.index.json", `{"weight_map": {"x": "other.safetensors"}}`)
	if got := IndexedFiles(dir, all); !slices.Equal(got, all) {
		t.Errorf("an index naming none of them: %v, want %v", got, all)
	}
}
