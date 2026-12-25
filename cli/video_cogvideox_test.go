package cli

import (
	"os"
	"path/filepath"
	"testing"
)

// TestIsCogVideoXVideo checks that `light video` sends a folder whose
// model_index.json names CogVideoXPipeline to the CogVideoX command, and
// nothing else there.
func TestIsCogVideoXVideo(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "model_index.json"), []byte(`{"_class_name": "CogVideoXPipeline"}`), 0o644); err != nil {
		t.Fatal(err)
	}
	args := []string{"-steps", "2", dir, "a panda"}
	if !isCogVideoXVideo(args) {
		t.Fatal("a CogVideoXPipeline folder not dispatched to CogVideoX")
	}
	if isPAN2Video(args) || isHeliosVideo(args) || isLTX2Video(args) || isKandinsky6Video(args) {
		t.Fatal("a CogVideoXPipeline folder claimed by another video command")
	}
	other := t.TempDir()
	if err := os.WriteFile(filepath.Join(other, "model_index.json"), []byte(`{"_class_name": "WanPipeline"}`), 0o644); err != nil {
		t.Fatal(err)
	}
	if isCogVideoXVideo([]string{other, "x"}) {
		t.Fatal("a WanPipeline folder dispatched to CogVideoX")
	}
}
