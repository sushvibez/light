package hub

import (
	"context"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// TestDownloadModelSafetensors_HFPythonCache verifies that we recognise the
// official HuggingFace Python cache layout (`refs/<rev>` + `snapshots/<sha>/`)
// and return the existing shard paths without making any network calls. The
// test only runs when the user actually has Qwen2.5-3B-Instruct cached.
func TestDownloadModelSafetensors_HFPythonCache(t *testing.T) {
	cache, err := CacheDir()
	if err != nil {
		t.Skipf("no cache dir: %v", err)
	}
	repoDir := filepath.Join(cache, "models--Qwen--Qwen2.5-3B-Instruct")
	if _, err := os.Stat(filepath.Join(repoDir, "refs", "main")); err != nil {
		t.Skipf("Qwen2.5-3B-Instruct not cached locally: %v", err)
	}
	paths, err := DownloadModelSafetensors("Qwen/Qwen2.5-3B-Instruct", "main")
	if err != nil {
		t.Fatalf("DownloadModelSafetensors: %v", err)
	}
	if len(paths) != 2 {
		t.Fatalf("expected 2 shards, got %d (%v)", len(paths), paths)
	}
	for _, p := range paths {
		if _, err := os.Stat(p); err != nil {
			t.Fatalf("shard %s missing: %v", p, err)
		}
	}
	t.Logf("resolved %d shards: %v", len(paths), paths)
}

// A shard whose tensors all fall under a skipped prefix is not fetched (an
// Apertus 1.5 text-only load leaves its vision and audio tokenizers out); a
// shard holding any other tensor is.
func TestDownloadModelSafetensorsSkipping(t *testing.T) {
	h, _ := newFakeHub(t)
	h.files["model.safetensors.index.json"] = `{"weight_map": {
		"model.language_model.a": "lm-1.safetensors",
		"model.language_model.b": "lm-2.safetensors",
		"model.vision_tokenizer.x": "lm-2.safetensors",
		"model.vision_tokenizer.y": "vision.safetensors",
		"model.audio_tokenizer.z": "audio.safetensors"}}`
	for _, f := range []string{"lm-1", "lm-2", "vision", "audio"} {
		h.files[f+".safetensors"] = f
	}
	skip := []string{"model.vision_tokenizer.", "model.audio_tokenizer."}
	paths, err := DownloadModelSafetensorsSkipping(context.Background(), "org/mm", shaA, skip)
	if err != nil {
		t.Fatal(err)
	}
	var got []string
	for _, p := range paths {
		got = append(got, filepath.Base(p))
	}
	if want := []string{"lm-1.safetensors", "lm-2.safetensors"}; !slices.Equal(got, want) {
		t.Errorf("shards %v, want %v", got, want)
	}
	for _, r := range h.requests() {
		if strings.Contains(r, "vision.safetensors") || strings.Contains(r, "audio.safetensors") {
			t.Errorf("skipped shard requested: %s", r)
		}
	}
	if _, err := DownloadModelSafetensorsSkipping(context.Background(), "org/mm", shaA, []string{"model."}); err == nil {
		t.Error("every shard skipped: want an error")
	}
}
