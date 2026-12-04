package convert

import (
	"path/filepath"
	"strings"
)

// Ming-Image has no model_index.json and calls its text encoder's folder
// mllm: a Bailing MoE V2 language model of 256 experts a layer, here cast
// without what a text-to-image prompt does not use (the vision tower and its
// projection, the LM head, the audio experts' router).
const (
	mingFolder = "mllm"
	mingClass  = "BailingMM2NativeForConditionalGeneration"
)

// ComponentFolder is the name of a component's folder in a local pipeline
// folder.
func ComponentFolder(repo, component string) string {
	if component == TextEncoder && !isDir(filepath.Join(repo, component)) && isDir(filepath.Join(repo, mingFolder)) {
		return mingFolder
	}
	return component
}

func mingKeeps(name string) bool {
	return strings.HasPrefix(name, "model.model.") && !strings.Contains(name, ".audio_gate.")
}

// mingCasts leaves the token embedding and the routers as stored.
func mingCasts(name string) bool {
	return !strings.Contains(name, "word_embeddings") && !strings.HasSuffix(name, "gate.weight")
}
