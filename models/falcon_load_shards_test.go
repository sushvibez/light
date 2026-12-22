package models

import (
	"encoding/json"
	"github.com/sushvibez/light/internal/testfix"
	"os"
	"path/filepath"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/pth"
)

// A folder with torch shards and pytorch_model.bin.index.json (MPT-7B's
// layout) loads every tensor the index names.
func TestLoadCheckpointTensorsTorchShards(t *testing.T) {
	src := testfix.Path(filepath.Join("..", "pth", "testdata", "state_dict.pth"))
	want, err := pth.Load(src, "", device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile(src)
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	for _, f := range []string{"pytorch_model-00001-of-00002.bin", "pytorch_model-00002-of-00002.bin"} {
		if err := os.WriteFile(filepath.Join(dir, f), raw, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	wm := map[string]string{}
	i := 0
	for k := range want {
		wm[k] = []string{"pytorch_model-00001-of-00002.bin", "pytorch_model-00002-of-00002.bin"}[i%2]
		i++
	}
	ix, _ := json.Marshal(map[string]any{"weight_map": wm})
	if err := os.WriteFile(filepath.Join(dir, torchShardIndex), ix, 0o644); err != nil {
		t.Fatal(err)
	}
	got, err := loadCheckpointTensors(dir)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != len(want) {
		t.Fatalf("%d tensors, want %d", len(got), len(want))
	}
	for k, w := range want {
		g, ok := got[k]
		if !ok {
			t.Fatalf("missing %s", k)
		}
		if g.NumElements() != w.NumElements() {
			t.Fatalf("%s: %d elements, want %d", k, g.NumElements(), w.NumElements())
		}
	}
}
