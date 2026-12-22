package diffusion

import (
	"github.com/sushvibez/light/internal/testfix"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/internal/testtmp"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/tensor"
)

// The kept AdaLN rows are the computed ones, are what a later load uses, and
// are not used for other weights, adapters or timesteps.
func TestH3AdaLNCache(t *testing.T) {
	testfix.Need(t)
	var tdir = testfix.Path("testdata/minimax-h3-tiny-pipe/transformer")
	cache := testtmp.Dir(t)
	sets := [][]float32{{0, 0.1, 0.999}, {0, 0.4, 0.999}, {0, 0.1, 0.999}}
	load := func(dir string, sets [][]float32) map[string][]*tensor.Tensor {
		m, err := models.LoadMiniMaxH3TransformerOpts(tdir, device.CPU(), models.MiniMaxH3TransformerLoadOptions{HostAdaLN: true})
		if err != nil {
			t.Fatal(err)
		}
		if err := h3AdaLNRows(m, dir, tdir, nil, "f32", sets); err != nil {
			t.Fatal(err)
		}
		return m.AdaLNRows()
	}
	same := func(a, b map[string][]*tensor.Tensor) bool {
		if len(a) != len(b) {
			return false
		}
		for k := range a {
			for i := range a[k] {
				if len(b[k]) != len(a[k]) || !slices.Equal(tensor.MustSlice[float32](a[k][i]), tensor.MustSlice[float32](b[k][i])) {
					return false
				}
			}
		}
		return true
	}
	want := load("", sets)
	if f, _ := os.ReadDir(cache); len(f) != 0 {
		t.Fatal("written without a folder")
	}
	if !same(want, load(cache, sets)) || !same(want, load(cache, sets)) {
		t.Fatal("the kept rows differ")
	}
	files, _ := filepath.Glob(filepath.Join(cache, "*"))
	if len(files) != 1 {
		t.Fatalf("files %v", files)
	}

	// Rows of zeros in the file: the next load has them, so it read the file.
	zero := map[string][]*tensor.Tensor{}
	for k, ts := range want {
		for _, r := range ts {
			z, err := tensor.New(make([]float32, r.NumElements()), r.Shape().Dims(), device.CPU())
			if err != nil {
				t.Fatal(err)
			}
			zero[k] = append(zero[k], z)
		}
	}
	other := filepath.Join(testtmp.Dir(t), filepath.Base(files[0]))
	if err := writeH3AdaRows(other, zero); err != nil {
		t.Fatal(err)
	}
	if !same(zero, load(filepath.Dir(other), sets)) {
		t.Fatal("the file was not used")
	}
	// A broken one is computed again.
	bad := filepath.Join(testtmp.Dir(t), filepath.Base(files[0]))
	if err := os.WriteFile(bad, []byte("not a safetensors file"), 0o644); err != nil {
		t.Fatal(err)
	}
	if !same(want, load(filepath.Dir(bad), sets)) {
		t.Fatal("a broken file changed the rows")
	}

	lora := filepath.Join(testtmp.Dir(t), "a.safetensors")
	if err := os.WriteFile(lora, []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	keys := map[string]bool{}
	for _, c := range []struct {
		loras   []FluxLoRA
		storage string
		sets    [][]float32
	}{{nil, "a", sets}, {nil, "b", sets}, {nil, "a", sets[:1]}, {[]FluxLoRA{{Path: lora, Scale: 1}}, "a", sets}, {[]FluxLoRA{{Path: lora, Scale: 0.5}}, "a", sets}} {
		k, err := h3AdaKey(tdir, c.loras, c.storage, c.sets)
		if err != nil {
			t.Fatal(err)
		}
		keys[k] = true
	}
	if len(keys) != 5 {
		t.Errorf("%d keys for 5 cases", len(keys))
	}
	for i := range h3AdaCacheFiles + 2 { // more schedules than are kept
		if err := load(cache, [][]float32{{float32(i) / 100}}); err == nil {
			t.Fatal("no rows")
		}
	}
	if files, _ = filepath.Glob(filepath.Join(cache, "*")); len(files) != h3AdaCacheFiles {
		t.Errorf("%d files kept, want %d", len(files), h3AdaCacheFiles)
	}
}
