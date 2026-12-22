package diffusion

import (
	"bytes"
	"context"
	"github.com/sushvibez/light/internal/testfix"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/internal/testtmp"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

func jevCopy(t *testing.T, src, dst string) {
	t.Helper()
	raw, err := os.ReadFile(src)
	if err != nil {
		t.Fatal(err)
	}
	if err = os.WriteFile(dst, raw, 0o644); err != nil {
		t.Fatal(err)
	}
}

func jevWriteST(t *testing.T, path string, ts map[string][]float32, shapes map[string][]int) {
	t.Helper()
	m := map[string]*tensor.Tensor{}
	for n, v := range ts {
		x, err := tensor.New(v, shapes[n], device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		m[n] = x
	}
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if err = safetensors.Write(f, m, nil); err != nil {
		t.Fatal(err)
	}
}

func jevEqual(t *testing.T, name string, got, want *tensor.Tensor) {
	t.Helper()
	if got == nil || want == nil || got.DType() != want.DType() || !got.Shape().Equal(want.Shape()) {
		t.Fatalf("%s: %v, want %v", name, got, want)
	}
	n := got.DType().ByteSize(got.NumElements())
	if !bytes.Equal(got.Storage().RawCPUBytes()[:n], want.Storage().RawCPUBytes()[:n]) {
		t.Fatalf("%s: values differ", name)
	}
}

// Conversion from tiny released-format sources: the converted files load
// the tensors the released-file loaders build; a valid snapshot is reused,
// and a changed source or damaged output makes it stale and rewritten.
func TestJeverationConvertedSnapshot(t *testing.T) {
	t.Setenv("LIGHT_JEVERATION_CACHE", testtmp.Dir(t))
	src := testtmp.Dir(t)
	o := JeverationOptions{Weights: filepath.Join(src, "w"), Tokenizer: filepath.Join(src, "tok"), CLIP: filepath.Join(src, "clip")}
	for _, d := range []string{o.Weights, o.Tokenizer, o.CLIP} {
		if err := os.MkdirAll(d, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	fixtures := testfix.Path(filepath.Join("..", "models", "testdata", "jeveration"))
	jevCopy(t, filepath.Join(fixtures, "generator.pt"), filepath.Join(o.Weights, "jeveration.pt"))
	jevCopy(t, filepath.Join(fixtures, "decoder.pt"), filepath.Join(o.Weights, "decoder512.pt"))
	seq := func(n int) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(i)/7 - 1
		}
		return v
	}
	jevWriteST(t, filepath.Join(o.CLIP, "open_clip_model.safetensors"),
		map[string][]float32{"token_embedding.weight": seq(12), "transformer.resblocks.0.attn.in_proj_weight": seq(36), "transformer.resblocks.0.attn.in_proj_bias": seq(6),
			"positional_embedding": seq(6), "visual.proj": seq(4), "text_projection": seq(4), "logit_scale": seq(1)},
		map[string][]int{"token_embedding.weight": {6, 2}, "transformer.resblocks.0.attn.in_proj_weight": {6, 6}, "transformer.resblocks.0.attn.in_proj_bias": {6},
			"positional_embedding": {3, 2}, "visual.proj": {2, 2}, "text_projection": {2, 2}, "logit_scale": {1}})
	jevWriteST(t, filepath.Join(o.Tokenizer, "model.safetensors"),
		map[string][]float32{jevCodebook: seq(15), "encoder.weight": seq(4)}, map[string][]int{jevCodebook: {5, 3}, "encoder.weight": {2, 2}})

	ctx := context.Background()
	dir, err := convertJeveration(ctx, o, false)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasPrefix(filepath.Base(dir), "local-") {
		t.Fatalf("snapshot folder %s", dir)
	}
	entries, _ := os.ReadDir(filepath.Dir(dir))
	if len(entries) != 1 {
		t.Fatalf("leftovers next to the snapshot: %v", entries)
	}

	cpu := device.CPU()
	clipWant, err := loadJeverationCLIP(filepath.Join(o.CLIP, "open_clip_model.safetensors"), cpu, true)
	if err != nil {
		t.Fatal(err)
	}
	ts, err := jevLoadConverted(dir, "clip_text.safetensors")
	if err != nil {
		t.Fatal(err)
	}
	clip, err := models.JeverationConverted(ts, nil, cpu)
	if err != nil {
		t.Fatal(err)
	}
	if len(clip) != 4 || len(clip) != len(clipWant) {
		t.Fatalf("CLIP text tower: %d tensors, released loader %d", len(clip), len(clipWant))
	}
	for n, v := range clipWant {
		jevEqual(t, n, clip[n], v)
	}
	cbWant, kWant, err := loadJeverationCodebook("", filepath.Join(o.Tokenizer, "model.safetensors"))
	if err != nil {
		t.Fatal(err)
	}
	cb, k, err := loadJeverationCodebook(dir, "")
	if err != nil {
		t.Fatal(err)
	}
	if k != kWant || !slices.Equal(cb, cbWant) {
		t.Fatal("converted codebook differs")
	}
	for _, name := range []string{"generator.safetensors", "decoder.safetensors"} {
		if _, err = jevLoadConverted(dir, name); err != nil {
			t.Fatal(err)
		}
	}

	manifest := func() string {
		raw, err := os.ReadFile(filepath.Join(dir, "manifest.json"))
		if err != nil {
			t.Fatal(err)
		}
		return string(raw)
	}
	first := manifest()
	if again, err := convertJeveration(ctx, o, false); err != nil || again != dir || manifest() != first {
		t.Fatalf("valid snapshot not reused: %v %s", err, again)
	}
	srcs, err := jevSources(o, false)
	if err != nil {
		t.Fatal(err)
	}
	if !jevSnapshotValid(dir, srcs) {
		t.Fatal("fresh snapshot reported stale")
	}
	// A changed source invalidates it.
	future := time.Now().Add(time.Hour)
	if err = os.Chtimes(filepath.Join(o.Weights, "decoder512.pt"), future, future); err != nil {
		t.Fatal(err)
	}
	if srcs, err = jevSources(o, false); err != nil {
		t.Fatal(err)
	}
	if jevSnapshotValid(dir, srcs) {
		t.Fatal("snapshot of a changed source reported valid")
	}
	time.Sleep(1100 * time.Millisecond) // a new RFC 3339 timestamp
	if _, err = convertJeveration(ctx, o, false); err != nil {
		t.Fatal(err)
	}
	second := manifest()
	if second == first || !jevSnapshotValid(dir, srcs) {
		t.Fatal("stale snapshot not rewritten")
	}
	// So does a damaged output.
	if err = os.Truncate(filepath.Join(dir, "decoder.safetensors"), 10); err != nil {
		t.Fatal(err)
	}
	if jevSnapshotValid(dir, srcs) {
		t.Fatal("truncated snapshot reported valid")
	}
	// A conversion that cannot finish leaves nothing behind (the caller
	// then reads the released files).
	if err = os.Remove(filepath.Join(o.Weights, "jeveration.pt")); err != nil {
		t.Fatal(err)
	}
	if _, err = convertJeveration(ctx, o, false); err == nil {
		t.Fatal("conversion without jeveration.pt succeeded")
	}
	if entries, _ = os.ReadDir(filepath.Dir(dir)); len(entries) != 1 {
		t.Fatalf("leftovers after a failed conversion: %v", entries)
	}
}

func TestJeverationSnapshotKeyPinned(t *testing.T) {
	key := jevSnapshotKey(nil, true)
	if want := jeverationRevision[:12] + "-" + jeverationTokenizerRevision[:12] + "-" + jeverationCLIPRevision[:12]; key != want {
		t.Fatalf("key %s, want %s", key, want)
	}
}
