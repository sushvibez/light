package diffusion

import (
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// emu35Dir is scripts/verify/ref_emu35_tiny.py's output: a tiny release
// (the decoder without its embedding and LM head, which emu35Table makes)
// and the release's own outputs on it (F32, CPU).
const emu35Dir = "testdata/emu35-tiny"

type emu35Run struct {
	Guidance     float64 `json:"guidance"`
	Height       *int    `json:"height"`
	Width        *int    `json:"width"`
	MaxNewTokens int     `json:"max_new_tokens"`
	Question     string  `json:"question"`
	ImageArea    int     `json:"image_area"`
}

type emu35Ref struct {
	Runs      map[string]emu35Run `json:"runs"`
	Tokenizer []struct {
		Text string  `json:"text"`
		IDs  []int64 `json:"ids"`
	} `json:"tokenizer"`
	t map[string]*tensor.Tensor
}

func loadEmu35Ref(t *testing.T) *emu35Ref {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join(emu35Dir, "ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	r := &emu35Ref{}
	if err := json.Unmarshal(raw, r); err != nil {
		t.Fatal(err)
	}
	if r.t, _, err = safetensors.LoadFiles([]string{filepath.Join(emu35Dir, "ref.safetensors")}, device.CPU()); err != nil {
		t.Fatal(err)
	}
	return r
}

func (r *emu35Ref) get(t *testing.T, name string) *tensor.Tensor {
	t.Helper()
	x := r.t[name]
	if x == nil {
		t.Fatalf("no reference %q", name)
	}
	return x
}

func (r *emu35Ref) f32(t *testing.T, name string) []float32 {
	return tensor.MustSlice[float32](r.get(t, name))
}

func (r *emu35Ref) i64(t *testing.T, name string) []int64 {
	return tensor.MustSlice[int64](r.get(t, name))
}

func emu35Close(t *testing.T, what string, got, want []float32, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: %d values, want %d", what, len(got), len(want))
	}
	worst, scale := maxDiff(got, want)
	t.Logf("%s: max |diff| %.3g (scale %.3g)", what, worst, scale)
	if worst > tol*max(1, scale) {
		t.Errorf("%s: max |diff| %.3g > %.3g", what, worst, tol*max(1, scale))
	}
}

// TestEmu35VQTiny encodes a random image and decodes its codes with the
// vision tokenizer (the release's IBQ and the Hub's class agree on it).
func TestEmu35VQTiny(t *testing.T) {
	r := loadEmu35Ref(t)
	vq, err := models.LoadEmu35VQ(filepath.Join(emu35Dir, "vq"), device.CPU(), dtype.F32)
	if err != nil {
		t.Fatal(err)
	}
	img := r.get(t, "vq.image")
	z, err := vq.Latent(img)
	if err != nil {
		t.Fatal(err)
	}
	emu35Close(t, "latent", tensor.MustSlice[float32](z), r.f32(t, "vq.z"), 1e-5)
	codes, h, w, err := vq.Encode(img)
	if err != nil {
		t.Fatal(err)
	}
	if want := r.i64(t, "vq.codes"); !slices.Equal(codes, want) {
		t.Errorf("codes %v, want %v", codes, want)
	}
	x, err := vq.Decode(r.i64(t, "vq.codes"), h, w)
	if err != nil {
		t.Fatal(err)
	}
	emu35Close(t, "decoded", tensor.MustSlice[float32](x), r.f32(t, "vq.decoded"), 1e-5)
}
