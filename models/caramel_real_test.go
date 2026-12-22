package models

import (
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/tokenizer"
)

// Caramel-2 on real weights against the release's MLX code in F32
// (scripts/verify/ref_caramel_real.py). LIGHT_CARAMEL names the weights
// folder, LIGHT_CARAMEL_REF the reference's; LIGHT_CARAMEL_DEVICE=cuda runs
// on the GPU. The text ids, the prefill, the first patch's flow steps, every
// patch with the reference's noise, the stop and the vocoder are compared.
func TestCaramelReal(t *testing.T) {
	dir, ref := os.Getenv("LIGHT_CARAMEL"), os.Getenv("LIGHT_CARAMEL_REF")
	if dir == "" || ref == "" {
		t.Skip("LIGHT_CARAMEL / LIGHT_CARAMEL_REF not set")
	}
	var c struct {
		Text     string
		Voice    string
		Steps    int
		Schedule string
		IDs      []int
		Cap      int
		Patches  int
		PerPatch float64 `json:"seconds_per_patch"`
	}
	raw, err := os.ReadFile(filepath.Join(ref, "case.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &c); err != nil {
		t.Fatal(err)
	}
	dev := device.CPU()
	if os.Getenv("LIGHT_CARAMEL_DEVICE") == "cuda" {
		if dev, err = device.CUDA(0); err != nil {
			t.Fatal(err)
		}
	}
	tok, err := tokenizer.Load(filepath.Join(dir, "tokenizer.json"))
	if err != nil {
		t.Fatal(err)
	}
	ids, err := CaramelEncode(tok, c.Text)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(ids, c.IDs) {
		t.Errorf("ids %v\nwant %v", ids, c.IDs)
	}
	m, err := LoadCaramel(dir, dev)
	if err != nil {
		t.Fatal(err)
	}
	voc, err := LoadCaramelVocoder(dir, m.Cfg.VocoderRates, dev)
	if err != nil {
		t.Fatal(err)
	}
	if got := m.MaxPatches(len(c.IDs), m.Voices[c.Voice].Len); got != c.Cap {
		t.Errorf("cap %d, reference %d", got, c.Cap)
	}
	cpu := func(x *tensor.Tensor) []float32 {
		y, err := x.To(device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		return tensor.MustSlice[float32](y)
	}
	check := func(name string, got, want []float32, limit float64) {
		t.Helper()
		rel, worst := aceRel(got, want)
		t.Logf("%-8s rel %.2e, max |diff| %.2e", name, rel, worst)
		if rel > limit {
			t.Errorf("%s: rel %.2e (limit %g)", name, rel, limit)
		}
	}
	st, err := m.Prefill(c.IDs, c.Voice)
	if err != nil {
		t.Fatal(err)
	}
	prefix, _ := aceReadF32(t, filepath.Join(ref, "prefix.npy"))
	check("prefix", append(cpu(st.LM), cpu(st.Res)...), prefix, 1e-4)
	s, err := m.Schedule(c.Steps, c.Schedule)
	if err != nil {
		t.Fatal(err)
	}
	noise, _ := aceReadF32(t, filepath.Join(ref, "noise.npy"))
	P, F := m.Cfg.PatchSize, m.Cfg.FeatDim
	nz := func(i int) *tensor.Tensor {
		x, err := tensor.New(append([]float32(nil), noise[i*P*F:(i+1)*P*F]...), []int{1, P, F}, dev)
		if err != nil {
			t.Fatal(err)
		}
		return x
	}
	steps, _ := aceReadF32(t, filepath.Join(ref, "steps.npy"))
	var trace []float32
	if _, err := m.Patch(st, s, nz(0), func(x *tensor.Tensor) { trace = append(trace, cpu(x)...) }); err != nil {
		t.Fatal(err)
	}
	check("steps", trace, steps, 1e-4)

	preds, _ := aceReadF32(t, filepath.Join(ref, "preds.npy"))
	var got []float32
	t0 := time.Now()
	for i := range c.Cap {
		p, err := m.Patch(st, s, nz(i), nil)
		if err != nil {
			t.Fatal(err)
		}
		got = append(got, cpu(p)...)
		stop, err := m.Step(st, p)
		if err != nil {
			t.Fatal(err)
		}
		if i > 2 && stop {
			break
		}
	}
	n := len(got) / (P * F)
	t.Logf("%d patches (reference %d), %.2f s a patch (reference %.2f)", n, c.Patches, time.Since(t0).Seconds()/float64(n), c.PerPatch)
	if n != c.Patches {
		t.Errorf("%d patches, reference %d", n, c.Patches)
	}
	if k := min(len(got), len(preds)); k > 0 {
		check("patches", got[:k], preds[:k], 1e-2)
	}
	wav, _ := aceReadF32(t, filepath.Join(ref, "wav.npy"))
	samples, err := voc.Decode(preds, len(preds)/F)
	if err != nil {
		t.Fatal(err)
	}
	check("vocoder", samples, wav, 1e-4)
}
