package models

import (
	"bytes"
	"github.com/sushvibez/light/internal/testfix"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/testtmp"
	"github.com/sushvibez/light/pth"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

func jevSameTensor(t *testing.T, name string, got, want *tensor.Tensor) {
	t.Helper()
	if got.DType() != want.DType() || !got.Shape().Equal(want.Shape()) {
		t.Fatalf("%s: %v %v, want %v %v", name, got.DType(), got.Shape(), want.DType(), want.Shape())
	}
	g, err := got.Contiguous()
	if err != nil {
		t.Fatal(err)
	}
	w, err := want.Contiguous()
	if err != nil {
		t.Fatal(err)
	}
	n := got.DType().ByteSize(got.NumElements())
	if !bytes.Equal(g.Storage().RawCPUBytes()[:n], w.Storage().RawCPUBytes()[:n]) {
		t.Fatalf("%s: values differ", name)
	}
}

// jevConvert writes entries to a file and maps it back.
func jevConvert(t *testing.T, entries []safetensors.Entry) map[string]*tensor.Tensor {
	t.Helper()
	path := filepath.Join(testtmp.Dir(t), "converted.safetensors")
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	if err = safetensors.WriteStream(f, entries, nil); err != nil {
		t.Fatal(err)
	}
	if err = f.Close(); err != nil {
		t.Fatal(err)
	}
	ts, _, err := safetensors.LoadFiles([]string{path}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	for n, v := range ts {
		if v.Storage().Unaligned() {
			t.Errorf("%s: misaligned in the converted file (copied on load)", n)
		}
	}
	return ts
}

func jevKeys[M ~map[string]*tensor.Tensor](m M) []string {
	k := make([]string, 0, len(m))
	for n := range m {
		k = append(k, n)
	}
	sort.Strings(k)
	return k
}

// The converted generator (heads F32, transposed LoRA factors, statistics)
// and decoder (F16 matrices) load the same tensors the pickle path builds.
func TestJeverationConvertedRoundTrip(t *testing.T) {
	testfix.Need(t)
	cpu := device.CPU()
	f, err := pth.Open(testfix.Path(filepath.Join("testdata", "jeveration", "generator.pt")), "")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	entries, err := JeverationEntries(f, "ema.", false, true)
	if err != nil {
		t.Fatal(err)
	}
	for _, n := range []string{"lat_mean", "lat_std"} {
		entries = append(entries, JeverationEntry(f, n, n, dtype.F32, false))
	}
	conv := jevConvert(t, entries)
	want, err := JeverationWeightsFrom(f, "ema.", cpu, false)
	if err != nil {
		t.Fatal(err)
	}
	for _, n := range []string{"lat_mean", "lat_std"} {
		if want[n], err = f.Get(n, cpu); err != nil {
			t.Fatal(err)
		}
	}
	if want["z_pos"] == nil || want["head.pos"] == nil {
		t.Fatal("fixture lacks z_pos / head.pos")
	}

	// Adapters: the same factors nn.NewLoRA builds, installed on the tiny
	// Qwen3.5's released targets.
	load := func() *Qwen35 {
		m, err := LoadQwen35FromHF(filepath.Join(testfix.Path("testdata/qwen35"), "tiny"), cpu, dtype.F32)
		if err != nil {
			t.Fatal(err)
		}
		return m
	}
	ref, got := load(), load()
	if err = LoadJeverationAdapters(ref, f, "ema.", cpu); err != nil {
		t.Fatal(err)
	}
	w, err := JeverationConverted(conv, got, cpu)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(jevKeys(w), jevKeys(want)) {
		t.Fatalf("converted weights %v, want %v", jevKeys(w), jevKeys(want))
	}
	for n, v := range want {
		jevSameTensor(t, n, w[n], v)
	}
	gl, rl := got.JeverationLinears(), ref.JeverationLinears()
	if len(gl) != 26 {
		t.Fatalf("%d adapter targets", len(gl))
	}
	for n, l := range rl {
		if gl[n].LoRA == nil {
			t.Fatalf("%s: no adapter installed", n)
		}
		jevSameTensor(t, n+" Aᵀ", gl[n].LoRA.AT, l.LoRA.AT)
		jevSameTensor(t, n+" Bᵀ", gl[n].LoRA.BT, l.LoRA.BT)
		if gl[n].LoRA.Scale != l.LoRA.Scale {
			t.Fatalf("%s: scale %g, want %g", n, gl[n].LoRA.Scale, l.LoRA.Scale)
		}
	}

	// A converted file without one adapter is rejected, not half-installed silently.
	delete(conv, jevLoRAPrefix+"lm.layers.1.self_attn.q_proj.AT")
	if _, err = JeverationConverted(conv, load(), cpu); err == nil {
		t.Fatal("missing adapter accepted")
	}

	// Decoder at 16-bit storage: F16 matrices, F32 vectors.
	dec, err := OpenJeverationDecoder(testfix.Path(filepath.Join("testdata", "jeveration", "decoder.pt")))
	if err != nil {
		t.Fatal(err)
	}
	defer dec.Close()
	if entries, err = JeverationEntries(dec, "", true, false); err != nil {
		t.Fatal(err)
	}
	dw, err := JeverationConverted(jevConvert(t, entries), nil, cpu)
	if err != nil {
		t.Fatal(err)
	}
	dwant, err := LoadJeverationWeights(testfix.Path(filepath.Join("testdata", "jeveration", "decoder.pt")), "ema_plain", cpu, true)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(jevKeys(dw), jevKeys(dwant)) {
		t.Fatalf("converted decoder %v, want %v", jevKeys(dw), jevKeys(dwant))
	}
	f16 := 0
	for n, v := range dwant {
		jevSameTensor(t, n, dw[n], v)
		if v.DType() == dtype.F16 {
			f16++
		}
	}
	if f16 == 0 {
		t.Fatal("no F16 decoder matrices")
	}
}
