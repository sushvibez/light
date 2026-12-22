package models

import (
	"encoding/json"
	"github.com/sushvibez/light/internal/testfix"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// checkEncodec encodes the reference clip, compares the first chunk's
// encoder output, the codes and scales, then decodes the reference codes.
func checkEncodec(t *testing.T, m *Encodec, dir string, tol float64) {
	t.Helper()
	ref, _, err := safetensors.LoadFiles([]string{filepath.Join(dir, "ref.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	var meta struct {
		Bandwidth float64
		Pad       int
	}
	raw, err := os.ReadFile(filepath.Join(dir, "ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &meta); err != nil {
		t.Fatal(err)
	}
	a := refF32(t, ref, "audio")
	C := ref["audio"].Dim(0)
	L := len(a) / C
	audio, first := make([][]float32, C), make([][]float32, C)
	n := L
	if cl := m.Cfg.ChunkLength(); cl > 0 {
		n = min(cl, L)
	}
	for c := range C {
		audio[c] = a[c*L : (c+1)*L]
		first[c] = audio[c][:n]
	}
	if m.Cfg.Normalize {
		var ss float64
		for i := range n {
			var mono float32
			for c := range C {
				mono += first[c][i]
			}
			mono /= float32(C)
			ss += float64(mono) * float64(mono)
		}
		s := float32(math.Sqrt(ss/float64(n))) + 1e-8
		for c := range C {
			f := make([]float32, n)
			for i := range f {
				f[i] = first[c][i] / s
			}
			first[c] = f
		}
	}
	emb, err := m.Embeddings(first)
	if err != nil {
		t.Fatal(err)
	}
	eh, err := kHost(emb)
	if err != nil {
		t.Fatal(err)
	}
	we := refF32(t, ref, "embeddings")
	codecCmp(t, "embeddings", eh, we, tol*max(1, maxAbs(we)))
	codes, err := m.Encode(audio, meta.Bandwidth)
	if err != nil {
		t.Fatal(err)
	}
	if codes.Pad != meta.Pad {
		t.Errorf("last chunk padding %d, want %d", codes.Pad, meta.Pad)
	}
	want := refInts(t, ref, "codes")
	dims := ref["codes"].Shape().Dims() // (chunks, quantizers, frames)
	bad := 0
	for f := range dims[0] {
		for q := range dims[1] {
			for i := range dims[2] {
				w := want[(f*dims[1]+q)*dims[2]+i]
				if f >= len(codes.Frames) || q >= len(codes.Frames[f]) || i >= len(codes.Frames[f][q]) {
					t.Fatalf("codes are (%d, %d, %d) short of %v", len(codes.Frames), len(codes.Frames[0]), len(codes.Frames[0][0]), dims)
				}
				if codes.Frames[f][q][i] != w {
					bad++
				}
				codes.Frames[f][q][i] = w // decode the reference's codes
			}
		}
	}
	if bad > 0 {
		t.Errorf("%d of %d codes differ", bad, len(want))
	}
	if s, ok := ref["scales"]; ok {
		codecCmp(t, "scales", codes.Scales, tensor.MustSlice[float32](s), 1e-5)
	}
	out, err := m.Decode(codes)
	if err != nil {
		t.Fatal(err)
	}
	var flat []float32
	for _, ch := range out {
		flat = append(flat, ch...)
	}
	codecCmp(t, "audio", flat, refF32(t, ref, "out"), tol)
}

// TestEncodecMatchesReference runs EnCodec with tiny random weights against
// transformers' EncodecModel (scripts/verify/ref_encodec.py): the 24 kHz
// layout (mono, causal, weight norm, four codebooks) and the 48 kHz one
// (stereo, normalized overlapping chunks, centred convolutions, time group
// norm, dilated residual layers). CPU and WebGPU.
func TestEncodecMatchesReference(t *testing.T) {
	for _, dev := range codecDevices() {
		for _, name := range []string{"causal", "chunked"} {
			t.Run(dev.String()+"/"+name, func(t *testing.T) {
				dir := testfix.Path(filepath.Join("testdata", "encodec-tiny", name))
				m, err := LoadEncodec(dir, dev)
				if err != nil {
					t.Fatal(err)
				}
				checkEncodec(t, m, dir, 1e-4)
			})
		}
	}
}

// TestEncodecRealMatchesReference runs facebook/encodec_24khz at 6 kbps on
// a 1 s chirp against transformers (ref_encodec.py --real, saved in
// testdata/encodec-24khz-real). Skipped unless the checkpoint is in the HF
// cache.
func TestEncodecRealMatchesReference(t *testing.T) {
	home, _ := os.UserHomeDir()
	if m, _ := filepath.Glob(filepath.Join(home, ".cache/huggingface/hub/models--facebook--encodec_24khz/snapshots/*/model.safetensors")); len(m) == 0 {
		t.Skip(EncodecRepo + " not in HF cache")
	}
	t.Setenv("HF_HUB_OFFLINE", "1")
	for _, dev := range codecDevices() {
		t.Run(dev.String(), func(t *testing.T) {
			m, err := LoadEncodec(EncodecRepo, dev)
			if err != nil {
				t.Fatal(err)
			}
			checkEncodec(t, m, testfix.Path(filepath.Join("testdata", "encodec-24khz-real")), 2e-4)
		})
	}
}
