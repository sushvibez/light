package models

import (
	"github.com/sushvibez/light/internal/testfix"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// codecDevices is the CPU and, when present, WebGPU.
func codecDevices() []device.Device {
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	return devs
}

// codecCmp fails when got and want differ by more than tol (max abs).
func codecCmp(t *testing.T, name string, got, want []float32, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: %d values, want %d", name, len(got), len(want))
	}
	md := 0.0
	for i := range got {
		md = math.Max(md, math.Abs(float64(got[i]-want[i])))
	}
	t.Logf("%s: max diff %.3g", name, md)
	if md > tol || math.IsNaN(md) {
		t.Errorf("%s differs by %.3g", name, md)
	}
}

func maxAbs(v []float32) float64 {
	m := 0.0
	for _, x := range v {
		m = math.Max(m, math.Abs(float64(x)))
	}
	return m
}

func refF32(t *testing.T, ref map[string]*tensor.Tensor, name string) []float32 {
	t.Helper()
	x, ok := ref[name]
	if !ok {
		t.Fatalf("reference has no %s", name)
	}
	v, err := kHost(x)
	if err != nil {
		t.Fatal(err)
	}
	return v
}

func refInts(t *testing.T, ref map[string]*tensor.Tensor, name string) []int {
	t.Helper()
	x, ok := ref[name]
	if !ok {
		t.Fatalf("reference has no %s", name)
	}
	v := tensor.MustSlice[int64](x)
	out := make([]int, len(v))
	for i, c := range v {
		out[i] = int(c)
	}
	return out
}

// snacRefNoise replays the reference's noise.<block> streams.
func snacRefNoise(t *testing.T, ref map[string]*tensor.Tensor) SNACNoise {
	return func(block, n int) []float32 {
		return refF32(t, ref, "noise."+strconv.Itoa(block))
	}
}

func checkSNAC(t *testing.T, m *SNAC, ref map[string]*tensor.Tensor, tol float64) {
	t.Helper()
	audio := refF32(t, ref, "audio")
	z, err := m.Latent(audio)
	if err != nil {
		t.Fatal(err)
	}
	zh, err := kHost(z)
	if err != nil {
		t.Fatal(err)
	}
	// The real latent runs to tens: its bound scales with its range.
	wz := refF32(t, ref, "latent")
	codecCmp(t, "latent", zh, wz, tol*max(1, maxAbs(wz)))
	codes, err := m.Quantize(z)
	if err != nil {
		t.Fatal(err)
	}
	var want [][]int
	for i := range codes {
		w := refInts(t, ref, "codes."+strconv.Itoa(i))
		want = append(want, w)
		bad := 0
		for j := range w {
			if j >= len(codes[i]) || codes[i][j] != w[j] {
				bad++
			}
		}
		if bad > 0 || len(codes[i]) != len(w) {
			t.Errorf("level %d: %d of %d codes differ (%d codes)", i, bad, len(w), len(codes[i]))
		}
	}
	out, err := m.Decode(want, snacRefNoise(t, ref))
	if err != nil {
		t.Fatal(err)
	}
	codecCmp(t, "audio", out, refF32(t, ref, "out"), tol)
}

// TestSNACMatchesReference runs SNAC with tiny random weights against
// snac's own modules (scripts/verify/ref_snac.py): the released 24 kHz
// layout (depthwise residual units, noise blocks, three levels) and the
// 32 / 44 kHz features (windowed local attention), encoder latent, codes
// and decoded audio. CPU and WebGPU.
func TestSNACMatchesReference(t *testing.T) {
	testfix.Need(t)
	for _, dev := range codecDevices() {
		for _, name := range []string{"dw", "attn"} {
			t.Run(dev.String()+"/"+name, func(t *testing.T) {
				dir := filepath.Join(testfix.Path("testdata/snac-tiny"), name)
				m, err := LoadSNAC(dir, dev)
				if err != nil {
					t.Fatal(err)
				}
				ref, _, err := safetensors.LoadFiles([]string{filepath.Join(dir, "ref.safetensors")}, device.CPU())
				if err != nil {
					t.Fatal(err)
				}
				checkSNAC(t, m, ref, 1e-4)
			})
		}
	}
}

// TestSNACRealMatchesReference runs hubertsiuzdak/snac_24khz on a 1 s
// chirp against snac (scripts/verify/ref_snac.py --real, saved in
// testdata/snac-24khz-real; LIGHT_SNAC_REF names another folder). Skipped
// unless the checkpoint is in the HF cache.
func TestSNACRealMatchesReference(t *testing.T) {
	testfix.Need(t)
	dir := os.Getenv("LIGHT_SNAC_REF")
	if dir == "" {
		dir = filepath.Join(testfix.Path("testdata/snac-24khz-real"))
	}
	home, _ := os.UserHomeDir()
	if m, _ := filepath.Glob(filepath.Join(home, ".cache/huggingface/hub/models--hubertsiuzdak--snac_24khz/snapshots/*/pytorch_model.bin")); len(m) == 0 {
		t.Skip(SNACRepo + " not in HF cache")
	}
	t.Setenv("HF_HUB_OFFLINE", "1")
	ref, _, err := safetensors.LoadFiles([]string{filepath.Join(dir, "ref.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	for _, dev := range codecDevices() {
		t.Run(dev.String(), func(t *testing.T) {
			m, err := LoadSNAC(SNACRepo, dev)
			if err != nil {
				t.Fatal(err)
			}
			checkSNAC(t, m, ref, 2e-4)
		})
	}
}
