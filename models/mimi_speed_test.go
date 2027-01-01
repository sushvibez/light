package models

import (
	"encoding/binary"
	"math"
	"math/rand/v2"
	"os"
	"runtime"
	"strconv"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/tensor"
)

// TestMimiDecodeSpeed times the full-sequence Mimi decode (codes to audio)
// on the CPU with kyutai/mimi's shapes and random weights (uniform
// ±1/sqrt(fan-in); norms and layer scales near 1). Opt-in:
// LIGHT_MIMI_SPEED=1, LIGHT_MIMI_SECONDS (default 4), LIGHT_MIMI_CODEBOOKS
// (default 32), LIGHT_MIMI_OUT (a file for the raw F32 audio).
// scripts/verify/mimi_decode_speed.py times transformers on the same
// shapes. Run with -cpuprofile to profile.
func TestMimiDecodeSpeed(t *testing.T) {
	if os.Getenv("LIGHT_MIMI_SPEED") == "" {
		t.Skip("set LIGHT_MIMI_SPEED=1")
	}
	secs, ncb := 4.0, 32
	if v, err := strconv.ParseFloat(os.Getenv("LIGHT_MIMI_SECONDS"), 64); err == nil {
		secs = v
	}
	if v, err := strconv.Atoi(os.Getenv("LIGHT_MIMI_CODEBOOKS")); err == nil {
		ncb = v
	}
	cpu := device.CPU()
	cfg := DefaultMimiConfig()
	m, err := NewMimi(cfg, cpu)
	if err != nil {
		t.Fatal(err)
	}
	r := rand.New(rand.NewPCG(1, 2))
	for _, p := range m.Parameters() {
		v := make([]float32, p.NumElements())
		a, c := float32(1/math.Sqrt(float64(p.NumElements()/p.Dim(0)))), float32(0)
		if p.Rank() == 1 {
			a, c = 0.1, 1
		}
		for i := range v {
			v[i] = c + a*(2*r.Float32()-1)
		}
		src, err := tensor.New(v, p.Shape().Dims(), cpu)
		if err != nil {
			t.Fatal(err)
		}
		if err := p.CopyFrom(src); err != nil {
			t.Fatal(err)
		}
	}
	for _, cb := range append(append([]*mimiCodebook{}, m.Semantic.Layers...), m.Acoustic.Layers...) {
		cb.embed = nil // EmbedSum / ClusterUsage changed
	}
	T := int(secs * cfg.FrameRate)
	codes := make([]int64, ncb*T)
	for i := range codes {
		codes[i] = int64(r.IntN(cfg.CodebookSize))
	}
	x, err := tensor.New(codes, []int{1, ncb, T}, cpu)
	if err != nil {
		t.Fatal(err)
	}
	best := time.Duration(math.MaxInt64)
	var out *tensor.Tensor
	for i := range 4 {
		t0 := time.Now()
		if out, err = m.Decode(x); err != nil {
			t.Fatal(err)
		}
		if d := time.Since(t0); i > 0 && d < best {
			best = d
		}
	}
	y := tensor.MustSlice[float32](out)
	var ss float64
	for _, v := range y {
		ss += float64(v) * float64(v)
	}
	if p := os.Getenv("LIGHT_MIMI_OUT"); p != "" { // raw little-endian F32, to compare builds
		b := make([]byte, 4*len(y))
		for i, v := range y {
			binary.LittleEndian.PutUint32(b[4*i:], math.Float32bits(v))
		}
		if err := os.WriteFile(p, b, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	t.Logf("Mimi decode %d frames x %d codebooks -> %v, GOMAXPROCS %d: best of 3 %.3f s (rms %.4g)",
		T, ncb, out.Shape(), runtime.GOMAXPROCS(0), best.Seconds(), math.Sqrt(ss/float64(len(y))))
	// The encoder (Kyutai STT, Moshi) on a random signal of the same length.
	wav := make([]float32, T*cfg.HopLength())
	for i := range wav {
		wav[i] = 0.3 * (2*r.Float32() - 1)
	}
	a, err := tensor.New(wav, []int{1, 1, len(wav)}, cpu)
	if err != nil {
		t.Fatal(err)
	}
	best = time.Duration(math.MaxInt64)
	for i := range 4 {
		t0 := time.Now()
		if out, err = m.Encode(a, ncb); err != nil {
			t.Fatal(err)
		}
		if d := time.Since(t0); i > 0 && d < best {
			best = d
		}
	}
	t.Logf("Mimi encode %d samples -> %v, GOMAXPROCS %d: best of 3 %.3f s", len(wav), out.Shape(), runtime.GOMAXPROCS(0), best.Seconds())
}
