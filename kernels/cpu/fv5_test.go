package cpu

import (
	"encoding/binary"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/sushvibez/light/quant"
)

// The AVX2 FV5 row decoder gives quant.DecodeFV5Block's bits exactly, for
// random planes (invalid overlaps included) and odd scales.
func TestFV5AVX2Exact(t *testing.T) {
	if !decodeAVX2 {
		t.Skip("no AVX2")
	}
	rng := rand.New(rand.NewPCG(5, 6))
	const nb = 7
	raw := make([]byte, nb*quant.FV5BlockBytes)
	for i := range raw {
		raw[i] = byte(rng.Uint32())
	}
	scales := []float32{0.01, -0.02, 3e30, 1e-40, 0, float32(math.Inf(1)), 0.5}
	for b := range nb {
		binary.LittleEndian.PutUint32(raw[b*quant.FV5BlockBytes:], math.Float32bits(scales[b]))
		binary.LittleEndian.PutUint32(raw[b*quant.FV5BlockBytes+4:], math.Float32bits(-scales[(b+3)%nb]))
	}
	got := make([]float32, nb*quant.QKFV5)
	want := make([]float32, nb*quant.QKFV5)
	fv5RowAVX2(&raw[0], &got[0], nb)
	for b := range nb {
		quant.DecodeFV5Block(raw[b*quant.FV5BlockBytes:], want[b*quant.QKFV5:])
	}
	for i := range want {
		if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
			t.Fatalf("element %d: %g (%08x), want %g (%08x)", i, got[i], math.Float32bits(got[i]), want[i], math.Float32bits(want[i]))
		}
	}
}

// The fused M = 1 kernel equals the decoded row's float64 dot up to F32
// summation order.
func TestFV5DotAVX2(t *testing.T) {
	if !decodeAVX2 {
		t.Skip("no AVX2")
	}
	rng := rand.New(rand.NewPCG(7, 8))
	const nb = 5
	raw := make([]byte, nb*quant.FV5BlockBytes)
	for i := range raw {
		raw[i] = byte(rng.Uint32())
	}
	x := make([]float32, nb*quant.QKFV5)
	for i := range x {
		x[i] = float32(rng.NormFloat64())
	}
	for b := range nb {
		o := raw[b*quant.FV5BlockBytes:]
		binary.LittleEndian.PutUint32(o, math.Float32bits(0.01*float32(b+1)))
		binary.LittleEndian.PutUint32(o[4:], math.Float32bits(-0.03))
	}
	w := make([]float32, len(x))
	for b := range nb {
		quant.DecodeFV5Block(raw[b*quant.FV5BlockBytes:], w[b*quant.QKFV5:])
	}
	var want, mag float64
	for i := range x {
		want += float64(w[i]) * float64(x[i])
		mag += math.Abs(float64(w[i]) * float64(x[i]))
	}
	got := fv5DotAVX2(&raw[0], &x[0], nb)
	if d := math.Abs(float64(got) - want); d > 1e-6*mag {
		t.Fatalf("dot %g, want %g", got, want)
	}
}
