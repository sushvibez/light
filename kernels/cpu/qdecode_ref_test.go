package cpu

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/quant"
	"github.com/sushvibez/light/tensor"
)

// Every fused-matmul block decoder produces exactly quant.Dequantize's
// floats, over random blocks whose scale fields include the edge values
// (zeros, subnormals, the largest F16, infinities). NaNs compare by
// NaN-ness.
func TestGGUFDecodersMatchDequantize(t *testing.T) {
	rng := rand.New(rand.NewPCG(21, 22))
	edges := []float32{0, float32(math.Copysign(0, -1)), 5.96e-8, -5.96e-8, 6.1e-5, 65504, -65504,
		float32(math.Inf(1)), float32(math.Inf(-1)), 1, -1, 0.5}
	scale := func() float32 {
		if rng.IntN(3) == 0 {
			return edges[rng.IntN(len(edges))]
		}
		return 0.1*rng.Float32() - 0.05
	}
	const K = 2048
	for dt, dec := range ggufDecoders {
		for range 16 {
			raw := randomRowScales(rng, dt, K, scale)
			src, err := tensor.FromBytes(raw, dt, []int{K}, device.CPU())
			if err != nil {
				t.Fatal(dt, err)
			}
			ref, err := quant.Dequantize(src)
			if err != nil {
				t.Fatal(dt, err)
			}
			want := tensor.MustSlice[float32](ref)
			got := make([]float32, K)
			for b := 0; b < K/dec.elems; b++ {
				dec.decode(raw[b*dec.bytes:], got[b*dec.elems:])
			}
			check := func(path string, got []float32) {
				for i := range want {
					g, w := got[i], want[i]
					if math.IsNaN(float64(w)) && math.IsNaN(float64(g)) {
						continue
					}
					if math.Float32bits(g) != math.Float32bits(w) {
						t.Fatalf("%v %s [%d] = %g, quant.Dequantize %g", dt, path, i, g, w)
					}
				}
			}
			check("go", got)
			if decodeAVX2 && ggufAVX2[dt] {
				got := make([]float32, K)
				decodeRowAVX2(dt, raw, K, got, make([]float32, K/32))
				check("avx2", got)
			}
			if ggufNEON[dt] {
				got := make([]float32, K)
				decodeRowNEON(dt, raw, K, got, make([]float32, K/32))
				check("neon", got)
			}
		}
	}
}
