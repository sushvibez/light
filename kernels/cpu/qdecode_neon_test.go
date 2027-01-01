package cpu

import (
	"math"
	"math/rand/v2"
	"testing"
)

// The NEON row decoders (on arm64 the assembly; elsewhere their Go forms,
// which checks the glue) produce exactly the Go decoders' floats, for
// every format decodeRowNEON handles, and int4RowNEON the GPTQ / AWQ
// formula's, with 1-word and 4-word group tails.
func TestNEONDecodersExact(t *testing.T) {
	t.Logf("NEON assembly: %v", decodeNEON)
	rng := rand.New(rand.NewPCG(41, 42))
	for _, K := range []int{256, 1024} {
		for dt := range ggufNEON {
			dec := ggufDecoders[dt]
			for rep := range 20 {
				raw := randomRow(rng, dt, K)
				if rep == 0 { // extreme scales too: large, subnormal, negative zero
					raw = randomRowScales(rng, dt, K, func() float32 {
						return []float32{60000, -60000, 6e-8, float32(math.Copysign(0, -1)), 1}[rng.IntN(5)]
					})
				}
				want, got, ds := make([]float32, K), make([]float32, K), make([]float32, K/32)
				for b := 0; b < K/dec.elems; b++ {
					dec.decode(raw[b*dec.bytes:], want[b*dec.elems:])
				}
				if !decodeRowNEON(dt, raw, K, got, ds) {
					t.Fatalf("%v: no NEON decoder", dt)
				}
				for i := range want {
					if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
						t.Fatalf("%v K=%d [%d] = %g (%#08x), Go decoder %g (%#08x)", dt, K, i, got[i], math.Float32bits(got[i]), want[i], math.Float32bits(want[i]))
					}
				}
				if decodeNEON {
					clear(got)
					if !decodeRowFast(dt, raw, K, got, ds) {
						t.Fatalf("%v: decodeRowFast declined", dt)
					}
					for i := range want {
						if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
							t.Fatalf("%v decodeRowFast [%d] = %g, Go decoder %g", dt, i, got[i], want[i])
						}
					}
				}
			}
		}
	}
	for _, G := range []int{8, 24, 32, 40, 128} {
		const groups = 5
		K := G * groups
		codes := make([]uint32, K/8)
		s, z := make([]float32, groups), make([]float32, groups)
		for i := range codes {
			codes[i] = rng.Uint32()
		}
		for i := range s {
			s[i], z[i] = 0.01*rng.Float32(), 8*rng.Float32()
		}
		got := make([]float32, K+8)
		got[K] = 7
		int4RowNEON(&codes[0], &s[0], &z[0], &got[0], groups, G/8)
		for k := range K {
			g := k / G
			want := s[g] * (float32((codes[k/8]>>(4*(k%8)))&15) - z[g])
			if math.Float32bits(got[k]) != math.Float32bits(want) {
				t.Fatalf("int4 G=%d [%d] = %g, want %g", G, k, got[k], want)
			}
		}
		if got[K] != 7 {
			t.Fatalf("int4 G=%d wrote past the row", G)
		}
	}
}

// The NEON decoders write exactly one row: nothing past dst[K).
func TestNEONDecodersStayInRow(t *testing.T) {
	rng := rand.New(rand.NewPCG(43, 44))
	const K = 512
	for dt := range ggufNEON {
		raw := randomRow(rng, dt, K)
		got := make([]float32, K+64)
		for i := range got {
			got[i] = 7
		}
		decodeRowNEON(dt, raw, K, got[:K], make([]float32, K/32))
		for i := K; i < len(got); i++ {
			if got[i] != 7 {
				t.Fatalf("%v: wrote dst[%d]", dt, i)
			}
		}
	}
}
