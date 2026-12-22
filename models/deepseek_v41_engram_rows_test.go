package models

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/tensor"
)

// TestV41EngramRowsMatchScalar: the block-wise F8 row decode of the engram
// gather equals f32(code) · scale per element (E8M0 and F32 scales, blocks
// of 16 and 12 codes so the F16C path and its scalar tail both run).
func TestV41EngramRowsMatchScalar(t *testing.T) {
	rng := rand.New(rand.NewPCG(41, 1))
	for _, c := range []struct{ hd, nb int }{{48, 3}, {36, 3}} {
		R := 7
		codes := make([]byte, R*c.hd)
		for i := range codes {
			codes[i] = byte(rng.IntN(256))
			if codes[i]&0x7F == 0x7F { // NaN codes: not in tables
				codes[i] ^= 1
			}
		}
		table, err := tensor.FromBytes(codes, dtype.F8E4M3, []int{R, c.hd}, device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		e8 := make([]byte, R*c.nb)
		f32 := make([]float32, R*c.nb)
		for i := range e8 {
			e8[i] = byte(110 + rng.IntN(30))
			f32[i] = rng.Float32() * 0.01
		}
		u8, err := tensor.FromBytes(e8, dtype.U8, []int{R, c.nb}, device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		fs, err := tensor.New(f32, []int{R, c.nb}, device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		ids := []int64{3, 0, 6, 3}
		blk := c.hd / c.nb
		for _, s := range []struct {
			t  *tensor.Tensor
			at func(i int) float32
		}{{u8, func(i int) float32 { return e8m0ToF32(e8[i]) }}, {fs, func(i int) float32 { return f32[i] }}} {
			got, err := v41EngramRows(table, s.t, ids)
			if err != nil {
				t.Fatal(err)
			}
			for i, id := range ids {
				r := int(id)
				for j := range c.hd {
					want := dtype.Float8(codes[r*c.hd+j]).ToF32() * s.at(r*c.nb+j/blk)
					if g := got[i*c.hd+j]; math.Float32bits(g) != math.Float32bits(want) {
						t.Fatalf("hd %d row %d col %d: %v, want %v", c.hd, r, j, g, want)
					}
				}
			}
		}
	}
}
