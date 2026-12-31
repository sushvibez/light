//go:build !nowebgpu

package webgpu_test

import (
	"fmt"
	"math"
	"testing"

	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// TestMatmulTiledShapes checks the register-tiled matmul (and the old 16x16
// kernels it replaces, still selectable) against a float64 host reference
// on sizes that are not multiples of 4 or of the tile, for B row-major
// (K, N), the (N, K) weight read transposed, and bf16 / f16 weights; and
// a few other tile shapes LIGHT_MM_TILE can pick.
func TestMatmulTiledShapes(t *testing.T) {
	gpu := gpuOrSkip(t)
	shapes := [][3]int{ // M, K, N
		{9, 6, 5}, {13, 7, 9}, {17, 2, 3}, {65, 33, 130}, {70, 20, 129},
		{64, 64, 128}, {128, 256, 64}, {100, 132, 260}, {200, 18, 67},
	}
	kernels := []struct{ name, old, tile, ag, pf string }{
		{"tiled", "", "", "", ""},
		{"old", "old", "", "", ""},
		{"tile 4,4,16,16,16", "", "4,4,16,16,16", "", ""},
		{"tile 4,8,16,16,8", "", "4,8,16,16,8", "", ""},
		{"tile 8,4,16,8,16", "", "8,4,16,8,16", "", ""},
		{"tile 4,8,8,16,32", "", "4,8,8,16,32", "", ""},
		{"tile 4,8,16,16,32 A global", "", "4,8,16,16,32", "1", ""},
		{"tile 4,8,16,16,16 A global", "", "4,8,16,16,16", "1", ""},
		{"tiled prefetch", "", "", "", "1"},
		{"tile 8,4,16,8,16 prefetch", "", "8,4,16,8,16", "", "1"},
		{"tile 4,8,16,16,32 A global prefetch", "", "4,8,16,16,32", "1", "1"},
	}
	for _, kn := range kernels {
		t.Run(kn.name, func(t *testing.T) {
			t.Setenv("LIGHT_WEBGPU_MATMUL", kn.old)
			t.Setenv("LIGHT_MM_TILE", kn.tile)
			t.Setenv("LIGHT_MM_AG", kn.ag)
			t.Setenv("LIGHT_MM_PF", kn.pf)
			for si, s := range shapes {
				M, K, N := s[0], s[1], s[2]
				xh, wh := randF32(M*K, uint64(40+si)), randF32(N*K, uint64(60+si))
				x := mustNew(t, xh, []int{M, K}, gpu)
				w := mustNew(t, wh, []int{N, K}, gpu) // (N, K)
				wT, err := w.Transpose(0, 1)
				if err != nil {
					t.Fatal(err)
				}
				// B (K, N) row-major: the transpose made contiguous.
				bh := make([]float32, K*N)
				for k := range K {
					for n := range N {
						bh[k*N+n] = wh[n*K+k]
					}
				}
				bkn := mustNew(t, bh, []int{K, N}, gpu)
				check := func(what string, y *tensor.Tensor, wv []float32) {
					t.Helper()
					got := toCPUF32(t, y)
					for i := range M {
						for j := range N {
							var want, mag float64
							for k := range K {
								p := float64(xh[i*K+k]) * float64(wv[j*K+k])
								want += p
								mag += math.Abs(p)
							}
							if g := float64(got[i*N+j]); math.Abs(g-want) > 1e-5*mag+1e-5 {
								t.Fatalf("%s M%d K%d N%d: out[%d,%d] = %g, want %g", what, M, K, N, i, j, g, want)
							}
						}
					}
				}
				y, err := ops.MatMul(x, wT)
				if err != nil {
					t.Fatal(err)
				}
				check("transB", y, wh)
				y, err = ops.MatMul(x, bkn)
				if err != nil {
					t.Fatal(err)
				}
				check("row-major B", y, wh)
				if K%2 != 0 {
					continue
				}
				for _, dt := range []dtype.DType{dtype.BF16, dtype.F16} {
					w16, err := ops.Cast(w, dt)
					if err != nil {
						t.Fatal(err)
					}
					wr := make([]float32, len(wh))
					for i, v := range wh {
						if dt == dtype.BF16 {
							wr[i] = dtype.BF16FromF32(v).ToF32()
						} else {
							wr[i] = dtype.HalfFromF32(v).ToF32()
						}
					}
					y, err := ops.MatMulW16(x, w16)
					if err != nil {
						t.Fatal(err)
					}
					check(fmt.Sprint(dt), y, wr)
				}
			}
		})
	}
}
