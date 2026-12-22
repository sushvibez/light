package ops_test

import (
	"fmt"
	"math"
	"math/rand"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// MoENVFP4SiLU (fused on CUDA for decode-sized routings) against MoENVFP4
// with SiLU: the fused kernels round where the unfused ops do.
func TestMoENVFP4SiLU(t *testing.T) {
	rng := rand.New(rand.NewSource(9))
	E, H, I := 9, 64, 48
	gu, dn := nvfp4Rand(t, rng, E, 2*I, H), nvfp4Rand(t, rng, E, H, I)
	for _, dev := range nvfp4Devices(t) {
		gud, err := gu.To(dev)
		if err != nil {
			t.Fatal(err)
		}
		dnd, err := dn.To(dev)
		if err != nil {
			t.Fatal(err)
		}
		for _, c := range [][2]int{{1, 2}, {1, 8}, {3, 4}, {9, 8}} {
			T, tk := c[0], c[1]
			for _, dt := range []dtype.DType{dtype.F32, dtype.BF16} {
				t.Run(fmt.Sprintf("%v/T=%d/k=%d/%v", dev, T, tk, dt), func(t *testing.T) {
					if device.IsWebGPU(dev) && dt == dtype.BF16 {
						t.Skip("BF16 NVFP4 on WebGPU widens through F32")
					}
					x := make([]float32, T*H)
					for i := range x {
						x[i] = float32(rng.NormFloat64())
					}
					xt, err := tensor.New(x, []int{T, H}, dev)
					if err == nil && dt != dtype.F32 {
						xt, err = ops.Cast(xt, dt)
					}
					if err != nil {
						t.Fatal(err)
					}
					ids, wts := make([]int64, T*tk), make([]float32, T*tk)
					for i := range T {
						perm := rng.Perm(E)
						for j := range tk {
							ids[i*tk+j], wts[i*tk+j] = int64(perm[j]), float32(rng.Float64())
						}
					}
					route, err := ops.MoERouteFromIDs(ids, wts, T, tk, dev)
					if err != nil {
						t.Fatal(err)
					}
					want, err := ops.MoENVFP4(xt, gud, dnd, route, tk, ops.SiLU)
					if err != nil {
						t.Fatal(err)
					}
					fused := ops.MoENVFP4Fused(dev, T*tk, dt)
					if fused {
						route.SortedPairs, route.SortedExpts = nil, nil // the fused kernels must not need them
					}
					got, err := ops.MoENVFP4SiLU(xt, gud, dnd, route, tk)
					if err != nil {
						t.Fatal(err)
					}
					gv, wv := nvHostF32(t, got), nvHostF32(t, want)
					var worst, scale float64
					same := 0
					for i := range gv {
						worst = math.Max(worst, math.Abs(float64(gv[i]-wv[i])))
						scale = math.Max(scale, math.Abs(float64(wv[i])))
						if gv[i] == wv[i] {
							same++
						}
					}
					t.Logf("fused %v: %d of %d equal, largest difference %.3g of %.3g", fused, same, len(gv), worst, scale)
					tol := 1e-6 * scale
					if dt == dtype.BF16 {
						tol = 8e-3 * scale // one BF16 step, should an exp round the other way
					}
					if worst > tol {
						t.Errorf("largest difference %.3g of %.3g", worst, scale)
					}
				})
			}
		}
	}
}
