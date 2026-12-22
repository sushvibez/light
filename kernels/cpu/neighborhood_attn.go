package cpu

import (
	"math"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/parallel"
	"github.com/sushvibez/light/internal/registry"
)

func init() {
	registry.Register(registry.Key{Op: "neighborhood_attn3d", Dev: device.KindCPU, DType: dtype.F32}, neighborhoodAttn3D)
}

// naWindow is ops.NAWindow: the first position, count and stride of the
// window along an axis of length n for query position i.
func naWindow(i, n, kernel, dilation int, causal bool) (start, count, stride int) {
	d := max(dilation, 1)
	g, ig := i%d, i/d
	if causal {
		s := max(ig-kernel+1, 0)
		return g + s*d, ig - s + 1, d
	}
	ng := (n - g + d - 1) / d
	s := min(max(ig-kernel/2, 0), ng-kernel)
	return g + s*d, kernel, d
}

// neighborhoodAttn3D: ops.NeighborhoodAttention3D on the CPU.
//
//	Inputs: q, k, v (B, T, H, W, heads, D) F32 contiguous
//	Output: (B, T, H, W, heads, D)
//	Attrs:  "kernel", "dilation" [3]int, "causal" [3]bool, "scale" float32
func neighborhoodAttn3D(ctx *registry.Context) error {
	q, k, v, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Inputs[2], ctx.Output
	kern, dil := ctx.Attrs["kernel"].([3]int), ctx.Attrs["dilation"].([3]int)
	causal, scale := ctx.Attrs["causal"].([3]bool), ctx.Attrs["scale"].(float32)
	B, T, H, W, NH, D := q.Dim(0), q.Dim(1), q.Dim(2), q.Dim(3), q.Dim(4), q.Dim(5)
	qs, ks, vs, os := asSlice[float32](q), asSlice[float32](k), asSlice[float32](v), asSlice[float32](out)
	tok := NH * D // stride between tokens
	maxWin := kern[0] * kern[1] * kern[2]
	n := B * T * H * W
	parallel.For(n*NH, 1+parallel.Grain/(maxWin*D), func(lo, hi int) {
		sc := make([]float32, maxWin)
		idx := make([]int, maxWin)
		acc := make([]float32, D)
		for qi := lo; qi < hi; qi++ {
			h, r := qi%NH, qi/NH
			x := r % W
			y := (r / W) % H
			t := (r / (W * H)) % T
			b := r / (W * H * T)
			t0, tn, ts := naWindow(t, T, kern[0], dil[0], causal[0])
			y0, yn, ys := naWindow(y, H, kern[1], dil[1], causal[1])
			x0, xn, xs := naWindow(x, W, kern[2], dil[2], causal[2])
			qv := qs[r*tok+h*D:][:D]
			m := float32(math.Inf(-1))
			c := 0
			for it := range tn {
				for iy := range yn {
					for ix := range xn {
						kr := ((b*T+t0+it*ts)*H+y0+iy*ys)*W + x0 + ix*xs
						kv := ks[kr*tok+h*D:][:D]
						var s float32
						for d := range D {
							s += qv[d] * kv[d]
						}
						s *= scale
						sc[c], idx[c] = s, kr
						m = max(m, s)
						c++
					}
				}
			}
			var sum float32
			for j := range c {
				sc[j] = float32(math.Exp(float64(sc[j] - m)))
				sum += sc[j]
			}
			clear(acc)
			for j := range c {
				p := sc[j] / sum
				vv := vs[idx[j]*tok+h*D:][:D]
				for d := range D {
					acc[d] += p * vv[d]
				}
			}
			copy(os[r*tok+h*D:][:D], acc)
		}
	})
	return nil
}
