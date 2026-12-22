package cpu

import (
	"math"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/parallel"
	"github.com/sushvibez/light/internal/registry"
)

func init() {
	registry.Register(registry.Key{Op: "mamba_scan", Dev: device.KindCPU, DType: dtype.F32}, mambaScan)
}

// mambaScan: see ops.Mamba.Scan. The recurrence of one channel runs in
// float64 (its state is kept in F32 between calls).
//
//	Inputs: x, dt (B,T,E), xdbc (B,T,R+2N), proj (B,T,2E), coef (E,N+2) rows
//	        [negA | dtBias | d], state (B,E,N), final (B,E,N) written (may be state)
//	Output: (B,T,E)
//	Attrs:  "rank", "state" int
func mambaScan(ctx *registry.Context) error {
	x, proj := ctx.Inputs[0], ctx.Inputs[3]
	R, N := ctx.Attrs["rank"].(int), ctx.Attrs["state"].(int)
	B, T, E := x.Dim(0), x.Dim(1), x.Dim(2)
	W := R + 2*N
	xs, dts, bc, ps := asSlice[float32](x), asSlice[float32](ctx.Inputs[1]), asSlice[float32](ctx.Inputs[2]), asSlice[float32](proj)
	coef := asSlice[float32](ctx.Inputs[4])
	st, fin, out := asSlice[float32](ctx.Inputs[5]), asSlice[float32](ctx.Inputs[6]), asSlice[float32](ctx.Output)
	parallel.For(B*E, 1+parallel.Grain/(T*N+1), func(lo, hi int) {
		h := make([]float64, N)
		for be := lo; be < hi; be++ {
			b, e := be/E, be%E
			for n := range h {
				h[n] = float64(st[be*N+n])
			}
			c := coef[e*(N+2) : (e+1)*(N+2)]
			a, dtBias, dskip := c[:N], c[N], c[N+1]
			for t := range T {
				bt := b*T + t
				xv := float64(xs[bt*E+e])
				dt := softplus(float64(dts[bt*E+e] + dtBias))
				row := bc[bt*W+R : bt*W+W]
				u := dt * xv
				y := 0.0
				for n := range h {
					h[n] = math.Exp(float64(a[n])*dt)*h[n] + u*float64(row[n])
					y += h[n] * float64(row[N+n])
				}
				y += float64(dskip) * xv
				z := float64(ps[bt*2*E+E+e])
				out[bt*E+e] = float32(y * z / (1 + math.Exp(-z)))
			}
			for n := range h {
				fin[be*N+n] = float32(h[n])
			}
		}
	})
	return nil
}
