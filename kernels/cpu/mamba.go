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
	if mambaVec && E%4 == 0 {
		mambaScan4(xs, dts, bc, ps, coef, st, fin, out, B, T, E, R, N)
		return nil
	}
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
					h[n] = decayExp(float64(a[n])*dt)*h[n] + u*float64(row[n])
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

// decayExp is exp(x) to about 1e-11 relative (well inside float32) for the
// scan's decays x = negA·dt <= 0: x = (k/8)·ln2 + r with |r| <= ln2/16,
// e^r by its degree-5 Taylor polynomial, 2^(k/8) from a table and the
// exponent bits. math.Exp took two thirds of the voice isolator's Mamba
// blocks. Positive or very negative x go to math.Exp.
func decayExp(x float64) float64 {
	if x > 0 || x < -700 || x != x {
		return math.Exp(x)
	}
	k := int64(x*log2e8 - 0.5) // round to nearest (x <= 0)
	fk := float64(k)
	r := (x - fk*ln2hi8) - fk*ln2lo8
	r2 := r * r
	p := (1 + r) + r2*((0.5+r*(1.0/6))+r2*(1.0/24+r*(1.0/120)))
	return p * exp2Eighths[k&7] * math.Float64frombits(uint64((k>>3)+1023)<<52)
}

// decayExp's reduction constants (shared with the vector step).
const log2e8, ln2hi8, ln2lo8 = 8 * 1.4426950408889634, 6.93147180369123816490e-01 / 8, 1.90821492927058770002e-10 / 8

// exp2Eighths[j] = 2^(j/8).
var exp2Eighths = [8]float64{1, 1.0905077326652577, 1.189207115002721, 1.2968395546510096, 1.4142135623730951, 1.5422108254079407, 1.681792830507429, 1.8340080864093424}
