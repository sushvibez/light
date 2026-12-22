package cpu

import (
	"math"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/parallel"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/internal/simd"
)

func init() {
	registry.Register(registry.Key{Op: "mamba2_conv", Dev: device.KindCPU, DType: dtype.F32}, mamba2Conv)
	registry.Register(registry.Key{Op: "mamba2_scan", Dev: device.KindCPU, DType: dtype.F32}, mamba2Scan)
}

// mamba2Conv: see ops.Mamba2.Conv.
//
//	Inputs: proj (B,T,W), w (C,K), bias (C,), state (B,C,K-1), final written (may be state)
//	Output: (B,T,C)
//	Attrs:  "off" int, the first conv channel of proj
func mamba2Conv(ctx *registry.Context) error {
	proj, w, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Output
	off := ctx.Attrs["off"].(int)
	B, T, W, C, K := proj.Dim(0), proj.Dim(1), proj.Dim(2), w.Dim(0), w.Dim(1)
	ps, ws, bias := asSlice[float32](proj), asSlice[float32](w), asSlice[float32](ctx.Inputs[2])
	ss, fs, os := asSlice[float32](ctx.Inputs[3]), asSlice[float32](ctx.Inputs[4]), asSlice[float32](out)
	P := K - 1
	parallel.For(B*T, 1+parallel.Grain/C, func(lo, hi int) {
		for bt := lo; bt < hi; bt++ {
			b, t := bt/T, bt%T
			o := os[bt*C : (bt+1)*C]
			copy(o, bias)
			for j := range K {
				if i := t - P + j; i < 0 {
					st := ss[b*C*P : (b+1)*C*P]
					for c := range o {
						o[c] += ws[c*K+j] * st[c*P+P+i]
					}
				} else {
					x := ps[(b*T+i)*W+off:][:C]
					for c := range o {
						o[c] += ws[c*K+j] * x[c]
					}
				}
			}
			simd.SiLU(o, o)
		}
	})
	parallel.For(B*C, parallel.Grain, func(lo, hi int) {
		for bc := lo; bc < hi; bc++ {
			b, c := bc/C, bc%C
			for i := range P { // ascending, so that an in-place shift reads before it writes
				if src := T - P + i; src < 0 {
					fs[bc*P+i] = ss[bc*P+P+src]
				} else {
					fs[bc*P+i] = ps[(b*T+src)*W+off+c]
				}
			}
		}
	})
	return nil
}

// mamba2Scan: see ops.Mamba2.Scan.
//
//	Inputs: xbc (B,T,C), proj (B,T,W), dtBias, negA, d (H,), state (B,H,P,N),
//	        final (B,H,P,N) written (may be state)
//	Output: (B,T,H*P)
//	Attrs:  "heads", "head_dim", "groups", "state" int
func mamba2Scan(ctx *registry.Context) error {
	xbc, proj := ctx.Inputs[0], ctx.Inputs[1]
	H, P, G, N := ctx.Attrs["heads"].(int), ctx.Attrs["head_dim"].(int), ctx.Attrs["groups"].(int), ctx.Attrs["state"].(int)
	B, T, C, W := proj.Dim(0), proj.Dim(1), xbc.Dim(2), proj.Dim(2)
	in, ps := asSlice[float32](xbc), asSlice[float32](proj)
	dtBias, negA, ds := asSlice[float32](ctx.Inputs[2]), asSlice[float32](ctx.Inputs[3]), asSlice[float32](ctx.Inputs[4])
	st, fin, out := asSlice[float32](ctx.Inputs[5]), asSlice[float32](ctx.Inputs[6]), asSlice[float32](ctx.Output)
	I := H * P
	parallel.For(B*H, 1, func(lo, hi int) {
		for bh := lo; bh < hi; bh++ {
			b, h := bh/H, bh%H
			S := fin[bh*P*N : (bh+1)*P*N]
			copy(S, st[bh*P*N:(bh+1)*P*N])
			bOff := I + h/(H/G)*N // this head's group in B, then C
			for t := range T {
				bt := b*T + t
				row := in[bt*C : (bt+1)*C]
				dt := softplus(float64(ps[bt*W+I+C+h] + dtBias[h]))
				a := math.Exp(float64(negA[h]) * dt)
				simd.Axpy(float32(a-1), S, S) // S *= a, to 1 ulp of S
				bv, cv := row[bOff:bOff+N], row[bOff+G*N:][:N]
				x, y := row[h*P:(h+1)*P], out[bt*I+h*P:][:P]
				for p, xp := range x {
					s := S[p*N : (p+1)*N]
					simd.Axpy(float32(dt)*xp, bv, s)
					y[p] = simd.Dot(s, cv) + ds[h]*xp
				}
			}
		}
	})
	return nil
}

func softplus(x float64) float64 {
	if x > 20 { // torch's threshold
		return x
	}
	return math.Log1p(math.Exp(x))
}
