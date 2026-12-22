package cpu

import (
	"math"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/parallel"
	"github.com/sushvibez/light/internal/registry"
)

func init() {
	registry.Register(registry.Key{Op: "rwkv_wkv", Dev: device.KindCPU, DType: dtype.F32}, rwkvWKV)
}

// rwkvWKV: see ops.WKV. One (batch, head) per task; its state runs in
// float64 within a call (kept in F32 between calls).
//
//	Inputs: r, k, v (B,T,C), w (B,T,C) or (C,) when "static", u (C,),
//	        state (B,H,N,N), final (B,H,N,N) written (may be state)
//	Output: (B,T,C)
//	Attrs:  "heads" int, "static" bool
func rwkvWKV(ctx *registry.Context) error {
	r := ctx.Inputs[0]
	H, static := ctx.Attrs["heads"].(int), ctx.Attrs["static"].(bool)
	B, T, C := r.Dim(0), r.Dim(1), r.Dim(2)
	N := C / H
	rs, ks, vs := asSlice[float32](r), asSlice[float32](ctx.Inputs[1]), asSlice[float32](ctx.Inputs[2])
	ws, us := asSlice[float32](ctx.Inputs[3]), asSlice[float32](ctx.Inputs[4])
	st, fin, out := asSlice[float32](ctx.Inputs[5]), asSlice[float32](ctx.Inputs[6]), asSlice[float32](ctx.Output)
	parallel.For(B*H, 1+parallel.Grain/(T*N*N+1), func(lo, hi int) {
		s := make([]float64, N*N)
		rr, kk, dd, uu := make([]float64, N), make([]float64, N), make([]float64, N), make([]float64, N)
		for bh := lo; bh < hi; bh++ {
			b, h := bh/H, bh%H
			for i := range s {
				s[i] = float64(st[bh*N*N+i])
			}
			for j := range N {
				uu[j] = float64(us[h*N+j])
				if static {
					dd[j] = math.Exp(-math.Exp(float64(ws[h*N+j])))
				}
			}
			for t := range T {
				base := (b*T+t)*C + h*N
				for j := range N {
					rr[j], kk[j] = float64(rs[base+j]), float64(ks[base+j])
					if !static {
						dd[j] = math.Exp(-math.Exp(float64(ws[base+j])))
					}
				}
				for i := range N {
					vi := float64(vs[base+i])
					y := 0.0
					for j := range N {
						kv := kk[j] * vi
						y += rr[j] * (uu[j]*kv + s[j*N+i])
						s[j*N+i] = s[j*N+i]*dd[j] + kv
					}
					out[base+i] = float32(y)
				}
			}
			for i := range s {
				fin[bh*N*N+i] = float32(s[i])
			}
		}
	})
	return nil
}
