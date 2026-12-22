package ops_test

import (
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// wkvWant is ops.WKV in float64 from zero state: y (B, T, C) and the final
// state (B, H, N, N).
func wkvWant(H, N, B, T int, static bool, r, k, v, w, u []float32) (y, s []float64) {
	C := H * N
	y, s = make([]float64, B*T*C), make([]float64, B*H*N*N)
	for b := range B {
		for h := range H {
			st := s[(b*H+h)*N*N:][:N*N]
			for t := range T {
				base := (b*T+t)*C + h*N
				for i := range N {
					vi := float64(v[base+i])
					var acc float64
					for j := range N {
						wj := w[h*N+j]
						if !static {
							wj = w[base+j]
						}
						kv := float64(k[base+j]) * vi
						acc += float64(r[base+j]) * (float64(u[h*N+j])*kv + st[j*N+i])
						st[j*N+i] = st[j*N+i]*math.Exp(-math.Exp(float64(wj))) + kv
					}
					y[base+i] = acc
				}
			}
		}
	}
	return y, s
}

// The WKV op against float64 on every device with the kernel: several
// batches and heads (the WebGPU kernel's index arithmetic), head sizes
// below 64 (idle threads), per-token (v6) and static (v5) decays, and the
// sequence fed in pieces with one-token steps updating the state in place
// (the pieces match the whole); a 300-token prompt for the long-sequence
// recurrence; CUDA when built in.
func TestWKV(t *testing.T) {
	devs := []device.Device{device.CPU()}
	if d, err := device.WebGPU(0); err == nil {
		devs = append(devs, d)
	}
	if d, err := device.CUDA(0); err == nil {
		devs = append(devs, d)
	}
	for _, c := range []struct{ H, N, B, T int }{{3, 64, 2, 9}, {2, 16, 3, 6}, {1, 40, 1, 5}, {2, 33, 1, 7}, {1, 64, 1, 300}} {
		for _, static := range []bool{false, true} {
			H, N, B, T := c.H, c.N, c.B, c.T
			C := H * N
			rng := rand.New(rand.NewPCG(5, uint64(N)))
			vec := func(n int, center, spread float64) []float32 {
				x := make([]float32, n)
				for i := range x {
					x[i] = float32(center + spread*(2*rng.Float64()-1))
				}
				return x
			}
			r, k, v := vec(B*T*C, 0, 1), vec(B*T*C, 0, 1), vec(B*T*C, 0, 1)
			u := vec(C, 0.3, 0.5)
			wn := B * T * C
			if static {
				wn = C
			}
			w := vec(wn, -2.5, 3.5) // decays exp(-exp(w)) from ~1 to ~0.07
			wantY, wantS := wkvWant(H, N, B, T, static, r, k, v, w, u)
			for _, dev := range devs {
				t.Run(fmt.Sprintf("H%d/N%d/B%d/T%d/static=%v/%v", H, N, B, T, static, dev), func(t *testing.T) {
					on := func(x []float32, dims ...int) *tensor.Tensor {
						y, err := tensor.New(x, dims, device.CPU())
						if err == nil {
							y, err = y.To(dev)
						}
						if err != nil {
							t.Fatal(err)
						}
						return y
					}
					host := func(x *tensor.Tensor) []float32 {
						x, err := x.To(device.CPU())
						if err != nil {
							t.Fatal(err)
						}
						return slices.Clone(tensor.MustSlice[float32](x))
					}
					rT, kT, vT, uT := on(r, B, T, C), on(k, B, T, C), on(v, B, T, C), on(u, C)
					var wT *tensor.Tensor
					if static {
						wT = on(w, C)
					} else {
						wT = on(w, B, T, C)
					}
					op := ops.WKV{Heads: H, HeadSize: N}
					run := func(pieces []int) (y, s []float32) {
						var ys []*tensor.Tensor
						var state *tensor.Tensor
						off := 0
						for _, n := range pieces {
							cut := func(x *tensor.Tensor) *tensor.Tensor {
								p, err := x.Narrow(1, off, n)
								if err == nil {
									p, err = p.Contiguous()
								}
								if err != nil {
									t.Fatal(err)
								}
								return p
							}
							wp := wT
							if !static {
								wp = cut(wT)
							}
							inPlace := n == 1 && state != nil
							yp, fin, err := op.Forward(cut(rT), cut(kT), cut(vT), wp, uT, state, inPlace)
							if err != nil {
								t.Fatal(err)
							}
							if inPlace && fin != state {
								t.Fatal("a one-token step moved the state")
							}
							off += n
							ys, state = append(ys, yp), fin
						}
						all, err := ops.Concat(ys, 1)
						if err != nil {
							t.Fatal(err)
						}
						return host(all), host(state)
					}
					y, s := run([]int{T})
					for _, x := range []struct {
						name string
						got  []float32
						want []float64
					}{{"y", y, wantY}, {"state", s, wantS}} {
						worst, size := 0.0, 0.0
						for i, w := range x.want {
							worst, size = max(worst, math.Abs(float64(x.got[i])-w)), max(size, math.Abs(w))
						}
						t.Logf("%s: max diff %.3g (relative %.3g)", x.name, worst, worst/size)
						if len(x.got) != len(x.want) || !(worst <= 1e-5*size) {
							t.Errorf("%s: %d values, max diff %g at size %g", x.name, len(x.got), worst, size)
						}
					}
					for _, pieces := range [][]int{{1, T - 1}, {T - 2, 1, 1}, {2, 1, T - 3}} {
						py, ps := run(pieces)
						// The state is F32 between calls (float64 within one
						// on the CPU), so pieces round where the whole does not.
						for _, x := range [][2][]float32{{py, y}, {ps, s}} {
							worst, size := 0.0, 0.0
							for i, w := range x[1] {
								worst, size = max(worst, math.Abs(float64(x[0][i]-w))), max(size, math.Abs(float64(w)))
							}
							if !(worst <= 1e-5*size) {
								t.Errorf("pieces %v: differs from the whole by %g at size %g", pieces, worst, size)
							}
						}
					}
				})
			}
		}
	}
}
