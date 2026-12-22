package ops_test

import (
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// mambaScanWant is ops.Mamba.Scan in float64 from zero state: y (B, T, E)
// and the final state (B, E, N). z is proj's second half as the kernel
// reads it.
func mambaScanWant(m ops.Mamba, B, T int, x, dt, xdbc, proj, negA, dtBias, d []float32) (y, s []float64) {
	E, N, R := m.Inner, m.State, m.Rank
	W := R + 2*N
	y, s = make([]float64, B*T*E), make([]float64, B*E*N)
	for b := range B {
		for e := range E {
			h := s[(b*E+e)*N:][:N]
			for t := range T {
				bt := b*T + t
				v := float64(dt[bt*E+e]) + float64(dtBias[e])
				dd := v
				if v <= 20 {
					dd = math.Log1p(math.Exp(v))
				}
				xv := float64(x[bt*E+e])
				acc := 0.0
				for n := range N {
					h[n] = math.Exp(float64(negA[e*N+n])*dd)*h[n] + dd*xv*float64(xdbc[bt*W+R+n])
					acc += h[n] * float64(xdbc[bt*W+R+N+n])
				}
				z := float64(proj[bt*2*E+E+e])
				y[bt*E+e] = (acc + float64(d[e])*xv) * z / (1 + math.Exp(-z))
			}
		}
	}
	return y, s
}

// Mamba-1's selective scan against float64 on every device with the
// kernel: state sizes below, at and above a warp's lanes (CUDA groups
// lanes per channel) and odd channel counts, a 300-token prompt for the
// long recurrence, a BF16 projection (read in place on CUDA), and the
// sequence fed in pieces with one-token steps updating the state in place
// (the pieces match the whole).
func TestMambaScan(t *testing.T) {
	devs := []device.Device{device.CPU()}
	if d, err := device.WebGPU(0); err == nil {
		devs = append(devs, d)
	}
	if d, err := device.CUDA(0); err == nil {
		devs = append(devs, d)
	}
	for _, c := range []struct{ E, N, R, B, T int }{
		{48, 16, 3, 2, 37}, {7, 5, 1, 1, 9}, {3, 33, 2, 3, 5}, {20, 64, 4, 1, 300},
	} {
		for _, pdt := range []dtype.DType{dtype.F32, dtype.BF16} {
			E, N, R, B, T := c.E, c.N, c.R, c.B, c.T
			m := ops.Mamba{Inner: E, State: N, Rank: R}
			rng := rand.New(rand.NewPCG(7, uint64(E*N)))
			vec := func(n int, center, spread float64) []float32 {
				x := make([]float32, n)
				for i := range x {
					x[i] = float32(center + spread*(2*rng.Float64()-1))
				}
				return x
			}
			x, dt := vec(B*T*E, 0, 1), vec(B*T*E, -1, 2)
			xdbc, proj := vec(B*T*(R+2*N), 0, 1), vec(B*T*2*E, 0, 2)
			negA := make([]float32, E*N) // the S4D-real init, A = 1 .. N, spread per channel
			for e := range E {
				for n := range N {
					negA[e*N+n] = -float32(n+1) * (0.5 + float32(e%5)/4)
				}
			}
			dtBias, dSkip := vec(E, -0.5, 1), vec(E, 0.7, 0.7)
			projT, err := tensor.New(proj, []int{B, T, 2 * E}, device.CPU())
			if err != nil {
				t.Fatal(err)
			}
			if pdt == dtype.BF16 { // the reference reads the rounded values
				if projT, err = ops.Cast(projT, dtype.BF16); err != nil {
					t.Fatal(err)
				}
				r, err := ops.Cast(projT, dtype.F32)
				if err != nil {
					t.Fatal(err)
				}
				proj = slices.Clone(tensor.MustSlice[float32](r))
			}
			wantY, wantS := mambaScanWant(m, B, T, x, dt, xdbc, proj, negA, dtBias, dSkip)
			for _, dev := range devs {
				if pdt == dtype.BF16 && device.IsWebGPU(dev) {
					continue // WebGPU activations are F32 only
				}
				t.Run(fmt.Sprintf("E%d/N%d/R%d/B%d/T%d/%v/%v", E, N, R, B, T, pdt, dev), func(t *testing.T) {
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
					xT, dtT, bcT := on(x, B, T, E), on(dt, B, T, E), on(xdbc, B, T, R+2*N)
					pT, err := projT.To(dev)
					if err != nil {
						t.Fatal(err)
					}
					coef, err := ops.MambaCoef(on(negA, E, N), on(dtBias, E), on(dSkip, E), dev)
					if err != nil {
						t.Fatal(err)
					}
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
							inPlace := n == 1 && state != nil
							yp, fin, err := m.Scan(cut(xT), cut(dtT), cut(bcT), cut(pT), coef, state, inPlace)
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
