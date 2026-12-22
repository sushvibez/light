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

// mamba2Want is the mixer between the projections, in float64.
func mamba2Want(m ops.Mamba2, K, B, T int, eps float64, proj, w, bias, dtBias, negA, d, norm []float32) (xbc, y, out, conv, state []float64) {
	I, C, W, G, N := m.Inner(), m.ConvDim(), m.Width(), m.Groups, m.State
	silu := func(x float64) float64 { return x / (1 + math.Exp(-x)) }
	xbc, y, out = make([]float64, B*T*C), make([]float64, B*T*I), make([]float64, B*T*I)
	state, conv = make([]float64, B*m.Heads*m.HeadDim*N), make([]float64, B*C*(K-1))
	at := func(b, t, c int) float64 {
		if t < 0 {
			return 0
		}
		return float64(proj[(b*T+t)*W+I+c])
	}
	for b := range B {
		for c := range C {
			for j := range K - 1 {
				conv[(b*C+c)*(K-1)+j] = at(b, T-K+1+j, c)
			}
		}
		for t := range T {
			row := (b*T + t)
			for c := range C {
				s := float64(bias[c])
				for j := range K {
					s += float64(w[c*K+j]) * at(b, t-K+1+j, c)
				}
				xbc[row*C+c] = silu(s)
			}
			for h := range m.Heads {
				g := h / (m.Heads / G)
				dt := math.Log1p(math.Exp(float64(proj[row*W+I+C+h]) + float64(dtBias[h])))
				a := math.Exp(float64(negA[h]) * dt)
				for p := range m.HeadDim {
					x := xbc[row*C+h*m.HeadDim+p]
					s := state[((b*m.Heads+h)*m.HeadDim+p)*N:][:N]
					v := float64(d[h]) * x
					for n := range s {
						s[n] = a*s[n] + dt*x*xbc[row*C+I+g*N+n]
						v += s[n] * xbc[row*C+I+(G+g)*N+n]
					}
					y[row*I+h*m.HeadDim+p] = v
				}
			}
			for g := range G {
				var sum float64
				cols := I / G
				for i := g * cols; i < (g+1)*cols; i++ {
					out[row*I+i] = y[row*I+i] * silu(float64(proj[row*W+i]))
					sum += out[row*I+i] * out[row*I+i]
				}
				for i := g * cols; i < (g+1)*cols; i++ {
					out[row*I+i] *= float64(norm[i]) / math.Sqrt(sum/float64(cols)+eps)
				}
			}
		}
	}
	return xbc, y, out, conv, state
}

// The Mamba-2 ops against a float64 version on every device: small and real
// shapes, F32 and BF16 projections, in one piece and cut anywhere (the state
// and outputs of the pieces are those of the whole, bit for bit on CPU and
// CUDA), with one-token pieces updating the states in place.
func TestMamba2(t *testing.T) {
	devs := []device.Device{device.CPU()}
	if d, err := device.WebGPU(0); err == nil {
		devs = append(devs, d)
	}
	if d, err := device.CUDA(0); err == nil {
		devs = append(devs, d)
	}
	for _, c := range []struct {
		m       ops.Mamba2
		K, B, T int
	}{
		{ops.Mamba2{Heads: 6, HeadDim: 12, Groups: 3, State: 10}, 4, 2, 37},
		{ops.Mamba2{Heads: 4, HeadDim: 8, Groups: 4, State: 16}, 4, 1, 131},
		{ops.Mamba2{Heads: 2, HeadDim: 5, Groups: 1, State: 3}, 3, 1, 9},
		{ops.Mamba2{Heads: 96, HeadDim: 80, Groups: 8, State: 128}, 4, 1, 83},  // Nemotron 3 Nano 4B
		{ops.Mamba2{Heads: 128, HeadDim: 80, Groups: 8, State: 128}, 4, 1, 17}, // Nemotron Nano 9B v2
	} {
		m, K, B, T := c.m, c.K, c.B, c.T
		const eps = 1e-5
		rng := rand.New(rand.NewPCG(1, 2))
		vec := func(n int, center, spread float64) []float32 {
			v := make([]float32, n)
			for i := range v {
				v[i] = float32(center + spread*(2*rng.Float64()-1))
			}
			return v
		}
		w, bias := vec(m.ConvDim()*K, 0, 0.8), vec(m.ConvDim(), 0, 0.1)
		dtBias, negA, d, norm := vec(m.Heads, -3, 3), vec(m.Heads, -8.5, 7.5), vec(m.Heads, 1, 0.5), vec(m.Inner(), 1, 0.2)
		proj := make([]float32, B*T*m.Width())
		for i := range proj { // BF16 values, so that both dtypes have one answer
			proj[i] = dtype.BF16FromF32(float32(1.5 * rng.NormFloat64())).ToF32()
		}
		wantX, wantY, wantO, wantC, wantS := mamba2Want(m, K, B, T, eps, proj, w, bias, dtBias, negA, d, norm)
		for _, dev := range devs {
			for _, dt := range []dtype.DType{dtype.F32, dtype.BF16} {
				if dt == dtype.BF16 && device.IsWebGPU(dev) {
					continue // WebGPU computes in F32 only
				}
				t.Run(fmt.Sprintf("%v/T%d/%v/%v", m, T, dev, dt), func(t *testing.T) {
					on := func(v []float32, dt dtype.DType, dims ...int) *tensor.Tensor {
						x, err := tensor.New(v, dims, device.CPU())
						if err == nil && dt != dtype.F32 {
							x, err = ops.Cast(x, dt)
						}
						if err == nil {
							x, err = x.To(dev)
						}
						if err != nil {
							t.Fatal(err)
						}
						return x
					}
					host := func(x *tensor.Tensor) []float32 {
						x, err := x.To(device.CPU())
						if err != nil {
							t.Fatal(err)
						}
						return tensor.MustSlice[float32](x)
					}
					pT := on(proj, dt, B, T, m.Width())
					wT, bT := on(w, dtype.F32, m.ConvDim(), K), on(bias, dtype.F32, m.ConvDim())
					dbT, aT, dT := on(dtBias, dtype.F32, m.Heads), on(negA, dtype.F32, m.Heads), on(d, dtype.F32, m.Heads)
					nT := on(norm, dtype.F32, m.Inner())
					// run feeds the pieces and returns xbc, y, out, conv state, SSM state.
					run := func(pieces []int) [5][]float32 {
						var parts [3][]*tensor.Tensor
						var conv, rec *tensor.Tensor
						off := 0
						for _, n := range pieces {
							p, err := pT.Narrow(1, off, n)
							if err == nil {
								p, err = p.Contiguous()
							}
							if err != nil {
								t.Fatal(err)
							}
							off += n
							inPlace := n == 1 && conv != nil
							x, conv2, err := m.Conv(p, wT, bT, conv, inPlace)
							if err != nil {
								t.Fatal(err)
							}
							y, rec2, err := m.Scan(x, p, dbT, aT, dT, rec, inPlace)
							if err != nil {
								t.Fatal(err)
							}
							if inPlace && (conv2 != conv || rec2 != rec) {
								t.Fatal("a one-token step moved the states")
							}
							conv, rec = conv2, rec2
							o, err := m.Norm(y, p, nT, eps, dtype.F32)
							if err != nil {
								t.Fatal(err)
							}
							for i, z := range []*tensor.Tensor{x, y, o} {
								parts[i] = append(parts[i], z)
							}
							// The output as BF16 is the F32 one, rounded.
							if dt == dtype.BF16 {
								o16, err := m.Norm(y, p, nT, eps, dtype.BF16)
								if err != nil {
									t.Fatal(err)
								}
								if o16, err = o16.To(device.CPU()); err == nil {
									o16, err = ops.Cast(o16, dtype.F32)
								}
								if err != nil {
									t.Fatal(err)
								}
								rounded := tensor.MustSlice[float32](o16) // a copy
								for i, v := range host(o) {
									if g := rounded[i]; g != dtype.BF16FromF32(v).ToF32() {
										t.Fatalf("BF16 output %d: %g for %g", i, g, v)
									}
								}
							}
						}
						var res [5][]float32
						for i, ps := range parts {
							x, err := ops.Concat(ps, 1)
							if err != nil {
								t.Fatal(err)
							}
							res[i] = host(x)
						}
						res[3], res[4] = host(conv), host(rec)
						return res
					}
					whole := run([]int{T})
					for i, want := range [][]float64{wantX, wantY, wantO, wantC, wantS} {
						worst, size := 0.0, 0.0
						for j, v := range want {
							worst, size = max(worst, math.Abs(float64(whole[i][j])-v)), max(size, math.Abs(v))
						}
						if len(want) != len(whole[i]) || !(worst <= 1e-5*size) {
							t.Errorf("tensor %d of %d: %d values, worst difference %g at size %g", i, 5, len(whole[i]), worst, size)
						}
					}
					ones := []int{T - 5, 1, 1, 1, 1, 1}
					for _, pieces := range [][]int{{1, T - 1}, {5, 1, T - 6}, {T - 2, 2}, ones} {
						for i, got := range run(pieces) {
							worst := 0.0
							for j, v := range whole[i] {
								worst = max(worst, math.Abs(float64(got[j]-v)))
							}
							if tol := 1e-5; worst > tol || (!device.IsWebGPU(dev) && !(device.IsCUDA(dev) && K != 4) && !slices.Equal(got, whole[i])) {
								t.Errorf("pieces %v, tensor %d: differs from the whole by %g", pieces, i, worst)
							}
						}
					}
				})
			}
		}
	}
}

// A slice of a prompt over its cached keys gives the rows the whole prompt's
// causal attention gives there (every device with the kernel: CUDA).
func TestFlashAttentionBF16Prior(t *testing.T) {
	dev, err := device.CUDA(0)
	if err != nil {
		t.Skip(err)
	}
	rng := rand.New(rand.NewPCG(3, 4))
	for _, c := range []struct{ heads, prior, s int }{{1, 1, 1}, {2, 100, 37}, {3, 128, 128}, {5, 1000, 129}, {2, 37, 1500}, {1, 4096, 700}} {
		S := c.prior + c.s
		dims := []int{1, c.heads, S, 128}
		n := c.heads * S * 128
		mk := func(scale float64) *tensor.Tensor {
			v := make([]float32, n)
			for i := range v {
				v[i] = float32(scale * rng.NormFloat64())
			}
			x, err := tensor.New(v, dims, device.CPU())
			if err == nil {
				x, err = ops.Cast(x, dtype.BF16)
			}
			if err == nil {
				x, err = x.To(dev)
			}
			if err != nil {
				t.Fatal(err)
			}
			return x
		}
		q, k, v := mk(1), mk(1), mk(1)
		whole, err := ops.FlashAttentionBF16(q, k, v, true)
		if err != nil {
			t.Fatal(err)
		}
		cut := func(x *tensor.Tensor) *tensor.Tensor {
			y, err := x.Narrow(2, c.prior, c.s)
			if err == nil {
				y, err = y.Contiguous()
			}
			if err != nil {
				t.Fatal(err)
			}
			return y
		}
		got, err := ops.FlashAttentionBF16Prior(cut(q), k, v)
		if err != nil {
			t.Fatal(err)
		}
		a, err := got.To(device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		b, err := cut(whole).To(device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		worst, size := 0.0, 0.0
		want := tensor.MustSlice[float32](b) // a copy
		for i, x := range tensor.MustSlice[float32](a) {
			size = max(size, math.Abs(float64(x)))
			worst = max(worst, math.Abs(float64(x-want[i])))
		}
		t.Logf("%+v: largest difference %.3g", c, worst)
		// The kernel rounds the probabilities to BF16 relative to a running
		// maximum, so both are within 1e-2 of the exact rows.
		if !(worst <= 2e-2*size) {
			t.Errorf("%+v: differs from the whole prompt's rows by %g", c, worst)
		}
	}
}
