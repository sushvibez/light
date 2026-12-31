//go:build !nocuda && cgo

package ops_test

import (
	"math"
	"math/rand/v2"
	"os"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/cudart"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// wanAttnRef is softmax(q·kᵀ/√D)·v per (batch, head) in F64 for q (B, Sq,
// H, D), k, v (B, Sk, H, D) row-major.
func wanAttnRef(q, k, v []float32, B, Sq, Sk, H, D int) []float64 {
	out := make([]float64, B*Sq*H*D)
	s := make([]float64, Sk)
	sc := 1 / math.Sqrt(float64(D))
	for b := range B {
		for h := range H {
			for i := range Sq {
				qi := q[((b*Sq+i)*H+h)*D:][:D]
				mx := math.Inf(-1)
				for j := range Sk {
					kj := k[((b*Sk+j)*H+h)*D:][:D]
					d := 0.0
					for c := range D {
						d += float64(qi[c]) * float64(kj[c])
					}
					s[j] = d * sc
					mx = math.Max(mx, s[j])
				}
				sum := 0.0
				for j := range Sk {
					s[j] = math.Exp(s[j] - mx)
					sum += s[j]
				}
				o := out[((b*Sq+i)*H+h)*D:][:D]
				for j := range Sk {
					vj := v[((b*Sk+j)*H+h)*D:][:D]
					for c := range D {
						o[c] += s[j] / sum * float64(vj[c])
					}
				}
			}
		}
	}
	return out
}

// The Wan attention kernels against F64: the exact-F32 GEMM path and the
// F32 flash kernel (self and cross attention, a partial last tile), and
// the BF16 flash kernel with Sk != Sq.
func TestWanAttentionCUDA(t *testing.T) {
	gpu := gpuOrSkip(t)
	rng := rand.New(rand.NewPCG(5, 6))
	cpu := device.CPU()
	const B, Sq, H, D = 2, 300, 3, 128
	for _, Sk := range []int{Sq, 77} {
		q := randTensor(t, rng, []int{B, Sq, H, D}, 1, cpu, dtype.F32)
		k := randTensor(t, rng, []int{B, Sk, H, D}, 1, cpu, dtype.F32)
		v := randTensor(t, rng, []int{B, Sk, H, D}, 1, cpu, dtype.F32)
		want := wanAttnRef(f32(t, q), f32(t, k), f32(t, v), B, Sq, Sk, H, D)
		up := func(x *tensor.Tensor, dt dtype.DType) *tensor.Tensor {
			g, err := x.To(gpu)
			if err == nil && dt != dtype.F32 {
				g, err = ops.Cast(g, dt)
			}
			if err != nil {
				t.Fatal(err)
			}
			return g
		}
		for _, c := range []struct {
			name string
			f    func(q, k, v *tensor.Tensor) (*tensor.Tensor, error)
			dt   dtype.DType
			tol  float64
		}{{"gemm f32", ops.WanAttention, dtype.F32, 2e-6}, {"flash f32", ops.WanFlashAttention, dtype.F32, 2e-6},
			{"flash bf16", ops.WanAttentionBF16, dtype.BF16, 3e-2}} {
			o, err := c.f(up(q, c.dt), up(k, c.dt), up(v, c.dt))
			// On Turing the F32 flash kernel's 86 KiB of shared memory does
			// not fit and the BF16 one needs sm_80: both must refuse with
			// an error (models then use the cuBLAS attention).
			major, _, _ := device.CUDAComputeCapability(gpu.Ordinal())
			if (c.name == "flash f32" && !ops.WanFlashOK(gpu)) || (c.name == "flash bf16" && major < 8) {
				if err == nil {
					t.Errorf("Sk %d, %s: ran on a GPU it does not support", Sk, c.name)
				}
				t.Logf("Sk %d, %s: %v", Sk, c.name, err)
				continue
			}
			if err != nil {
				t.Fatal(err)
			}
			if o, err = o.To(cpu); err != nil {
				t.Fatal(err)
			}
			got := f32(t, o)
			md := 0.0
			for i := range want {
				md = math.Max(md, math.Abs(float64(got[i])-want[i]))
			}
			t.Logf("Sk %d, %s: max diff %.3g", Sk, c.name, md)
			if md > c.tol {
				t.Errorf("Sk %d, %s: max diff %.3g > %.3g", Sk, c.name, md, c.tol)
			}
		}
	}
}

// The fused block kernels against a straightforward F64 evaluation: the
// gated residual + modulated LayerNorm (chunks of a (B, 6, C) table, the
// gate from another table), the affine LayerNorm, q / k RMSNorm across
// heads + RoPE, bias (+ GELU); F32 and BF16 outputs.
func TestWanFusedKernelsCUDA(t *testing.T) {
	gpu := gpuOrSkip(t)
	rng := rand.New(rand.NewPCG(7, 8))
	cpu := device.CPU()
	const B, S, C, dh = 2, 19, 256, 64
	mk := func(dims ...int) *tensor.Tensor { return randTensor(t, rng, dims, 1, cpu, dtype.F32) }
	up := func(x *tensor.Tensor) *tensor.Tensor {
		g, err := x.To(gpu)
		if err != nil {
			t.Fatal(err)
		}
		return g
	}
	cmp := func(name string, got *tensor.Tensor, want []float64, tol float64) {
		t.Helper()
		g, err := got.To(cpu)
		if err == nil && g.DType() != dtype.F32 {
			g, err = ops.Cast(g, dtype.F32)
		}
		if err != nil {
			t.Fatal(err)
		}
		gs := f32(t, g)
		md := 0.0
		for i := range want {
			md = math.Max(md, math.Abs(float64(gs[i])-want[i])/math.Max(1, math.Abs(want[i])))
		}
		t.Logf("%s: max rel diff %.3g", name, md)
		if md > tol {
			t.Errorf("%s differs by %.3g", name, md)
		}
	}
	x, y, bias, mod, gtab := mk(B, S, C), mk(B, S, C), mk(C), mk(B, 6, C), mk(B, 2, C)
	w, nb := mk(C), mk(C)
	xs, ys, bs, ms, gs, ws, nbs := f32(t, x), f32(t, y), f32(t, bias), f32(t, mod), f32(t, gtab), f32(t, w), f32(t, nb)
	// x' = x + (y + bias)·gtab[b, 1]; LN(x')·(1 + mod[b, 4]) + mod[b, 3]; and LN(x')·w + nb.
	xr := make([]float64, B*S*C)
	lnMod, lnAff := make([]float64, B*S*C), make([]float64, B*S*C)
	for b := range B {
		for s := range S {
			row := xr[(b*S+s)*C:][:C]
			mean := 0.0
			for c := range C {
				i := (b*S+s)*C + c
				row[c] = float64(xs[i]) + (float64(ys[i])+float64(bs[c]))*float64(gs[(b*2+1)*C+c])
				mean += row[c]
			}
			mean /= C
			v := 0.0
			for c := range C {
				v += (row[c] - mean) * (row[c] - mean)
			}
			inv := 1 / math.Sqrt(v/C+1e-6)
			for c := range C {
				n := (row[c] - mean) * inv
				lnMod[(b*S+s)*C+c] = n*(1+float64(ms[(b*6+4)*C+c])) + float64(ms[(b*6+3)*C+c])
				lnAff[(b*S+s)*C+c] = n*float64(ws[c]) + float64(nbs[c])
			}
		}
	}
	for _, dt := range []dtype.DType{dtype.F32, dtype.BF16} {
		tol := 2e-6
		if dt == dtype.BF16 {
			tol = 8e-3
		}
		xo, n, err := ops.WanResLN(up(x), up(y), up(bias), ops.WanMod{Mod: up(gtab)}, 1,
			ops.WanLN{Mod: ops.WanMod{Mod: up(mod)}, Scale: 4, Shift: 3, Out: dt})
		if err != nil {
			t.Fatal(err)
		}
		cmp("residual", xo, xr, 2e-6)
		cmp("LN + modulation "+dt.String(), n, lnMod, tol)
		_, n, err = ops.WanResLN(up(x), up(y), up(bias), ops.WanMod{Mod: up(gtab)}, 1, ops.WanLN{W: up(w), B: up(nb), Out: dt})
		if err != nil {
			t.Fatal(err)
		}
		cmp("residual + affine LN "+dt.String(), n, lnAff, tol)
	}
	// q / k: RMSNorm over C then RoPE on heads of dh with (1, S, 1, dh) tables.
	gamma := mk(C)
	cs, sn := make([]float32, S*dh), make([]float32, S*dh)
	for s := range S {
		for j := 0; j < dh; j += 2 {
			a := float64(s) * math.Pow(10000, -float64(j)/dh)
			cs[s*dh+j], cs[s*dh+j+1] = float32(math.Cos(a)), float32(math.Cos(a))
			sn[s*dh+j], sn[s*dh+j+1] = float32(math.Sin(a)), float32(math.Sin(a))
		}
	}
	cosT, _ := tensor.New(cs, []int{1, S, 1, dh}, cpu)
	sinT, _ := tensor.New(sn, []int{1, S, 1, dh}, cpu)
	gms := f32(t, gamma)
	qk, bb, gl := make([]float64, B*S*C), make([]float64, B*S*C), make([]float64, B*S*C)
	for r := range B * S {
		ss := 0.0
		z := make([]float64, C)
		for c := range C {
			z[c] = float64(ys[r*C+c]) + float64(bs[c])
			ss += z[c] * z[c]
			bb[r*C+c] = z[c]
			gl[r*C+c] = 0.5 * z[c] * (1 + math.Tanh(0.7978845608028654*(z[c]+0.044715*z[c]*z[c]*z[c])))
		}
		inv := 1 / math.Sqrt(ss/C+1e-6)
		s := r % S
		for c := 0; c < C; c += 2 {
			a, b := z[c]*inv*float64(gms[c]), z[c+1]*inv*float64(gms[c+1])
			ti := s*dh + c%dh
			co, si := float64(cs[ti]), float64(sn[ti])
			qk[r*C+c], qk[r*C+c+1] = a*co-b*si, b*co+a*si
		}
	}
	for _, dt := range []dtype.DType{dtype.F32, dtype.BF16} {
		tol := 2e-6
		if dt == dtype.BF16 {
			tol = 8e-3
		}
		o, err := ops.WanQK(up(y), up(bias), up(gamma), up(cosT), up(sinT), dh, 1e-6, dt)
		if err != nil {
			t.Fatal(err)
		}
		cmp("q/k RMSNorm + RoPE "+dt.String(), o, qk, tol)
		if o, err = ops.WanBias(up(y), up(bias), false, dt); err != nil {
			t.Fatal(err)
		}
		cmp("bias "+dt.String(), o, bb, tol)
		if o, err = ops.WanBias(up(y), up(bias), true, dt); err != nil {
			t.Fatal(err)
		}
		cmp("bias + GELU "+dt.String(), o, gl, max(tol, 1e-5)) // fast-math tanhf, as gelu_f32
	}
}

// Wan2.1-1.3B's attention at 480x832x17 (7800 tokens, 12 heads of 128):
// the F32 GEMM path, the F32 flash kernel, BF16 flash (LIGHT_WAN_ATTN_BENCH=1).
func TestWanAttentionBenchCUDA(t *testing.T) {
	if os.Getenv("LIGHT_WAN_ATTN_BENCH") == "" {
		t.Skip("LIGHT_WAN_ATTN_BENCH not set")
	}
	gpu := gpuOrSkip(t)
	rng := rand.New(rand.NewPCG(9, 10))
	for _, Sk := range []int{7800, 512} {
		mk := func(S int, dt dtype.DType) *tensor.Tensor {
			x := randTensor(t, rng, []int{1, S, 12, 128}, 1, gpu, dtype.F32)
			if dt != dtype.F32 {
				var err error
				if x, err = ops.Cast(x, dt); err != nil {
					t.Fatal(err)
				}
			}
			return x
		}
		for _, c := range []struct {
			name string
			f    func(q, k, v *tensor.Tensor) (*tensor.Tensor, error)
			dt   dtype.DType
		}{{"gemm f32", ops.WanAttention, dtype.F32}, {"flash f32", ops.WanFlashAttention, dtype.F32}, {"flash bf16", ops.WanAttentionBF16, dtype.BF16}} {
			q, k, v := mk(7800, c.dt), mk(Sk, c.dt), mk(Sk, c.dt)
			best := time.Hour
			for range 5 {
				_ = cudart.DeviceSynchronize()
				t0 := time.Now()
				if _, err := c.f(q, k, v); err != nil {
					t.Fatal(err)
				}
				_ = cudart.DeviceSynchronize()
				best = min(best, time.Since(t0))
			}
			fl := 4 * 7800.0 * float64(Sk) * 12 * 128
			t.Logf("Sk %d %s: %v (%.1f TFLOPS)", Sk, c.name, best, fl/best.Seconds()/1e12)
		}
	}
}

// WanChanRMS (the Wan VAE's channel RMSNorm, + SiLU) against an F64
// reference on (N, C, T, H, W), F32 and BF16 outputs.
func TestWanChanRMSCUDA(t *testing.T) {
	dev, err := device.CUDA(0)
	if err != nil {
		t.Skip("no CUDA device")
	}
	rng := rand.New(rand.NewPCG(3, 4))
	for _, sh := range [][]int{{1, 96, 3, 17, 23}, {2, 384, 2, 5, 7}, {1, 5, 1, 1, 3}} {
		N, C := sh[0], sh[1]
		S := sh[2] * sh[3] * sh[4]
		x := make([]float32, N*C*S)
		for i := range x {
			x[i] = float32(rng.NormFloat64() * 2)
		}
		g := make([]float32, C)
		for i := range g {
			g[i] = float32(1 + 0.3*rng.NormFloat64())
		}
		xt, _ := tensor.New(x, sh, dev)
		gt, _ := tensor.New(g, []int{C, 1, 1, 1}, dev)
		for _, silu := range []bool{false, true} {
			want := make([]float64, len(x))
			for n := range N {
				for s := range S {
					var ss float64
					for c := range C {
						v := float64(x[(n*C+c)*S+s])
						ss += v * v
					}
					r := 1 / math.Sqrt(ss/float64(C)+1e-24)
					for c := range C {
						v := float64(x[(n*C+c)*S+s]) * r * float64(g[c])
						if silu {
							v /= 1 + math.Exp(-v)
						}
						want[(n*C+c)*S+s] = v
					}
				}
			}
			for _, dt := range []dtype.DType{dtype.F32, dtype.BF16} {
				y, err := ops.WanChanRMS(xt, gt, 1e-24, silu, dt)
				if err != nil {
					t.Fatal(err)
				}
				if y, err = ops.Cast(y, dtype.F32); err != nil {
					t.Fatal(err)
				}
				c, _ := y.To(device.CPU())
				got := tensor.MustSlice[float32](c)
				md, mx := 0.0, 0.0
				for i := range want {
					md, mx = math.Max(md, math.Abs(float64(got[i])-want[i])), math.Max(mx, math.Abs(want[i]))
				}
				tol := 2e-6
				if dt == dtype.BF16 {
					tol = 8e-3
				}
				t.Logf("%v silu %v %v: max diff %.3g (relative to max |y| %.3g)", sh, silu, dt, md, md/mx)
				if md/mx > tol {
					t.Errorf("%v silu %v %v: max diff %.3g", sh, silu, dt, md)
				}
			}
		}
	}
}
