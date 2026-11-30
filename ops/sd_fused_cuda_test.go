//go:build !nocuda && cgo

package ops_test

import (
	"math"
	"math/rand/v2"
	"testing"
	"time"

	"light/device"
	"light/dtype"
	"light/internal/cudart"
	"light/ops"
	"light/tensor"
)

// SDFlashAttention against F64 for the SD UNet's head dims: self-attention
// on column slices of one fused (B, S, 3·H·D) projection, and cross
// attention on 77 keys (a partial last key tile); then its speed at SD
// 1.5's 64 x 64 self-attention (2, 4096, 8 x 40).
func TestSDFlashAttentionCUDA(t *testing.T) {
	gpu := gpuOrSkip(t)
	rng := rand.New(rand.NewPCG(9, 10))
	cpu := device.CPU()
	const B, Sq, H = 2, 200, 3
	for _, D := range []int{40, 64, 80, 128} {
		C := H * D
		for _, Sk := range []int{Sq, 77} {
			var q, k, v, qg, kg, vg *tensor.Tensor
			if Sk == Sq {
				qkv := randTensor(t, rng, []int{B, Sq, 3 * C}, 1, cpu, dtype.F32)
				g, err := qkv.To(gpu)
				if err != nil {
					t.Fatal(err)
				}
				part := func(x *tensor.Tensor, i int) *tensor.Tensor {
					p, err := x.Narrow(2, i*C, C)
					if err != nil {
						t.Fatal(err)
					}
					return p
				}
				q, k, v = part(qkv, 0), part(qkv, 1), part(qkv, 2)
				qg, kg, vg = part(g, 0), part(g, 1), part(g, 2)
			} else {
				q = randTensor(t, rng, []int{B, Sq, C}, 1, cpu, dtype.F32)
				k = randTensor(t, rng, []int{B, Sk, C}, 1, cpu, dtype.F32)
				v = randTensor(t, rng, []int{B, Sk, C}, 1, cpu, dtype.F32)
				var err error
				if qg, err = q.To(gpu); err != nil {
					t.Fatal(err)
				}
				if kg, err = k.To(gpu); err != nil {
					t.Fatal(err)
				}
				if vg, err = v.To(gpu); err != nil {
					t.Fatal(err)
				}
			}
			cont := func(x *tensor.Tensor) []float32 {
				c, err := x.Contiguous()
				if err != nil {
					t.Fatal(err)
				}
				return f32(t, c)
			}
			want := wanAttnRef(cont(q), cont(k), cont(v), B, Sq, Sk, H, D)
			o, err := ops.SDFlashAttention(qg, kg, vg, H)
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
			t.Logf("D %d, Sk %d: max diff %.3g", D, Sk, md)
			if md > 2e-6 {
				t.Errorf("D %d, Sk %d: max diff %.3g", D, Sk, md)
			}
		}
	}
	for _, c := range []struct{ S, Sk, H, D int }{{4096, 4096, 8, 40}, {4096, 77, 8, 40}, {1024, 1024, 8, 80}, {4096, 4096, 10, 64},
		{1024, 1024, 20, 64}} {
		q := randTensor(t, rng, []int{2, c.S, c.H * c.D}, 1, cpu, dtype.F32)
		g, err := q.To(gpu)
		if err != nil {
			t.Fatal(err)
		}
		kv, err := g.Narrow(1, 0, c.Sk)
		if err != nil {
			t.Fatal(err)
		}
		if kv, err = kv.Contiguous(); err != nil {
			t.Fatal(err)
		}
		run := func() {
			if _, err := ops.SDFlashAttention(g, kv, kv, c.H); err != nil {
				t.Fatal(err)
			}
		}
		run()
		_ = cudart.DeviceSynchronize()
		t0 := time.Now()
		const n = 10
		for range n {
			run()
		}
		_ = cudart.DeviceSynchronize()
		d := time.Since(t0).Seconds() / n
		fl := 4.0 * 2 * float64(c.S) * float64(c.Sk) * float64(c.H*c.D)
		t.Logf("(2, %d, %d x %d), %d keys: %.3f ms, %.1f TFLOPS", c.S, c.H, c.D, c.Sk, d*1e3, fl/d/1e12)
		if c.Sk != c.S {
			continue
		}
		// q / k / v as column slices of one (2, S, 3·H·D) projection, as
		// the UNet's fused q / k / v GEMM gives them.
		qkv, err := randTensor(t, rng, []int{2, c.S, 3 * c.H * c.D}, 1, cpu, dtype.F32).To(gpu)
		if err != nil {
			t.Fatal(err)
		}
		C := c.H * c.D
		sl := func(i int) *tensor.Tensor {
			p, err := qkv.Narrow(2, i*C, C)
			if err != nil {
				t.Fatal(err)
			}
			return p
		}
		q3, k3, v3 := sl(0), sl(1), sl(2)
		if _, err := ops.SDFlashAttention(q3, k3, v3, c.H); err != nil {
			t.Fatal(err)
		}
		_ = cudart.DeviceSynchronize()
		t0 = time.Now()
		for range n {
			if _, err := ops.SDFlashAttention(q3, k3, v3, c.H); err != nil {
				t.Fatal(err)
			}
		}
		_ = cudart.DeviceSynchronize()
		d = time.Since(t0).Seconds() / n
		t.Logf("  fused q / k / v slices: %.3f ms, %.1f TFLOPS", d*1e3, fl/d/1e12)
	}
}

// The fused SD kernels against F64 evaluations: GroupNorm of x + cb with
// SiLU / the token layout, bias + residual, the token layout back plus bias
// and residual, residual + LayerNorm (in place), GEGLU with bias.
func TestSDFusedKernelsCUDA(t *testing.T) {
	gpu := gpuOrSkip(t)
	rng := rand.New(rand.NewPCG(11, 12))
	cpu := device.CPU()
	mk := func(dims ...int) *tensor.Tensor { return randTensor(t, rng, dims, 1, cpu, dtype.F32) }
	up := func(x *tensor.Tensor) *tensor.Tensor {
		if x == nil {
			return nil
		}
		g, err := x.To(gpu)
		if err != nil {
			t.Fatal(err)
		}
		return g
	}
	down := func(x *tensor.Tensor) []float32 {
		c, err := x.To(cpu)
		if err != nil {
			t.Fatal(err)
		}
		return f32(t, c)
	}
	check := func(name string, got []float32, want []float64, tol float64) {
		t.Helper()
		if len(got) != len(want) {
			t.Fatalf("%s: %d values, want %d", name, len(got), len(want))
		}
		md := 0.0
		for i := range want {
			md = math.Max(md, math.Abs(float64(got[i])-want[i]))
		}
		t.Logf("%s: max diff %.3g", name, md)
		if md > tol {
			t.Errorf("%s: max diff %.3g > %.3g", name, md, tol)
		}
	}
	silu := func(v float64) float64 { return v / (1 + math.Exp(-v)) }

	const N, C, H, W, G = 2, 64, 6, 10, 32
	HW := H * W
	x, cb, gam, bet := mk(N, C, H, W), mk(N, C), mk(C), mk(C)
	xs, cbs, gs, bs := f32(t, x), f32(t, cb), f32(t, gam), f32(t, bet)
	// Offset the input so the shifted sums matter.
	for i := range xs {
		xs[i] += 3
	}
	x, _ = tensor.New(xs, []int{N, C, H, W}, cpu)
	for _, useCB := range []bool{false, true} {
		for _, act := range []bool{false, true} {
			for _, tr := range []bool{false, true} {
				want := make([]float64, N*C*HW)
				Cg := C / G
				for n := range N {
					for g := range G {
						var s, q float64
						val := func(c, i int) float64 {
							v := float64(xs[(n*C+c)*HW+i])
							if useCB {
								v += float64(cbs[n*C+c])
							}
							return v
						}
						for c := g * Cg; c < (g+1)*Cg; c++ {
							for i := range HW {
								s += val(c, i)
							}
						}
						m := s / float64(Cg*HW)
						for c := g * Cg; c < (g+1)*Cg; c++ {
							for i := range HW {
								q += (val(c, i) - m) * (val(c, i) - m)
							}
						}
						r := 1 / math.Sqrt(q/float64(Cg*HW)+1e-5)
						for c := g * Cg; c < (g+1)*Cg; c++ {
							for i := range HW {
								v := (val(c, i)-m)*r*float64(gs[c]) + float64(bs[c])
								if act {
									v = silu(v)
								}
								if tr {
									want[(n*HW+i)*C+c] = v
								} else {
									want[(n*C+c)*HW+i] = v
								}
							}
						}
					}
				}
				var cbg *tensor.Tensor
				if useCB {
					cbg = up(cb)
				}
				o, err := ops.SDGroupNorm(up(x), cbg, up(gam), up(bet), G, 1e-5, act, tr)
				if err != nil {
					t.Fatal(err)
				}
				check("group norm", down(o), want, 2e-5)
			}
		}
	}

	res, b1, b2 := mk(N, C, H, W), mk(C), mk(C)
	rs, b1s, b2s := f32(t, res), f32(t, b1), f32(t, b2)
	want := make([]float64, N*C*HW)
	for i := range want {
		c := (i / HW) % C
		want[i] = float64(xs[i]) + float64(b1s[c]) + float64(b2s[c]) + float64(rs[i])
	}
	o, err := ops.SDBiasRes(up(x), up(b1), up(b2), up(res))
	if err != nil {
		t.Fatal(err)
	}
	check("bias res", down(o), want, 1e-5)

	h := mk(N, HW, C)
	hs := f32(t, h)
	for n := range N {
		for c := range C {
			for i := range HW {
				want[(n*C+c)*HW+i] = float64(hs[(n*HW+i)*C+c]) + float64(b1s[c]) + float64(rs[(n*C+c)*HW+i])
			}
		}
	}
	if o, err = ops.SDTokRes(up(h), up(b1), up(res)); err != nil {
		t.Fatal(err)
	}
	check("tok res", down(o), want, 1e-5)

	for _, C := range []int{320, 1280} {
		const rows = 37
		x, hh, hb, w, b := mk(rows, C), mk(rows, C), mk(C), mk(C), mk(C)
		xs, hs, hbs, ws, bs := f32(t, x), f32(t, hh), f32(t, hb), f32(t, w), f32(t, b)
		wantS, wantY := make([]float64, rows*C), make([]float64, rows*C)
		for r := range rows {
			var m, q float64
			for c := range C {
				v := float64(xs[r*C+c]) + float64(hs[r*C+c]) + float64(hbs[c])
				wantS[r*C+c] = v
				m += v
			}
			m /= float64(C)
			for c := range C {
				q += (wantS[r*C+c] - m) * (wantS[r*C+c] - m)
			}
			rr := 1 / math.Sqrt(q/float64(C)+1e-5)
			for c := range C {
				wantY[r*C+c] = (wantS[r*C+c]-m)*rr*float64(ws[c]) + float64(bs[c])
			}
		}
		xg := up(x)
		sum, y, err := ops.SDResLN(xg, up(hh), up(hb), up(w), up(b), 1e-5, true)
		if err != nil {
			t.Fatal(err)
		}
		if sum != xg {
			t.Error("res ln: not in place")
		}
		check("res ln sum", down(sum), wantS, 1e-5)
		check("res ln norm", down(y), wantY, 2e-5)
	}

	const rows, I = 5, 64
	y, bias := mk(rows, 2*I), mk(2*I)
	ys, bis := f32(t, y), f32(t, bias)
	wantG := make([]float64, rows*I)
	for r := range rows {
		for c := range I {
			a := float64(ys[r*2*I+c]) + float64(bis[c])
			g := float64(ys[r*2*I+I+c]) + float64(bis[I+c])
			wantG[r*I+c] = a * 0.5 * g * (1 + math.Erf(g/math.Sqrt2))
		}
	}
	if o, err = ops.SDGeGLU(up(y), up(bias)); err != nil {
		t.Fatal(err)
	}
	check("geglu", down(o), wantG, 1e-5)
}
