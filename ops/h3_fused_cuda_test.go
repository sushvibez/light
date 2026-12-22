//go:build !nocuda && cgo

package ops_test

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

func h3Max(a, b []float32) (m float64) {
	for i := range b {
		m = math.Max(m, math.Abs(float64(a[i])-float64(b[i])))
	}
	return
}

// H3ResRMS against its formula in F64: the residual in place, the F32 norm,
// the BF16 norm equal to the F32 one rounded, and each half alone; per-token
// modulation rows, at MiniMax-H3's width and a narrow one.
func TestH3ResRMSCUDA(t *testing.T) {
	gpu := gpuOrSkip(t)
	rng := rand.New(rand.NewPCG(11, 12))
	cpu := device.CPU()
	const S, R, eps = 37, 5, 1e-5
	for _, D := range []int{5376, 64} {
		up := func(x *tensor.Tensor) *tensor.Tensor {
			g, err := x.To(gpu)
			if err != nil {
				t.Fatal(err)
			}
			return g
		}
		x := randTensor(t, rng, []int{S, D}, 1, cpu, dtype.F32)
		y := randTensor(t, rng, []int{S, D}, 1, cpu, dtype.F32)
		w := randTensor(t, rng, []int{D}, 1, cpu, dtype.F32)
		tab := randTensor(t, rng, []int{R, 6 * D}, 1, cpu, dtype.F32)
		idx := make([]int64, S)
		for i := range idx {
			idx[i] = int64(rng.IntN(R))
		}
		id, err := tensor.New(idx, []int{S}, gpu)
		if err != nil {
			t.Fatal(err)
		}
		xv, yv, wv, tv := f32(t, x), f32(t, y), f32(t, w), f32(t, tab)
		res, norm := make([]float32, S*D), make([]float32, S*D)
		for s := range S {
			m := tv[int(idx[s])*6*D:]
			q := 0.0
			for d := range D {
				v := float64(xv[s*D+d]) + float64(yv[s*D+d])*float64(m[2*D+d])
				res[s*D+d] = float32(v)
				q += v * v
			}
			inv := 1 / math.Sqrt(q/float64(D)+eps)
			for d := range D {
				v := float64(xv[s*D+d]) + float64(yv[s*D+d])*float64(m[2*D+d])
				norm[s*D+d] = float32(v*inv*float64(wv[d])*(1+float64(m[4*D+d])) + float64(m[3*D+d]))
			}
		}
		mod := ops.H3Mod{Table: up(tab), Idx: id}
		gw := up(w)
		empty := func(dt dtype.DType) *tensor.Tensor {
			o, err := tensor.Empty(dt, []int{S, D}, gpu)
			if err != nil {
				t.Fatal(err)
			}
			return o
		}
		gx, n := up(x), empty(dtype.F32)
		if err := ops.H3ResRMS(gx, up(y), mod, 2, n, gw, mod, 4, 3, eps); err != nil {
			t.Fatal(err)
		}
		if d := h3Max(f32(t, gx), res); d > 1e-6 {
			t.Errorf("D %d: residual max |diff| %.3g", D, d)
		}
		if d := h3Max(f32(t, n), norm); d > 5e-6 {
			t.Errorf("D %d: norm max |diff| %.3g", D, d)
		}
		// Residual only, then norm only at BF16: the same numbers.
		gx2, n16 := up(x), empty(dtype.BF16)
		if err := ops.H3ResRMS(gx2, up(y), mod, 2, nil, nil, ops.H3Mod{}, 0, 0, 0); err != nil {
			t.Fatal(err)
		}
		if d := h3Max(f32(t, gx2), f32(t, gx)); d != 0 {
			t.Errorf("D %d: residual alone differs by %.3g", D, d)
		}
		if err := ops.H3ResRMS(gx2, nil, ops.H3Mod{}, 0, n16, gw, mod, 4, 3, eps); err != nil {
			t.Fatal(err)
		}
		if d := h3Max(f32(t, gx2), f32(t, gx)); d != 0 {
			t.Errorf("D %d: the norm alone changed x by %.3g", D, d)
		}
		want, err := ops.Cast(n, dtype.BF16)
		if err != nil {
			t.Fatal(err)
		}
		if want, err = ops.Cast(want, dtype.F32); err != nil {
			t.Fatal(err)
		}
		got, err := ops.Cast(n16, dtype.F32)
		if err != nil {
			t.Fatal(err)
		}
		if d := h3Max(f32(t, got), f32(t, want)); d != 0 {
			t.Errorf("D %d: BF16 norm differs from the rounded F32 one by %.3g", D, d)
		}
	}
}

// H3QKInto against RMSNorm per head and partial rotate-half RoPE in F64,
// rounded to BF16 (a value next to a rounding boundary may land one step
// off), with R = 96 (MiniMax-H3) and the whole head.
func TestH3QKCUDA(t *testing.T) {
	gpu := gpuOrSkip(t)
	rng := rand.New(rand.NewPCG(13, 14))
	cpu := device.CPU()
	const S, H, Dh, eps = 53, 7, 128, 1e-5
	for _, R := range []int{96, 128} {
		y := randTensor(t, rng, []int{S, H * Dh}, 1, cpu, dtype.F32)
		w := randTensor(t, rng, []int{Dh}, 1, cpu, dtype.F32)
		cs, sn := make([]float32, S*R), make([]float32, S*R)
		for i := range cs {
			a := rng.Float64() * 7
			cs[i], sn[i] = float32(math.Cos(a)), float32(math.Sin(a))
		}
		yv, wv := f32(t, y), f32(t, w)
		want := make([]float32, S*H*Dh)
		for s := range S {
			for h := range H {
				row := yv[(s*H+h)*Dh:][:Dh]
				q := 0.0
				for _, v := range row {
					q += float64(v) * float64(v)
				}
				inv := 1 / math.Sqrt(q/Dh+eps)
				z := func(c int) float64 { return float64(row[c]) * inv * float64(wv[c]) }
				for c := range Dh {
					v := z(c)
					if c < R {
						p := 0.0
						if c < R/2 {
							p = -z(c + R/2)
						} else {
							p = z(c - R/2)
						}
						v = v*float64(cs[s*R+c]) + p*float64(sn[s*R+c])
					}
					want[(s*H+h)*Dh+c] = float32(v)
				}
			}
		}
		mk := func(v []float32, shape ...int) *tensor.Tensor {
			x, err := tensor.New(v, shape, gpu)
			if err != nil {
				t.Fatal(err)
			}
			return x
		}
		out, err := tensor.Empty(dtype.BF16, []int{1, S, H, Dh}, gpu)
		if err != nil {
			t.Fatal(err)
		}
		if err := ops.H3QKInto(out, mk(yv, S, H*Dh), mk(wv, Dh), mk(cs, 1, S, 1, R), mk(sn, 1, S, 1, R), eps); err != nil {
			t.Fatal(err)
		}
		o, err := ops.Cast(out, dtype.F32)
		if err != nil {
			t.Fatal(err)
		}
		got := f32(t, o)
		worst := 0.0
		for i := range want {
			worst = math.Max(worst, math.Abs(float64(got[i])-float64(want[i]))/math.Max(math.Abs(float64(want[i])), 1e-3))
		}
		if worst > 1.01/256 { // half a BF16 step
			t.Errorf("R %d: max relative difference %.4g", R, worst)
		}
	}
}
