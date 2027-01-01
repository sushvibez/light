//go:build !nocuda && cgo

package ops_test

import (
	"fmt"
	"math"
	mrand "math/rand"
	"math/rand/v2"
	"os"
	"runtime"
	"sort"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/cudart"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/kernels/cuda"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/quant"
	"github.com/sushvibez/light/tensor"
)

// mmqTCBar is the quantized tensor-core matmul's bar against the F32
// product with the same dequantized weight: the 16-bit matmuls' bars
// (TestMatMulHalfCUDAParity's relative RMS, 5e-3 for BF16 and 2e-3 for an
// F16 weight against F32; conv16Bar's max abs difference over the output's
// max, 2e-2 and 3e-3).
var mmqTCBar = map[dtype.DType][2]float64{dtype.BF16: {5e-3, 2e-2}, dtype.F16: {2e-3, 3e-3}}

// mmqNearF32Bar is the near-F32 kernels' bar against the F32 product
// (relative RMS, max abs difference over the output's max), far inside the
// 2e-4 the F32 routes are held to (TestCUDAMatMulQParity): measured 3.0e-7
// and 5.3e-7 on an RTX 5060 Ti.
var mmqNearF32Bar = [2]float64{3e-6, 5e-6}

// mmqNearF32 runs the near-F32 tensor-core kernel itself (no fallback):
// x (M, K) F32 on the GPU times w (GGUF, or the codes of i4 when w is nil).
func mmqNearF32(t *testing.T, x, w *tensor.Tensor, i4 *quant.Int4) []float32 {
	t.Helper()
	y, err := mmqTCRun(x, w, i4, dtype.F32)
	if err != nil {
		t.Fatal(err)
	}
	return cpu32(t, y)
}

// mmqTCRun is the tensor-core kernel at half on F32 x, without routing.
func mmqTCRun(x, w *tensor.Tensor, i4 *quant.Int4, half dtype.DType) (*tensor.Tensor, error) {
	op, in, attrs := "matmul_q_tc", []*tensor.Tensor{x, w}, map[string]any{"half": half}
	var dt dtype.DType
	var N int
	if i4 != nil {
		op, dt, in, N = "int4_matmul_tc", dtype.F32, []*tensor.Tensor{x, i4.Codes, i4.Scales, i4.Zeros}, i4.N()
		attrs["group"] = i4.Group
	} else {
		dt, N = w.DType(), w.Dim(0)
	}
	k, err := registry.Lookup(registry.Key{Op: op, Dev: device.KindCUDA, DType: dt})
	if err != nil {
		return nil, err
	}
	out, err := tensor.Empty(dtype.F32, []int{x.Dim(0), N}, x.Device())
	if err != nil {
		return nil, err
	}
	if err := k(&registry.Context{Inputs: in, Output: out, Attrs: attrs}); err != nil {
		return nil, fmt.Errorf("%s %v at %v: %w", op, dt, half, err)
	}
	return out, nil
}

// mmqTimeIt is f's median wall time in ms over 11 runs after 3 warm-ups,
// synchronised.
func mmqTimeIt(t *testing.T, f func() (*tensor.Tensor, error)) float64 {
	t.Helper()
	for range 3 {
		if _, err := f(); err != nil {
			t.Fatal(err)
		}
	}
	_ = cudart.DeviceSynchronize()
	ds := make([]float64, 11)
	for i := range ds {
		if i%4 == 0 {
			runtime.GC()
			time.Sleep(2 * time.Millisecond)
			_ = cudart.DeviceSynchronize()
		}
		t0 := time.Now()
		_, _ = f()
		_ = cudart.DeviceSynchronize()
		ds[i] = time.Since(t0).Seconds() * 1e3
	}
	sort.Float64s(ds)
	return ds[len(ds)/2]
}

// TestMatMulQNearF32Bench times the near-F32 tensor-core kernels on a
// Llama-7B MLP shape (11008 x 4096) for Q4_K and 4-bit g128 against the
// F32 routes they replace (fused kernels / GEMV below 8 rows, dequantize +
// cuBLAS F32 from 8) and the F16 kernels, with each one's relative RMS
// difference from the F32 route's output (and, at 8 rows, from the F64
// product).
//
//	LIGHT_MMQ_BENCH=1 go test ./ops -run TestMatMulQNearF32Bench -v
func TestMatMulQNearF32Bench(t *testing.T) {
	if os.Getenv("LIGHT_MMQ_BENCH") == "" {
		t.Skip("set LIGHT_MMQ_BENCH=1")
	}
	gpu := cudaOrSkip(t)
	cc80OrSkip(t, "the GGUF / INT4 tensor-core prefill kernels")
	defer func(v, f bool) { ops.QuantPrefillNearF32, ops.QuantPrefillF16 = v, f }(ops.QuantPrefillNearF32, ops.QuantPrefillF16)
	ops.QuantPrefillF16 = false
	rng := rand.New(rand.NewPCG(3, 4))
	const N, K = 11008, 4096
	wv := make([]float32, N*K)
	for i := range wv {
		wv[i] = float32(rng.NormFloat64()) * 0.02
	}
	wc, _ := tensor.New(wv, []int{N, K}, device.CPU())
	q4kC := randomQuantBlocks(rng, dtype.Q4_K, N, K)
	q4k, err := q4kC.To(gpu)
	if err != nil {
		t.Fatal(err)
	}
	i4 := quantInt4(t, wc, 128, gpu)
	wdQ, err := quant.Dequantize(q4kC)
	if err != nil {
		t.Fatal(err)
	}
	i4C := quantInt4(t, wc, 128, device.CPU())
	wdI, err := i4C.Dequant()
	if err != nil {
		t.Fatal(err)
	}
	t.Log("| weight | M | F32 route ms | near-F32 ms | F16 TC ms | default now ms | near-F32 rel RMS vs F32 route | F16 rel RMS vs F32 route |")
	others := map[string]*tensor.Tensor{}
	for _, dt := range []dtype.DType{dtype.Q4_0, dtype.Q5_0, dtype.Q8_0, dtype.Q5_K, dtype.Q6_K} {
		if others[dt.String()], err = randomQuantBlocks(rng, dt, N, K).To(gpu); err != nil {
			t.Fatal(err)
		}
	}
	for _, name := range []string{"Q4_K", "INT4 g128", "Q4_0", "Q5_0", "Q8_0", "Q5_K", "Q6_K"} {
		rows := []int{1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096}
		if others[name] != nil {
			rows = []int{2, 8, 64, 256, 1024, 4096}
		}
		for _, M := range rows {
			xs := make([]float32, M*K)
			for i := range xs {
				xs[i] = float32(rng.NormFloat64())
			}
			x, _ := tensor.New(xs, []int{M, K}, gpu)
			var wi *quant.Int4
			w := q4k
			if others[name] != nil {
				w = others[name]
			}
			route := func() (*tensor.Tensor, error) { return ops.MatMulQ(x, w) }
			if name == "INT4 g128" {
				w, wi = nil, &i4
				route = func() (*tensor.Tensor, error) { return ops.MatMulInt4(x, i4) }
			}
			ops.QuantPrefillNearF32 = false
			old := mmqTimeIt(t, route)
			yOld, err := route()
			if err != nil {
				t.Fatal(err)
			}
			near := mmqTimeIt(t, func() (*tensor.Tensor, error) { return mmqTCRun(x, w, wi, dtype.F32) })
			f16 := mmqTimeIt(t, func() (*tensor.Tensor, error) { return mmqTCRun(x, w, wi, dtype.F16) })
			ops.QuantPrefillNearF32 = true
			now := mmqTimeIt(t, route)
			yN, err := mmqTCRun(x, w, wi, dtype.F32)
			if err != nil {
				t.Fatal(err)
			}
			yF, err := mmqTCRun(x, w, wi, dtype.F16)
			if err != nil {
				t.Fatal(err)
			}
			ref := cpu32(t, yOld)
			ref64 := make([]float64, len(ref))
			for i, v := range ref {
				ref64[i] = float64(v)
			}
			rN, _ := mmqErr(cpu32(t, yN), ref64)
			rF, _ := mmqErr(cpu32(t, yF), ref64)
			t.Logf("| %s | %d | %.3f | %.3f | %.3f | %.3f | %.2g | %.2g |", name, M, old, near, f16, now, rN, rF)
			if M == 8 && others[name] == nil {
				wd := tensor.MustSlice[float32](wdQ)
				if name != "Q4_K" {
					wd = wdI
				}
				want, _ := mmqRefs(xs, wd, M, N, K, dtype.F32)
				e0, m0 := mmqErr(ref, want)
				e1, m1 := mmqErr(cpu32(t, yN), want)
				e2, m2 := mmqErr(cpu32(t, yF), want)
				t.Logf("%s M=8 against the F64 product (rel RMS / max over max): F32 route %.2g / %.2g, near-F32 %.2g / %.2g, F16 %.2g / %.2g",
					name, e0, m0, e1, m1, e2, m2)
			}
		}
	}
}

// mmqActs is an (M, K) activation with N(0, 1) entries, one row with a
// 3000 outlier (past F16's range once summed, not alone) and one row of
// 1e-6-sized values, so the F16 row scale is exercised both ways.
func mmqActs(rng *rand.Rand, M, K int) []float32 {
	x := make([]float32, M*K)
	for i := range x {
		x[i] = float32(rng.NormFloat64())
	}
	if M > 3 {
		x[1*K+7] = 3000
		for k := range K {
			x[2*K+k] *= 1e-6
		}
	}
	return x
}

// round16Like is v rounded to half the way the kernel rounds it: F16 after
// the row's power-of-two scale (scaled back), BF16 as is.
func mmqRowScale(row []float32) float32 {
	var mx float64
	for _, v := range row {
		mx = math.Max(mx, math.Abs(float64(v)))
	}
	if mx == 0 || math.IsInf(mx, 0) || math.IsNaN(mx) {
		return 1
	}
	_, e := math.Frexp(mx)
	return float32(math.Ldexp(1, min(14-e, 100)))
}

func round16As(v float32, half dtype.DType) float32 {
	if half == dtype.F16 {
		return dtype.HalfFromF32(v).ToF32()
	}
	return dtype.BF16FromF32(v).ToF32()
}

// mmqRefs returns x · wdᵀ in F64 with F32 inputs (want) and with x and wd
// rounded as the kernel rounds them (emu).
func mmqRefs(x, wd []float32, M, N, K int, half dtype.DType) (want, emu []float64) {
	want, emu = make([]float64, M*N), make([]float64, M*N)
	wr := make([]float64, N*K)
	for i, v := range wd {
		wr[i] = float64(round16As(v, half))
	}
	xr := make([]float64, K)
	for m := range M {
		row := x[m*K : (m+1)*K]
		s := float32(1)
		if half == dtype.F16 {
			s = mmqRowScale(row)
		}
		for k, v := range row {
			xr[k] = float64(round16As(v*s, half)) / float64(s)
		}
		for n := range N {
			var a, b float64
			wn := wd[n*K : (n+1)*K]
			for k := range K {
				a += float64(row[k]) * float64(wn[k])
				b += xr[k] * wr[n*K+k]
			}
			want[m*N+n], emu[m*N+n] = a, b
		}
	}
	return want, emu
}

// mmqErr is (relative RMS, max abs diff over max |ref|) of got against ref.
func mmqErr(got []float32, ref []float64) (float64, float64) {
	var num, den, mx, ma float64
	for i, r := range ref {
		d := float64(got[i]) - r
		num += d * d
		den += r * r
		mx = math.Max(mx, math.Abs(d))
		ma = math.Max(ma, math.Abs(r))
	}
	return math.Sqrt(num / math.Max(den, 1e-30)), mx / math.Max(ma, 1e-30)
}

func cpu32(t *testing.T, y *tensor.Tensor) []float32 {
	t.Helper()
	if y.DType() != dtype.F32 {
		var err error
		if y, err = ops.Cast(y, dtype.F32); err != nil {
			t.Fatal(err)
		}
	}
	y, err := y.To(device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	return tensor.MustSlice[float32](y)
}

// The tensor-core prefill kernels (MatMulQMixed at BF16, MatMulQ with
// QuantPrefillF16 at F16, MatMulInt4 at both) against x · dequant(w)ᵀ:
// within 1e-4 of the product of the same 16-bit-rounded operands (F32
// accumulation order) and within the 16-bit matmul bars of the F32 one.
// Shapes cover both row tiles, M and N tails and several K blocks.
func TestCUDAMatMulQTensorCores(t *testing.T) {
	gpu := cudaOrSkip(t)
	cc80OrSkip(t, "the GGUF / INT4 tensor-core prefill kernels")
	defer func(v, n bool) { ops.QuantPrefillF16, ops.QuantPrefillNearF32 = v, n }(ops.QuantPrefillF16, ops.QuantPrefillNearF32)
	rng := rand.New(rand.NewPCG(11, 12))
	worst := map[string][2]float64{}
	check := func(tag string, got []float32, x, wd []float32, M, N, K int, half dtype.DType) {
		want, emu := mmqRefs(x, wd, M, N, K, half)
		_, me := mmqErr(got, emu)
		rr, ma := mmqErr(got, want)
		if me > 1e-4 {
			t.Errorf("%s: max diff %.3g of the max against the 16-bit-rounded product", tag, me)
		}
		if bar := mmqTCBar[half]; rr > bar[0] || ma > bar[1] {
			t.Errorf("%s: against F32 rel RMS %.3g (bar %g), max %.3g (bar %g)", tag, rr, bar[0], ma, bar[1])
		}
		k := half.String()
		w := worst[k]
		worst[k] = [2]float64{math.Max(w[0], rr), math.Max(w[1], ma)}
	}
	checkF32 := func(tag string, got []float32, x, wd []float32, M, N, K int) {
		want, _ := mmqRefs(x, wd, M, N, K, dtype.F32)
		rr, ma := mmqErr(got, want)
		if rr > mmqNearF32Bar[0] || ma > mmqNearF32Bar[1] {
			t.Errorf("%s near-F32: against F32 rel RMS %.3g (bar %g), max %.3g (bar %g)", tag, rr, mmqNearF32Bar[0], ma, mmqNearF32Bar[1])
		}
		w := worst["near-F32"]
		worst["near-F32"] = [2]float64{math.Max(w[0], rr), math.Max(w[1], ma)}
	}
	shapes := [][3]int{{40, 130, 512}, {300, 256, 768}, {64, 4096 + 64, 256}, {9, 136, 1024}}
	for _, sh := range shapes {
		M, N, K := sh[0], sh[1], sh[2]
		xs := mmqActs(rng, M, K)
		xc, _ := tensor.New(xs, []int{M, K}, device.CPU())
		xg, _ := xc.To(gpu)
		for _, dt := range []dtype.DType{dtype.Q4_0, dtype.Q5_0, dtype.Q8_0, dtype.Q4_K, dtype.Q5_K, dtype.Q6_K} {
			if K%dt.BlockElems() != 0 {
				continue
			}
			w := randomQuantBlocks(rng, dt, N, K)
			wf, err := quant.Dequantize(w)
			if err != nil {
				t.Fatal(err)
			}
			wd := tensor.MustSlice[float32](wf)
			wg, _ := w.To(gpu)
			for _, half := range []dtype.DType{dtype.BF16, dtype.F16} {
				var y *tensor.Tensor
				if half == dtype.BF16 {
					y, err = ops.MatMulQMixed(xg, wg)
				} else {
					ops.QuantPrefillF16 = true
					y, err = ops.MatMulQ(xg, wg)
					ops.QuantPrefillF16 = false
				}
				if err != nil {
					t.Fatalf("%v %v: %v", dt, half, err)
				}
				check(fmt.Sprintf("%v %v M=%d N=%d K=%d", dt, half, M, N, K), cpu32(t, y), xs, wd, M, N, K, half)
			}
			checkF32(fmt.Sprintf("%v M=%d N=%d K=%d", dt, M, N, K), mmqNearF32(t, xg, wg, nil), xs, wd, M, N, K)
			ops.QuantPrefillNearF32 = true // the default route
			y, err := ops.MatMulQ(xg, wg)
			if err != nil {
				t.Fatal(err)
			}
			checkF32(fmt.Sprintf("MatMulQ %v M=%d N=%d K=%d", dt, M, N, K), cpu32(t, y), xs, wd, M, N, K)
		}
		for _, G := range []int{32, 128} {
			if K%G != 0 {
				continue
			}
			w := randomInt4(t, mrand.New(mrand.NewSource(int64(M+G))), N, K, G, device.CPU())
			wd, err := w.Dequant()
			if err != nil {
				t.Fatal(err)
			}
			c, _ := w.Codes.To(gpu)
			s, _ := w.Scales.To(gpu)
			z, _ := w.Zeros.To(gpu)
			wg := quant.Int4{Codes: c, Scales: s, Zeros: z, Group: G}
			ops.QuantPrefillF16 = true
			y, err := ops.MatMulInt4(xg, wg)
			ops.QuantPrefillF16 = false
			if err != nil {
				t.Fatal(err)
			}
			check(fmt.Sprintf("INT4 g%d F16 M=%d N=%d K=%d", G, M, N, K), cpu32(t, y), xs, wd, M, N, K, dtype.F16)
			checkF32(fmt.Sprintf("INT4 g%d M=%d N=%d K=%d", G, M, N, K), mmqNearF32(t, xg, nil, &wg), xs, wd, M, N, K)
			ops.QuantPrefillNearF32 = true
			if y, err = ops.MatMulInt4(xg, wg); err != nil {
				t.Fatal(err)
			}
			checkF32(fmt.Sprintf("MatMulInt4 g%d M=%d N=%d K=%d", G, M, N, K), cpu32(t, y), xs, wd, M, N, K)
			// BF16 activations: the output rounds to BF16 as well, so the
			// emulated product is matched to BF16's half ulp.
			xb, _ := ops.Cast(xg, dtype.BF16)
			yb, err := ops.MatMulInt4(xb, wg)
			if err != nil {
				t.Fatal(err)
			}
			if yb.DType() != dtype.BF16 {
				t.Fatalf("INT4 BF16 x: out %v", yb.DType())
			}
			xr := cpu32(t, xb)
			want, emu := mmqRefs(xr, wd, M, N, K, dtype.BF16)
			got := cpu32(t, yb)
			var top float64
			for _, e := range emu {
				top = math.Max(top, math.Abs(e))
			}
			for i := range emu {
				if d := math.Abs(float64(got[i]) - emu[i]); d > 4e-3*math.Abs(emu[i])+1e-4*top {
					t.Fatalf("INT4 g%d BF16 x [%d] = %g, want %g", G, i, got[i], emu[i])
				}
			}
			rr, ma := mmqErr(got, want)
			if rr > mmqTCBar[dtype.BF16][0] || ma > mmqTCBar[dtype.BF16][1] {
				t.Errorf("INT4 g%d BF16 x: rel RMS %.3g, max %.3g against F32 on the BF16 x", G, rr, ma)
			}
		}
	}
	for k, v := range worst {
		t.Logf("%s against the F32 product: worst rel RMS %.3g, worst max diff / max %.3g", k, v[0], v[1])
	}
}

// TestMatMulQTCBench times the quantized prefill matmuls on Llama-7B /
// Mistral-7B projection shapes: the tensor-core kernels against the
// dequantize + cuBLAS routes and plain cuBLAS GEMMs on the expanded weight.
//
//	LIGHT_MMQ_BENCH=1 go test ./ops -run TestMatMulQTCBench -v
func TestMatMulQTCBench(t *testing.T) {
	if os.Getenv("LIGHT_MMQ_BENCH") == "" {
		t.Skip("set LIGHT_MMQ_BENCH=1")
	}
	gpu := cudaOrSkip(t)
	cc80OrSkip(t, "the GGUF / INT4 tensor-core prefill kernels")
	defer func(v bool, r int) { ops.QuantPrefillF16, ops.MatMulQTCMinRows = v, r }(ops.QuantPrefillF16, ops.MatMulQTCMinRows)
	defer func(v bool) { ops.QuantPrefillNearF32 = v }(ops.QuantPrefillNearF32)
	ops.QuantPrefillNearF32 = false // the F32 routes as they were (TestMatMulQNearF32Bench times the near-F32 kernels)
	rng := rand.New(rand.NewPCG(1, 2))
	must := func(x *tensor.Tensor, err error) *tensor.Tensor {
		if err != nil {
			t.Fatal(err)
		}
		return x
	}
	timeIt := func(f func() (*tensor.Tensor, error)) float64 { return mmqTimeIt(t, f) }
	tc := func(on bool) {
		ops.QuantPrefillF16 = on
		ops.MatMulQTCMinRows = 32
		if !on {
			ops.MatMulQTCMinRows = 1 << 30
		}
	}
	shapes := [][2]int{{4096, 4096}, {11008, 4096}, {4096, 11008}, {14336, 4096}, {4096, 14336}} // (N, K)
	ms := []int{64, 256, 1024}
	t.Log("| weight | N x K | M | dequant + cuBLAS F32 (old default) | dequant + cuBLAS BF16 | cuBLAS F32 GEMM only | cuBLAS BF16 GEMM only | TC F16 | TC BF16 | TC BF16 TFLOPS |")
	for _, sh := range shapes {
		N, K := sh[0], sh[1]
		wv := make([]float32, N*K)
		for i := range wv {
			wv[i] = float32(rng.NormFloat64()) * 0.02
		}
		wc := must(tensor.New(wv, []int{N, K}, device.CPU()))
		wf := must(wc.To(gpu))
		wfT := must(wf.Transpose(0, 1))
		wb := must(ops.Cast(wf, dtype.BF16))
		wbT := must(wb.Transpose(0, 1))
		for _, M := range ms {
			xs := make([]float32, M*K)
			for i := range xs {
				xs[i] = float32(rng.NormFloat64())
			}
			x := must(tensor.New(xs, []int{M, K}, gpu))
			xb := must(ops.Cast(x, dtype.BF16))
			fl := 2 * float64(M) * float64(N) * float64(K)
			gF32 := timeIt(func() (*tensor.Tensor, error) { return ops.MatMul(x, wfT) })
			gBF16 := timeIt(func() (*tensor.Tensor, error) { return ops.MatMulMixed(x, wbT) })
			for _, q := range []dtype.DType{dtype.Q4_K, dtype.Q6_K, dtype.Q8_0} {
				wq := must(randomQuantBlocks(rng, q, N, K).To(gpu)) // (no K-quant encoder; the values do not matter here)
				tc(false)
				old := timeIt(func() (*tensor.Tensor, error) { return ops.MatMulQ(x, wq) })
				oldB := timeIt(func() (*tensor.Tensor, error) { return ops.MatMulQMixed(x, wq) })
				tc(true)
				f16 := timeIt(func() (*tensor.Tensor, error) { return ops.MatMulQ(x, wq) })
				b16 := timeIt(func() (*tensor.Tensor, error) { return ops.MatMulQMixed(x, wq) })
				t.Logf("| %v | %d x %d | %d | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %.1f |", q, N, K, M, old, oldB, gF32, gBF16, f16, b16, fl/(b16*1e-3)/1e12)
			}
			for _, G := range []int{128} {
				w4 := quantInt4(t, wc, G, gpu)
				tc(false)
				old := timeIt(func() (*tensor.Tensor, error) { return ops.MatMulInt4(x, w4) })
				oldB := timeIt(func() (*tensor.Tensor, error) { return ops.MatMulInt4(xb, w4) })
				tc(true)
				f16 := timeIt(func() (*tensor.Tensor, error) { return ops.MatMulInt4(x, w4) })
				b16 := timeIt(func() (*tensor.Tensor, error) { return ops.MatMulInt4(xb, w4) })
				t.Logf("| INT4 g%d | %d x %d | %d | %.3f | %.3f (BF16 x) | %.3f | %.3f | %.3f | %.3f (BF16 x) | %.1f |", G, N, K, M, old, oldB, gF32, gBF16, f16, b16, fl/(b16*1e-3)/1e12)
			}
		}
	}
	// Row tiles: the 64- and 128-row kernels on one shape.
	N, K := 11008, 4096
	wq := must(randomQuantBlocks(rng, dtype.Q4_K, N, K).To(gpu))
	tc(true)
	for _, M := range []int{1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024} {
		x := must(tensor.New(make([]float32, M*K), []int{M, K}, gpu))
		row := fmt.Sprintf("Q4_K %d x %d M=%d:", N, K, M)
		ops.MatMulQTCMinRows = 1
		row += fmt.Sprintf(" TC F16 forced %.3f ms;", timeIt(func() (*tensor.Tensor, error) { return ops.MatMulQ(x, wq) }))
		ops.MatMulQTCMinRows = 32
		for _, bm := range []int{64, 128, 0} {
			cuda.MatMulQTCTileM = bm
			row += fmt.Sprintf(" tile %d %.3f ms;", bm, timeIt(func() (*tensor.Tensor, error) { return ops.MatMulQMixed(x, wq) }))
		}
		cuda.MatMulQTCTileM = 0
		ops.MatMulQTCMinRows = 1 << 30
		row += fmt.Sprintf(" dequant BF16 %.3f ms;", timeIt(func() (*tensor.Tensor, error) { return ops.MatMulQMixed(x, wq) }))
		ops.QuantPrefillF16 = false
		row += fmt.Sprintf(" old default %.3f ms", timeIt(func() (*tensor.Tensor, error) { return ops.MatMulQ(x, wq) }))
		tc(true)
		t.Log(row)
	}
}

// quantInt4 is w (N, K) as a canonical 4-bit weight with groups of G
// (asymmetric min / max per group), on dev.
func quantInt4(t *testing.T, w *tensor.Tensor, G int, dev device.Device) quant.Int4 {
	t.Helper()
	N, K := w.Dim(0), w.Dim(1)
	v := tensor.MustSlice[float32](w)
	codes := make([]uint32, N*K/8)
	s, z := make([]float32, N*K/G), make([]float32, N*K/G)
	for n := range N {
		for g := range K / G {
			seg := v[n*K+g*G : n*K+(g+1)*G]
			lo, hi := seg[0], seg[0]
			for _, e := range seg {
				lo, hi = min(lo, e), max(hi, e)
			}
			sc := (hi - lo) / 15
			if sc == 0 {
				sc = 1
			}
			zp := float32(math.Round(float64(-lo / sc)))
			s[n*(K/G)+g], z[n*(K/G)+g] = sc, zp
			for i, e := range seg {
				q := uint32(min(15, max(0, math.Round(float64(e/sc+zp)))))
				k := g*G + i
				codes[(n*K+k)/8] |= q << (4 * (k % 8))
			}
		}
	}
	ct, err := tensor.New(codes, []int{N, K / 8}, dev)
	if err != nil {
		t.Fatal(err)
	}
	st, _ := tensor.New(s, []int{N, K / G}, dev)
	zt, _ := tensor.New(z, []int{N, K / G}, dev)
	return quant.Int4{Codes: ct, Scales: st, Zeros: zt, Group: G}
}
