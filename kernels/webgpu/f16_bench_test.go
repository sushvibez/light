//go:build !nowebgpu

package webgpu_test

import (
	"fmt"
	"math"
	"os"
	"runtime"
	"slices"
	"testing"
	"time"

	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/wgpudev"
	"github.com/sushvibez/light/kernels/webgpu"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// TestF16Bench times the F32 kernels against the approximate 16-bit ones
// (approx_f16.go) on transformer sizes: 4096 tokens, width 1024, 1536 and
// 2048, the matmuls W -> W, W -> 4W and 4W -> W (x (M, K) . W (N, K)^T),
// and non-causal attention with 16 and 24 heads of 64. TestGemmAttnBench's
// method: each case recorded once and replayed, 3 warm-ups, then
// LIGHT_GEMM_RUNS timed runs (default 20), each waiting for the GPU before
// the clock stops, the device checked after every wait.
//
// After the runs the error against float64 maths on the original F32
// operands is measured on 16 rows of each matmul and 3 query rows of
// attention. The F32 kernels must match (as in TestGemmAttnBench); the
// 16-bit errors are reported, and fail only when far too large for
// rounding (a broken kernel).
//
// Kinds: "f32"; "f16 tile", "f16 half", "f16 f32acc" (F16 x, w and
// result; the three accumulations); "f16 tile f32-io" (F32 x and result,
// F16 weights: what the SetApproxF16 opt-in runs). Attention: "f32",
// "f16 tile", "f16 f32acc" (F16 q, k, v), "f16 tile f32-io".
//
// LIGHT_F16_BENCH=1 runs all; otherwise a comma-separated list of
// substrings of the case names.
func TestF16Bench(t *testing.T) {
	filter := os.Getenv("LIGHT_F16_BENCH")
	if filter == "" {
		t.Skip("set LIGHT_F16_BENCH=1")
	}
	runs := 20
	if s := os.Getenv("LIGHT_GEMM_RUNS"); s != "" {
		fmt.Sscan(s, &runs)
	}
	gpu := gpuOrSkip(t)
	d, err := wgpudev.Get()
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("adapter %q backend %q shader-f16 %v subgroups %v", d.AdapterName, d.BackendName, d.ShaderF16, d.SubgroupsAvailable)
	logAdapter(t)
	f16 := webgpu.ApproxF16Available()

	// time records op once, replays it and returns the median ms and the
	// outputs.
	time1 := func(name string, op func() (*tensor.Tensor, error)) (float64, *tensor.Tensor) {
		if err := d.BeginRecord(); err != nil {
			t.Fatal(err)
		}
		y, err := op()
		if err != nil {
			d.AbortRecord()
			t.Fatalf("%s: %v", name, err)
		}
		plan, err := d.EndRecord()
		if err != nil {
			t.Fatal(err)
		}
		defer plan.Release()
		for range 3 {
			if err := plan.Run(); err != nil {
				t.Fatal(err)
			}
			syncOK(t, d, name+" warm-up")
		}
		ms := make([]float64, runs)
		for i := range ms {
			t0 := time.Now()
			if err := plan.Run(); err != nil {
				t.Fatal(err)
			}
			syncOK(t, d, name)
			ms[i] = float64(time.Since(t0).Nanoseconds()) / 1e6
		}
		slices.Sort(ms)
		med := ms[len(ms)/2]
		if len(ms)%2 == 0 {
			med = (ms[len(ms)/2-1] + ms[len(ms)/2]) / 2
		}
		return med, y
	}
	logRow := func(name string, flop, med float64, msg string) {
		t.Logf("%-36s %10.2f %10.0f  %s", name, med, flop/med/1e6, msg)
	}
	t.Logf("%-36s %10s %10s", "case", "median ms", "GFLOP/s")

	const M = 4096
	mmKinds := []string{"f32", "f16 tile", "f16 half", "f16 f32acc", "f16 tile f32-io"}
	for _, W := range []int{1024, 1536, 2048} {
		for _, kn := range [][2]int{{W, W}, {W, 4 * W}, {4 * W, W}} {
			K, N := kn[0], kn[1]
			var sel []string
			for _, kind := range mmKinds {
				if (kind == "f32" || f16) && benchSelected(filter, fmt.Sprintf("matmul %s M%d K%d N%d", kind, M, K, N)) {
					sel = append(sel, kind)
				}
			}
			if len(sel) == 0 {
				continue
			}
			xh, wh := randF32(M*K, 41), randF32(N*K, 42)
			for i := range wh {
				wh[i] *= 0.05 // weight-like scale
			}
			const r0, nr = M / 2, 16
			want := refLinear(xh[r0*K:(r0+nr)*K], wh, nr, K, N)
			x := mustNew(t, xh, []int{M, K}, gpu)
			w := mustNew(t, wh, []int{N, K}, gpu)
			var x16, w16 *tensor.Tensor
			for _, kind := range sel {
				name := fmt.Sprintf("matmul %s M%d K%d N%d", kind, M, K, N)
				var op func() (*tensor.Tensor, error)
				if kind == "f32" {
					wT, err := w.Transpose(0, 1)
					if err != nil {
						t.Fatal(err)
					}
					op = func() (*tensor.Tensor, error) { return ops.MatMul(x, wT) }
				} else {
					if w16 == nil {
						if w16, err = ops.Cast(w, dtype.F16); err != nil {
							t.Fatal(err)
						}
						if x16, err = ops.Cast(x, dtype.F16); err != nil {
							t.Fatal(err)
						}
					}
					acc := map[string]webgpu.F16Acc{"f16 tile": webgpu.F16AccTile, "f16 half": webgpu.F16AccHalf, "f16 f32acc": webgpu.F16AccF32, "f16 tile f32-io": webgpu.F16AccTile}[kind]
					xin, odt := x16, dtype.F16
					if kind == "f16 tile f32-io" {
						xin, odt = x, dtype.F32
					}
					op = func() (*tensor.Tensor, error) { return webgpu.MatMulF16Approx(xin, w16, acc, odt) }
				}
				med, y := time1(name, op)
				if y.DType() != dtype.F32 { // F16 views cannot be made contiguous on WebGPU
					if y, err = ops.Cast(y, dtype.F32); err != nil {
						t.Fatal(err)
					}
				}
				part, err := y.Narrow(0, r0, nr)
				if err != nil {
					t.Fatal(err)
				}
				if part, err = part.Contiguous(); err != nil {
					t.Fatal(err)
				}
				mx, rel := relErr(toCPUF32(t, part), want)
				// F32 must match; 16-bit fails only past 50% (broken, not rounding).
				lim := 0.5
				if kind == "f32" {
					lim = 1e-4
				}
				if rel > lim {
					t.Fatalf("%s: max/rms error %.3g above %.3g", name, rel, lim)
				}
				logRow(name, 2*float64(M)*float64(N)*float64(K), med, fmt.Sprintf("vs F32 maths: max abs %.3g, max/rms %.3g", mx, rel))
				y, part = nil, nil
				runtime.GC()
			}
			x, w, x16, w16 = nil, nil, nil, nil
			runtime.GC() // finalizers free the buffers (an iGPU shares system RAM)
		}
	}

	const T, D = 4096, 64
	for _, H := range []int{16, 24} {
		var sel []string
		for _, kind := range []string{"f32", "f16 tile", "f16 f32acc", "f16 tile f32-io"} {
			if (kind == "f32" || f16) && benchSelected(filter, fmt.Sprintf("attn %s T%d H%d D%d", kind, T, H, D)) {
				sel = append(sel, kind)
			}
		}
		if len(sel) == 0 {
			continue
		}
		qh, kh, vh := randF32(H*T*D, 51), randF32(H*T*D, 52), randF32(H*T*D, 53)
		rows := [][2]int{{0, 0}, {H - 1, T - 1}, {H / 2, T / 3}}
		var want []float64
		for _, hi := range rows {
			h, i := hi[0], hi[1]
			base := h * T * D
			s := make([]float64, T)
			mx := math.Inf(-1)
			for j := range T {
				for e := range D {
					s[j] += float64(qh[base+i*D+e]) * float64(kh[base+j*D+e])
				}
				s[j] /= math.Sqrt(D)
				mx = max(mx, s[j])
			}
			var sum float64
			for j := range s {
				s[j] = math.Exp(s[j] - mx)
				sum += s[j]
			}
			for e := range D {
				var o float64
				for j := range T {
					o += s[j] * float64(vh[base+j*D+e])
				}
				want = append(want, o/sum)
			}
		}
		dims := []int{1, H, T, D}
		for _, kind := range sel {
			name := fmt.Sprintf("attn %s T%d H%d D%d", kind, T, H, D)
			dt := dtype.F16
			if kind == "f32" || kind == "f16 tile f32-io" {
				dt = dtype.F32
			}
			q, k, v := gpuAs(t, qh, dims, gpu, dt), gpuAs(t, kh, dims, gpu, dt), gpuAs(t, vh, dims, gpu, dt)
			var op func() (*tensor.Tensor, error)
			switch kind {
			case "f32":
				op = func() (*tensor.Tensor, error) { return ops.FlashAttention(q, k, v, false) }
			case "f16 f32acc":
				op = func() (*tensor.Tensor, error) {
					return webgpu.FlashAttentionF16Approx(q, k, v, false, webgpu.F16AccF32)
				}
			default:
				op = func() (*tensor.Tensor, error) {
					return webgpu.FlashAttentionF16Approx(q, k, v, false, webgpu.F16AccTile)
				}
			}
			med, y := time1(name, op)
			yh := readF32(t, y)
			var got []float32
			for _, hi := range rows {
				base := hi[0]*T*D + hi[1]*D
				got = append(got, yh[base:base+D]...)
			}
			mx, rel := relErr(got, want)
			lim := 0.2 // 16-bit: reported; fails only when broken
			if kind == "f32" {
				lim = 1e-3
			}
			if mx > lim {
				t.Fatalf("%s: max abs error %.3g above %.3g", name, mx, lim)
			}
			logRow(name, 4*float64(T)*float64(T)*float64(D)*float64(H), med, fmt.Sprintf("vs F32 maths: max abs %.3g, max/rms %.3g", mx, rel))
			q, k, v, y = nil, nil, nil, nil
			runtime.GC()
		}
	}
}
