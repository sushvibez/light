//go:build !nowebgpu

package webgpu_test

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"slices"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/kernels/webgpu"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// f16OrSkip returns the WebGPU device when it has shader-f16. Without it
// the approximate kernels must refuse with ErrNoF16, which it checks before
// skipping.
func f16OrSkip(t *testing.T) device.Device {
	t.Helper()
	gpu := gpuOrSkip(t)
	if webgpu.ApproxF16Available() {
		return gpu
	}
	x := mustNew(t, make([]float32, 16), []int{4, 4}, gpu)
	w, err := ops.Cast(x, dtype.F16)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := webgpu.MatMulF16Approx(x, w, webgpu.F16AccTile, dtype.F32); !errors.Is(err, webgpu.ErrNoF16) {
		t.Fatalf("no shader-f16: MatMulF16Approx returned %v, want ErrNoF16", err)
	}
	t.Skip("device has no shader-f16 (ErrNoF16 returned as it should)")
	return nil
}

var allAcc = []webgpu.F16Acc{webgpu.F16AccTile, webgpu.F16AccHalf, webgpu.F16AccF32}

func roundF16(xs []float32) []float32 {
	out := make([]float32, len(xs))
	for i, x := range xs {
		out[i] = dtype.HalfFromF32(x).ToF32()
	}
	return out
}

// gpuAs uploads data as an F32 tensor and casts it to dt on the GPU.
func gpuAs(t *testing.T, data []float32, dims []int, gpu device.Device, dt dtype.DType) *tensor.Tensor {
	t.Helper()
	x := mustNew(t, data, dims, gpu)
	if dt == dtype.F32 {
		return x
	}
	y, err := ops.Cast(x, dt)
	if err != nil {
		t.Fatal(err)
	}
	return y
}

// readF32 reads an F32 or F16 GPU tensor back as float32.
func readF32(t *testing.T, x *tensor.Tensor) []float32 {
	t.Helper()
	if x.DType() != dtype.F32 {
		y, err := ops.Cast(x, dtype.F32)
		if err != nil {
			t.Fatal(err)
		}
		x = y
	}
	return toCPUF32(t, x)
}

// refLinear is x (M, K) times w (N, K) transposed in float64.
func refLinear(x, w []float32, M, K, N int) []float64 {
	out := make([]float64, M*N)
	for i := 0; i < M; i++ {
		for j := 0; j < N; j++ {
			s := 0.0
			for k := 0; k < K; k++ {
				s += float64(x[i*K+k]) * float64(w[j*K+k])
			}
			out[i*N+j] = s
		}
	}
	return out
}

// relErr returns max |got - want| and that over the root mean square of
// want.
func relErr(got []float32, want []float64) (maxAbs, rel float64) {
	ss := 0.0
	for i := range want {
		maxAbs = math.Max(maxAbs, math.Abs(float64(got[i])-want[i]))
		ss += want[i] * want[i]
	}
	rms := math.Sqrt(ss / float64(max(1, len(want))))
	if rms == 0 {
		return maxAbs, maxAbs
	}
	return maxAbs, maxAbs / rms
}

func f64s(xs []float32) []float64 {
	out := make([]float64, len(xs))
	for i, x := range xs {
		out[i] = float64(x)
	}
	return out
}

// TestMatMulF16Approx checks the approximate 16-bit matrix multiply on
// sizes that are not multiples of its 64 x 128 x 32 tile, F16 and F32
// activations, F16 and F32 results, all three accumulations, against
// float64 sums of the same f16-rounded operands: the largest error over the
// result's root mean square stays under 1% with tile or F32 sums and 5%
// with all sums in f16 (an indexing mistake gives about 100%).
func TestMatMulF16Approx(t *testing.T) {
	gpu := f16OrSkip(t)
	cases := []struct{ M, K, N int }{{1, 4, 4}, {37, 36, 12}, {130, 100, 132}, {65, 1028, 260}, {64, 64, 128}}
	for ci, c := range cases {
		x := roundF16(randF32(c.M*c.K, uint64(1000+ci)))
		w := roundF16(randF32(c.N*c.K, uint64(1100+ci)))
		want := refLinear(x, w, c.M, c.K, c.N)
		wg := gpuAs(t, w, []int{c.N, c.K}, gpu, dtype.F16)
		for _, xdt := range []dtype.DType{dtype.F16, dtype.F32} {
			xg := gpuAs(t, x, []int{c.M, c.K}, gpu, xdt)
			for _, odt := range []dtype.DType{dtype.F16, dtype.F32} {
				for _, acc := range allAcc {
					y, err := webgpu.MatMulF16Approx(xg, wg, acc, odt)
					if err != nil {
						t.Fatal(err)
					}
					if y.DType() != odt || y.Dim(0) != c.M || y.Dim(1) != c.N {
						t.Fatalf("%+v: result %v %v", c, y.DType(), y.Shape())
					}
					mx, rel := relErr(readF32(t, y), want)
					name := fmt.Sprintf("%+v x %v out %v acc %v", c, xdt, odt, acc)
					t.Logf("%s: max abs %.3g, max/rms %.3g", name, mx, rel)
					lim := map[webgpu.F16Acc]float64{webgpu.F16AccTile: 0.01, webgpu.F16AccHalf: 0.05, webgpu.F16AccF32: 0.01}[acc]
					if rel > lim {
						t.Errorf("%s: max/rms %.3g above %.3g", name, rel, lim)
					}
				}
			}
		}
	}
	if _, err := webgpu.MatMulF16Approx(gpuAs(t, make([]float32, 6), []int{2, 3}, gpu, dtype.F16), gpuAs(t, make([]float32, 6), []int{2, 3}, gpu, dtype.F16), webgpu.F16AccTile, dtype.F32); err == nil {
		t.Error("K 3 accepted (must be a multiple of 4)")
	}
}

// TestMatMulF16ApproxRange measures the 16-bit range limits and logs them:
// a sum above 65504 (f16's largest finite value) of in-range products, an
// input above 65504, and very small weights (f16 subnormals start below
// 6.1e-5). Only the tile and F32 accumulations of the large sum are
// asserted (their F32 sums hold it); the rest is reported as measured.
func TestMatMulF16ApproxRange(t *testing.T) {
	gpu := f16OrSkip(t)
	run := func(name string, xv, wv float32, K int, acc webgpu.F16Acc) (got float32, want float64) {
		const M, N = 4, 4
		x := make([]float32, M*K)
		w := make([]float32, N*K)
		for i := range x {
			x[i] = xv
		}
		for i := range w {
			w[i] = wv
		}
		y, err := webgpu.MatMulF16Approx(gpuAs(t, x, []int{M, K}, gpu, dtype.F32), gpuAs(t, w, []int{N, K}, gpu, dtype.F16), acc, dtype.F32)
		if err != nil {
			t.Fatal(err)
		}
		got = readF32(t, y)[0]
		want = float64(xv) * float64(dtype.HalfFromF32(wv).ToF32()) * float64(K)
		exact := float64(xv) * float64(wv) * float64(K)
		t.Logf("%s acc %v: got %g; exact on the f16-rounded weight %g (rel err %.3g); exact on the F32 weight %g (rel err %.3g)",
			name, acc, got, want, math.Abs(float64(got)-want)/math.Abs(want), exact, math.Abs(float64(got)-exact)/math.Abs(exact))
		return got, want
	}
	for _, acc := range allAcc {
		got, want := run("sum 102400 of products 100", 10, 10, 1024, acc)
		if acc != webgpu.F16AccHalf && math.Abs(float64(got)-want) > 1e-3*want {
			t.Errorf("tile sums: %g, want %g", got, want)
		}
		run("input 70000 (above 65504)", 70000, 1, 8, acc)
		run("product 300 x 300 = 90000", 300, 300, 4, acc)
		run("weights 1e-3", 1, 1e-3, 256, acc)
		run("weights 1e-5 (f16 subnormal)", 1, 1e-5, 256, acc)
		run("weights 1e-7 (under f16's smallest subnormal 6e-8 x 2)", 1, 1e-7, 256, acc)
		run("weights 1e-5, inputs 100", 100, 1e-5, 256, acc)
	}
}

// TestFlashAttentionF16Approx checks the approximate 16-bit attention
// against the CPU's F32 attention of the same f16-rounded inputs, on the
// shapes of TestFlashAttentionTiledShapes the tiled kernel takes (head size
// up to 64), causal and not, F16 and F32 storage, f16 (tile) and F32
// products: largest error under 0.03 for values of order 1.
func TestFlashAttentionF16Approx(t *testing.T) {
	gpu := f16OrSkip(t)
	cpu := device.CPU()
	cases := []struct{ B, H, S, D int }{
		{1, 1, 1, 4}, {1, 2, 15, 8}, {2, 3, 33, 12}, {1, 2, 70, 64},
		{1, 4, 129, 64}, {2, 1, 47, 60}, {1, 1, 17, 36},
	}
	for ci, c := range cases {
		n := c.B * c.H * c.S * c.D
		dims := []int{c.B, c.H, c.S, c.D}
		qd, kd, vd := roundF16(randF32(n, uint64(1200+ci))), roundF16(randF32(n, uint64(1300+ci))), roundF16(randF32(n, uint64(1400+ci)))
		for _, causal := range []bool{false, true} {
			want, err := ops.FlashAttention(mustNew(t, qd, dims, cpu), mustNew(t, kd, dims, cpu), mustNew(t, vd, dims, cpu), causal)
			if err != nil {
				t.Fatal(err)
			}
			wantF := f64s(toCPUF32(t, want))
			for _, dt := range []dtype.DType{dtype.F16, dtype.F32} {
				for _, acc := range []webgpu.F16Acc{webgpu.F16AccTile, webgpu.F16AccF32} {
					got, err := webgpu.FlashAttentionF16Approx(gpuAs(t, qd, dims, gpu, dt), gpuAs(t, kd, dims, gpu, dt), gpuAs(t, vd, dims, gpu, dt), causal, acc)
					if err != nil {
						t.Fatal(err)
					}
					if got.DType() != dt || !got.Shape().Equal(want.Shape()) {
						t.Fatalf("%+v: result %v %v", c, got.DType(), got.Shape())
					}
					mx, rel := relErr(readF32(t, got), wantF)
					t.Logf("%+v causal %v %v acc %v: max abs %.3g, max/rms %.3g", c, causal, dt, acc, mx, rel)
					if mx > 0.03 {
						t.Errorf("%+v causal %v %v acc %v: max abs error %.3g above 0.03", c, causal, dt, acc, mx)
					}
				}
			}
		}
	}
}

// TestApproxF16KleinTiny measures the 16-bit kernels against F32 on real
// activations: the seeded tiny FLUX.2 klein-style transformer
// (models/testdata/flux2-tiny, 2 + 2 blocks, 2 heads of 16) run on the CPU
// on diffusers' reference inputs, its attention q, k, v (after RoPE) and
// attention outputs captured. Each attention call is redone with the 16-bit
// kernel and compared with WebGPU's F32 kernel; each first-double-block
// attention output (the image tokens) times that block's output projection
// is redone with the 16-bit matmul and compared with float64. Tolerances as
// in the random tests; the numbers are logged for the report.
func TestApproxF16KleinTiny(t *testing.T) {
	gpu := f16OrSkip(t)
	raw, err := os.ReadFile("../../models/testdata/refs/flux2-tiny.json")
	if err != nil {
		t.Skip(err)
	}
	var ref struct {
		X        []float32 `json:"x"`
		Txt      []float32 `json:"txt"`
		ImgIDs   []float32 `json:"img_ids"`
		TxtIDs   []float32 `json:"txt_ids"`
		XShape   []int     `json:"x_shape"`
		TxtShape []int     `json:"txt_shape"`
		Timestep []float32 `json:"timestep"`
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	m, err := models.LoadFlux2Transformer("../../models/testdata/flux2-tiny", device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	type call struct{ q, k, v, o *tensor.Tensor }
	var calls []call
	cur := call{}
	models.SetFluxDebug(func(name string, x *tensor.Tensor) {
		switch name {
		case "q_rope":
			cur.q = x
		case "k_rope":
			cur.k = x
		case "v_in":
			cur.v = x
		case "sdpa_out":
			cur.o = x
			calls = append(calls, cur)
			cur = call{}
		}
	})
	defer models.SetFluxDebug(nil)
	x, _ := tensor.New(ref.X, ref.XShape, device.CPU())
	txt, _ := tensor.New(ref.Txt, ref.TxtShape, device.CPU())
	if _, err := m.Forward(models.Flux2Inputs{Image: x, Text: txt, Timestep: ref.Timestep, ImgIDs: ref.ImgIDs, TxtIDs: ref.TxtIDs}); err != nil {
		t.Fatal(err)
	}
	if len(calls) == 0 {
		t.Fatal("no attention captured")
	}
	St := ref.TxtShape[1]
	for i, c := range calls {
		if c.q == nil || c.k == nil || c.v == nil {
			t.Fatalf("call %d: incomplete capture", i)
		}
		dims := c.q.Shape().Dims()
		qd, kd, vd := toCPUF32(t, c.q), toCPUF32(t, c.k), toCPUF32(t, c.v)
		want, err := ops.FlashAttention(gpuAs(t, qd, dims, gpu, dtype.F32), gpuAs(t, kd, dims, gpu, dtype.F32), gpuAs(t, vd, dims, gpu, dtype.F32), false)
		if err != nil {
			t.Fatal(err)
		}
		amax := 0.0
		for _, f := range append(append(append([]float32{}, qd...), kd...), vd...) {
			amax = math.Max(amax, math.Abs(float64(f)))
		}
		wantF := f64s(toCPUF32(t, want))
		for _, acc := range []webgpu.F16Acc{webgpu.F16AccTile, webgpu.F16AccF32} {
			got, err := webgpu.FlashAttentionF16Approx(gpuAs(t, qd, dims, gpu, dtype.F16), gpuAs(t, kd, dims, gpu, dtype.F16), gpuAs(t, vd, dims, gpu, dtype.F16), false, acc)
			if err != nil {
				t.Fatal(err)
			}
			mx, rel := relErr(readF32(t, got), wantF)
			t.Logf("attention call %d %v (|q|,|k|,|v| up to %.3g) acc %v: 16-bit vs WebGPU F32 max abs %.3g, max/rms %.3g", i, dims, amax, acc, mx, rel)
			if rel > 0.05 {
				t.Errorf("attention call %d acc %v: max/rms %.3g above 0.05", i, acc, rel)
			}
		}
	}
	// The first double block's image-token attention output times its
	// output projection (x (S_img, 32) . W (32, 32)^T).
	o := calls[0].o // (B, H, S, Dh)
	B, H, S, Dh := o.Dim(0), o.Dim(1), o.Dim(2), o.Dim(3)
	od := toCPUF32(t, o)
	Si := S - St
	K := H * Dh
	xa := make([]float32, B*Si*K)
	for b := 0; b < B; b++ {
		for s := 0; s < Si; s++ {
			for h := 0; h < H; h++ {
				for d := 0; d < Dh; d++ {
					xa[(b*Si+s)*K+h*Dh+d] = od[((b*H+h)*S+St+s)*Dh+d]
				}
			}
		}
	}
	W := m.Double[0].Out.W
	N := W.Dim(0)
	wd := toCPUF32(t, W)
	want := refLinear(xa, wd, B*Si, K, N)
	for _, acc := range allAcc {
		y, err := webgpu.MatMulF16Approx(gpuAs(t, xa, []int{B * Si, K}, gpu, dtype.F32), gpuAs(t, wd, []int{N, K}, gpu, dtype.F16), acc, dtype.F32)
		if err != nil {
			t.Fatal(err)
		}
		mx, rel := relErr(readF32(t, y), want)
		t.Logf("output projection (%d x %d) . (%d x %d)^T acc %v: 16-bit vs float64 max abs %.3g, max/rms %.3g", B*Si, K, N, K, acc, mx, rel)
		if rel > 0.01 {
			t.Errorf("output projection acc %v: max/rms %.3g above 0.01", acc, rel)
		}
	}
}

// TestApproxF16OptIn checks the opt-in (SetApproxF16): with it on,
// ops.MatMulW16 with F16 weights and F32 ops.FlashAttention give exactly
// the approximate kernels' F32-in, F32-out results; with it off (the
// default) they give the F32 kernels' results again.
func TestApproxF16OptIn(t *testing.T) {
	gpu := f16OrSkip(t)
	defer webgpu.SetApproxF16(false, webgpu.F16AccTile)
	const M, K, N = 70, 96, 132
	xd, wd := randF32(M*K, 1500), randF32(N*K, 1501)
	x := gpuAs(t, xd, []int{M, K}, gpu, dtype.F32)
	w := gpuAs(t, wd, []int{N, K}, gpu, dtype.F16)
	dims := []int{1, 2, 77, 64}
	n := 2 * 77 * 64
	q, k, v := gpuAs(t, randF32(n, 1502), dims, gpu, dtype.F32), gpuAs(t, randF32(n, 1503), dims, gpu, dtype.F32), gpuAs(t, randF32(n, 1504), dims, gpu, dtype.F32)
	run := func() (mm, at []float32) {
		y, err := ops.MatMulW16(x, w)
		if err != nil {
			t.Fatal(err)
		}
		a, err := ops.FlashAttention(q, k, v, true)
		if err != nil {
			t.Fatal(err)
		}
		return toCPUF32(t, y), toCPUF32(t, a)
	}
	mm32, at32 := run()
	for _, acc := range allAcc {
		webgpu.SetApproxF16(true, acc)
		mm, at := run()
		ym, err := webgpu.MatMulF16Approx(x, w, acc, dtype.F32)
		if err != nil {
			t.Fatal(err)
		}
		ya, err := webgpu.FlashAttentionF16Approx(q, k, v, true, acc)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(mm, toCPUF32(t, ym)) {
			t.Errorf("acc %v: MatMulW16 with the opt-in differs from MatMulF16Approx", acc)
		}
		if !slices.Equal(at, toCPUF32(t, ya)) {
			t.Errorf("acc %v: FlashAttention with the opt-in differs from FlashAttentionF16Approx", acc)
		}
		mx, rel := relErr(mm, f64s(mm32))
		mxa, rela := relErr(at, f64s(at32))
		t.Logf("acc %v: matmul vs F32 kernel max abs %.3g max/rms %.3g; attention max abs %.3g max/rms %.3g", acc, mx, rel, mxa, rela)
		if slices.Equal(mm, mm32) {
			t.Errorf("acc %v: matmul with the opt-in equals the F32 kernel bit for bit (opt-in not taken?)", acc)
		}
	}
	webgpu.SetApproxF16(false, webgpu.F16AccTile)
	mm, at := run()
	if !slices.Equal(mm, mm32) || !slices.Equal(at, at32) {
		t.Error("opt-in off: results differ from the F32 kernels")
	}
}
