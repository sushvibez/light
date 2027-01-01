//go:build !nocuda && cgo

package ops_test

import (
	"fmt"
	mrand "math/rand"
	"math/rand/v2"
	"os"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/kernels/cuda"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/quant"
	"github.com/sushvibez/light/tensor"
)

// mmqInt4BF16Run is the BF16-activation 4-bit tensor-core kernel itself.
func mmqInt4BF16Run(x *tensor.Tensor, w quant.Int4) (*tensor.Tensor, error) {
	k, err := registry.Lookup(registry.Key{Op: "int4_matmul_tc", Dev: device.KindCUDA, DType: dtype.BF16})
	if err != nil {
		return nil, err
	}
	out, err := tensor.Empty(dtype.BF16, []int{x.Dim(0), w.N()}, x.Device())
	if err != nil {
		return nil, err
	}
	err = k(&registry.Context{Inputs: []*tensor.Tensor{x, w.Codes, w.Scales, w.Zeros}, Output: out,
		Attrs: map[string]any{"group": w.Group, "half": dtype.BF16}})
	return out, err
}

// TestMatMulQTCTuneBench sweeps the tensor-core quantized matmul's row
// tile and K splits on 11008 x 4096 for every format at each compute (near
// F32 on F32 x; BF16 through MatMulQMixed's kernel; BF16 x on 4-bit), next
// to the routes small rows took before (the fused GEMV kernels), so the
// thresholds in kernels/cuda/matmul_q_tc.go and ops can be read off it.
// LIGHT_MMQ_FMT restricts the formats (e.g. "Q4_K,INT4 g128").
//
//	LIGHT_MMQ_BENCH=1 go test ./ops -run TestMatMulQTCTuneBench -v
func TestMatMulQTCTuneBench(t *testing.T) {
	if os.Getenv("LIGHT_MMQ_BENCH") == "" {
		t.Skip("set LIGHT_MMQ_BENCH=1")
	}
	gpu := cudaOrSkip(t)
	cc80OrSkip(t, "the GGUF / INT4 tensor-core prefill kernels")
	defer func(a, b int) { cuda.MatMulQTCTileM, cuda.MatMulQTCSplitK = a, b }(cuda.MatMulQTCTileM, cuda.MatMulQTCSplitK)
	defer func(v, f bool) { ops.QuantPrefillNearF32, ops.QuantPrefillF16 = v, f }(ops.QuantPrefillNearF32, ops.QuantPrefillF16)
	minBF16, smallRows := ops.Int4BF16TCMinRows, cuda.MatMulQTCSmallRows
	defer func() { ops.Int4BF16TCMinRows, cuda.MatMulQTCSmallRows = minBF16, smallRows }()
	const N, K = 11008, 4096
	rows := mmqBenchRows([]int{1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 256, 512, 1024, 2048, 4096})
	rng := rand.New(rand.NewPCG(7, 8))
	for _, wt := range mmqBenchWeights(t, gpu, N, K, os.Getenv("LIGHT_MMQ_FMT")) {
		for _, M := range rows {
			xs := make([]float32, M*K)
			for i := range xs {
				xs[i] = float32(rng.NormFloat64())
			}
			x, _ := tensor.New(xs, []int{M, K}, gpu)
			xb, _ := ops.Cast(x, dtype.BF16)
			type kind struct {
				tag string
				run func() (*tensor.Tensor, error)
			}
			var kinds []kind
			if wt.i4 == nil {
				kinds = append(kinds,
					kind{"near-F32", func() (*tensor.Tensor, error) { return mmqTCRun(x, wt.w, nil, dtype.F32) }},
					kind{"BF16", func() (*tensor.Tensor, error) { return mmqTCRun(x, wt.w, nil, dtype.BF16) }})
			} else {
				i4 := *wt.i4
				kinds = append(kinds,
					kind{"near-F32", func() (*tensor.Tensor, error) { return mmqTCRun(x, nil, wt.i4, dtype.F32) }},
					kind{"BF16 x", func() (*tensor.Tensor, error) { return mmqInt4BF16Run(xb, i4) }})
			}
			for _, kd := range kinds {
				row := fmt.Sprintf("| %s | %s | %d |", wt.name, kd.tag, M)
				if M <= 8 {
					// The fused GEMV / decode kernels small rows took.
					ops.QuantPrefillNearF32, ops.QuantPrefillF16 = false, false
					ops.Int4BF16TCMinRows = 1 << 30
					var f func() (*tensor.Tensor, error)
					switch {
					case wt.i4 != nil && kd.tag == "BF16 x":
						f = func() (*tensor.Tensor, error) { return ops.MatMulInt4(xb, *wt.i4) }
					case wt.i4 != nil:
						f = func() (*tensor.Tensor, error) { return ops.MatMulInt4(x, *wt.i4) }
					default:
						f = func() (*tensor.Tensor, error) { return ops.MatMulQ(x, wt.w) }
					}
					row += fmt.Sprintf(" GEMV %.3f |", mmqTimeIt(t, f))
					ops.QuantPrefillNearF32, ops.Int4BF16TCMinRows = true, minBF16
				} else {
					row += " - |"
				}
				if M <= 16 {
					cuda.MatMulQTCSmallRows = 16
					best, bestS := 1e9, 0
					for _, S := range []int{1, 2, 3, 4, 6, 8} {
						cuda.MatMulQTCSplitK = S
						if ms := mmqTimeIt(t, kd.run); ms < best {
							best, bestS = ms, S
						}
					}
					cuda.MatMulQTCSplitK = 0
					row += fmt.Sprintf(" small-row best S%d %.3f, auto %.3f |", bestS, best, mmqTimeIt(t, kd.run))
				} else {
					row += " - |"
				}
				cuda.MatMulQTCSmallRows = 0
				for _, bm := range []int{32, 64, 128} {
					if (bm == 32 && M > 64) || (bm == 128 && M < 64) {
						row += " - |"
						continue
					}
					cuda.MatMulQTCTileM = bm
					best, bestS := 1e9, 0
					var s1 float64
					for _, S := range []int{1, 2, 3, 4, 6, 8, 12, 16} {
						if S > 1 && M > 256 {
							break
						}
						cuda.MatMulQTCSplitK = S
						ms := mmqTimeIt(t, kd.run)
						if S == 1 {
							s1 = ms
						}
						if ms < best {
							best, bestS = ms, S
						}
					}
					cuda.MatMulQTCSplitK = 0
					auto := mmqTimeIt(t, kd.run)
					row += fmt.Sprintf(" t%d S1 %.3f, best S%d %.3f, auto %.3f |", bm, s1, bestS, best, auto)
				}
				cuda.MatMulQTCTileM, cuda.MatMulQTCSplitK, cuda.MatMulQTCSmallRows = 0, 0, smallRows
				row += fmt.Sprintf(" default %.3f |", mmqTimeIt(t, kd.run))
				t.Log(row)
			}
		}
	}
}

// TestCUDAMatMulQTCTilesSplits holds every row tile (32, 64, 128) and K
// split count of the tensor-core quantized matmul, forced, to the bars of
// TestCUDAMatMulQTensorCores: near F32 (mmqNearF32Bar against the F32
// product), F16 and BF16 (within 1e-4 of the product of the 16-bit-rounded
// operands and within mmqTCBar of F32), BF16 x on 4-bit (the rounded
// product to BF16's half ulp), on small and tail row counts.
func TestCUDAMatMulQTCTilesSplits(t *testing.T) {
	gpu := cudaOrSkip(t)
	cc80OrSkip(t, "the GGUF / INT4 tensor-core prefill kernels")
	defer func(a, b, c int) { cuda.MatMulQTCTileM, cuda.MatMulQTCSplitK, cuda.MatMulQTCSmallRows = a, b, c }(
		cuda.MatMulQTCTileM, cuda.MatMulQTCSplitK, cuda.MatMulQTCSmallRows)
	rng := rand.New(rand.NewPCG(21, 22))
	for _, sh := range [][3]int{{2, 136, 2048}, {5, 300, 1024}, {9, 200, 1024}, {16, 256, 4096}, {130, 136, 512}, {1, 72, 256}} {
		M, N, K := sh[0], sh[1], sh[2]
		xs := mmqActs(rng, M, K)
		xc, _ := tensor.New(xs, []int{M, K}, device.CPU())
		xg, _ := xc.To(gpu)
		xb, _ := ops.Cast(xg, dtype.BF16)
		xbr := cpu32(t, xb)
		type wcase struct {
			name string
			w    *tensor.Tensor
			i4   *quant.Int4
			wd   []float32
		}
		var cases []wcase
		for _, dt := range []dtype.DType{dtype.Q4_0, dtype.Q5_0, dtype.Q8_0, dtype.Q4_K, dtype.Q5_K, dtype.Q6_K} {
			w := randomQuantBlocks(rng, dt, N, K)
			wf, err := quant.Dequantize(w)
			if err != nil {
				t.Fatal(err)
			}
			wg, _ := w.To(gpu)
			cases = append(cases, wcase{dt.String(), wg, nil, tensor.MustSlice[float32](wf)})
		}
		for _, G := range []int{32, 128} {
			w := randomInt4(t, mrand.New(mrand.NewSource(int64(M*G))), N, K, G, device.CPU())
			wd, err := w.Dequant()
			if err != nil {
				t.Fatal(err)
			}
			c, _ := w.Codes.To(gpu)
			s, _ := w.Scales.To(gpu)
			z, _ := w.Zeros.To(gpu)
			cases = append(cases, wcase{fmt.Sprintf("INT4 g%d", G), nil, &quant.Int4{Codes: c, Scales: s, Zeros: z, Group: G}, wd})
		}
		for _, wc := range cases {
			want, _ := mmqRefs(xs, wc.wd, M, N, K, dtype.F32)
			emu := map[dtype.DType][]float64{}
			for _, h := range []dtype.DType{dtype.F16, dtype.BF16} {
				_, emu[h] = mmqRefs(xs, wc.wd, M, N, K, h)
			}
			wantB, emuB := mmqRefs(xbr, wc.wd, M, N, K, dtype.BF16)
			// (small-row kernels on, tile, splits): the tile kernels at every
			// tile and split, the small-row kernels (M <= 16) at several splits.
			var cfgs [][3]int
			for _, bm := range []int{32, 64, 128} {
				for _, S := range []int{1, 3, 7} {
					cfgs = append(cfgs, [3]int{0, bm, S})
				}
			}
			if M <= 16 {
				for _, S := range []int{0, 1, 2, 5} {
					cfgs = append(cfgs, [3]int{16, 0, S})
				}
			}
			for _, cfg := range cfgs {
				{
					cuda.MatMulQTCSmallRows, cuda.MatMulQTCTileM, cuda.MatMulQTCSplitK = cfg[0], cfg[1], cfg[2]
					tag := fmt.Sprintf("%s M=%d N=%d K=%d small-row %d tile %d split %d", wc.name, M, N, K, cfg[0], cfg[1], cfg[2])
					y, err := mmqTCRun(xg, wc.w, wc.i4, dtype.F32)
					if err != nil {
						t.Fatal(err)
					}
					if rr, ma := mmqErr(cpu32(t, y), want); rr > mmqNearF32Bar[0] || ma > mmqNearF32Bar[1] {
						t.Errorf("%s near-F32: rel RMS %.3g (bar %g), max %.3g (bar %g)", tag, rr, mmqNearF32Bar[0], ma, mmqNearF32Bar[1])
					}
					for _, h := range []dtype.DType{dtype.F16, dtype.BF16} {
						if wc.i4 != nil && h == dtype.BF16 {
							continue // F32 x on 4-bit has no BF16 kernel
						}
						y, err := mmqTCRun(xg, wc.w, wc.i4, h)
						if err != nil {
							t.Fatal(err)
						}
						got := cpu32(t, y)
						if _, me := mmqErr(got, emu[h]); me > 1e-4 {
							t.Errorf("%s %v: max diff %.3g of the max against the 16-bit-rounded product", tag, h, me)
						}
						if rr, ma := mmqErr(got, want); rr > mmqTCBar[h][0] || ma > mmqTCBar[h][1] {
							t.Errorf("%s %v: rel RMS %.3g, max %.3g against F32", tag, h, rr, ma)
						}
					}
					if wc.i4 == nil {
						continue
					}
					yb, err := mmqInt4BF16Run(xb, *wc.i4)
					if err != nil {
						t.Fatal(err)
					}
					got := cpu32(t, yb)
					var top float64
					for _, e := range emuB {
						top = max(top, abs64(e))
					}
					for i := range emuB {
						if d := abs64(float64(got[i]) - emuB[i]); d > 4e-3*abs64(emuB[i])+1e-4*top {
							t.Fatalf("%s BF16 x [%d] = %g, want %g", tag, i, got[i], emuB[i])
						}
					}
					if rr, ma := mmqErr(got, wantB); rr > mmqTCBar[dtype.BF16][0] || ma > mmqTCBar[dtype.BF16][1] {
						t.Errorf("%s BF16 x: rel RMS %.3g, max %.3g against F32 on the BF16 x", tag, rr, ma)
					}
				}
			}
		}
	}
}
