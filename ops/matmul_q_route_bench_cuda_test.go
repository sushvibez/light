//go:build !nocuda && cgo

package ops_test

import (
	"fmt"
	mrand "math/rand"
	"math/rand/v2"
	"os"
	"strings"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/quant"
	"github.com/sushvibez/light/tensor"
)

// mmqBenchWeight is one weight the quantized prefill benches time on an
// 11008 x 4096 (Llama-7B MLP) shape: a GGUF weight w, or a 4-bit one i4.
type mmqBenchWeight struct {
	name string
	w    *tensor.Tensor
	i4   *quant.Int4
}

// mmqTCTypes are the GGUF formats of the tensor-core prefill kernels
// (kernels/cuda/src/matmul_q_tc.cu), the first six first so the benches'
// random weights stay those of earlier runs.
var mmqTCTypes = []dtype.DType{dtype.Q4_0, dtype.Q5_0, dtype.Q8_0, dtype.Q4_K, dtype.Q5_K, dtype.Q6_K,
	dtype.Q4_1, dtype.Q5_1, dtype.Q2_K, dtype.Q3_K}

// mmqBenchWeights are the GGUF formats (mmqTCTypes) and 4-bit with groups
// of 32 and 128 (random blocks), those named in only if it is not empty.
func mmqBenchWeights(t *testing.T, gpu device.Device, N, K int, only string) []mmqBenchWeight {
	t.Helper()
	rng := rand.New(rand.NewPCG(5, 6))
	var ws []mmqBenchWeight
	for _, dt := range mmqTCTypes {
		if only != "" && !strings.Contains(only, dt.String()) {
			continue
		}
		w, err := randomQuantBlocks(rng, dt, N, K).To(gpu)
		if err != nil {
			t.Fatal(err)
		}
		ws = append(ws, mmqBenchWeight{name: dt.String(), w: w})
	}
	for _, G := range []int{32, 128} {
		name := fmt.Sprintf("INT4 g%d", G)
		if only != "" && !strings.Contains(only, name) {
			continue
		}
		w := randomInt4(t, mrand.New(mrand.NewSource(int64(G))), N, K, G, gpu)
		ws = append(ws, mmqBenchWeight{name: name, i4: &w})
	}
	return ws
}

// mmqBenchRows is def, or the row counts in LIGHT_MMQ_ROWS ("2,8,64").
func mmqBenchRows(def []int) []int {
	s := os.Getenv("LIGHT_MMQ_ROWS")
	if s == "" {
		return def
	}
	var rows []int
	for _, f := range strings.Split(s, ",") {
		var m int
		if _, err := fmt.Sscan(f, &m); err == nil && m > 0 {
			rows = append(rows, m)
		}
	}
	return rows
}

// TestMatMulQRouteBench times the public quantized matmul routes with
// their default routing on 11008 x 4096 for every format and row count:
// MatMulQ (F32 x; near F32 on tensor cores from 2 rows), MatMulQMixed
// (BF16 compute) and MatMulInt4 on F32 and BF16 x; the median of 11 runs
// (mmqTimeIt). It uses only the public API, so the same file times an
// older tree for before / after tables. LIGHT_MMQ_FMT and LIGHT_MMQ_ROWS
// restrict it.
//
//	LIGHT_MMQ_BENCH=1 go test ./ops -run TestMatMulQRouteBench -v
func TestMatMulQRouteBench(t *testing.T) {
	if os.Getenv("LIGHT_MMQ_BENCH") == "" {
		t.Skip("set LIGHT_MMQ_BENCH=1")
	}
	gpu := cudaOrSkip(t)
	const N, K = 11008, 4096
	rows := mmqBenchRows([]int{1, 2, 3, 4, 8, 12, 16, 24, 32, 64, 128, 256, 512, 1024, 4096})
	rng := rand.New(rand.NewPCG(9, 10))
	t.Log("| weight | route | M | ms |")
	for _, wt := range mmqBenchWeights(t, gpu, N, K, os.Getenv("LIGHT_MMQ_FMT")) {
		for _, M := range rows {
			xs := make([]float32, M*K)
			for i := range xs {
				xs[i] = float32(rng.NormFloat64())
			}
			x, err := tensor.New(xs, []int{M, K}, gpu)
			if err != nil {
				t.Fatal(err)
			}
			xb, err := ops.Cast(x, dtype.BF16)
			if err != nil {
				t.Fatal(err)
			}
			type route struct {
				name string
				f    func() (*tensor.Tensor, error)
			}
			var rs []route
			if wt.i4 == nil {
				rs = []route{
					{"MatMulQ F32", func() (*tensor.Tensor, error) { return ops.MatMulQ(x, wt.w) }},
					{"MatMulQMixed", func() (*tensor.Tensor, error) { return ops.MatMulQMixed(x, wt.w) }},
				}
			} else {
				w := *wt.i4
				rs = []route{
					{"MatMulInt4 F32", func() (*tensor.Tensor, error) { return ops.MatMulInt4(x, w) }},
					{"MatMulInt4 BF16", func() (*tensor.Tensor, error) { return ops.MatMulInt4(xb, w) }},
				}
			}
			for _, r := range rs {
				t.Logf("| %s | %s | %d | %.3f |", wt.name, r.name, M, mmqTimeIt(t, r.f))
			}
		}
	}
}
