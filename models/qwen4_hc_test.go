package models

import (
	"fmt"
	"math"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/cudart"
	"github.com/sushvibez/light/tensor"
)

// On CUDA the fused hyper-connections (ops.HCNorm and the rest) give the
// separate ops' logits, for a prompt past the indexer's budget and the decode
// steps after it, in F32 and BF16, in a fraction of the launches.
func TestQwen4FusedHyperConnections(t *testing.T) {
	if !device.CUDAAvailable() {
		t.Skip("no CUDA")
	}
	dev, err := device.CUDA(0)
	if err != nil {
		t.Fatal(err)
	}
	ids := tensor.MustSlice[int64](qwen4Ref(t)["bf16.ids"])
	nvDir, _ := writeQwen4NVFP4(t, t.TempDir())
	const steps = 6
	for _, dir := range []string{qwen4Tiny, nvDir} {
		for _, dt := range []dtype.DType{dtype.F32, dtype.BF16} {
			t.Run(fmt.Sprintf("%s/%v", dir, dt), func(t *testing.T) {
				m := loadQwen4(t, dir, dev, dt)
				m.noStep = true // the fused decode step replaces both
				var toks []int64
				run := func(unfused bool) (rows [][]float32, launches uint64) {
					m.hcUnfused = unfused
					defer func() { m.hcUnfused = false }()
					cache := NewKVCache(m.NumLayers())
					rows = append(rows, lastLogits(t, m, ids, cache, dev))
					if toks == nil {
						toks = []int64{argmaxF32(rows[0])}
					}
					for i := range steps {
						before := cudart.ReadCounters()
						rows = append(rows, lastLogits(t, m, toks[i:i+1], cache, dev))
						launches = cudart.ReadCounters().Sub(before).Launches
						if len(toks) == i+1 {
							toks = append(toks, argmaxF32(rows[i+1]))
						}
					}
					return rows, launches
				}
				want, opsLaunches := run(true)
				got, fusedLaunches := run(false)
				tol := 1e-5
				if dt == dtype.BF16 {
					tol = 1e-2 // a sum of products over the streams may round otherwise
				}
				for i := range want {
					var scale float64
					for _, v := range want[i] {
						scale = math.Max(scale, math.Abs(float64(v)))
					}
					if d := maxAbsDiff(got[i], want[i]); d > tol*scale || argmaxF32(got[i]) != argmaxF32(want[i]) {
						t.Errorf("position %d: logits differ from the separate ops' by %.3g of %.3g", len(ids)+i-1, d, scale)
					} else if d != 0 {
						t.Logf("position %d: logits differ by %.3g of %.3g", len(ids)+i-1, d, scale)
					}
				}
				t.Logf("a decode step: %d launches, %d with the separate ops", fusedLaunches, opsLaunches)
				if fusedLaunches >= opsLaunches {
					t.Errorf("fused: %d launches a step, separate ops %d", fusedLaunches, opsLaunches)
				}
			})
		}
	}
}
