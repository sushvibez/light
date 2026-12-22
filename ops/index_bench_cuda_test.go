//go:build !nocuda && cgo

package ops_test

import (
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/cudart"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// BenchmarkIndexOpsCUDA times the bounds-checked kernels on decode- and
// prefill-sized lookups (the check is one compare per element):
//
//	go test ./ops -run '^$' -bench IndexOpsCUDA
func BenchmarkIndexOpsCUDA(b *testing.B) {
	gpu, err := device.CUDA(0)
	if err != nil {
		b.Skip(err)
	}
	const V, D = 32000, 2048
	table, _ := tensor.Zeros(dtype.BF16, []int{V, D}, gpu)
	tableF, _ := tensor.Zeros(dtype.F32, []int{V, D}, gpu)
	ids := func(n int) *tensor.Tensor {
		v := make([]int64, n)
		for i := range v {
			v[i] = int64((i * 7919) % V)
		}
		x, _ := tensor.New(v, []int{n}, device.CPU())
		x, _ = x.To(gpu)
		return x
	}
	id1, id512 := ids(1), ids(512)
	src, _ := tensor.Zeros(dtype.F32, []int{4096, 1024}, gpu)
	gv := make([]int64, 4096*1024)
	for i := range gv {
		gv[i] = int64((i * 31) % 1024)
	}
	gIdx, _ := tensor.New(gv, []int{4096, 1024}, device.CPU())
	gIdx, _ = gIdx.To(gpu)
	run := func(name string, f func() (*tensor.Tensor, error)) {
		b.Run(name, func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				if _, err := f(); err != nil {
					b.Fatal(err)
				}
			}
			if err := cudart.DeviceSynchronize(); err != nil {
				b.Fatal(err)
			}
		})
	}
	run("embed_bf16_1tok", func() (*tensor.Tensor, error) { return ops.IndexSelect(table, id1) })
	run("embed_bf16_512tok", func() (*tensor.Tensor, error) { return ops.IndexSelect(table, id512) })
	run("embed_f32_512tok", func() (*tensor.Tensor, error) { return ops.IndexSelect(tableF, id512) })
	run("gather_f32_4096x1024", func() (*tensor.Tensor, error) { return ops.Gather(src, gIdx, 1) })
	run("scatter_add_f32_4096x1024", func() (*tensor.Tensor, error) { return ops.ScatterAdd(src, gIdx, src, 1) })
}
