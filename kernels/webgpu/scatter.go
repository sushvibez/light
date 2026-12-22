//go:build !nowebgpu

package webgpu

import (
	"fmt"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/internal/wgpudev"
	"github.com/sushvibez/light/tensor"
)

func init() {
	reg := func(op string, k registry.Kernel) {
		registry.Register(registry.Key{Op: op, Dev: device.KindWebGPU, DType: dtype.F32}, k)
	}
	reg("gather", gatherF32)
	reg("scatter", scatterSetF32)
	reg("scatter_add", scatterAddLauncher(false))
	reg("index_add", scatterAddLauncher(true))
}

// axisSplit is (outer, axis, inner) for dims split at dim.
func axisSplit(dims []int, dim int) (outer, axis, inner int) {
	outer, inner = 1, 1
	for i, s := range dims {
		if i < dim {
			outer *= s
		} else if i > dim {
			inner *= s
		}
	}
	return outer, dims[dim], inner
}

// indexInputs makes src and the I64 indices contiguous.
func indexInputs(op string, src, idx *tensor.Tensor) (*tensor.Tensor, *tensor.Tensor, error) {
	if idx.DType() != dtype.I64 {
		return nil, nil, fmt.Errorf("webgpu %s: indices must be I64, got %v", op, idx.DType())
	}
	src, err := contig(src)
	if err != nil {
		return nil, nil, err
	}
	idx, err = contig(idx)
	return src, idx, err
}

// gatherF32: out[o, j, i] = src[o, idx[o, j, i], i] (ops.Gather narrows src
// to the index shape off dim). An out-of-range index gathers 0, as on CUDA.
func gatherF32(ctx *registry.Context) error {
	src, idx, err := indexInputs("gather", ctx.Inputs[0], ctx.Inputs[1])
	if err != nil {
		return err
	}
	out := ctx.Output
	dim := ctx.Attrs["dim"].(int)
	n := out.NumElements()
	if n == 0 {
		return nil
	}
	_, idxAxis, inner := axisSplit(out.Shape().Dims(), dim)
	d, err := dev()
	if err != nil {
		return err
	}
	params, err := d.Uniform(uint32(n), uint32(inner), uint32(idxAxis), uint32(src.Dim(dim)))
	if err != nil {
		return err
	}
	defer params.Release()
	return run1D(d, "gather", []wgpudev.Binding{rd(raw(src)), rd(raw(idx)), rw(raw(out)), uni(params)}, n)
}

// scatterParams: [n, inner, srcAxis, outAxis], [oneD, 0, 0, 0], one thread
// per src element.
func scatterParams(d *wgpudev.Device, src, out *tensor.Tensor, dim int, oneD bool) (*wgpudev.Param, int, error) {
	_, srcAxis, inner := axisSplit(src.Shape().Dims(), dim)
	n := src.NumElements()
	one := uint32(0)
	if oneD {
		one = 1
	}
	p, err := d.Uniform(uint32(n), uint32(inner), uint32(srcAxis), uint32(out.Dim(dim)), one, 0, 0, 0)
	return p, n, err
}

// scatterAddLauncher: out[o, k, i] += src[o, j, i] with k = idx[o, j, i]
// (scatter_add) or idx[j] (index_add, 1-D indices). Duplicate indices add
// through a compare-and-swap loop on the output's bits (WGSL has no float
// atomics), so the summation order across duplicates is unspecified.
// Out-of-range indices are skipped, as on CUDA.
func scatterAddLauncher(oneD bool) registry.Kernel {
	op := "scatter_add"
	if oneD {
		op = "index_add"
	}
	return func(ctx *registry.Context) error {
		src, idx, err := indexInputs(op, ctx.Inputs[0], ctx.Inputs[1])
		if err != nil {
			return err
		}
		out := ctx.Output
		d, err := dev()
		if err != nil {
			return err
		}
		params, n, err := scatterParams(d, src, out, ctx.Attrs["dim"].(int), oneD)
		if err != nil {
			return err
		}
		defer params.Release()
		if n == 0 {
			return nil
		}
		return run1D(d, "scatter_add", []wgpudev.Binding{rd(raw(src)), rd(raw(idx)), rw(raw(out)), uni(params)}, n)
	}
}

// scatterSetF32: out[o, idx[o, j, i], i] = src[o, j, i]. With duplicate
// indices the last source in row-major order wins, as on the CPU: a first
// pass records the winning source per output element (atomicMax of its
// index + 1), a second writes only the winners.
func scatterSetF32(ctx *registry.Context) error {
	src, idx, err := indexInputs("scatter", ctx.Inputs[0], ctx.Inputs[1])
	if err != nil {
		return err
	}
	out := ctx.Output
	d, err := dev()
	if err != nil {
		return err
	}
	params, n, err := scatterParams(d, src, out, ctx.Attrs["dim"].(int), false)
	if err != nil {
		return err
	}
	defer params.Release()
	if n == 0 {
		return nil
	}
	win, err := tensor.Zeros(dtype.I32, []int{out.NumElements()}, out.Device())
	if err != nil {
		return err
	}
	if err := run1D(d, "scatter_win", []wgpudev.Binding{rd(raw(idx)), rw(raw(win)), uni(params)}, n); err != nil {
		return err
	}
	return run1D(d, "scatter_set", []wgpudev.Binding{rd(raw(src)), rd(raw(idx)), rd(raw(win)), rw(raw(out)), uni(params)}, n)
}
