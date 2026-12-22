//go:build !nocuda && cgo

package ops_test

import (
	"bytes"
	"errors"
	"math/rand"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/cudart"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// Review R23: the CUDA index kernels check every index against its axis.
// A negative index, one past the axis (which would land in the next row,
// still inside the allocation) and an oversized one must not touch memory
// outside the indexed rows: gather / index_select yield 0 there, scatter,
// scatter_add and index_add skip the write. The fault surfaces as an error
// at the next host read, after which valid ops run and report normally.
// Run under compute-sanitizer to check the "no access" part directly.

// Bad indices for an axis of 3: negative, row-crossing, oversized.
var ibBad = []int64{-1, 3, 4, 1 << 40, -(1 << 40)}

// ibT builds a dt tensor on dev from small integer values (exact in every dtype).
func ibT(t *testing.T, vals []float64, dims []int, dt dtype.DType, dev device.Device) *tensor.Tensor {
	t.Helper()
	x, err := tensor.New(vals, dims, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	if dt != dtype.F64 {
		if x, err = ops.Cast(x, dt); err != nil {
			t.Fatal(err)
		}
	}
	if x, err = x.To(dev); err != nil {
		t.Fatal(err)
	}
	return x
}

// ibIdx puts I64 indices on dev.
func ibIdx(t *testing.T, idx []int64, dims []int, dev device.Device) *tensor.Tensor {
	t.Helper()
	x, err := tensor.New(idx, dims, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	if x, err = x.To(dev); err != nil {
		t.Fatal(err)
	}
	return x
}

// ibF64 reads a tensor back as float64s; the read must not report a fault.
func ibF64(t *testing.T, x *tensor.Tensor) []float64 {
	t.Helper()
	c, err := x.To(device.CPU())
	if err != nil {
		t.Fatalf("read back: %v", err)
	}
	if c.DType() != dtype.F64 {
		if c, err = ops.Cast(c, dtype.F64); err != nil {
			t.Fatal(err)
		}
	}
	return tensor.MustSlice[float64](c)
}

// ibWantFault checks that an index fault is pending and clears it (via a
// device synchronise, or via the read back itself when read is set).
func ibWantFault(t *testing.T, name string, out *tensor.Tensor, read bool) {
	t.Helper()
	var err error
	if read {
		_, err = out.To(device.CPU())
	} else {
		err = cudart.DeviceSynchronize()
	}
	if !errors.Is(err, cudart.ErrIndexOutOfRange) {
		t.Fatalf("%s: want ErrIndexOutOfRange at the next sync, got %v", name, err)
	}
	if err := cudart.DeviceSynchronize(); err != nil {
		t.Fatalf("%s: fault not cleared: %v", name, err)
	}
}

func ibValid(j int64, axis int) bool { return j >= 0 && j < int64(axis) }

func ibEqual(t *testing.T, name string, got, want []float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: len %d, want %d", name, len(got), len(want))
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("%s: [%d] = %v, want %v\n got  %v\n want %v", name, i, got[i], want[i], got, want)
		}
	}
}

// ibRun runs op with launch-time errors expected only under
// LIGHT_CUDA_CHECK_INDICES=1 (synchronous checking).
func ibRun(t *testing.T, name string, bad bool, op func() (*tensor.Tensor, error)) *tensor.Tensor {
	t.Helper()
	out, err := op()
	if bad && cudart.IndexCheckSync() {
		if !errors.Is(err, cudart.ErrIndexOutOfRange) {
			t.Fatalf("%s: LIGHT_CUDA_CHECK_INDICES=1: want the error from the op, got %v", name, err)
		}
		return nil
	}
	if err != nil {
		t.Fatalf("%s: %v", name, err)
	}
	return out
}

func TestIndexOpsCUDABounds(t *testing.T) {
	gpu := gpuOrSkip(t)
	if err := cudart.DeviceSynchronize(); err != nil {
		t.Fatalf("pending fault before the test: %v", err)
	}
	const R, C = 4, 3
	srcVals := make([]float64, R*C)
	for i := range srcVals {
		srcVals[i] = float64(i + 1) // 1..12: no zeros, so a gathered 0 is a skipped read
	}
	baseVals := make([]float64, R*C)
	for i := range baseVals {
		baseVals[i] = float64(100 + i)
	}
	guardVals := make([]float64, 64)
	for i := range guardVals {
		guardVals[i] = 77
	}
	for _, dt := range []dtype.DType{dtype.F32, dtype.F64, dtype.I32, dtype.I64, dtype.BF16, dtype.F16} {
		t.Run(dt.String(), func(t *testing.T) {
			// Guards allocated around the operands: an escaped write would
			// most likely land in one of them (compute-sanitizer catches the rest).
			guardA := ibT(t, guardVals, []int{64}, dt, gpu)
			src := ibT(t, srcVals, []int{R, C}, dt, gpu)
			base := ibT(t, baseVals, []int{R, C}, dt, gpu)
			guardB := ibT(t, guardVals, []int{64}, dt, gpu)

			for _, bad := range ibBad {
				// Each row mixes valid indices with one bad one; distinct
				// valid indices per row keep scatter deterministic.
				idx := []int64{0, bad, 2, bad, 1, 0, 2, 1, bad, 1, 0, 2}
				// Row-crossing: the last row's 3 would leave the allocation,
				// the others land in the next row.
				gIdx := ibIdx(t, idx, []int{R, C}, gpu)
				for _, read := range []bool{false, true} {
					// gather dim 1
					name := dt.String() + " gather"
					out := ibRun(t, name, true, func() (*tensor.Tensor, error) { return ops.Gather(src, gIdx, 1) })
					if out != nil {
						ibWantFault(t, name, out, read)
						if !read {
							want := make([]float64, R*C)
							for r := range R {
								for k := range C {
									if j := idx[r*C+k]; ibValid(j, C) {
										want[r*C+k] = srcVals[r*C+int(j)]
									}
								}
							}
							ibEqual(t, name, ibF64(t, out), want)
						}
					}
					// scatter / scatter_add dim 1
					for _, add := range []bool{false, true} {
						name := dt.String() + " scatter"
						if add {
							name += "_add"
						}
						out := ibRun(t, name, true, func() (*tensor.Tensor, error) {
							if add {
								return ops.ScatterAdd(base, gIdx, src, 1)
							}
							return ops.Scatter(base, gIdx, src, 1)
						})
						if out == nil {
							continue
						}
						ibWantFault(t, name, out, read)
						if read {
							continue
						}
						want := append([]float64(nil), baseVals...)
						for r := range R {
							for k := range C {
								if j := idx[r*C+k]; ibValid(j, C) {
									if add {
										want[r*C+int(j)] += srcVals[r*C+k]
									} else {
										want[r*C+int(j)] = srcVals[r*C+k]
									}
								}
							}
						}
						ibEqual(t, name, ibF64(t, out), want)
					}
					// index_add dim 1 (1-D indices over src's 3 columns) and dim 0.
					name = dt.String() + " index_add"
					ia := []int64{2, bad, 0}
					out = ibRun(t, name, true, func() (*tensor.Tensor, error) {
						return ops.IndexAdd(base, ibIdx(t, ia, []int{3}, gpu), src, 1)
					})
					if out != nil {
						ibWantFault(t, name, out, read)
						if !read {
							want := append([]float64(nil), baseVals...)
							for r := range R {
								for k, j := range ia {
									if ibValid(j, C) {
										want[r*C+int(j)] += srcVals[r*C+k]
									}
								}
							}
							ibEqual(t, name, ibF64(t, out), want)
						}
					}
					ia0 := []int64{3, bad, 0, 1}
					out = ibRun(t, name+" dim0", bad != 3, func() (*tensor.Tensor, error) {
						return ops.IndexAdd(base, ibIdx(t, ia0, []int{4}, gpu), src, 0)
					})
					if out != nil && bad != 3 { // 3 is valid on an axis of 4
						ibWantFault(t, name+" dim0", out, read)
					}
					if out != nil && !read {
						if bad == 3 {
							if err := cudart.DeviceSynchronize(); err != nil {
								t.Fatalf("%s dim0: valid indices reported %v", name, err)
							}
						}
						want := append([]float64(nil), baseVals...)
						for k, j := range ia0 {
							if ibValid(j, R) {
								for c := range C {
									want[int(j)*C+c] += srcVals[k*C+c]
								}
							}
						}
						ibEqual(t, name+" dim0", ibF64(t, out), want)
					}
				}
			}

			// Nothing escaped into the guards, and the operands are intact.
			ibEqual(t, "guardA", ibF64(t, guardA), guardVals)
			ibEqual(t, "guardB", ibF64(t, guardB), guardVals)
			ibEqual(t, "src", ibF64(t, src), srcVals)
			ibEqual(t, "base", ibF64(t, base), baseVals)

			// Valid ops afterwards run without a report and match the CPU.
			idx := []int64{2, 0, 1, 1, 1, 0, 0, 2, 2, 2, 1, 0}
			cpuSrc := ibT(t, srcVals, []int{R, C}, dt, device.CPU())
			cpuBase := ibT(t, baseVals, []int{R, C}, dt, device.CPU())
			cpuIdx := ibIdx(t, idx, []int{R, C}, device.CPU())
			gIdx := ibIdx(t, idx, []int{R, C}, gpu)
			type pair struct {
				name string
				run  func(s, b, i *tensor.Tensor) (*tensor.Tensor, error)
			}
			for _, p := range []pair{
				{"gather", func(s, _, i *tensor.Tensor) (*tensor.Tensor, error) { return ops.Gather(s, i, 1) }},
				{"gather dim0", func(s, _, i *tensor.Tensor) (*tensor.Tensor, error) { return ops.Gather(s, i, 0) }},
				{"scatter_add", func(s, b, i *tensor.Tensor) (*tensor.Tensor, error) { return ops.ScatterAdd(b, i, s, 1) }},
				{"scatter_add dim0", func(s, b, i *tensor.Tensor) (*tensor.Tensor, error) { return ops.ScatterAdd(b, i, s, 0) }},
			} {
				g, err := p.run(src, base, gIdx)
				if err != nil {
					t.Fatalf("valid %s: %v", p.name, err)
				}
				got := ibF64(t, g)
				c, err := p.run(cpuSrc, cpuBase, cpuIdx)
				if err != nil {
					continue // no CPU kernel for this dtype (BF16 / F16 gather)
				}
				ibEqual(t, "valid "+p.name+" vs CPU", got, ibF64(t, c))
			}
		})
	}
}

// IndexSelect (embedding lookups): the typed F32 / BF16 kernels and the
// byte-row kernel (F16, U8, block-quantized tables).
func TestIndexSelectCUDABounds(t *testing.T) {
	gpu := gpuOrSkip(t)
	if err := cudart.DeviceSynchronize(); err != nil {
		t.Fatalf("pending fault before the test: %v", err)
	}
	const V, D = 5, 64
	rng := rand.New(rand.NewSource(3))
	for _, dt := range []dtype.DType{dtype.F32, dtype.BF16, dtype.F16, dtype.U8, dtype.Q8_0, dtype.Q4_K} {
		t.Run(dt.String(), func(t *testing.T) {
			dims := []int{V, D}
			if dt.IsQuantized() {
				dims = []int{V, dt.BlockElems()}
			}
			raw := make([]byte, dt.ByteSize(dims[0]*dims[1]))
			for i := range raw {
				raw[i] = byte(1 + rng.Intn(60)) // no zero bytes; small exponents keep floats finite
			}
			rowBytes := len(raw) / V
			table, err := tensor.FromBytes(raw, dt, dims, device.CPU())
			if err != nil {
				t.Fatal(err)
			}
			gt, err := table.To(gpu)
			if err != nil {
				t.Fatal(err)
			}
			for _, bad := range []int64{-1, V, V + 1, 1 << 40, -(1 << 40)} {
				idx := []int64{4, bad, 0, 2, bad, 1}
				for _, read := range []bool{false, true} {
					out := ibRun(t, "index_select", true, func() (*tensor.Tensor, error) {
						return ops.IndexSelect(gt, ibIdx(t, idx, []int{len(idx)}, gpu))
					})
					if out == nil {
						continue
					}
					ibWantFault(t, "index_select", out, read)
					if read {
						continue
					}
					c, err := out.To(device.CPU())
					if err != nil {
						t.Fatal(err)
					}
					got := c.Storage().CPUBytes()
					for k, j := range idx {
						want := make([]byte, rowBytes)
						if ibValid(j, V) {
							want = raw[int(j)*rowBytes : (int(j)+1)*rowBytes]
						}
						if !bytes.Equal(got[k*rowBytes:(k+1)*rowBytes], want) {
							t.Fatalf("%v index_select bad=%d: row %d (index %d) wrong", dt, bad, k, j)
						}
					}
				}
			}
			// Valid lookups still match the CPU byte for byte.
			idx := []int64{4, 4, 0, 3, 1}
			g, err := ops.IndexSelect(gt, ibIdx(t, idx, []int{len(idx)}, gpu))
			if err != nil {
				t.Fatal(err)
			}
			gc, err := g.To(device.CPU())
			if err != nil {
				t.Fatalf("valid index_select reported %v", err)
			}
			cc, err := ops.IndexSelect(table, ibIdx(t, idx, []int{len(idx)}, device.CPU()))
			if err != nil {
				t.Fatal(err)
			}
			if !bytes.Equal(gc.Storage().CPUBytes(), cc.Storage().CPUBytes()) {
				t.Fatalf("%v valid index_select differs from the CPU", dt)
			}
		})
	}
}

// Gather with indices smaller than src off the gather dim (PyTorch allows
// it): the CUDA kernels address both with one (outer, inner), so ops.Gather
// narrows src first. Before, the launch was sized by src and wrote past out.
func TestGatherCUDASmallerIndexShape(t *testing.T) {
	gpu := gpuOrSkip(t)
	src := ibT(t, []float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, []int{3, 4}, dtype.F32, device.CPU())
	idx := ibIdx(t, []int64{1, 0, 3, 2, 0, 0}, []int{2, 3}, device.CPU())
	want, err := ops.Gather(src, idx, 1)
	if err != nil {
		t.Fatal(err)
	}
	for _, dt := range []dtype.DType{dtype.F32, dtype.BF16} {
		s, _ := ops.Cast(src, dt)
		gs, _ := s.To(gpu)
		gi, _ := idx.To(gpu)
		got, err := ops.Gather(gs, gi, 1)
		if err != nil {
			t.Fatal(err)
		}
		ibEqual(t, dt.String()+" gather [2,3] from [3,4]", ibF64(t, got), ibF64(t, want))
	}
}
