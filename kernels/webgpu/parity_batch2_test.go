//go:build !nowebgpu

package webgpu_test

import (
	"fmt"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// Batch 2: compare / logical ops (U8 out), where, all / any, argmax /
// argmin, cumsum / cumprod, l2norm / lpnorm, CPU against WebGPU.

func toCPUAny(t *testing.T, x *tensor.Tensor) *tensor.Tensor {
	t.Helper()
	c, err := x.To(device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	if !c.IsContiguous() || c.Offset() != 0 {
		if c, err = c.Contiguous(); err != nil {
			t.Fatal(err)
		}
	}
	return c
}

// sameAny compares two CPU tensors of the same dtype element by element
// (exact for integers, tol for floats).
func sameAny(t *testing.T, name string, want, got *tensor.Tensor, tol float64) {
	t.Helper()
	if want.DType() != got.DType() || !want.Shape().Equal(got.Shape()) {
		t.Fatalf("%s: CPU %v %v, GPU %v %v", name, want.DType(), want.Shape(), got.DType(), got.Shape())
	}
	w, g := toCPUAny(t, want), toCPUAny(t, got)
	switch want.DType() {
	case dtype.F32:
		assertClose(t, name, tensor.MustSlice[float32](w), tensor.MustSlice[float32](g), tol)
		return
	}
	ws, gs := fmt.Sprint(sliceOf(w)), fmt.Sprint(sliceOf(g))
	if ws != gs {
		t.Errorf("%s:\n CPU %s\n GPU %s", name, ws, gs)
	}
}

func sliceOf(x *tensor.Tensor) any {
	switch x.DType() {
	case dtype.U8:
		return tensor.MustSlice[uint8](x)
	case dtype.I32:
		return tensor.MustSlice[int32](x)
	case dtype.U32:
		return tensor.MustSlice[uint32](x)
	case dtype.I64:
		return tensor.MustSlice[int64](x)
	}
	return nil
}

// both runs fn on CPU inputs and on their WebGPU copies.
func both(t *testing.T, name string, ins []*tensor.Tensor, fn func(xs []*tensor.Tensor) (*tensor.Tensor, error), tol float64) {
	t.Helper()
	gpu := gpuOrSkip(t)
	want, err := fn(ins)
	if err != nil {
		t.Fatalf("%s CPU: %v", name, err)
	}
	var gs []*tensor.Tensor
	for _, x := range ins {
		g, err := x.To(gpu)
		if err != nil {
			t.Fatal(err)
		}
		gs = append(gs, g)
	}
	got, err := fn(gs)
	if err != nil {
		t.Fatalf("%s WebGPU: %v", name, err)
	}
	if got.Device().Kind() != device.KindWebGPU {
		t.Fatalf("%s: output on %v", name, got.Device())
	}
	sameAny(t, name, want, got, tol)
}

func newT[T dtype.Numeric](t *testing.T, v []T, dims ...int) *tensor.Tensor {
	t.Helper()
	x, err := tensor.New(v, dims, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	return x
}

// ints returns n values in [-r, r] with repeats (so ties and equality occur).
func ints(n, r int, seed uint64) []int64 {
	f := randF32(n, seed)
	out := make([]int64, n)
	for i, v := range f {
		out[i] = int64(v * float32(r) / 2)
	}
	return out
}

func asI32(v []int64) []int32 {
	o := make([]int32, len(v))
	for i, x := range v {
		o[i] = int32(x)
	}
	return o
}

func asU8(v []int64) []uint8 {
	o := make([]uint8, len(v))
	for i, x := range v {
		o[i] = uint8(x & 1)
	}
	return o
}

func roundF(v []float32) []float32 {
	o := make([]float32, len(v))
	for i, x := range v {
		o[i] = float32(int(x*2)) / 2 // repeats, so eq / le / ge see ties
	}
	return o
}

func TestCompareParity(t *testing.T) {
	cmp := map[string]func(a, b *tensor.Tensor) (*tensor.Tensor, error){
		"lt": ops.LT, "le": ops.LE, "gt": ops.GT, "ge": ops.GE, "eq": ops.EQ, "ne": ops.NE,
	}
	big := []int64{1 << 40, -(1 << 40), 5, -5, 1<<40 + 1, 0, 7, -(1<<40 + 3)}
	inputs := map[string][2]*tensor.Tensor{
		"f32":  {newT(t, roundF(randF32(77, 1)), 7, 11), newT(t, roundF(randF32(77, 2)), 7, 11)},
		"i32":  {newT(t, asI32(ints(77, 6, 3)), 7, 11), newT(t, asI32(ints(77, 6, 4)), 7, 11)},
		"u8":   {newT(t, asU8(ints(77, 6, 7)), 7, 11), newT(t, asU8(ints(77, 6, 8)), 7, 11)},
		"bcst": {newT(t, roundF(randF32(77, 9)), 7, 11), newT(t, roundF(randF32(11, 10)), 1, 11)},
	}
	// i64: both operands hold 64-bit values too.
	b64 := append(ints(69, 6, 6), big[4:]...)
	b64 = append(b64, big[:4]...)
	inputs["i64"] = [2]*tensor.Tensor{newT(t, append(ints(69, 6, 5), big...), 7, 11), newT(t, b64, 7, 11)}
	for name, in := range inputs {
		for op, fn := range cmp {
			t.Run(name+"/"+op, func(t *testing.T) {
				both(t, op, in[:], func(xs []*tensor.Tensor) (*tensor.Tensor, error) { return fn(xs[0], xs[1]) }, 0)
			})
		}
	}
	// Strided: a transposed view against a column broadcast, odd sizes.
	a := newT(t, roundF(randF32(5*13, 11)), 13, 5)
	b := newT(t, roundF(randF32(5, 12)), 5, 1)
	both(t, "lt(transposed, broadcast)", []*tensor.Tensor{a, b}, func(xs []*tensor.Tensor) (*tensor.Tensor, error) {
		at, err := xs[0].Transpose(0, 1)
		if err != nil {
			return nil, err
		}
		return ops.LT(at, xs[1])
	}, 0)
	// Offset view of U8.
	u := newT(t, asU8(ints(30, 6, 13)), 30)
	both(t, "eq(u8 narrowed)", []*tensor.Tensor{u}, func(xs []*tensor.Tensor) (*tensor.Tensor, error) {
		x, err := xs[0].Narrow(0, 3, 13)
		if err != nil {
			return nil, err
		}
		y, err := xs[0].Narrow(0, 17, 13)
		if err != nil {
			return nil, err
		}
		return ops.EQ(x, y)
	}, 0)
}

func TestLogicalParity(t *testing.T) {
	a := newT(t, asU8(ints(55, 6, 20)), 5, 11)
	b := newT(t, asU8(ints(11, 6, 21)), 1, 11)
	both(t, "and", []*tensor.Tensor{a, b}, func(xs []*tensor.Tensor) (*tensor.Tensor, error) { return ops.LogicalAnd(xs[0], xs[1]) }, 0)
	both(t, "or", []*tensor.Tensor{a, b}, func(xs []*tensor.Tensor) (*tensor.Tensor, error) { return ops.LogicalOr(xs[0], xs[1]) }, 0)
	both(t, "not", []*tensor.Tensor{a}, func(xs []*tensor.Tensor) (*tensor.Tensor, error) { return ops.LogicalNot(xs[0]) }, 0)
	both(t, "not(narrowed)", []*tensor.Tensor{a}, func(xs []*tensor.Tensor) (*tensor.Tensor, error) {
		x, err := xs[0].Narrow(1, 3, 7)
		if err != nil {
			return nil, err
		}
		return ops.LogicalNot(x)
	}, 0)
}

func TestWhereParity(t *testing.T) {
	c := newT(t, asU8(ints(33, 6, 30)), 3, 11)
	for name, ab := range map[string][2]*tensor.Tensor{
		"f32": {newT(t, randF32(33, 31), 3, 11), newT(t, randF32(11, 32), 1, 11)},
		"i32": {newT(t, asI32(ints(33, 100, 33)), 3, 11), newT(t, asI32(ints(3, 100, 34)), 3, 1)},
		"i64": {newT(t, []int64{1 << 40, -(1 << 41), 3}, 3, 1), newT(t, ints(33, 100, 35), 3, 11)},
	} {
		t.Run(name, func(t *testing.T) {
			both(t, "where", []*tensor.Tensor{c, ab[0], ab[1]}, func(xs []*tensor.Tensor) (*tensor.Tensor, error) {
				return ops.Where(xs[0], xs[1], xs[2])
			}, 0)
		})
	}
	// cond broadcast along rows and a transposed branch.
	cr := newT(t, asU8(ints(11, 6, 36)), 11)
	a := newT(t, randF32(33, 37), 11, 3)
	b := newT(t, randF32(33, 38), 3, 11)
	both(t, "where(strided)", []*tensor.Tensor{cr, a, b}, func(xs []*tensor.Tensor) (*tensor.Tensor, error) {
		at, err := xs[1].Transpose(0, 1)
		if err != nil {
			return nil, err
		}
		return ops.Where(xs[0], at, xs[2])
	}, 0)
}

func TestAllAnyParity(t *testing.T) {
	v := asU8(ints(4*6*5, 6, 40))
	for i := 0; i < 30; i++ { // a few all-ones rows
		v[i] = 1
	}
	a := newT(t, v, 4, 6, 5)
	for _, o := range []ops.ReduceOptions{{}, {Axes: []int{2}}, {Axes: []int{0, 2}}, {Axes: []int{1}, KeepDims: true}, {Axes: []int{0}}} {
		name := fmt.Sprint(o.Axes, o.KeepDims)
		both(t, "all"+name, []*tensor.Tensor{a}, func(xs []*tensor.Tensor) (*tensor.Tensor, error) { return ops.All(xs[0], o) }, 0)
		both(t, "any"+name, []*tensor.Tensor{a}, func(xs []*tensor.Tensor) (*tensor.Tensor, error) { return ops.Any(xs[0], o) }, 0)
	}
	// A large reduction (one output) and a narrowed input.
	z := make([]uint8, 3000)
	z[2999] = 1
	big := newT(t, z, 3000)
	both(t, "any(3000)", []*tensor.Tensor{big}, func(xs []*tensor.Tensor) (*tensor.Tensor, error) { return ops.Any(xs[0], ops.ReduceOptions{}) }, 0)
	both(t, "all(narrowed)", []*tensor.Tensor{a}, func(xs []*tensor.Tensor) (*tensor.Tensor, error) {
		x, err := xs[0].Narrow(1, 1, 4)
		if err != nil {
			return nil, err
		}
		return ops.All(x, ops.ReduceOptions{Axes: []int{2}})
	}, 0)
}

func TestL2LpNormParity(t *testing.T) {
	a := newT(t, randF32(6*7*300, 50), 6, 7, 300)
	for _, o := range []ops.ReduceOptions{{}, {Axes: []int{2}}, {Axes: []int{0, 2}, KeepDims: true}, {Axes: []int{1}}} {
		name := fmt.Sprint(o.Axes, o.KeepDims)
		both(t, "l2norm"+name, []*tensor.Tensor{a}, func(xs []*tensor.Tensor) (*tensor.Tensor, error) { return ops.L2Norm(xs[0], o) }, 1e-4)
		for _, p := range []float64{1, 2, 3, 0.5} {
			both(t, fmt.Sprintf("norm p%g%s", p, name), []*tensor.Tensor{a}, func(xs []*tensor.Tensor) (*tensor.Tensor, error) { return ops.Norm(xs[0], p, o) }, 1e-4)
		}
	}
	both(t, "l2norm(transposed)", []*tensor.Tensor{a}, func(xs []*tensor.Tensor) (*tensor.Tensor, error) {
		x, err := xs[0].Transpose(1, 2)
		if err != nil {
			return nil, err
		}
		return ops.L2Norm(x, ops.ReduceOptions{Axes: []int{2}})
	}, 1e-4)
}

func TestArgScanParity(t *testing.T) {
	f := newT(t, roundF(randF32(4*9*5, 60)), 4, 9, 5)
	i32 := newT(t, asI32(ints(4*9*5, 8, 61)), 4, 9, 5)
	i64v := ints(4*9*5, 8, 62)
	i64v[7], i64v[40] = 1<<40, -(1 << 41)
	i64 := newT(t, i64v, 4, 9, 5)
	for name, x := range map[string]*tensor.Tensor{"f32": f, "i32": i32, "i64": i64} {
		for _, ax := range []int{0, 1, 2, -1} {
			for _, keep := range []bool{false, true} {
				both(t, fmt.Sprintf("%s argmax %d %v", name, ax, keep), []*tensor.Tensor{x}, func(xs []*tensor.Tensor) (*tensor.Tensor, error) { return ops.Argmax(xs[0], ax, keep) }, 0)
				both(t, fmt.Sprintf("%s argmin %d %v", name, ax, keep), []*tensor.Tensor{x}, func(xs []*tensor.Tensor) (*tensor.Tensor, error) { return ops.Argmin(xs[0], ax, keep) }, 0)
			}
			both(t, fmt.Sprintf("%s cumsum %d", name, ax), []*tensor.Tensor{x}, func(xs []*tensor.Tensor) (*tensor.Tensor, error) { return ops.Cumsum(xs[0], ax) }, 1e-5)
		}
	}
	// cumprod on small values (no overflow in F32; I32 / I64 wrap alike).
	sm := make([]float32, 4*9*5)
	for i, v := range randF32(len(sm), 63) {
		sm[i] = 0.6 + v/5
	}
	fp := newT(t, sm, 4, 9, 5)
	ip := newT(t, asI32(ints(4*9*5, 6, 64)), 4, 9, 5)
	lv := ints(4*9*5, 6, 65)
	for i := range lv {
		lv[i] = lv[i]*100003 + 7
	}
	lp := newT(t, lv, 4, 9, 5)
	for name, x := range map[string]*tensor.Tensor{"f32": fp, "i32": ip, "i64": lp} {
		for _, ax := range []int{0, 1, 2} {
			both(t, fmt.Sprintf("%s cumprod %d", name, ax), []*tensor.Tensor{x}, func(xs []*tensor.Tensor) (*tensor.Tensor, error) { return ops.Cumprod(xs[0], ax) }, 1e-5)
		}
	}
	// A narrowed (offset, contiguous) input.
	both(t, "cumsum(narrowed)", []*tensor.Tensor{f}, func(xs []*tensor.Tensor) (*tensor.Tensor, error) {
		x, err := xs[0].Narrow(0, 1, 2)
		if err != nil {
			return nil, err
		}
		return ops.Cumsum(x, 1)
	}, 1e-5)
}
