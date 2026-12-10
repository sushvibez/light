package cpu

import (
	"light/device"
	"light/dtype"
	"light/internal/parallel"
	"light/internal/registry"
)

func init() {
	reg := func(op string, dt dtype.DType, k registry.Kernel) {
		registry.Register(registry.Key{Op: op, Dev: device.KindCPU, DType: dt}, k)
	}
	reg("reflection_pad2d", dtype.F32, reflectionPad2dKernel[float32])
	reg("reflection_pad2d", dtype.F64, reflectionPad2dKernel[float64])
	reg("prelu", dtype.F32, preluKernel[float32])
	reg("prelu", dtype.F64, preluKernel[float64])
}

// reflectIndex maps a padded coordinate back into [0, n) by mirroring
// about the edges without repeating them (pad < n).
func reflectIndex(i, n int) int {
	if i < 0 {
		return -i
	}
	if i >= n {
		return 2*(n-1) - i
	}
	return i
}

// reflectionPad2dKernel: ops.ReflectionPad2d on a contiguous (N, C, H, W).
//
//	Inputs[0]: contiguous input
//	Output:    (N, C, H + top + bottom, W + left + right)
//	Attrs:     "left", "top" int
func reflectionPad2dKernel[T float32 | float64](ctx *registry.Context) error {
	in, out := ctx.Inputs[0], ctx.Output
	left, top := ctx.Attrs["left"].(int), ctx.Attrs["top"].(int)
	H, W := in.Dim(2), in.Dim(3)
	Ho, Wo := out.Dim(2), out.Dim(3)
	planes := in.Dim(0) * in.Dim(1)
	src, dst := asSlice[T](in), asSlice[T](out)
	cols := make([]int, Wo)
	for x := range Wo {
		cols[x] = reflectIndex(x-left, W)
	}
	parallel.For(planes*Ho, 64, func(lo, hi int) {
		for r := lo; r < hi; r++ {
			p, y := r/Ho, r%Ho
			srow := src[(p*H+reflectIndex(y-top, H))*W:]
			drow := dst[r*Wo : (r+1)*Wo]
			for x, c := range cols {
				drow[x] = srow[c]
			}
		}
	})
	return nil
}

// preluKernel: ops.PReLU on a contiguous (N, C, inner) view.
//
//	Inputs: x, w ((C,) or (1,))
//	Attrs:  "channels", "inner" int, "shared" bool
func preluKernel[T float32 | float64](ctx *registry.Context) error {
	x, w, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Output
	C, inner := ctx.Attrs["channels"].(int), ctx.Attrs["inner"].(int)
	shared := ctx.Attrs["shared"].(bool)
	xs, ws, ys := asSlice[T](x), asSlice[T](w), asSlice[T](out)
	rows := x.NumElements() / inner
	parallel.For(rows, 16, func(lo, hi int) {
		for r := lo; r < hi; r++ {
			a := ws[0]
			if !shared {
				a = ws[r%C]
			}
			xr, yr := xs[r*inner:(r+1)*inner], ys[r*inner:(r+1)*inner]
			for i, v := range xr {
				if v >= 0 {
					yr[i] = v
				} else {
					yr[i] = a * v
				}
			}
		}
	})
	return nil
}
