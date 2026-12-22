package cpu

import (
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/parallel"
	"github.com/sushvibez/light/internal/registry"
)

func init() {
	reg := func(op string, dt dtype.DType, k registry.Kernel) {
		registry.Register(registry.Key{Op: op, Dev: device.KindCPU, DType: dt}, k)
	}
	reg("reflection_pad2d", dtype.F32, reflectionPad2dKernel[float32])
	reg("reflection_pad2d", dtype.F64, reflectionPad2dKernel[float64])
	reg("prelu", dtype.F32, preluKernel[float32])
	reg("prelu", dtype.F64, preluKernel[float64])
	reg("warp_bilinear", dtype.F32, warpBilinearKernel[float32])
	reg("warp_bilinear", dtype.F64, warpBilinearKernel[float64])
}

// warpBilinearKernel: ops.WarpBilinear on contiguous (N, C, H, W) and
// (N, 2, H, W): sample at (x + u, y + v) clamped to the image, bilinear,
// neighbours past the last row or column weighted out (grid_sample with
// border padding and align_corners).
func warpBilinearKernel[T float32 | float64](ctx *registry.Context) error {
	in, flow, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Output
	N, C, H, W := in.Dim(0), in.Dim(1), in.Dim(2), in.Dim(3)
	src, fl, dst := asSlice[T](in), asSlice[T](flow), asSlice[T](out)
	hw := H * W
	parallel.For(N*H, 8, func(lo, hi int) {
		for r := lo; r < hi; r++ {
			n, y := r/H, r%H
			u, v := fl[(n*2)*hw+y*W:], fl[(n*2+1)*hw+y*W:]
			for x := range W {
				ix := min(max(T(x)+u[x], 0), T(W-1))
				iy := min(max(T(y)+v[x], 0), T(H-1))
				x0, y0 := int(ix), int(iy)
				tx, ty := ix-T(x0), iy-T(y0)
				x1, y1 := x0+1, y0+1
				w00, w01 := (1-tx)*(1-ty), tx*(1-ty)
				w10, w11 := (1-tx)*ty, tx*ty
				for c := range C {
					p := src[(n*C+c)*hw:]
					acc := p[y0*W+x0] * w00
					if x1 < W {
						acc += p[y0*W+x1] * w01
					}
					if y1 < H {
						acc += p[y1*W+x0] * w10
						if x1 < W {
							acc += p[y1*W+x1] * w11
						}
					}
					dst[(n*C+c)*hw+y*W+x] = acc
				}
			}
		}
	})
	return nil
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
