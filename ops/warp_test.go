package ops_test

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// warpRef is grid_sample(padding_mode="border", align_corners=True) on a
// pixel-offset grid, in float64: clamp the sample point to the image, then
// blend the four neighbours.
func warpRef(x, flow []float64, n, c, h, w int) []float64 {
	out := make([]float64, n*c*h*w)
	at := func(b, ch, yy, xx int) float64 { return x[((b*c+ch)*h+yy)*w+xx] }
	for b := range n {
		for y := range h {
			for xx := range w {
				sx := float64(xx) + flow[((b*2+0)*h+y)*w+xx]
				sy := float64(y) + flow[((b*2+1)*h+y)*w+xx]
				sx = math.Min(math.Max(sx, 0), float64(w-1))
				sy = math.Min(math.Max(sy, 0), float64(h-1))
				x0, y0 := int(math.Floor(sx)), int(math.Floor(sy))
				x1, y1 := min(x0+1, w-1), min(y0+1, h-1)
				fx, fy := sx-float64(x0), sy-float64(y0)
				for ch := range c {
					v := (1-fy)*((1-fx)*at(b, ch, y0, x0)+fx*at(b, ch, y0, x1)) +
						fy*((1-fx)*at(b, ch, y1, x0)+fx*at(b, ch, y1, x1))
					out[((b*c+ch)*h+y)*w+xx] = v
				}
			}
		}
	}
	return out
}

func TestWarpBilinearCPU(t *testing.T) {
	const n, c, h, w = 2, 3, 9, 13
	r := rand.New(rand.NewPCG(3, 4))
	x := make([]float64, n*c*h*w)
	for i := range x {
		x[i] = r.Float64()
	}
	flow := make([]float64, n*2*h*w)
	for i := range flow {
		flow[i] = (r.Float64() - 0.5) * 12 // runs off every edge
	}
	flow[0], flow[1] = 2, -3 // whole-pixel motion
	want := warpRef(x, flow, n, c, h, w)

	x64, _ := tensor.New(x, []int{n, c, h, w}, device.CPU())
	f64, _ := tensor.New(flow, []int{n, 2, h, w}, device.CPU())
	got, err := ops.WarpBilinear(x64, f64)
	if err != nil {
		t.Fatal(err)
	}
	d64 := 0.0
	for i, v := range tensor.MustSlice[float64](got) {
		d64 = max(d64, math.Abs(v-want[i]))
	}

	x32v, f32v := make([]float32, len(x)), make([]float32, len(flow))
	for i, v := range x {
		x32v[i] = float32(v)
	}
	for i, v := range flow {
		f32v[i] = float32(v)
	}
	// The F64 reference again on the rounded F32 inputs.
	xr, fr := make([]float64, len(x)), make([]float64, len(flow))
	for i, v := range x32v {
		xr[i] = float64(v)
	}
	for i, v := range f32v {
		fr[i] = float64(v)
	}
	want32 := warpRef(xr, fr, n, c, h, w)
	x32, _ := tensor.New(x32v, []int{n, c, h, w}, device.CPU())
	f32, _ := tensor.New(f32v, []int{n, 2, h, w}, device.CPU())
	got32, err := ops.WarpBilinear(x32, f32)
	if err != nil {
		t.Fatal(err)
	}
	d32 := 0.0
	for i, v := range tensor.MustSlice[float32](got32) {
		d32 = max(d32, math.Abs(float64(v)-want32[i]))
	}
	t.Logf("CPU vs float64 reference: F64 max diff %.3g, F32 max diff %.3g", d64, d32)
	if d64 > 1e-12 || d32 > 1e-6 {
		t.Fatalf("WarpBilinear: F64 max diff %g (bar 1e-12), F32 max diff %g (bar 1e-6)", d64, d32)
	}
}
