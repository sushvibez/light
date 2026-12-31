package training

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/cudart"
	"github.com/sushvibez/light/internal/wgpudev"
	"github.com/sushvibez/light/tensor"
)

// accelerators returns the CUDA and WebGPU devices present, by name.
func accelerators() (names []string, devs []device.Device) {
	if d, err := device.CUDA(0); err == nil {
		names, devs = append(names, "cuda"), append(devs, d)
	}
	if d, err := device.WebGPU(0); err == nil {
		names, devs = append(names, "webgpu"), append(devs, d)
	}
	return
}

// syncDevice waits for the device and fails tb if it reports an error (a
// lost WebGPU device, whose Synchronize returns nothing).
func syncDevice(tb testing.TB, d device.Device) {
	tb.Helper()
	switch d.Kind() {
	case device.KindCUDA:
		if err := cudart.DeviceSynchronize(); err != nil {
			tb.Fatal(err)
		}
	case device.KindWebGPU:
		if w, err := wgpudev.Get(); err == nil {
			w.Synchronize()
			if err := w.Err(); err != nil {
				tb.Fatal(err)
			}
		}
	}
}

func toDev(tb testing.TB, t *tensor.Tensor, d device.Device) *tensor.Tensor {
	o, err := t.To(d)
	if err != nil {
		tb.Fatal(err)
	}
	return o
}

func toCPU(tb testing.TB, t *tensor.Tensor) []float32 {
	return tensor.MustSlice[float32](toDev(tb, t, device.CPU()))
}

// TestAdamWFusedDevice: the fused device update (ops.AdamWUpdate) against
// the fused CPU update over 12 steps, with and without weight decay, a
// learning rate changed mid-run and parameters skipping steps. CUDA's
// kernel rounds every operation as the CPU does, so it must be
// bit-identical; WebGPU leaves division / sqrt accuracy and multiply-add
// contraction to the implementation, so it is held to rtol 1e-6, atol 1e-8
// (a parameter near zero cancels its update). Also checks the device's
// tensor-op path (forceGeneric) agrees to rtol 1e-5, atol 1e-7.
func TestAdamWFusedDevice(t *testing.T) {
	names, devs := accelerators()
	if len(devs) == 0 {
		t.Skip("no CUDA or WebGPU device")
	}
	for di, d := range devs {
		for _, wd := range []float32{0, 0.01} {
			t.Run(fmt.Sprintf("%s/wd=%g", names[di], wd), func(t *testing.T) {
				r := rand.New(rand.NewPCG(3, uint64(wd*1000)))
				cpu := []*tensor.Tensor{randParam(t, r, 33, 17), randParam(t, r, 5), randParam(t, r, 4, 3, 2), randParam(t, r, 300, 257)}
				var gpu, gen []*tensor.Tensor
				for _, p := range cpu {
					gpu = append(gpu, toDev(t, p, d))
					gen = append(gen, toDev(t, p, d))
				}
				opts := AdamWOptions{LR: 3e-3, WeightDecay: wd}
				oc, _ := NewAdamW(cpu, opts)
				og, _ := NewAdamW(gpu, opts)
				oe, _ := NewAdamW(gen, opts)
				oe.forceGeneric = true
				for step := range 12 {
					if step == 6 {
						for _, o := range []*AdamW{oc, og, oe} {
							o.SetLR(7e-4)
						}
					}
					for i := range cpu {
						if (step+i)%4 == 3 {
							cpu[i].SetGrad(nil)
							gpu[i].SetGrad(nil)
							gen[i].SetGrad(nil)
							continue
						}
						g := randParam(t, r, cpu[i].Shape().Dims()...)
						cpu[i].SetGrad(g)
						gpu[i].SetGrad(toDev(t, g, d))
						gen[i].SetGrad(toDev(t, g, d))
					}
					for _, o := range []*AdamW{oc, og, oe} {
						if err := o.Step(); err != nil {
							t.Fatal(err)
						}
					}
				}
				bitwise := d.Kind() == device.KindCUDA
				// e: worst |Δ| / (rtol·|x| + atol) (≤ 1 passes); rel: worst
				// relative error where |x| ≥ 1e-2; abs: worst |Δ|.
				type stat struct{ e, rel, abs float64 }
				var fused, tops stat
				acc := func(s *stat, x, y float32, rtol, atol float64) {
					d := math.Abs(float64(y) - float64(x))
					s.e = math.Max(s.e, d/(rtol*math.Abs(float64(x))+atol))
					s.abs = math.Max(s.abs, d)
					if math.Abs(float64(x)) >= 1e-2 {
						s.rel = math.Max(s.rel, d/math.Abs(float64(x)))
					}
				}
				check := func(what string, i int, want, got, other *tensor.Tensor) {
					x, y, z := toCPU(t, want), toCPU(t, got), toCPU(t, other)
					for j := range x {
						if bitwise && math.Float32bits(x[j]) != math.Float32bits(y[j]) {
							t.Fatalf("%s[%d][%d]: device %v, cpu %v", what, i, j, y[j], x[j])
						}
						acc(&fused, x[j], y[j], 1e-6, 1e-8)
						acc(&tops, x[j], z[j], 1e-5, 1e-7)
					}
				}
				for i := range cpu {
					check("p", i, cpu[i], gpu[i], gen[i])
					check("m", i, oc.m[i], og.m[i], oe.m[i])
					check("v", i, oc.v[i], og.v[i], oe.v[i])
				}
				t.Logf("vs CPU fused: device fused max rel %.3g, max abs %.3g; device tensor-op path max rel %.3g, max abs %.3g",
					fused.rel, fused.abs, tops.rel, tops.abs)
				if fused.e > 1 {
					t.Errorf("fused device update outside rtol 1e-6, atol 1e-8 (worst %.3g× tolerance)", fused.e)
				}
				if tops.e > 1 {
					t.Errorf("device tensor-op path outside rtol 1e-5, atol 1e-7 (worst %.3g× tolerance)", tops.e)
				}
			})
		}
	}
}

// BenchmarkAdamWStepDevice: AdamW.Step on each accelerator, fused kernel
// vs the tensor-op path, on the CPU benchmark's ~4.2M parameters (five
// tensors) and on ~25M (a 12-block 512-wide MLP's 48 tensors). Each
// iteration ends with a device sync.
func BenchmarkAdamWStepDevice(b *testing.B) {
	names, devs := accelerators()
	if len(devs) == 0 {
		b.Skip("no CUDA or WebGPU device")
	}
	sets := map[string][][]int{
		"4M":  {{1024, 1024}, {1024}, {2048, 1024}, {2048}, {1024, 1024}},
		"25M": mlpShapes(12, 512, 4),
	}
	for di, d := range devs {
		for _, set := range []string{"4M", "25M"} {
			for _, generic := range []bool{false, true} {
				name := fmt.Sprintf("%s/%s/fused", names[di], set)
				if generic {
					name = fmt.Sprintf("%s/%s/ops", names[di], set)
				}
				b.Run(name, func(b *testing.B) {
					var ps []*tensor.Tensor
					for _, s := range sets[set] {
						p, err := tensor.RandN(dtype.F32, s, d)
						if err != nil {
							b.Fatal(err)
						}
						g, err := tensor.RandN(dtype.F32, s, d)
						if err != nil {
							b.Fatal(err)
						}
						p.SetGrad(g)
						ps = append(ps, p)
					}
					opt, err := NewAdamW(ps, AdamWOptions{LR: 1e-3, WeightDecay: 0.01})
					if err != nil {
						b.Fatal(err)
					}
					opt.forceGeneric = generic
					if err := opt.Step(); err != nil { // allocate the moments
						b.Fatal(err)
					}
					syncDevice(b, d)
					b.ReportAllocs()
					b.ResetTimer()
					for range b.N {
						if err := opt.Step(); err != nil {
							b.Fatal(err)
						}
						syncDevice(b, d)
					}
					b.ReportMetric(float64(b.N)/b.Elapsed().Seconds(), "steps/s")
				})
			}
		}
	}
}

// mlpShapes: layers blocks of a width-wide MLP with an mult·width hidden
// layer (two weights and two biases each).
func mlpShapes(layers, width, mult int) [][]int {
	var s [][]int
	for range layers {
		s = append(s, []int{mult * width, width}, []int{mult * width}, []int{width, mult * width}, []int{width})
	}
	return s
}
