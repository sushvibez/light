package models

import (
	"math"
	"os"
	"runtime"
	"slices"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/cudart"
	"github.com/sushvibez/light/storage"
	"github.com/sushvibez/light/tensor"
)

// TestSDRestyleProfile times the parts of a 512 x 512 restyle frame and lists
// each part's kernels, at F32, BF16 and F16, and with the tiny VAE, and
// compares the pictures (LIGHT_RESTYLE_PROFILE=<repo>,
// such as stabilityai/sd-turbo; CUDA).
func TestSDRestyleProfile(t *testing.T) {
	repo := os.Getenv("LIGHT_RESTYLE_PROFILE")
	if repo == "" || !device.CUDAAvailable() {
		t.Skip("LIGHT_RESTYLE_PROFILE not set, or no CUDA")
	}
	dev, err := device.CUDA(0)
	if err != nil {
		t.Fatal(err)
	}
	const W, H = 512, 512
	px := make([]float32, W*H*3)
	for i := range px {
		px[i] = float32(i/3%W) / W
	}
	hwc, err := tensor.New(px, []int{H, W, 3}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	frame := t.TempDir() + "/frame.png"
	savePNGHWC(t, frame, hwc)
	var ref []float32
	for _, c := range []struct {
		dt           dtype.DType
		tiny, graphs bool
	}{{dtype.F32, false, false}, {dtype.BF16, false, false}, {dtype.F16, false, false}, {dtype.F16, false, true},
		{dtype.F32, true, false}, {dtype.F16, true, false}, {dtype.F16, true, true}} {
		dt, name := c.dt, c.dt.String()
		if c.tiny {
			name += " tiny VAE"
		}
		if c.graphs {
			name += " graphs"
		}
		t.Run(name, func(t *testing.T) {
			if c.tiny && dt == dtype.F32 {
				ref = nil // the 16-bit ones compare with this
			}
			releaseModelMemory(t)
			sd, err := LoadSD15FromHFWithDType(repo, dt, dev)
			if err != nil {
				t.Fatal(err)
			}
			t.Logf("asked for %v: streams of UNet, decoder, encoder %v %v %v, their convolutions %v %v %v", dt,
				sd.UNet.ConvIn.Weight.DType(), sd.VAE.ConvIn.Weight.DType(), sd.Encoder.ConvIn.Weight.DType(),
				sd.UNet.Mid.R0.Conv1.Weight.DType(), sd.VAE.Mid.R0.Conv1.Weight.DType(), sd.Encoder.Mid.R0.Conv1.Weight.DType())
			if c.tiny {
				v, err := LoadTinyVAE(TinyVAERepoSD, dtype.F32, dev)
				if err != nil {
					t.Fatal(err)
				}
				if err := sd.SetTinyVAE(v); err != nil {
					t.Fatal(err)
				}
			}
			o := DefaultSDGenerateOpts("a video game frame, oil painting style")
			o.Width, o.Height, o.NumInference, o.GuidanceScale, o.Strength = W, H, 2, 0, 0.5
			o.Seed = 1 // the same noise for both
			o.InitImage = restylePNGAt(t, frame)
			conds, err := sd.encodeConds(o, dev)
			if err != nil {
				t.Fatal(err)
			}
			o.conds = &conds
			if c.graphs {
				o.graphs = newSDGraphs(dev)
				defer o.graphs.close()
			}
			run := func() time.Duration {
				o.graphs.nextFrame()
				t0 := time.Now()
				if _, err := sd.Generate(o, dev); err != nil {
					t.Fatal(err)
				}
				return time.Since(t0)
			}
			run()
			o.graphs.nextFrame()
			img, err := sd.Generate(o, dev)
			if err != nil {
				t.Fatal(err)
			}
			if got := tensor.MustSlice[float32](img); ref == nil {
				ref = slices.Clone(got)
			} else {
				worst, sum := 0.0, 0.0
				for i, v := range got {
					d := math.Abs(float64(v - ref[i]))
					worst, sum = max(worst, d), sum+d
				}
				t.Logf("against F32, of 1.0: mean %.5f, largest %.5f", sum/float64(len(got)), worst)
			}
			var total []float64
			c0 := cudart.ReadCounters()
			const n = 15
			for range n {
				total = append(total, float64(run().Microseconds())/1000)
			}
			slices.Sort(total)
			t.Logf("frame: median %.1f ms, fastest %.1f, slowest %.1f; counters of %d frames %+v", total[n/2], total[0], total[n-1], n, cudart.ReadCounters().Sub(c0))
			if free, total, err := cudart.MemInfo(); err == nil {
				mem := 0
				if c.graphs {
					mem = o.graphs.arena.Bytes()
				}
				t.Logf("device memory in use %d MB, of it cached %d, graphs' %d", (int64(total)-int64(free))>>20, storage.CUDAPoolCachedBytes()>>20, mem>>20)
			}
			t0 := time.Now()
			runtime.GC()
			t.Logf("one runtime.GC %.1f ms", float64(time.Since(t0).Microseconds())/1000)

			// The parts on the clock, the device waited for at each border; then
			// once more with each part's kernels.
			phases, order := map[string][]float64{}, []string{}
			for i := range n + 1 {
				traced := i == n
				name, start := "", time.Now()
				next := func(phase string) {
					if err := cudart.DeviceSynchronize(); err != nil {
						t.Fatal(err)
					}
					ms := float64(time.Since(start).Microseconds()) / 1000
					if traced {
						tr, err := cudart.StopGPUTrace()
						if err != nil {
							t.Fatal(err)
						}
						if ms > 2 {
							t.Logf("%s, kernels:%s", name, cudart.GPUTraceTop(tr, 14))
						}
					} else if name != "" {
						if phases[name] == nil {
							order = append(order, name)
						}
						phases[name] = append(phases[name], ms)
					}
					name = phase
					if traced {
						cudart.StartGPUTrace()
					}
					start = time.Now()
				}
				o.OnPhase = next
				if traced {
					cudart.StartGPUTrace()
				}
				run()
				next("")
				if traced {
					_, _ = cudart.StopGPUTrace()
				}
				o.OnPhase = nil
			}
			for _, name := range order {
				ms := phases[name]
				slices.Sort(ms)
				t.Logf("%-14s median %6.1f ms, fastest %6.1f", name, ms[n/2], ms[0])
			}
		})
	}
}
