// Example 44: per-frame replay of a small conv net on WebGPU.
//
// A 2x super-resolution net in the FSRCNN / ESPCN mould (three 3x3
// convolutions, a pixel shuffle and an upsampled skip of the input, random
// weights) is recorded once with realtime.Record and replayed every frame
// with realtime.Plan.Run: one submit a frame, no allocation, no bind group
// or parameter work on the host. Without -bench it checks a few replayed
// frames against the eager forward (they must match bit for bit); with
// -bench it times eager and replayed frames at -width x -height.
//
//	go run ./examples/44_realtime_replay                  # check, 1920x1080
//	go run ./examples/44_realtime_replay -bench -frames 200
//
// The -bench table, per frame:
//
//	host ms   time until the call returns (upload + encoding + submit)
//	total ms  host ms plus waiting for the GPU (realtime.Sync)
//
// Eager frames free their device buffers only when the Go GC collects
// their tensors, and the GC does not see GPU memory: the loop collects
// between frames, outside the timing (as light upscale -bench does), or
// eager 1080p frames fill an integrated GPU's memory within a few dozen
// frames and the driver resets the device.
//
// for eager (every op allocates, stages parameters and makes bind groups),
// replay with a host upload of the input (Plan.Write) and replay with the
// input already on the GPU (an engine buffer: no upload at all).
package main

import (
	"encoding/binary"
	"flag"
	"fmt"
	"log"
	"math"
	"math/rand/v2"
	"runtime"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/realtime"
	"github.com/sushvibez/light/tensor"
)

type net struct {
	w1, b1, w2, b2, w3, b3 *tensor.Tensor
}

func param(r *rand.Rand, gpu device.Device, scale float32, dims ...int) *tensor.Tensor {
	n := 1
	for _, d := range dims {
		n *= d
	}
	v := make([]float32, n)
	for i := range v {
		v[i] = (r.Float32()*2 - 1) * scale
	}
	c, err := tensor.New(v, dims, device.CPU())
	if err != nil {
		log.Fatal(err)
	}
	g, err := c.To(gpu)
	if err != nil {
		log.Fatal(err)
	}
	return g
}

func newNet(gpu device.Device, ch int) *net {
	r := rand.New(rand.NewPCG(1, 2))
	return &net{
		w1: param(r, gpu, 0.3, ch, 3, 3, 3), b1: param(r, gpu, 0.1, ch),
		w2: param(r, gpu, 0.2, ch, ch, 3, 3), b2: param(r, gpu, 0.1, ch),
		w3: param(r, gpu, 0.2, 12, ch, 3, 3), b3: param(r, gpu, 0.1, 12),
	}
}

func (n *net) forward(x *tensor.Tensor) (*tensor.Tensor, error) {
	s, p := [2]int{1, 1}, [2]int{1, 1}
	h, err := ops.Conv2d(x, n.w1, n.b1, s, p)
	if err != nil {
		return nil, err
	}
	if h, err = ops.Relu(h); err != nil {
		return nil, err
	}
	if h, err = ops.Conv2d(h, n.w2, n.b2, s, p); err != nil {
		return nil, err
	}
	if h, err = ops.Relu(h); err != nil {
		return nil, err
	}
	if h, err = ops.Conv2d(h, n.w3, n.b3, s, p); err != nil {
		return nil, err
	}
	if h, err = ops.PixelShuffle(h, 2); err != nil {
		return nil, err
	}
	up, err := ops.UpsampleNearest(x, [2]int{2, 2})
	if err != nil {
		return nil, err
	}
	return ops.Add(h, up)
}

func frame(r *rand.Rand, n int) []byte {
	b := make([]byte, 4*n)
	for i := 0; i < n; i++ {
		binary.LittleEndian.PutUint32(b[4*i:], math.Float32bits(r.Float32()))
	}
	return b
}

func host(t *tensor.Tensor) []byte {
	c, err := t.To(device.CPU())
	if err != nil {
		log.Fatal(err)
	}
	return c.Storage().CPUBytes()[:c.DType().ByteSize(c.NumElements())]
}

func must(err error) {
	if err != nil {
		log.Fatal(err)
	}
}

func main() {
	width := flag.Int("width", 1920, "input width")
	height := flag.Int("height", 1080, "input height")
	ch := flag.Int("ch", 8, "hidden channels")
	bench := flag.Bool("bench", false, "time eager vs replayed frames")
	frames := flag.Int("frames", 100, "frames per timed run (-bench)")
	flag.Parse()

	gpu, err := device.WebGPU(0)
	must(err)
	nt := newNet(gpu, *ch)
	dims := []int{1, 3, *height, *width}
	n := 3 * *height * *width
	r := rand.New(rand.NewPCG(3, 4))
	inputs := [][]byte{frame(r, n), frame(r, n), frame(r, n)}

	in, err := tensor.Zeros(dtype.F32, dims, gpu)
	must(err)
	var out *tensor.Tensor
	plan, err := realtime.Record(func() (err error) {
		out, err = nt.forward(in)
		return err
	})
	must(err)
	defer plan.Release()
	st := plan.Stats()
	fmt.Printf("input %dx%d, output %v; plan: %d dispatches, %d copies, %d clears (%d dropped), %d buffers (%.1f MB), %d parameter bytes\n",
		*width, *height, out.Shape(), st.Dispatches, st.Copies, st.Clears, st.ClearsDropped, st.Buffers, float64(st.BufferBytes)/(1<<20), st.ParamBytes)

	if !*bench {
		for i, data := range inputs {
			must(plan.Write(in, data))
			must(plan.Run())
			got := host(out)
			x, err := tensor.FromBytes(data, dtype.F32, dims, gpu)
			must(err)
			y, err := nt.forward(x)
			must(err)
			want := host(y)
			diff := 0
			for k := range got {
				if got[k] != want[k] {
					diff++
				}
			}
			fmt.Printf("frame %d: replay vs eager, %d of %d bytes differ\n", i, diff, len(got))
		}
		return
	}

	// Eager: the input is uploaded into the same tensor each frame.
	hostIn := make([]*tensor.Tensor, len(inputs))
	for i, data := range inputs {
		hostIn[i], err = tensor.FromBytes(data, dtype.F32, dims, device.CPU())
		must(err)
	}
	eager := func(i int) {
		must(in.CopyFrom(hostIn[i%len(hostIn)]))
		_, err := nt.forward(in)
		must(err)
	}
	withWrite := func(i int) {
		must(plan.Write(in, inputs[i%len(inputs)]))
		must(plan.Run())
	}
	resident := func(int) { must(plan.Run()) }

	fmt.Printf("%-22s %10s %10s %12s %10s\n", "mode", "host ms", "total ms", "dispatches", "submits")
	for _, m := range []struct {
		name string
		fn   func(int)
	}{{"eager", eager}, {"replay + Plan.Write", withWrite}, {"replay, input on GPU", resident}} {
		for i := 0; i < 5; i++ { // warm-up: pipelines, pool
			m.fn(i)
			must(realtime.Sync())
			runtime.GC()
		}
		s0, d0 := realtime.Counters()
		var hostT, total time.Duration
		for i := 0; i < *frames; i++ {
			t0 := time.Now()
			m.fn(i)
			t1 := time.Now()
			must(realtime.Sync())
			hostT += t1.Sub(t0)
			total += time.Since(t0)
			runtime.GC() // eager frames' buffers back to the pool (not timed)
		}
		s1, d1 := realtime.Counters()
		f := float64(*frames)
		fmt.Printf("%-22s %10.3f %10.3f %12.1f %10.2f\n", m.name,
			hostT.Seconds()*1e3/f, total.Seconds()*1e3/f, float64(d1-d0)/f, float64(s1-s0)/f)
	}
}
