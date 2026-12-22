//go:build !nowebgpu

package realtime_test

import (
	"encoding/binary"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/realtime"
	"github.com/sushvibez/light/tensor"
)

func gpuOrSkip(t *testing.T) device.Device {
	t.Helper()
	gpu, err := device.WebGPU(0)
	if err != nil {
		t.Skipf("no WebGPU: %v", err)
	}
	return gpu
}

// tinyNet is a small 2x super-resolution conv net in the FSRCNN / ESPCN
// mould: three 3x3 convolutions, a pixel shuffle and a nearest-upsampled
// skip of the input.
type tinyNet struct {
	w1, b1, w2, b2, w3, b3 *tensor.Tensor
}

func randTensor(t *testing.T, r *rand.Rand, gpu device.Device, scale float32, dims ...int) *tensor.Tensor {
	t.Helper()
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
		t.Fatal(err)
	}
	g, err := c.To(gpu)
	if err != nil {
		t.Fatal(err)
	}
	return g
}

func newTinyNet(t *testing.T, gpu device.Device, seed uint64) *tinyNet {
	r := rand.New(rand.NewPCG(seed, 1))
	return &tinyNet{
		w1: randTensor(t, r, gpu, 0.3, 8, 3, 3, 3), b1: randTensor(t, r, gpu, 0.1, 8),
		w2: randTensor(t, r, gpu, 0.2, 8, 8, 3, 3), b2: randTensor(t, r, gpu, 0.1, 8),
		w3: randTensor(t, r, gpu, 0.2, 12, 8, 3, 3), b3: randTensor(t, r, gpu, 0.1, 12),
	}
}

func (n *tinyNet) Forward(x *tensor.Tensor) (*tensor.Tensor, error) {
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
	if h, err = ops.LeakyReLU(h, 0.1); err != nil {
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

// frameBytes is a frame of n float32 values in [0, 1) as little-endian bytes.
func frameBytes(r *rand.Rand, n int) []byte {
	b := make([]byte, 4*n)
	for i := 0; i < n; i++ {
		binary.LittleEndian.PutUint32(b[4*i:], math.Float32bits(r.Float32()))
	}
	return b
}

func hostBytes(t *testing.T, x *tensor.Tensor) []byte {
	t.Helper()
	c, err := x.To(device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	return c.Storage().CPUBytes()[:c.DType().ByteSize(c.NumElements())]
}

func sameBits(t *testing.T, what string, got, want []byte) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: %d bytes, want %d", what, len(got), len(want))
	}
	for i := 0; i+4 <= len(got); i += 4 {
		g, w := binary.LittleEndian.Uint32(got[i:]), binary.LittleEndian.Uint32(want[i:])
		if g != w {
			t.Fatalf("%s: element %d is %v, want %v (bits %08x vs %08x)", what, i/4,
				math.Float32frombits(g), math.Float32frombits(w), g, w)
		}
	}
}

// TestReplayMatchesEager records the net once, then replays it over frames
// with changing input: every frame must equal the eager forward bit for
// bit, cost one submit and the plan's dispatches, and allocate nothing.
func TestReplayMatchesEager(t *testing.T) {
	gpu := gpuOrSkip(t)
	net := newTinyNet(t, gpu, 7)
	const H, W = 24, 40
	dims := []int{1, 3, H, W}
	in, err := tensor.Zeros(dtype.F32, dims, gpu)
	if err != nil {
		t.Fatal(err)
	}
	r := rand.New(rand.NewPCG(3, 4))
	frames := make([][]byte, 6)
	for i := range frames {
		frames[i] = frameBytes(r, 3*H*W)
	}
	first, err := tensor.FromBytes(frames[0], dtype.F32, dims, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	if err := in.CopyFrom(first); err != nil {
		t.Fatal(err)
	}

	var out *tensor.Tensor
	plan, err := realtime.Record(func() (err error) {
		out, err = net.Forward(in)
		return err
	})
	if err != nil {
		t.Fatal(err)
	}
	defer plan.Release()
	st := plan.Stats()
	t.Logf("plan: %+v", st)
	if st.Dispatches == 0 {
		t.Fatal("plan has no dispatches")
	}
	if st.Clears != 0 || st.ClearsDropped == 0 {
		t.Errorf("every output here is fully overwritten: want 0 clears and some dropped, got %d kept, %d dropped", st.Clears, st.ClearsDropped)
	}

	for f, data := range frames {
		if err := plan.Write(in, data); err != nil {
			t.Fatal(err)
		}
		s0, d0 := realtime.Counters()
		if err := plan.Run(); err != nil {
			t.Fatal(err)
		}
		s1, d1 := realtime.Counters()
		if s1-s0 != 1 || d1-d0 != uint64(st.Dispatches) {
			t.Errorf("frame %d: %d submits and %d dispatches, want 1 and %d", f, s1-s0, d1-d0, st.Dispatches)
		}
		got := hostBytes(t, out)

		x, err := tensor.FromBytes(data, dtype.F32, dims, gpu)
		if err != nil {
			t.Fatal(err)
		}
		s0, d0 = realtime.Counters()
		y, err := net.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		want := hostBytes(t, y)
		s1, d1 = realtime.Counters()
		if f == 0 {
			t.Logf("eager forward: %d dispatches, %d submits (including the readback's)", d1-d0, s1-s0)
		}
		sameBits(t, "frame", got, want)
	}

	allocs := testing.AllocsPerRun(20, func() {
		if err := plan.Write(in, frames[1]); err != nil {
			t.Fatal(err)
		}
		if err := plan.Run(); err != nil {
			t.Fatal(err)
		}
	})
	if err := realtime.Sync(); err != nil {
		t.Fatal(err)
	}
	if allocs != 0 {
		t.Errorf("Write + Run allocate %.1f times per frame, want 0", allocs)
	}
}

// TestRecordRejectsHostRead: a forward that reads back to the host cannot
// be replayed, and the device is usable afterwards.
func TestRecordRejectsHostRead(t *testing.T) {
	gpu := gpuOrSkip(t)
	in, err := tensor.Zeros(dtype.F32, []int{4}, gpu)
	if err != nil {
		t.Fatal(err)
	}
	_, err = realtime.Record(func() error {
		y, err := ops.Relu(in)
		if err != nil {
			return err
		}
		_, err = y.To(device.CPU())
		return err
	})
	if err == nil {
		t.Fatal("Record accepted a read back to the host")
	}
	if _, err := ops.Relu(in); err != nil {
		t.Fatalf("device unusable after a rejected recording: %v", err)
	}
}
