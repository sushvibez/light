//go:build !nowebgpu

package realtime_test

import (
	"encoding/binary"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/gpu"
	"github.com/sushvibez/light/internal/wgpudev"
	"github.com/sushvibez/light/realtime"
	"github.com/sushvibez/light/tensor"
)

// engine stands in for a renderer on the shared device: it makes its own
// buffers and textures through its own wrappers of the raw handles.
func engine(t *testing.T) (*gpu.Device, *gpu.Queue, *wgpudev.Device) {
	t.Helper()
	h, err := realtime.DeviceHandles()
	if err != nil {
		t.Skipf("no WebGPU: %v", err)
	}
	d, err := wgpudev.Get()
	if err != nil {
		t.Fatal(err)
	}
	eng := gpu.WrapDevice(h.Device)
	return eng, eng.Queue(), d
}

const engineUsage = gpu.BufferStorage | gpu.BufferCopySrc | gpu.BufferCopyDst

// TestExternalBuffers: the net reads its input from one engine buffer and
// its output is copied into another, both made outside Light; every frame
// equals the eager forward bit for bit.
func TestExternalBuffers(t *testing.T) {
	dev := gpuOrSkip(t)
	eng, q, d := engine(t)
	net := newTinyNet(t, dev, 11)
	const H, W = 16, 20
	inBytes, outBytes := 4*3*H*W, 4*3*(2*H)*(2*W)
	inBuf := eng.CreateBuffer(engineUsage, inBytes)
	defer inBuf.Release()
	outBuf := eng.CreateBuffer(engineUsage, outBytes)
	defer outBuf.Release()

	in, err := realtime.WrapBuffer(inBuf.Handle(), inBytes, dtype.F32, []int{1, 3, H, W})
	if err != nil {
		t.Fatal(err)
	}
	out, err := realtime.WrapBuffer(outBuf.Handle(), outBytes, dtype.F32, []int{1, 3, 2 * H, 2 * W})
	if err != nil {
		t.Fatal(err)
	}
	if hd, off, err := realtime.BufferHandle(out); err != nil || hd != outBuf.Handle() || off != 0 {
		t.Fatalf("BufferHandle = %x, %d, %v; want %x, 0", hd, off, err, outBuf.Handle())
	}

	r := rand.New(rand.NewPCG(5, 6))
	q.WriteBuffer(inBuf, 0, frameBytes(r, 3*H*W))
	plan, err := realtime.Record(func() error {
		y, err := net.Forward(in)
		if err != nil {
			return err
		}
		return out.CopyFrom(y)
	})
	if err != nil {
		t.Fatal(err)
	}
	defer plan.Release()
	if st := plan.Stats(); st.Copies != 1 {
		t.Errorf("plan: %+v; want one copy into the engine's buffer", st)
	}

	for f := 0; f < 4; f++ {
		data := frameBytes(r, 3*H*W)
		q.WriteBuffer(inBuf, 0, data) // the engine's own upload, on the shared queue
		if err := plan.Run(); err != nil {
			t.Fatal(err)
		}
		got, err := d.Read(outBuf, 0, outBytes)
		if err != nil {
			t.Fatal(err)
		}
		x, err := tensor.FromBytes(data, dtype.F32, []int{1, 3, H, W}, dev)
		if err != nil {
			t.Fatal(err)
		}
		y, err := net.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		sameBits(t, "engine output", got, hostBytes(t, y))
	}
}

func pixels(r *rand.Rand, n int) []byte {
	b := make([]byte, n)
	for i := range b {
		b[i] = byte(r.IntN(256))
	}
	return b
}

// TestRGBA8Buffers: unpack an engine's packed RGBA8 buffer (rows padded to
// 256 bytes) to F32 and pack it into a second engine buffer, recorded.
func TestRGBA8Buffers(t *testing.T) {
	gpuOrSkip(t)
	eng, q, d := engine(t)
	const W, H, pitch = 30, 7, 64
	size := 4 * H * pitch
	srcBuf := eng.CreateBuffer(engineUsage, size)
	defer srcBuf.Release()
	dstBuf := eng.CreateBuffer(engineUsage, size)
	defer dstBuf.Release()
	src, err := realtime.WrapBuffer(srcBuf.Handle(), size, dtype.U32, []int{H, pitch})
	if err != nil {
		t.Fatal(err)
	}
	dst, err := realtime.WrapBuffer(dstBuf.Handle(), size, dtype.U32, []int{H, pitch})
	if err != nil {
		t.Fatal(err)
	}
	r := rand.New(rand.NewPCG(8, 9))
	var img *tensor.Tensor
	plan, err := realtime.Record(func() (err error) {
		if img, err = realtime.UnpackRGBA8(src, W, H, pitch, 4); err != nil {
			return err
		}
		return realtime.PackRGBA8(img, dst, pitch)
	})
	if err != nil {
		t.Fatal(err)
	}
	defer plan.Release()
	if st := plan.Stats(); st.Dispatches != 2 || st.Clears != 0 {
		t.Errorf("plan: %+v; want 2 dispatches and no clears", st)
	}
	for f := 0; f < 3; f++ {
		pix := pixels(r, size)
		q.WriteBuffer(srcBuf, 0, pix)
		if err := plan.Run(); err != nil {
			t.Fatal(err)
		}
		vals := tensor.MustSlice[float32](mustCPU(t, img))
		hw := H * W
		for c := 0; c < 4; c++ {
			for y := 0; y < H; y++ {
				for x := 0; x < W; x++ {
					want := float32(pix[4*(y*pitch+x)+c]) / 255
					if got := vals[c*hw+y*W+x]; math.Abs(float64(got-want)) > 1e-6 {
						t.Fatalf("frame %d: unpacked (c%d, %d, %d) = %v, want %v", f, c, y, x, got, want)
					}
				}
			}
		}
		back, err := d.Read(dstBuf, 0, size)
		if err != nil {
			t.Fatal(err)
		}
		for y := 0; y < H; y++ {
			for x := 0; x < W; x++ {
				i := 4 * (y*pitch + x)
				if g, w := binary.LittleEndian.Uint32(back[i:]), binary.LittleEndian.Uint32(pix[i:]); g != w {
					t.Fatalf("frame %d: repacked pixel (%d, %d) = %08x, want %08x", f, y, x, g, w)
				}
			}
		}
	}

	// Three channels, eagerly: alpha comes back opaque.
	rgb, err := realtime.UnpackRGBA8(src, W, H, pitch, 3)
	if err != nil {
		t.Fatal(err)
	}
	if err := realtime.PackRGBA8(rgb, dst, pitch); err != nil {
		t.Fatal(err)
	}
	pix, err := d.Read(srcBuf, 0, size)
	if err != nil {
		t.Fatal(err)
	}
	back, err := d.Read(dstBuf, 0, size)
	if err != nil {
		t.Fatal(err)
	}
	for y := 0; y < H; y++ {
		for x := 0; x < W; x++ {
			i := 4 * (y*pitch + x)
			want := binary.LittleEndian.Uint32(pix[i:])&0x00ffffff | 0xff000000
			if g := binary.LittleEndian.Uint32(back[i:]); g != want {
				t.Fatalf("RGB repack (%d, %d) = %08x, want %08x", y, x, g, want)
			}
		}
	}
}

// TestTextures: read an engine texture in place, write another in place.
func TestTextures(t *testing.T) {
	gpuOrSkip(t)
	eng, q, _ := engine(t)
	const W, H = 33, 9
	texIn := eng.CreateTexture2D(W, H, gpu.FormatRGBA8Unorm, gpu.TextureBinding|gpu.TextureCopyDst)
	defer texIn.Release()
	texOut := eng.CreateTexture2D(W, H, gpu.FormatRGBA8Unorm, gpu.TextureStorageBinding|gpu.TextureCopySrc)
	defer texOut.Release()
	a, err := realtime.WrapTexture(texIn.Handle(), W, H)
	if err != nil {
		t.Fatal(err)
	}
	defer a.Release()
	b, err := realtime.WrapTexture(texOut.Handle(), W, H)
	if err != nil {
		t.Fatal(err)
	}
	defer b.Release()

	r := rand.New(rand.NewPCG(10, 11))
	q.WriteTexture(texIn, W, H, pixels(r, 4*W*H))
	var img *tensor.Tensor
	plan, err := realtime.Record(func() (err error) {
		if img, err = realtime.UnpackTexture(a, 4); err != nil {
			return err
		}
		return realtime.PackTexture(img, b)
	})
	if err != nil {
		t.Fatal(err)
	}
	defer plan.Release()
	for f := 0; f < 3; f++ {
		pix := pixels(r, 4*W*H)
		q.WriteTexture(texIn, W, H, pix)
		if err := plan.Run(); err != nil {
			t.Fatal(err)
		}
		vals := tensor.MustSlice[float32](mustCPU(t, img))
		for c := 0; c < 4; c++ {
			for i := 0; i < W*H; i++ {
				want := float32(pix[4*i+c]) / 255
				if got := vals[c*W*H+i]; math.Abs(float64(got-want)) > 1e-6 {
					t.Fatalf("frame %d: unpacked texel %d channel %d = %v, want %v", f, i, c, got, want)
				}
			}
		}
		back, err := eng.ReadTexture(q, texOut, W, H)
		if err != nil {
			t.Fatal(err)
		}
		for i := range pix {
			if back[i] != pix[i] {
				t.Fatalf("frame %d: texture byte %d = %d, want %d", f, i, back[i], pix[i])
			}
		}
	}
}

func mustCPU(t *testing.T, x *tensor.Tensor) *tensor.Tensor {
	t.Helper()
	c, err := x.To(device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	return c
}
