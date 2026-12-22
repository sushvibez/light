package models

import (
	"image"
	"math"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// realtimeDevices is the CPU plus WebGPU when an adapter is present.
func realtimeDevices() []device.Device {
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	return devs
}

// relCompare checks got against want to tol relative to max |want|.
func relCompare(t *testing.T, name string, got, want *tensor.Tensor, tol float64) {
	t.Helper()
	if !got.Shape().Equal(want.Shape()) {
		t.Fatalf("%s: shape %v, want %v", name, got.Shape(), want.Shape())
	}
	g, err := got.To(device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	if g, err = g.Contiguous(); err != nil {
		t.Fatal(err)
	}
	gv, wv := tensor.MustSlice[float32](g), tensor.MustSlice[float32](want)
	md, ma := 0.0, 0.0
	for i := range gv {
		md = math.Max(md, math.Abs(float64(gv[i]-wv[i])))
		ma = math.Max(ma, math.Abs(float64(wv[i])))
	}
	rel := md / math.Max(ma, 1e-12)
	t.Logf("%s: max diff %.3g, max |ref| %.3g, relative %.3g", name, md, ma, rel)
	if rel > tol {
		t.Errorf("%s: relative difference %.3g > %.3g", name, rel, tol)
	}
}

// TestUpscalersMatchReference runs FSRCNN (x2, x3), ESPCN (x2, x4) and
// SRVGGNetCompact (x4 PReLU, x2 ReLU; Real-ESRGAN's {"params": ...} and
// {"params_ema": ...} checkpoints) with tiny random weights against the
// reference repositories' own classes (scripts/verify/ref_realtime_sr.py),
// plus FSRCNN x2's whole image path from yjn870's test.py. CPU and WebGPU.
func TestUpscalersMatchReference(t *testing.T) {
	const dir = "testdata/sr-tiny/"
	ref, _, err := safetensors.LoadFiles([]string{dir + "ref.safetensors"}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	cases := []struct {
		name, file, in, out string
		scale, ch           int
	}{
		{"fsrcnn-x2", "fsrcnn_x2.pth", "y_in", "fsrcnn_x2", 2, 1},
		{"fsrcnn-x3", "fsrcnn_x3.pth", "y_in", "fsrcnn_x3", 3, 1},
		{"espcn-x2", "espcn_x2.pth", "y_in", "espcn_x2", 2, 1},
		{"espcn-x4", "espcn_x4.pth", "y_in", "espcn_x4", 4, 1},
		{"realesr-animevideov3", "srvgg_x4.pth", "rgb_in", "srvgg_x4", 4, 3},
		{"srvgg", "srvgg_x2.pth", "rgb_in", "srvgg_x2", 2, 3},
	}
	for _, dev := range realtimeDevices() {
		t.Run(dev.String(), func(t *testing.T) {
			for _, c := range cases {
				u, err := LoadUpscaler(c.name, dir+c.file, dev)
				if err != nil {
					t.Fatal(err)
				}
				if u.Scale != c.scale || u.Channels != c.ch {
					t.Fatalf("%s: scale %d channels %d, want %d %d", c.name, u.Scale, u.Channels, c.scale, c.ch)
				}
				x, err := ref[c.in].To(dev)
				if err != nil {
					t.Fatal(err)
				}
				y, err := u.Forward(x)
				if err != nil {
					t.Fatal(err)
				}
				relCompare(t, c.name, y, ref[c.out], 1e-5)
			}
			if _, err := LoadUpscaler("espcn-x3", dir+"espcn_x2.pth", dev); err == nil {
				t.Error("espcn-x3 with x2 weights should fail")
			}

			// The image path: luma through the net, chroma from Pillow's
			// bicubic, uint8 out (truncated, so a value on a boundary may
			// land one step off).
			u, err := LoadUpscaler("fsrcnn-x2", dir+"fsrcnn_x2.pth", dev)
			if err != nil {
				t.Fatal(err)
			}
			lr := ref["image_lr"]
			H, W := lr.Dim(0), lr.Dim(1)
			img := image.NewRGBA(image.Rect(0, 0, W, H))
			for i, v := range tensor.MustSlice[uint8](lr) {
				img.Pix[i/3*4+i%3] = v
				img.Pix[i/3*4+3] = 255
			}
			out, err := u.UpscaleImage(img)
			if err != nil {
				t.Fatal(err)
			}
			want := tensor.MustSlice[uint8](ref["image_fsrcnn_x2"])
			if out.Bounds().Dx() != 2*W || out.Bounds().Dy() != 2*H {
				t.Fatalf("image %v, want %dx%d", out.Bounds(), 2*W, 2*H)
			}
			off, worst := 0, 0
			for i, w := range want {
				d := int(out.Pix[i/3*4+i%3]) - int(w)
				if d != 0 {
					off++
				}
				worst = max(worst, d, -d)
			}
			t.Logf("image: %d of %d bytes differ, at most by %d", off, len(want), worst)
			if worst > 1 || off > len(want)/50 {
				t.Errorf("image: %d bytes differ, at most by %d", off, worst)
			}
		})
	}
}
