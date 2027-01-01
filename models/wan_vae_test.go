package models

import (
	"github.com/sushvibez/light/internal/testfix"
	"math"
	"slices"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/devtest"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

func wanMaxDiff(t *testing.T, got, want *tensor.Tensor) float64 {
	t.Helper()
	if !slices.Equal(got.Shape().Dims(), want.Shape().Dims()) {
		t.Fatalf("shape %v, want %v", got.Shape(), want.Shape())
	}
	g, err := got.To(device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	w, err := want.To(device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	gs, ws := tensor.MustSlice[float32](g), tensor.MustSlice[float32](w)
	md := 0.0
	for i := range ws {
		md = math.Max(md, math.Abs(float64(gs[i]-ws[i])))
	}
	return md
}

// Tiny AutoencoderKLWan VAEs (scripts/verify/ref_wan_vae.py), Wan2.1-style
// and Wan2.2-style (residual blocks, patch size 2), against diffusers on
// the CPU and WebGPU: a 9-frame clip encoded as diffusers chunks it (first
// frame, then 4), 3 latent frames decoded frame by frame with the feature
// cache; then bigger chunks against the diffusers chunking, and the
// one-frame decode against the first frame of the clip.
func TestWanVAETinyMatchesDiffusers(t *testing.T) {
	testfix.Need(t)
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	if g, err := device.CUDA(0); err == nil {
		devs = append(devs, g)
	}
	devs = devtest.AddMetal(devs)
	// The CPU's BF16-convolution decode per model and its distance from
	// the reference.
	type wanCPU16 struct {
		video     []float32
		mean, max float64
	}
	cpu16 := map[string]wanCPU16{}
	for _, name := range []string{"wan21", "wan22"} {
		ref, _, err := safetensors.LoadFiles([]string{testfix.Path("testdata/wan-vae-tiny/") + name + ".ref.safetensors"}, device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		for _, dev := range devs {
			t.Run(name+"/"+dev.String(), func(t *testing.T) {
				devtest.TraceFallbacks(t, dev)
				v, err := LoadWanVAE(testfix.Path("testdata/wan-vae-tiny/")+name, dev)
				if err != nil {
					t.Fatal(err)
				}
				on := func(k string) *tensor.Tensor {
					x, err := ref[k].To(dev)
					if err != nil {
						t.Fatal(err)
					}
					return x
				}
				clip, lat := on("clip"), on("latents")
				m, err := v.Encode(clip)
				if err != nil {
					t.Fatal(err)
				}
				md := wanMaxDiff(t, m, ref["moments"])
				t.Logf("encode %v -> %v: max diff %.3g", clip.Shape(), m.Shape(), md)
				if md > 1e-4 {
					t.Errorf("moments differ by %.3g", md)
				}
				video, err := v.Decode(lat)
				if err != nil {
					t.Fatal(err)
				}
				md = wanMaxDiff(t, video, ref["video"])
				t.Logf("decode %v -> %v: max diff %.3g", lat.Shape(), video.Shape(), md)
				if md > 1e-4 {
					t.Errorf("video differs by %.3g", md)
				}

				// Chunking: all 8 frames after the first at once (encode),
				// both latent frames after the first at once (decode).
				m8, err := v.EncodeChunked(clip, 8)
				if err != nil {
					t.Fatal(err)
				}
				md = wanMaxDiff(t, m8, m)
				t.Logf("encode chunk 8 vs 4: max diff %.3g", md)
				if md > 1e-5 {
					t.Errorf("encode chunk 8 differs by %.3g", md)
				}
				var parts []*tensor.Tensor
				if err := v.DecodeStream(lat, 2, func(o *tensor.Tensor) error {
					parts = append(parts, o)
					return nil
				}); err != nil {
					t.Fatal(err)
				}
				if len(parts) != 2 || parts[0].Dim(2) != 1 || parts[1].Dim(2) != 8 {
					t.Fatalf("decode chunks %d", len(parts))
				}
				whole, err := ops.Concat(parts, 2)
				if err != nil {
					t.Fatal(err)
				}
				md = wanMaxDiff(t, whole, video)
				t.Logf("decode chunk 2 vs 1: max diff %.3g", md)
				if md > 1e-5 {
					t.Errorf("decode chunk 2 differs by %.3g", md)
				}

				// One frame: an image through the same network.
				z0, err := narrowContig(lat, 2, 0, 1)
				if err != nil {
					t.Fatal(err)
				}
				f0, err := v.Decode(z0)
				if err != nil {
					t.Fatal(err)
				}
				v0, err := narrowContig(video, 2, 0, 1)
				if err != nil {
					t.Fatal(err)
				}
				if md = wanMaxDiff(t, f0, v0); md > 1e-6 {
					t.Errorf("one-frame decode differs from the clip's first frame by %.3g", md)
				}
				c0, err := narrowContig(clip, 2, 0, 1)
				if err != nil {
					t.Fatal(err)
				}
				e0, err := v.Encode(c0)
				if err != nil {
					t.Fatal(err)
				}
				m0, err := narrowContig(m, 2, 0, 1)
				if err != nil {
					t.Fatal(err)
				}
				if md = wanMaxDiff(t, e0, m0); md > 1e-6 {
					t.Errorf("one-frame encode differs from the clip's first latent by %.3g", md)
				}

				// Latent normalisation round trip.
				n, err := v.NormalizeLatents(lat)
				if err != nil {
					t.Fatal(err)
				}
				back, err := v.DenormalizeLatents(n)
				if err != nil {
					t.Fatal(err)
				}
				if md = wanMaxDiff(t, back, ref["latents"]); md > 1e-5 {
					t.Errorf("normalise round trip off by %.3g", md)
				}

				// 16-bit convolutions (the CPU, CUDA and Metal have BF16 Conv3d).
				if k := dev.Kind(); k != device.KindCPU && k != device.KindCUDA && k != device.KindMetal {
					return
				}
				v.SetConv16(dtype.BF16)
				v16, err := v.Decode(lat)
				v.SetConv16(dtype.F32)
				if err == nil {
					v16, err = v16.To(device.CPU())
				}
				if err != nil {
					t.Fatal(err)
				}
				md = wanMaxDiff(t, v16, ref["video"])
				var mean float64
				w16, want := tensor.MustSlice[float32](v16), tensor.MustSlice[float32](ref["video"])
				for i := range want {
					mean += math.Abs(float64(w16[i] - want[i]))
				}
				mean /= float64(len(want))
				t.Logf("decode with BF16 convolutions: mean |diff| %.3g, max %.3g", mean, md)
				// Random tiny weights amplify the rounding (real weights:
				// TestWanVAERealMatchesDiffusers).
				if mean > 0.02 || md > 0.2 || md == 0 {
					t.Errorf("BF16-convolution decode differs by %.3g (mean %.3g)", md, mean)
				}
				// Metal against the CPU's BF16 run: the same roundings up to
				// F32 summation order, so inside the CPU's own BF16-vs-F32 gap
				// (the CPU: mean 8.6e-3 / 6.8e-3, max 0.083 / 0.075).
				if dev.Kind() == device.KindCPU {
					cpu16[name] = wanCPU16{w16, mean, md}
				} else if c, ok := cpu16[name]; ok && dev.Kind() == device.KindMetal {
					var mx, mn float64
					for i := range c.video {
						d := math.Abs(float64(w16[i] - c.video[i]))
						mx, mn = math.Max(mx, d), mn+d
					}
					mn /= float64(len(c.video))
					t.Logf("%v BF16 convolutions vs the CPU's: mean |diff| %.3g, max %.3g", dev, mn, mx)
					if mn > c.mean/2 || mx > c.max {
						t.Errorf("%v BF16-convolution decode differs from the CPU's by %.3g (mean %.3g), want under the CPU's BF16-vs-F32 %.3g (mean / 2: %.3g)",
							dev, mx, mn, c.max, c.mean/2)
					}
				}
				if f32, err := v.Decode(lat); err != nil || wanMaxDiff(t, f32, video) != 0 {
					t.Errorf("F32 decode after SetConv16(F32) changed (%v)", err)
				}
			})
		}
	}
}
