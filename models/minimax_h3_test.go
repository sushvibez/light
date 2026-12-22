package models

import (
	"github.com/sushvibez/light/internal/testfix"
	"math"
	"slices"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// The tiny MiniMax-H3 fixtures (scripts/verify/ref_minimax_h3.py) live with
// the pipeline's in diffusion/testdata.
var (
	h3TinyDir = testfix.Path("../diffusion/testdata/minimax-h3-tiny-pipe")
	h3TinyRef = testfix.Path("../diffusion/testdata/minimax-h3-tiny.ref.safetensors")
)

func h3Ref(t *testing.T) map[string]*tensor.Tensor {
	t.Helper()
	ref, _, err := safetensors.LoadFiles([]string{h3TinyRef}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	return ref
}

func h3Devices() []device.Device {
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	if g, err := device.CUDA(0); err == nil {
		devs = append(devs, g)
	}
	return devs
}

func h3F32(t *testing.T, x *tensor.Tensor) []float32 {
	t.Helper()
	x, err := x.To(device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	if x.DType() != dtype.F32 {
		if x, err = ops.Cast(x, dtype.F32); err != nil {
			t.Fatal(err)
		}
	}
	if x, err = x.Contiguous(); err != nil {
		t.Fatal(err)
	}
	return tensor.MustSlice[float32](x)
}

func h3Ints(t *testing.T, x *tensor.Tensor) []int {
	t.Helper()
	v := tensor.MustSlice[int64](x)
	out := make([]int, len(v))
	for i, a := range v {
		out[i] = int(a)
	}
	return out
}

func h3MaxDiff(t *testing.T, name string, got *tensor.Tensor, want *tensor.Tensor) float64 {
	t.Helper()
	if !slices.Equal(got.Shape().Dims(), want.Shape().Dims()) {
		t.Fatalf("%s: shape %v, want %v", name, got.Shape(), want.Shape())
	}
	g, w := h3F32(t, got), h3F32(t, want)
	md, mw := 0.0, 0.0
	for i := range w {
		md = math.Max(md, math.Abs(float64(g[i]-w[i])))
		mw = math.Max(mw, math.Abs(float64(w[i])))
	}
	t.Logf("%s: max diff %.3g (max |ref| %.3g) over %d values", name, md, mw, len(w))
	return md
}

// MiniMaxH3TinyLayout is the fl2va-shaped layout of the transformer
// reference (dit_* tensors).
func h3TinyLayout(t *testing.T, ref map[string]*tensor.Tensor) *MiniMaxH3Layout {
	pos := tensor.MustSlice[float64](ref["dit_pos"])
	l := &MiniMaxH3Layout{Timesteps: h3F32(t, ref["dit_timesteps"]), TimestepIdx: h3Ints(t, ref["dit_ts_idx"]),
		Tags: h3Ints(t, ref["dit_tags"]), VideoIdx: h3Ints(t, ref["dit_vidx"]), AudioIdx: h3Ints(t, ref["dit_aidx"]),
		TextIdx: h3Ints(t, ref["dit_tidx"])}
	for i := 0; i < len(pos); i += 3 {
		l.Pos = append(l.Pos, [3]float64{pos[i], pos[i+1], pos[i+2]})
	}
	return l
}

// The tiny transformer against diffusers over a packed fl2va-style
// sequence (text with a keyframe vision block, one conditioning frame,
// stereo audio rows, three latent frames) at three distinct timesteps.
func TestMiniMaxH3TransformerTinyMatchesDiffusers(t *testing.T) {
	testfix.Need(t)
	ref := h3Ref(t)
	run := func(t *testing.T, dev device.Device, storage16 bool) (float64, float64) {
		var m *MiniMaxH3Transformer
		load := func() (err error) {
			m, err = LoadMiniMaxH3Transformer(h3TinyDir+"/transformer", dev)
			return
		}
		var err error
		if storage16 {
			err = nn.WithWeightStorage16(dtype.BF16, load)
		} else {
			err = load()
		}
		if err != nil {
			t.Fatal(err)
		}
		up := func(n string) *tensor.Tensor {
			x, err := ref[n].To(dev)
			if err != nil {
				t.Fatal(err)
			}
			return x
		}
		v, a, err := m.Forward(up("dit_video"), up("dit_audio"), up("dit_text"), h3TinyLayout(t, ref))
		if err != nil {
			t.Fatal(err)
		}
		return h3MaxDiff(t, "video", v, ref["dit_out_video"]), h3MaxDiff(t, "audio", a, ref["dit_out_audio"])
	}
	for _, dev := range h3Devices() {
		t.Run(dev.String(), func(t *testing.T) {
			if dv, da := run(t, dev, false); dv > 2e-5 || da > 2e-5 {
				t.Errorf("velocity differs by %.3g / %.3g", dv, da)
			}
		})
	}
	t.Run("cpu-bf16-weights", func(t *testing.T) {
		if dv, da := run(t, device.CPU(), true); dv > 0.05 || da > 0.05 {
			t.Errorf("velocity differs by %.3g / %.3g", dv, da)
		}
	})
}

// h3Sub takes x (1, C, F, H, W) at strides (1, 1, sf, sh, sw).
func h3Sub(t *testing.T, x *tensor.Tensor, sf, sh, sw int) *tensor.Tensor {
	t.Helper()
	d := x.Shape().Dims()
	v := h3F32(t, x)
	var out []float32
	nf, nh, nw := (d[2]+sf-1)/sf, (d[3]+sh-1)/sh, (d[4]+sw-1)/sw
	for c := range d[1] {
		for f := 0; f < d[2]; f += sf {
			for h := 0; h < d[3]; h += sh {
				for w := 0; w < d[4]; w += sw {
					out = append(out, v[((c*d[2]+f)*d[3]+h)*d[4]+w])
				}
			}
		}
	}
	r, err := tensor.New(out, []int{1, d[1], nf, nh, nw}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	return r
}

// The tiny video VAE against diffusers: decoding 12 latent frames (two
// 17-frame clips cross-faded), a 20 x 20 latent stack (2 x 2 spatial tiles,
// compared at strides), and encoding one frame (the spatial path) and 22
// frames (two clips, token_drop).
func TestMiniMaxH3VAETinyMatchesDiffusers(t *testing.T) {
	testfix.Need(t)
	ref := h3Ref(t)
	for _, dev := range h3Devices() {
		t.Run(dev.String(), func(t *testing.T) {
			v, err := LoadMiniMaxH3VAE(h3TinyDir+"/vae", dev)
			if err != nil {
				t.Fatal(err)
			}
			up := func(n string) *tensor.Tensor {
				x, err := ref[n].To(dev)
				if err != nil {
					t.Fatal(err)
				}
				return x
			}
			check := func(name string, got *tensor.Tensor, err error, want *tensor.Tensor, tol float64) {
				if err != nil {
					t.Fatalf("%s: %v", name, err)
				}
				if md := h3MaxDiff(t, name, got, want); md > tol {
					t.Errorf("%s differs by %.3g", name, md)
				}
			}
			dec, err := v.Decode(up("vae_dec_z"))
			check("decode", dec, err, ref["vae_dec_out"], 5e-5)
			tile, err := v.Decode(up("vae_tile_z"))
			if err == nil {
				tile = h3Sub(t, tile, 5, 4, 4)
			}
			check("decode tiled", tile, err, ref["vae_tile_out"], 5e-5)
			narrow := func(m *tensor.Tensor) *tensor.Tensor {
				x, err := m.Narrow(1, 0, m.Dim(1)/2)
				if err != nil {
					t.Fatal(err)
				}
				return x
			}
			m1, err := v.EncodeMoments(up("vae_enc_img"))
			check("encode frame", narrow(m1), err, ref["vae_enc_img_mean"], 5e-5)
			if lv, err := m1.Narrow(1, m1.Dim(1)/2, m1.Dim(1)/2); err == nil {
				check("encode frame logvar", lv, nil, ref["vae_enc_img_logvar"], 5e-5)
			}
			m2, err := v.EncodeMoments(up("vae_enc_vid"))
			check("encode clips", narrow(m2), err, ref["vae_enc_vid_mean"], 5e-5)
		})
	}
}

// The tiny audio VAE decoder (BigVGAN, alias-free SnakeBeta) against
// diffusers: two channels of 9 latents to 7200 samples each.
func TestMiniMaxH3AudioVAETinyMatchesDiffusers(t *testing.T) {
	testfix.Need(t)
	ref := h3Ref(t)
	for _, dev := range h3Devices() {
		t.Run(dev.String(), func(t *testing.T) {
			a, err := LoadMiniMaxH3AudioVAE(h3TinyDir+"/audio_vae", dev)
			if err != nil {
				t.Fatal(err)
			}
			z, err := ref["avae_dec_z"].To(dev)
			if err != nil {
				t.Fatal(err)
			}
			w, err := a.Decode(z)
			if err != nil {
				t.Fatal(err)
			}
			if md := h3MaxDiff(t, "waveform", w, ref["avae_dec_out"]); md > 2e-5 {
				t.Errorf("waveform differs by %.3g", md)
			}
		})
	}
}

// The tiny audio VAE encoder (DAC encoder, causal-attention pre_block,
// mean head) against diffusers: two channels of 2000 samples, padded to
// 2400 (3 latents each).
func TestMiniMaxH3AudioEncoderTinyMatchesDiffusers(t *testing.T) {
	testfix.Need(t)
	ref := h3Ref(t)
	for _, dev := range h3Devices() {
		t.Run(dev.String(), func(t *testing.T) {
			e, err := LoadMiniMaxH3AudioEncoder(h3TinyDir+"/audio_vae", dev)
			if err != nil {
				t.Fatal(err)
			}
			m, err := e.EncodeMean(ref["avae_enc_in"])
			if err != nil {
				t.Fatal(err)
			}
			if md := h3MaxDiff(t, "audio latents", m, ref["avae_enc_mean"]); md > 2e-5 {
				t.Errorf("audio latents differ by %.3g", md)
			} else {
				t.Logf("audio latents: max diff %.3g", md)
			}
		})
	}
}
