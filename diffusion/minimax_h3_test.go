package diffusion

import (
	"image"
	_ "image/png"
	"math"
	"os"
	"slices"
	"testing"

	"light/device"
	"light/dtype"
	"light/hub"
	"light/ops"
	"light/safetensors"
	"light/tensor"
)

func minimaxF32(t *testing.T, x *tensor.Tensor) []float32 {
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

func minimaxDiff(t *testing.T, name string, got, want *tensor.Tensor) float64 {
	t.Helper()
	g, w := minimaxF32(t, got), minimaxF32(t, want)
	if len(g) != len(w) {
		t.Fatalf("%s: %v values, want %v (%v vs %v)", name, len(g), len(w), got.Shape(), want.Shape())
	}
	md, mw := 0.0, 0.0
	for i := range w {
		md = math.Max(md, math.Abs(float64(g[i]-w[i])))
		mw = math.Max(mw, math.Abs(float64(w[i])))
	}
	t.Logf("%s: max diff %.3g (max |ref| %.3g) over %d values", name, md, mw, len(w))
	return md
}

// The tiny MiniMax-H3 pipeline (scripts/verify/ref_minimax_h3.py) against
// diffusers' pieces end to end, 3 steps at 64 x 32, 22 frames (7 latent
// frames, 37 audio latents a channel) from the reference's noise: text to
// video + audio, and with a first keyframe (its "<Picture 1>" vision block
// in the conditioner, its VAE latent as the anchor rows), on the CPU and
// WebGPU, also with the DiT's AdaLN rows precomputed on the host and its
// blocks streamed. MiniMax-H3's own tokenizer is read from the Hub cache.
func TestMiniMaxH3PipelineTinyMatchesDiffusers(t *testing.T) {
	tj, err := hub.Download("MiniMaxAI/MiniMax-H3", "main", "tokenizer/tokenizer.json")
	if err != nil {
		t.Skipf("MiniMax-H3 tokenizer: %v", err)
	}
	ref, _, err := safetensors.LoadFiles([]string{"testdata/minimax-h3-tiny.ref.safetensors"}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	f, err := os.Open("testdata/minimax-h3-keyframe.png")
	if err != nil {
		t.Fatal(err)
	}
	kf, _, err := image.Decode(f)
	f.Close()
	if err != nil {
		t.Fatal(err)
	}
	prompt := "A red fox runs through snow at dawn, its breath steaming; wind and soft crunching footsteps."
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	type run struct {
		dev  device.Device
		name string
		o    MiniMaxH3LoadOptions
	}
	var runs []run
	for _, dev := range devs {
		runs = append(runs, run{dev, dev.String(), MiniMaxH3LoadOptions{TokenizerJSON: tj}},
			// The low-memory DiT: AdaLN rows precomputed on the host for the
			// schedule, blocks streamed after the first.
			run{dev, dev.String() + "/host-adaln+stream", MiniMaxH3LoadOptions{TokenizerJSON: tj, HostAdaLN: true,
				StreamBlocks: true, Resident: 1, Slots: 1}})
	}
	for _, rn := range runs {
		dev := rn.dev
		t.Run(rn.name, func(t *testing.T) {
			p, err := LoadMiniMaxH3("testdata/minimax-h3-tiny-pipe", dev, rn.o)
			if err != nil {
				t.Fatal(err)
			}
			for _, name := range []string{"t2va", "fl2va"} {
				o := MiniMaxH3Options{Prompt: prompt, Width: 64, Height: 32, Frames: 22, Steps: 4,
					VideoNoise: ref[name+"_noise_v"], AudioNoise: ref[name+"_noise_a"]}
				if name == "fl2va" {
					o.Image = kf
					o.CondNoise = []*tensor.Tensor{ref["fl2va_cond_noise"]}
					o.PostNoise = []*tensor.Tensor{ref["fl2va_post_noise"]}
				}
				r, err := p.Generate(o)
				if err != nil {
					t.Fatalf("%s: %v", name, err)
				}
				if !slices.Equal(r.IDs, tensor.MustSlice[int64](ref[name+"_ids"])) {
					t.Fatalf("%s: ids differ (%d vs %d tokens)", name, len(r.IDs), ref[name+"_ids"].NumElements())
				}
				wantTags := tensor.MustSlice[int64](ref[name+"_tags"])
				for i, g := range r.Tags {
					if int64(g) != wantTags[i] {
						t.Fatalf("%s: tag %d is %d, want %d", name, i, g, wantTags[i])
					}
				}
				if !slices.Equal(r.Sigmas, minimaxF32(t, ref[name+"_sigmas"])) {
					t.Errorf("%s: sigmas %v, want %v", name, r.Sigmas, minimaxF32(t, ref[name+"_sigmas"]))
				}
				// fl2va: the processor upscales the 64 x 32 keyframe to 384 x 192
				// (smart_resize's 65536-pixel floor) and models.Qwen35ImagePatches'
				// Pillow bicubic differs from Pillow's by 1-2 levels in 0.4% of the
				// values (1618 of 442368), which moves the conditioner state by
				// ~3e-3 and the latents by ~4e-5. At the real canvases (768 short
				// edge, multiples of 32) the processor does not resize.
				etol := 1e-4
				if name == "fl2va" {
					etol = 5e-3
				}
				for _, c := range []struct {
					what      string
					got, want *tensor.Tensor
					tol       float64
				}{
					{"embeds", r.Embeds, ref[name+"_embeds"], etol},
					{"video latents", r.Latents, ref[name+"_latents"], 1e-4},
					{"audio latents", r.AudioLatents, ref[name+"_audio_latents"], 1e-4},
					{"video", r.Video, ref[name+"_video"], 1e-4},
					{"audio", r.Audio, ref[name+"_audio"], 1e-4},
				} {
					if md := minimaxDiff(t, name+" "+c.what, c.got, c.want); md > c.tol {
						t.Errorf("%s %s differs by %.3g", name, c.what, md)
					}
				}
			}
		})
	}
}
