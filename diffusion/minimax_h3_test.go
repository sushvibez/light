package diffusion

import (
	"fmt"
	"github.com/sushvibez/light/internal/testfix"
	"image"
	_ "image/png"
	"math"
	"os"
	"slices"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/internal/testtmp"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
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
	testfix.Need(t)
	tj, err := hub.Download("MiniMaxAI/MiniMax-H3", "main", "tokenizer/tokenizer.json")
	if err != nil {
		t.Skipf("MiniMax-H3 tokenizer: %v", err)
	}
	ref, _, err := safetensors.LoadFiles([]string{testfix.Path("testdata/minimax-h3-tiny.ref.safetensors")}, device.CPU())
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
				StreamBlocks: true, Resident: 1, Slots: 1}},
			// light video's: each stage loaded for its phase alone.
			run{dev, dev.String() + "/sequential", MiniMaxH3LoadOptions{TokenizerJSON: tj, StreamEncoder: true, Sequential: true}},
			run{dev, dev.String() + "/fit", MiniMaxH3LoadOptions{TokenizerJSON: tj, Sequential: true, FitDevice: true, HostAdaLN: true, AdaLNCache: testtmp.Dir(t)}})
	}
	for _, rn := range runs {
		dev := rn.dev
		t.Run(rn.name, func(t *testing.T) {
			p, err := LoadMiniMaxH3(testfix.Path("testdata/minimax-h3-tiny-pipe"), dev, rn.o)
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

// ref2va on the tiny pipeline (scripts/verify/ref_minimax_h3_ref2va.py;
// its transformer standing in for transformer_ref): an image reference
// (40 x 24 → 64 x 32 at a short edge of 32) and an audio reference (2 x
// 3000 samples through the audio VAE encoder), the "<Picture 1>" /
// "<Audio 1>" presentation, the reference layout and its rotary clock,
// the audio reference rows held at t = 1 through 3 steps, on the CPU and
// WebGPU.
func TestMiniMaxH3Ref2VATinyMatchesDiffusers(t *testing.T) {
	testfix.Need(t)
	tj, err := hub.Download("MiniMaxAI/MiniMax-H3", "main", "tokenizer/tokenizer.json")
	if err != nil {
		t.Skipf("MiniMax-H3 tokenizer: %v", err)
	}
	ref, _, err := safetensors.LoadFiles([]string{testfix.Path("testdata/minimax-h3-ref2va.ref.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	f, err := os.Open("testdata/minimax-h3-ref-image.png")
	if err != nil {
		t.Fatal(err)
	}
	img, _, err := image.Decode(f)
	f.Close()
	if err != nil {
		t.Fatal(err)
	}
	wave := minimaxF32(t, ref["ref2va_wave"])
	n := len(wave) / 2
	prompt := "The fox from the picture sings along to the melody, snow falling."
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	for i := range 2 * len(devs) {
		dev, seq := devs[i/2], i%2 == 1
		t.Run(fmt.Sprintf("%s/sequential=%v", dev, seq), func(t *testing.T) {
			p, err := LoadMiniMaxH3(testfix.Path("testdata/minimax-h3-tiny-pipe"), dev, MiniMaxH3LoadOptions{TokenizerJSON: tj, Ref: true, Sequential: seq,
				Transformer: testfix.Path("testdata/minimax-h3-tiny-pipe/transformer")})
			if err != nil {
				t.Fatal(err)
			}
			r, err := p.Generate(MiniMaxH3Options{Prompt: prompt, Width: 64, Height: 32, Frames: 22, Steps: 4,
				References: []MiniMaxH3Reference{{Image: img}, {Audio: [][]float32{wave[:n], wave[n:]}}}, RefShortEdge: 32,
				CondNoise: []*tensor.Tensor{ref["ref2va_cond_noise"]}, PostNoise: []*tensor.Tensor{ref["ref2va_post_noise"]},
				VideoNoise: ref["ref2va_noise_v"], AudioNoise: ref["ref2va_noise_a"]})
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(r.IDs, tensor.MustSlice[int64](ref["ref2va_ids"])) {
				t.Fatalf("ids differ (%d vs %d tokens)", len(r.IDs), ref["ref2va_ids"].NumElements())
			}
			wantTags := tensor.MustSlice[int64](ref["ref2va_tags"])
			for i, g := range r.Tags {
				if int64(g) != wantTags[i] {
					t.Fatalf("tag %d is %d, want %d", i, g, wantTags[i])
				}
			}
			for _, c := range []struct {
				what      string
				got, want *tensor.Tensor
				tol       float64
			}{
				{"embeds", r.Embeds, ref["ref2va_embeds"], 5e-3}, // the processor's upscale (see the fl2va note)
				{"video latents", r.Latents, ref["ref2va_latents"], 1e-4},
				{"audio latents", r.AudioLatents, ref["ref2va_audio_latents"], 1e-4},
				{"video", r.Video, ref["ref2va_video"], 1e-4},
				{"audio", r.Audio, ref["ref2va_audio"], 1e-4},
			} {
				if md := minimaxDiff(t, c.what, c.got, c.want); md > c.tol {
					t.Errorf("%s differs by %.3g", c.what, md)
				}
			}
		})
	}
}

// The ref2va layout against build_ref2va_packed_sequence's (positions,
// video and audio row order) for the tiny request.
func TestMiniMaxH3Ref2VALayout(t *testing.T) {
	testfix.Need(t)
	ref, _, err := safetensors.LoadFiles([]string{testfix.Path("testdata/minimax-h3-ref2va.ref.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	tags64 := tensor.MustSlice[int64](ref["ref2va_tags"])
	tags := make([]int, len(tags64))
	for i, v := range tags64 {
		tags[i] = int(v)
	}
	// 22 frames: 7 latent frames of 2 x 4; 37 audio latents a channel; the
	// image reference 2 x 4 latents; the audio reference 4 latents a channel.
	l, ncv, nca, err := MiniMaxH3PackRef2VA(tags, []h3RefBlock{{Kind: "image", F: 1, H: 2, W: 4}, {Kind: "audio", AudioRows: 8}},
		7, 2, 4, 37, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	if ncv != 2 || nca != 8 {
		t.Errorf("reference rows %d / %d, want 2 / 8", ncv, nca)
	}
	vi, ai := tensor.MustSlice[int64](ref["ref2va_vidx"]), tensor.MustSlice[int64](ref["ref2va_aidx"])
	for i, v := range vi {
		if int64(l.VideoIdx[i]) != v {
			t.Fatalf("video index %d is %d, want %d", i, l.VideoIdx[i], v)
		}
	}
	for i, v := range ai {
		if int64(l.AudioIdx[i]) != v {
			t.Fatalf("audio index %d is %d, want %d", i, l.AudioIdx[i], v)
		}
	}
	pos := tensor.MustSlice[float64](ref["ref2va_pos"])
	if len(pos) != 3*l.S() {
		t.Fatalf("%d rows, want %d", l.S(), len(pos)/3)
	}
	for i := range l.S() {
		for k := range 3 {
			if l.Pos[i][k] != pos[3*i+k] {
				t.Fatalf("position %d.%d is %v, want %v", i, k, l.Pos[i][k], pos[3*i+k])
			}
		}
	}
}
