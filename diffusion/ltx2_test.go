package diffusion

import (
	"encoding/json"
	"github.com/sushvibez/light/internal/testfix"
	"image"
	_ "image/png"
	"math"
	"os"
	"slices"
	"testing"

	"path/filepath"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/testtmp"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

type ltx2Ref struct {
	IDs, Neg                        []int64
	L, Steps, Frames, Height, Width int
	FPS                             float64
	AudioFrames                     int       `json:"audio_frames"`
	Noise                           []float32 `json:"noise"`
	AudioNoise                      []float32 `json:"audio_noise"`
	States                          []float32 `json:"states"`
	ConnVideo                       []float32 `json:"conn_video"`
	ConnAudio                       []float32 `json:"conn_audio"`
	FwdVideo                        []float32 `json:"fwd_video"`
	FwdAudio                        []float32 `json:"fwd_audio"`
	FwdVideoIso                     []float32 `json:"fwd_video_iso"`
	FwdAudioIso                     []float32 `json:"fwd_audio_iso"`
	VAEDecode                       []float32 `json:"vae_decode"`
	Latents, Video, Wav             []float32
	AudioLatents                    []float32 `json:"audio_latents"`
	VideoShape                      []int     `json:"video_shape"`
	WavShape                        []int     `json:"wav_shape"`
	AudioLatentsShape               []int     `json:"audio_latents_shape"`
	VAEDecodeShape                  []int     `json:"vae_decode_shape"`
	StatesShape                     []int     `json:"states_shape"`
	ImageLatent                     []float32 `json:"image_latent"`
	I2VLatents                      []float32 `json:"i2v_latents"`
	I2VAudioLatents                 []float32 `json:"i2v_audio_latents"`
	I2VVideo                        []float32 `json:"i2v_video"`
	I2VWav                          []float32 `json:"i2v_wav"`
}

func ltx2Devices(t *testing.T) []device.Device {
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	if g, err := device.CUDA(0); err == nil {
		devs = append(devs, g)
	}
	return devs
}

func ltx2MaxDiff(t *testing.T, got *tensor.Tensor, want []float32) float64 {
	t.Helper()
	c, err := got.To(device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	if c, err = c.Contiguous(); err != nil {
		t.Fatal(err)
	}
	g := tensor.MustSlice[float32](c)
	if len(g) != len(want) {
		t.Fatalf("%d values, want %d", len(g), len(want))
	}
	md := 0.0
	for i := range want {
		md = math.Max(md, math.Abs(float64(g[i]-want[i])))
	}
	return md
}

// A tiny LTX2Pipeline (scripts/verify/ref_ltx2_pipe.py: tiny Gemma 3,
// connectors, two-block audio-video DiT, video VAE with all three
// downsampler kinds, audio VAE and vocoder) against diffusers: the stacked
// Gemma states, the connectors, one transformer forward (and its
// modality-isolated variant), a VAE decode, then 4 steps of text-to-video
// + audio at 64 x 32 x 9 with CFG 3 / 7, modality guidance 3 and rescale
// 0.7 from the recorded noise: video and audio latents, the video and the
// waveform, on the CPU and WebGPU.
func TestLTX2PipelineTinyMatchesDiffusers(t *testing.T) {
	testfix.Need(t)
	raw, err := os.ReadFile(testfix.Path("testdata/ltx2-tiny-pipe.json"))
	if err != nil {
		t.Fatal(err)
	}
	var ref ltx2Ref
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	check := func(t *testing.T, name string, got *tensor.Tensor, want []float32, tol float64) {
		t.Helper()
		if md := ltx2MaxDiff(t, got, want); md > tol {
			t.Errorf("%s differs by %.3g", name, md)
		} else {
			t.Logf("%s: max diff %.3g over %d values", name, md, len(want))
		}
	}
	for _, dev := range ltx2Devices(t) {
		t.Run(dev.String(), func(t *testing.T) {
			p, err := LoadLTX2(testfix.Path("testdata/ltx2-tiny-pipe"), dev, LTX2LoadOptions{})
			if err != nil {
				t.Fatal(err)
			}
			// Gemma 3 hidden states of the prompt's tokens, stacked.
			x, _ := tensor.New(ref.IDs, []int{1, len(ref.IDs)}, dev)
			hs, err := p.TextEncoder.HiddenStates(x)
			if err != nil {
				t.Fatal(err)
			}
			n, D, K := len(ref.IDs), hs[0].Dim(2), len(hs)
			stack := make([]float32, n*D*K)
			for k, h := range hs {
				v, err := host(h)
				if err != nil {
					t.Fatal(err)
				}
				for i, val := range v {
					stack[i*K+k] = val
				}
			}
			st, _ := tensor.New(stack, []int{n, D * K}, device.CPU())
			check(t, "text states", st, ref.States, 1e-5)
			// Connectors (the conditional half of the reference's [neg, pos]).
			cv, ca, err := p.EncodeIDs(ref.IDs, ref.L)
			if err != nil {
				t.Fatal(err)
			}
			half := len(ref.ConnVideo) / 2
			check(t, "connector video", cv, ref.ConnVideo[half:], 1e-5)
			check(t, "connector audio", ca, ref.ConnAudio[half:], 1e-5)
			// One transformer forward at t = 800.
			F, h, w := (ref.Frames-1)/4+1, ref.Height/8, ref.Width/8
			nz, _ := tensor.New(ref.Noise, []int{1, 8, F, h, w}, device.CPU())
			anz, _ := tensor.New(ref.AudioNoise, []int{1, 4, ref.AudioFrames, 4}, device.CPU())
			pv, err := packVideo(nz)
			if err != nil {
				t.Fatal(err)
			}
			pa, err := packAudio(anz)
			if err != nil {
				t.Fatal(err)
			}
			vt, _ := tensor.New(pv, []int{1, F * h * w, 8}, dev)
			at, _ := tensor.New(pa, []int{1, ref.AudioFrames, 16}, dev)
			for _, isolate := range []bool{false, true} {
				vo, ao, err := p.Transformer.Forward(models.LTX2Inputs{Video: vt, Audio: at, Text: cv, AText: ca,
					Timesteps: []float32{800}, F: F, H: h, W: w, FPS: ref.FPS, Isolate: isolate})
				if err != nil {
					t.Fatal(err)
				}
				wv, wa, name := ref.FwdVideo, ref.FwdAudio, "forward"
				if isolate {
					wv, wa, name = ref.FwdVideoIso, ref.FwdAudioIso, "isolated forward"
				}
				check(t, name+" video", vo, wv, 1e-5)
				check(t, name+" audio", ao, wa, 1e-5)
			}
			// VAE decode of the noise.
			nd, _ := tensor.New(ref.Noise, []int{1, 8, F, h, w}, dev)
			dec, err := p.VAE.Decode(nd)
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(dec.Shape().Dims(), ref.VAEDecodeShape) {
				t.Fatalf("decode %v, want %v", dec.Shape(), ref.VAEDecodeShape)
			}
			check(t, "vae decode", dec, ref.VAEDecode, 1e-4)
			// The pipeline.
			lat, _ := tensor.New(ref.Noise, []int{1, 8, F, h, w}, dev)
			alat, _ := tensor.New(ref.AudioNoise, []int{1, 4, ref.AudioFrames, 4}, dev)
			res, err := p.Generate(LTX2Options{PromptIDs: ref.IDs, NegativeIDs: ref.Neg, Width: ref.Width,
				Height: ref.Height, Frames: ref.Frames, FPS: ref.FPS, Steps: ref.Steps, MaxSequenceLength: ref.L,
				Latents: lat, AudioLatents: alat, DecodeAudio: true})
			if err != nil {
				t.Fatal(err)
			}
			t.Logf("sigmas %v", res.Sigmas)
			check(t, "latents", res.Latents, ref.Latents, 1e-4)
			if !slices.Equal(res.AudioLatents.Shape().Dims(), ref.AudioLatentsShape) {
				t.Fatalf("audio latents %v, want %v", res.AudioLatents.Shape(), ref.AudioLatentsShape)
			}
			check(t, "audio latents", res.AudioLatents, ref.AudioLatents, 1e-4)
			if !slices.Equal(res.Video.Shape().Dims(), ref.VideoShape) {
				t.Fatalf("video %v, want %v", res.Video.Shape(), ref.VideoShape)
			}
			check(t, "video", res.Video, ref.Video, 1e-4)
			if !slices.Equal(res.Audio.Shape().Dims(), ref.WavShape) {
				t.Fatalf("waveform %v, want %v", res.Audio.Shape(), ref.WavShape)
			}
			check(t, "waveform", res.Audio, ref.Wav, 1e-4)
			// Image-to-video (LTX2ImageToVideoPipeline, image_crf=0).
			fimg, err := os.Open("testdata/ltx2-tiny-image.png")
			if err != nil {
				t.Fatal(err)
			}
			img, _, err := image.Decode(fimg)
			fimg.Close()
			if err != nil {
				t.Fatal(err)
			}
			il, err := p.imageLatent(img, ref.Width, ref.Height, 0)
			if err != nil {
				t.Fatal(err)
			}
			ilt, _ := tensor.New(il, []int{len(il)}, device.CPU())
			// diffusers' latent is (1, C, 1, h, w); Light's is packed (h·w, C).
			want := make([]float32, len(il))
			C := 8
			for c := range C {
				for i := range h * w {
					want[i*C+c] = ref.ImageLatent[c*h*w+i]
				}
			}
			check(t, "image latent", ilt, want, 1e-4)
			lat, _ = tensor.New(ref.Noise, []int{1, 8, F, h, w}, dev)
			alat, _ = tensor.New(ref.AudioNoise, []int{1, 4, ref.AudioFrames, 4}, dev)
			ir, err := p.Generate(LTX2Options{PromptIDs: ref.IDs, NegativeIDs: ref.Neg, Width: ref.Width,
				Height: ref.Height, Frames: ref.Frames, FPS: ref.FPS, Steps: ref.Steps, MaxSequenceLength: ref.L,
				Latents: lat, AudioLatents: alat, DecodeAudio: true, Image: img})
			if err != nil {
				t.Fatal(err)
			}
			check(t, "i2v latents", ir.Latents, ref.I2VLatents, 1e-4)
			check(t, "i2v audio latents", ir.AudioLatents, ref.I2VAudioLatents, 1e-4)
			check(t, "i2v video", ir.Video, ref.I2VVideo, 1e-4)
			check(t, "i2v waveform", ir.Audio, ref.I2VWav, 1e-4)
		})
	}
}

// The tiny pipeline with its DiT blocks streamed (one resident, one slot)
// matches the resident run; a weight-only FP8 copy of the transformer
// (block weights F8E4M3 with per-tensor scales, as
// scripts/verify/make_ltx2_fp8_real.py writes) kept at 8 bits matches the
// same copy widened at load, and stays near the BF16 / F32 reference.
func TestLTX2TinyStreamedAndFP8(t *testing.T) {
	testfix.Need(t)
	raw, err := os.ReadFile(testfix.Path("testdata/ltx2-tiny-pipe.json"))
	if err != nil {
		t.Fatal(err)
	}
	var ref ltx2Ref
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	dev := device.CPU()
	F, h, w := (ref.Frames-1)/4+1, ref.Height/8, ref.Width/8
	gen := func(o LTX2LoadOptions) *LTX2Result {
		t.Helper()
		p, err := LoadLTX2(testfix.Path("testdata/ltx2-tiny-pipe"), dev, o)
		if err != nil {
			t.Fatal(err)
		}
		lat, _ := tensor.New(ref.Noise, []int{1, 8, F, h, w}, dev)
		alat, _ := tensor.New(ref.AudioNoise, []int{1, 4, ref.AudioFrames, 4}, dev)
		res, err := p.Generate(LTX2Options{PromptIDs: ref.IDs, NegativeIDs: ref.Neg, Width: ref.Width,
			Height: ref.Height, Frames: ref.Frames, FPS: ref.FPS, Steps: ref.Steps, MaxSequenceLength: ref.L,
			Latents: lat, AudioLatents: alat, SkipVideoDecode: true})
		if err != nil {
			t.Fatal(err)
		}
		return res
	}
	res := gen(LTX2LoadOptions{StreamBlocks: true, ResidentBlocks: 1, StreamSlots: 1})
	if md := ltx2MaxDiff(t, res.Latents, ref.Latents); md > 1e-4 {
		t.Errorf("streamed latents differ by %.3g", md)
	} else {
		t.Logf("streamed: latents max diff %.3g", md)
	}
	// FP8 copy of the transformer.
	dir := testtmp.Dir(t)
	src, _, err := safetensors.LoadFiles([]string{testfix.Path("testdata/ltx2-tiny-pipe/transformer/diffusion_pytorch_model.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	out := map[string]*tensor.Tensor{}
	for k, v := range src {
		if strings.HasPrefix(k, "transformer_blocks.") && strings.HasSuffix(k, ".weight") && v.Rank() == 2 {
			f, err := host(v)
			if err != nil {
				t.Fatal(err)
			}
			amax := float32(1e-12)
			for _, x := range f {
				amax = max(amax, float32(math.Abs(float64(x))))
			}
			s := amax / 448
			for i := range f {
				f[i] /= s
			}
			q, _ := tensor.New(f, v.Shape().Dims(), device.CPU())
			if q, err = ops.Cast(q, dtype.F8E4M3); err != nil {
				t.Fatal(err)
			}
			out[k] = q
			out[strings.TrimSuffix(k, ".weight")+".weight_scale"], _ = tensor.New([]float32{s}, []int{1}, device.CPU())
			continue
		}
		c, err := v.Contiguous()
		if err != nil {
			t.Fatal(err)
		}
		out[k] = c
	}
	fh, err := os.Create(filepath.Join(dir, "diffusion_pytorch_model.safetensors"))
	if err != nil {
		t.Fatal(err)
	}
	if err := safetensors.Write(fh, out, nil); err != nil {
		t.Fatal(err)
	}
	fh.Close()
	cfg, _ := os.ReadFile(testfix.Path("testdata/ltx2-tiny-pipe/transformer/config.json"))
	os.WriteFile(filepath.Join(dir, "config.json"), cfg, 0o644)
	kept := gen(LTX2LoadOptions{Transformer: dir, KeepFP8: true})
	widened := gen(LTX2LoadOptions{Transformer: dir})
	g, _ := host(widened.Latents)
	if md := ltx2MaxDiff(t, kept.Latents, g); md > 1e-4 {
		t.Errorf("FP8 kept vs widened: latents differ by %.3g", md)
	} else {
		t.Logf("FP8 kept vs widened: latents max diff %.3g", md)
	}
	md := ltx2MaxDiff(t, kept.Latents, ref.Latents)
	t.Logf("FP8 vs F32 reference: latents max diff %.3g", md)
	if md > 0.5 {
		t.Errorf("FP8 latents far from the reference (%.3g)", md)
	}
}
