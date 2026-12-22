package diffusion

import (
	"encoding/json"
	"github.com/sushvibez/light/internal/testfix"
	"os"
	"slices"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/tensor"
)

type ltx23Ref struct {
	IDs, Neg                        []int64
	L, Steps, Frames, Height, Width int
	FPS                             float64
	AudioFrames                     int       `json:"audio_frames"`
	Noise                           []float32 `json:"noise"`
	AudioNoise                      []float32 `json:"audio_noise"`
	ConnVideo                       ltx2Arr   `json:"conn_video"`
	ConnAudio                       ltx2Arr   `json:"conn_audio"`
	FwdVideo                        ltx2Arr   `json:"fwd_video"`
	FwdAudio                        ltx2Arr   `json:"fwd_audio"`
	FwdVideoIso                     ltx2Arr   `json:"fwd_video_iso"`
	FwdAudioIso                     ltx2Arr   `json:"fwd_audio_iso"`
	FwdVideoSTG                     ltx2Arr   `json:"fwd_video_stg"`
	FwdAudioSTG                     ltx2Arr   `json:"fwd_audio_stg"`
	Fwd25Video                      ltx2Arr   `json:"fwd25_video"`
	Fwd25Audio                      ltx2Arr   `json:"fwd25_audio"`
	Fwd25VideoSTG                   ltx2Arr   `json:"fwd25_video_stg"`
	Fwd25AudioSTG                   ltx2Arr   `json:"fwd25_audio_stg"`
	VAEDecode                       ltx2Arr   `json:"vae_decode"`
	VocIn                           ltx2Arr   `json:"voc_in"`
	VocOut                          ltx2Arr   `json:"voc_out"`
	Latents                         ltx2Arr   `json:"latents"`
	AudioLatents                    ltx2Arr   `json:"audio_latents"`
	Video                           ltx2Arr   `json:"video"`
	Wav                             ltx2Arr   `json:"wav"`
}

// A tiny LTX-2.3 pipeline (scripts/verify/ref_ltx2_23.py: per-modality
// connectors with gated attention, a DiT with gated attention, prompt
// cross-attention modulation and perturbed attention, 2.3's VAE decoder
// layout, the BWE vocoder) against diffusers: the connectors, one DiT
// forward (plain, modality-isolated, STG at block 1), the LTX-2.5
// transformer options (no FF biases, static prompt tables) plain and with
// STG, a VAE decode, the vocoder, then 3 steps of text-to-video + audio
// with CFG 3 / 7, STG 1 / 1, modality guidance 3 and rescale 0.7, on the
// CPU and WebGPU.
func TestLTX23PipelineTinyMatchesDiffusers(t *testing.T) {
	testfix.Need(t)
	raw, err := os.ReadFile(testfix.Path("testdata/ltx2.3-tiny.json"))
	if err != nil {
		t.Fatal(err)
	}
	var ref ltx23Ref
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	check := func(t *testing.T, name string, got *tensor.Tensor, want ltx2Arr, tol float64) {
		t.Helper()
		n := 1
		for _, d := range want.Shape {
			n *= d
		}
		if got.Shape().NumElements() != n {
			t.Fatalf("%s: shape %v, want %v", name, got.Shape(), want.Shape)
		}
		if md := ltx2MaxDiff(t, got, want.Data); md > tol {
			t.Errorf("%s differs by %.3g", name, md)
		} else {
			t.Logf("%s: max diff %.3g over %d values", name, md, len(want.Data))
		}
	}
	half := func(a ltx2Arr) ltx2Arr { // the conditional half of [neg, pos]
		return ltx2Arr{Shape: append([]int{1}, a.Shape[1:]...), Data: a.Data[len(a.Data)/2:]}
	}
	for _, dev := range ltx2Devices(t) {
		t.Run(dev.String(), func(t *testing.T) {
			p, err := LoadLTX2(testfix.Path("testdata/ltx2.3-tiny-pipe"), dev, LTX2LoadOptions{})
			if err != nil {
				t.Fatal(err)
			}
			cv, ca, err := p.EncodeIDs(ref.IDs, ref.L)
			if err != nil {
				t.Fatal(err)
			}
			check(t, "connector video", cv, half(ref.ConnVideo), 1e-5)
			check(t, "connector audio", ca, half(ref.ConnAudio), 1e-5)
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
			fwd := func(tr *models.LTX2Transformer, name string, isolate bool, stg []int, wv, wa ltx2Arr) {
				t.Helper()
				vo, ao, err := tr.Forward(models.LTX2Inputs{Video: vt, Audio: at, Text: cv, AText: ca,
					Timesteps: []float32{800}, F: F, H: h, W: w, FPS: ref.FPS, Isolate: isolate, STGBlocks: stg})
				if err != nil {
					t.Fatal(err)
				}
				check(t, name+" video", vo, wv, 1e-5)
				check(t, name+" audio", ao, wa, 1e-5)
			}
			fwd(p.Transformer, "forward", false, nil, ref.FwdVideo, ref.FwdAudio)
			fwd(p.Transformer, "isolated forward", true, nil, ref.FwdVideoIso, ref.FwdAudioIso)
			fwd(p.Transformer, "STG forward", false, []int{1}, ref.FwdVideoSTG, ref.FwdAudioSTG)
			tr25, err := models.LoadLTX2Transformer("testdata/ltx2.5-tiny-transformer", dev)
			if err != nil {
				t.Fatal(err)
			}
			fwd(tr25, "2.5 forward", false, nil, ref.Fwd25Video, ref.Fwd25Audio)
			fwd(tr25, "2.5 STG forward", false, []int{0}, ref.Fwd25VideoSTG, ref.Fwd25AudioSTG)
			nd, _ := tensor.New(ref.Noise, []int{1, 8, F, h, w}, dev)
			dec, err := p.VAE.Decode(nd)
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(dec.Shape().Dims(), ref.VAEDecode.Shape) {
				t.Fatalf("decode %v, want %v", dec.Shape(), ref.VAEDecode.Shape)
			}
			check(t, "vae decode", dec, ref.VAEDecode, 1e-4)
			wav, err := p.Vocoder.Forward(ref.VocIn.tensor(t, p.audioDev)) // on the CPU under WebGPU
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(wav.Shape().Dims(), ref.VocOut.Shape) {
				t.Fatalf("vocoder %v, want %v", wav.Shape(), ref.VocOut.Shape)
			}
			check(t, "vocoder (BWE)", wav, ref.VocOut, 1e-4)
			// The pipeline.
			lat, _ := tensor.New(ref.Noise, []int{1, 8, F, h, w}, dev)
			alat, _ := tensor.New(ref.AudioNoise, []int{1, 4, ref.AudioFrames, 4}, dev)
			res, err := p.Generate(LTX2Options{PromptIDs: ref.IDs, NegativeIDs: ref.Neg, Width: ref.Width,
				Height: ref.Height, Frames: ref.Frames, FPS: ref.FPS, Steps: ref.Steps, MaxSequenceLength: ref.L,
				Latents: lat, AudioLatents: alat, DecodeAudio: true,
				Guidance: 3, AudioGuidance: 7, STG: 1, AudioSTG: 1, STGBlocks: []int{1},
				Modality: 3, AudioModality: 3, Rescale: 0.7, AudioRescale: 0.7})
			if err != nil {
				t.Fatal(err)
			}
			t.Logf("sigmas %v", res.Sigmas)
			check(t, "latents", res.Latents, ref.Latents, 1e-4)
			check(t, "audio latents", res.AudioLatents, ref.AudioLatents, 1e-4)
			if !slices.Equal(res.Video.Shape().Dims(), ref.Video.Shape) {
				t.Fatalf("video %v, want %v", res.Video.Shape(), ref.Video.Shape)
			}
			check(t, "video", res.Video, ref.Video, 1e-4)
			if !slices.Equal(res.Audio.Shape().Dims(), ref.Wav.Shape) {
				t.Fatalf("waveform %v, want %v", res.Audio.Shape(), ref.Wav.Shape)
			}
			check(t, "waveform", res.Audio, ref.Wav, 1e-4)
		})
	}
}

// The tiny LTX-2.3 pipeline through the distilled recipe the real check
// (TestLTX23RealMatchesDiffusers) runs: all 8 LTX2DistilledSigmas unshifted
// (four steps of 0.00625, then 0.0656, 0.184, 0.303 and 0.422), no
// guidance, against diffusers given the same sigmas=
// (scripts/verify/ref_ltx2_23_distilled.py): the schedule and timesteps,
// the video and audio latents after every step and the final ones.
func TestLTX23DistilledTinyMatchesDiffusers(t *testing.T) {
	testfix.Need(t)
	raw, err := os.ReadFile("testdata/ltx2.3-tiny-distilled.json")
	if err != nil {
		t.Fatal(err)
	}
	var ref struct {
		IDs               []int64
		L, Frames, Height int
		Width             int
		FPS               float64
		AudioFrames       int         `json:"audio_frames"`
		Sigmas            []float32   `json:"sigmas"`
		Timesteps         []float32   `json:"timesteps"`
		Noise             []float32   `json:"noise"`
		AudioNoise        []float32   `json:"audio_noise"`
		Steps             [][]float32 `json:"steps"`
		AudioSteps        [][]float32 `json:"audio_steps"`
		Latents           ltx2Arr     `json:"latents"`
		AudioLatents      ltx2Arr     `json:"audio_latents"`
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	if len(ref.Sigmas) != len(LTX2DistilledSigmas)+1 || len(ref.Steps) != len(LTX2DistilledSigmas) {
		t.Fatalf("reference sigmas %v, %d steps", ref.Sigmas, len(ref.Steps))
	}
	for i, s := range LTX2DistilledSigmas {
		if ref.Sigmas[i] != s || ref.Timesteps[i] != s*1000 {
			t.Errorf("step %d: sigma %v timestep %v, diffusers %v %v", i, s, s*1000, ref.Sigmas[i], ref.Timesteps[i])
		}
	}
	maxDiff := func(g *tensor.Tensor, w []float32) float64 {
		h, err := hostF32(g)
		if err != nil {
			t.Fatal(err)
		}
		if len(h) != len(w) {
			t.Fatalf("%d values, want %d", len(h), len(w))
		}
		md := 0.0
		for i := range h {
			md = max(md, float64(abs32(h[i]-w[i])))
		}
		return md
	}
	for _, dev := range ltx2Devices(t) {
		t.Run(dev.String(), func(t *testing.T) {
			p, err := LoadLTX2(testfix.Path("testdata/ltx2.3-tiny-pipe"), dev, LTX2LoadOptions{})
			if err != nil {
				t.Fatal(err)
			}
			F, h, w := (ref.Frames-1)/4+1, ref.Height/8, ref.Width/8
			lat, _ := tensor.New(ref.Noise, []int{1, 8, F, h, w}, dev)
			alat, _ := tensor.New(ref.AudioNoise, []int{1, 4, ref.AudioFrames, 4}, dev)
			worst := 0.0
			res, err := p.Generate(LTX2Options{PromptIDs: ref.IDs, Width: ref.Width, Height: ref.Height,
				Frames: ref.Frames, FPS: ref.FPS, Sigmas: LTX2DistilledSigmas, NoShift: true, Guidance: 1, Modality: 1,
				MaxSequenceLength: ref.L, Latents: lat, AudioLatents: alat, SkipVideoDecode: true,
				OnStep: func(i int, v, a *tensor.Tensor) {
					dv, da := maxDiff(v, ref.Steps[i]), maxDiff(a, ref.AudioSteps[i])
					t.Logf("step %d (sigma %g -> %g): video max diff %.3g, audio %.3g", i+1, ref.Sigmas[i], ref.Sigmas[i+1], dv, da)
					worst = max(worst, dv, da)
				}})
			if err != nil {
				t.Fatal(err)
			}
			if worst > 1e-4 {
				t.Errorf("per-step latents differ by up to %.3g", worst)
			}
			if !slices.Equal(res.Sigmas, ref.Sigmas) {
				t.Errorf("sigmas %v, diffusers %v", res.Sigmas, ref.Sigmas)
			}
			if md := maxDiff(res.Latents, ref.Latents.Data); md > 1e-4 {
				t.Errorf("final latents differ by %.3g", md)
			}
			if md := maxDiff(res.AudioLatents, ref.AudioLatents.Data); md > 1e-4 {
				t.Errorf("final audio latents differ by %.3g", md)
			}
		})
	}
}
