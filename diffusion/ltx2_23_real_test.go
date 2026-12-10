package diffusion

import (
	"fmt"
	"path/filepath"
	"testing"

	"light/device"
	"light/tensor"
)

// TestLTX23RealMatchesDiffusers replays scripts/verify/ref_ltx2_23_real.py
// (diffusers' LTX2Pipeline on diffusers/LTX-2.3-Distilled-Diffusers, BF16
// on CUDA, the distilled 8-step recipe without guidance) with Light on
// CUDA at BF16 from the reference's noise: the prompt's token ids (equal),
// the connectors' video and audio text states, the packed video and audio
// latents after every step, the video and (reported only) the waveform,
// time per step and peak memory (image_real_check_test.go). Writes
// light.json, light.png (the first frame) and light.mp4 (+ .wav).
//
// Bars (relative RMS, BF16 on both sides, as the image checks): text
// states 2e-2, the first step 3e-2, the last step and the video 8e-2, the
// audio latents the same as the video's; LIGHT_PORT_TOL_SCALE scales them.
// With LIGHT_REAL_VRAM_GB the transformer (38 GB at BF16) streams every
// block and Gemma 3 12B runs on the CPU.
//
//	LIGHT_LTX2_23_REF=<out>/ltx2_23 [LIGHT_LTX2_23_PIPE=<folder or repo>] \
//	  go test ./diffusion -run TestLTX23RealMatchesDiffusers -v -timeout 120m
func TestLTX23RealMatchesDiffusers(t *testing.T) {
	ltx23Real(t, newImageReal(t, "ltx2_23", "LIGHT_LTX2_23_REF", "LIGHT_LTX2_23_PIPE"), "one")
}

// TestLTX23TwoStageRealMatchesDiffusers is the spatial two-stage recipe
// (scripts/verify/ref_ltx2_23_up_real.py: the distilled pass at half the
// size, Lightricks' ltx-2.3-spatial-upscaler-x2 converted to diffusers, 3
// refinement steps at full size from re-noised latents) through
// GenerateTwoStage with the reference's noise for both stages; steps of
// both stages are numbered on (8, then 3). Bars as
// TestLTX23RealMatchesDiffusers.
//
//	LIGHT_LTX2_23_UP_REF=<out>/ltx2_23_up go test ./diffusion -run TestLTX23TwoStageRealMatchesDiffusers -v -timeout 120m
func TestLTX23TwoStageRealMatchesDiffusers(t *testing.T) {
	ltx23Real(t, newImageReal(t, "ltx2_23_up", "LIGHT_LTX2_23_UP_REF", "LIGHT_LTX2_23_PIPE"), "spatial")
}

// TestLTX23TemporalTwoStageRealMatchesDiffusers is the temporal recipe
// (scripts/verify/ref_ltx2_23_tup_real.py: the distilled pass at half the
// frames and frame rate, the temporal upscaler x2 converted to diffusers,
// the refinement at the full rate). Bars as TestLTX23RealMatchesDiffusers.
//
//	LIGHT_LTX2_23_TUP_REF=<out>/ltx2_23_tup go test ./diffusion -run TestLTX23TemporalTwoStageRealMatchesDiffusers -v -timeout 120m
func TestLTX23TemporalTwoStageRealMatchesDiffusers(t *testing.T) {
	ltx23Real(t, newImageReal(t, "ltx2_23_tup", "LIGHT_LTX2_23_TUP_REF", "LIGHT_LTX2_23_PIPE"), "temporal")
}

func ltx23Real(t *testing.T, r *imageReal, mode string) {
	if got := r.RawString("mode"); got != mode {
		t.Fatalf("%s is a %q reference, not %q", r.dir, got, mode)
	}
	lo := LTX2LoadOptions{Storage16: true, Sequential: true}
	if r.lowMem {
		lo.StreamBlocks, lo.EncoderDevice = true, device.CPU()
	}
	if up := r.RawString("upsampler"); up != "" {
		if mode == "temporal" {
			lo.TemporalUpsampler = filepath.Join(r.dir, up)
		} else {
			lo.Upsampler = filepath.Join(r.dir, up)
		}
	}
	p, err := LoadLTX2(r.repo, r.dev, lo)
	if err != nil {
		t.Fatal(err)
	}
	r.Loaded()
	L := r.RawInt("max_seq", 1024)
	ids, err := p.tokenize(r.meta.Prompt, L)
	if err != nil {
		t.Fatal(err)
	}
	r.CompareIDs(ids)

	audio := map[int][]float32{}
	offset := 0
	stage1 := r.RawInt("stage1_steps", len(LTX2DistilledSigmas))
	o := LTX2Options{PromptIDs: ids, Width: r.meta.Width, Height: r.meta.Height, Frames: r.RawInt("frames", 49),
		FPS: r.RawFloat("fps", 24), Sigmas: LTX2DistilledSigmas, NoShift: true, Guidance: 1, Modality: 1,
		MaxSequenceLength: L, Latents: r.Ref("noise"), AudioLatents: r.Ref("audio_noise"), DecodeAudio: true,
		OnStep: func(i int, v, a *tensor.Tensor) {
			r.Step(offset+i, v)
			if h, err := hostF32(a); err == nil {
				audio[offset+i] = h
			}
		}}
	var res *LTX2Result
	if mode == "one" {
		res, err = p.Generate(o)
	} else {
		res, err = p.GenerateTwoStage(o, LTX2TwoStage{Temporal: mode == "temporal", Noise: r.Ref("noise2"),
			AudioNoise: r.Ref("audio_noise2"), OnStage: func(s int) {
				if s == 2 {
					offset = stage1
				}
			}})
	}
	if err != nil {
		t.Fatal(err)
	}
	r.Generated()
	if p.prompt.video != nil {
		r.Compare("connector video states", p.prompt.video, "conn_video", portTol(realTolEmbeds))
		r.Compare("connector audio states", p.prompt.audio, "conn_audio", portTol(realTolEmbeds))
	} else {
		t.Log("the connector states were released: not compared")
	}
	r.CompareStepsTol(portTol(realTolStep1), portTol(realTolLatents))
	n := len(r.marks)
	for i := range n {
		a, ok := audio[i]
		if !ok {
			continue
		}
		tol := 0.0
		switch i {
		case 0:
			tol = realTolStep1
		case n - 1:
			tol = realTolLatents
		}
		r.CompareF32(fmt.Sprintf("audio latents after step %d", i+1), a, nil, fmt.Sprintf("audio_step%d", i), portTol(tol))
	}
	r.Compare("video", res.Video, "video", portTol(realTolImage))
	if res.Audio != nil {
		r.Compare("waveform", res.Audio, "wav", 0)
	}
	if _, err := SaveLTX2(filepath.Join(r.dir, "light"+r.suffix+".mp4"), res, o.FPS); err != nil {
		t.Log(err)
	}
	first, err := res.Video.Narrow(2, 0, 1)
	if err == nil {
		first, err = first.Contiguous()
	}
	if err == nil {
		first, err = first.Reshape(1, 3, res.Video.Dim(3), res.Video.Dim(4))
	}
	if err != nil {
		t.Fatal(err)
	}
	r.Finish(first)
}
