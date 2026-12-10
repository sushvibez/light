package diffusion

import (
	"fmt"
	"math"
	"path/filepath"
	"testing"

	"light/device"
	"light/tensor"
)

// TestLTX25RealMatchesDiffusers replays scripts/verify/ref_ltx25_real.py
// (diffusers' LTX2Pipeline on Lightricks/LTX-2.5-Diffusers, BF16 on CUDA:
// the distilled transformer's 8 sigmas without guidance, the duration
// head's length, the diffusion decoder)
// with Light at BF16 from the reference's noise: the Gemma 4 token ids
// (equal), the duration head's frame count (equal), the connectors' text
// states, the packed latents after every step, the diffusion decoder's
// video from the reference's decoder noise and (reported only) the
// waveform. Bars as TestLTX23RealMatchesDiffusers; LIGHT_PORT_TOL_SCALE
// scales them. With LIGHT_REAL_VRAM_GB the transformer streams its blocks
// and the text encoder runs on the CPU. The neighbourhood attention has no
// CUDA kernel yet: the decoder's attention runs on the CPU.
//
//	LIGHT_LTX25_REF=<out>/ltx25 [LIGHT_LTX25_PIPE=<folder or repo>] \
//	  go test ./diffusion -run TestLTX25RealMatchesDiffusers -v -timeout 180m
func TestLTX25RealMatchesDiffusers(t *testing.T) {
	r := newImageReal(t, "ltx25", "LIGHT_LTX25_REF", "LIGHT_LTX25_PIPE")
	lo := LTX2LoadOptions{Storage16: true, Sequential: true}
	if r.lowMem {
		lo.StreamBlocks, lo.EncoderDevice = true, device.CPU()
	}
	p, err := LoadLTX2(r.repo, r.dev, lo)
	if err != nil {
		t.Fatal(err)
	}
	if p.DurationHead == nil || p.DiffusionDecoder == nil {
		t.Fatalf("%s: duration head %v, diffusion decoder %v", r.repo, p.DurationHead != nil, p.DiffusionDecoder != nil)
	}
	r.Loaded()
	L := r.RawInt("max_seq", 1024)
	ids, err := p.tokenize(r.meta.Prompt, L)
	if err != nil {
		t.Fatal(err)
	}
	r.CompareIDs(ids)

	audio := map[int][]float32{}
	o := LTX2Options{PromptIDs: ids, Width: r.meta.Width, Height: r.meta.Height, FPS: r.RawFloat("fps", 24),
		MotionSpeed: r.RawFloat("motion_speed", 1), MinSeconds: r.RawFloat("min_seconds", 1),
		MaxSeconds: r.RawFloat("max_seconds", 2), Sigmas: LTX2DistilledSigmas, NoShift: true, Guidance: 1,
		Modality: 1, MaxSequenceLength: L,
		Latents: r.Ref("noise"), AudioLatents: r.Ref("audio_noise"), DecodeAudio: true, SkipVideoDecode: true,
		OnStep: func(i int, v, a *tensor.Tensor) {
			r.Step(i, v)
			if h, err := hostF32(a); err == nil {
				audio[i] = h
			}
		}}
	res, err := p.Generate(o)
	if err != nil {
		t.Fatal(err)
	}
	if want := r.RawInt("frames", 0); res.Frames != want {
		t.Errorf("duration head: %d frames (%.3f s), diffusers %d (%.3f s)", res.Frames, res.Seconds, want,
			r.RawFloat("seconds", math.NaN()))
	}
	if res.Video, err = p.DiffusionDecoder.Decode(res.Latents, r.Ref("decoder_noise"), 0, 0); err == nil {
		res.Video, err = toUnitRange(res.Video)
	}
	if err != nil {
		t.Fatal(err)
	}
	r.Generated()
	if p.prompt.video != nil {
		r.Compare("connector video states", p.prompt.video, "conn_video", portTol(realTolEmbeds))
		r.Compare("connector audio states", p.prompt.audio, "conn_audio", portTol(realTolEmbeds))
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
	r.Compare("latents", res.Latents, "latents", portTol(realTolLatents))
	r.Compare("video (diffusion decoder)", res.Video, "video", portTol(realTolImage))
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
