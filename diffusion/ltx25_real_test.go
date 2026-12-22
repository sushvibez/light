package diffusion

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/tensor"
)

// TestLTX25RealMatchesDiffusers replays scripts/verify/ref_ltx25_real.py
// (diffusers' LTX2Pipeline on Lightricks/LTX-2.5-Diffusers, BF16 on CUDA:
// the distilled transformer's 8 sigmas without guidance, the duration
// head's length, the diffusion decoder) with Light at BF16 from the
// reference's noise: the Gemma 4 token ids (equal), the duration head's
// frame count (equal), the connectors' text states, the packed video and
// audio latents after every step, the final latents, the diffusion
// decoder's video from the reference's decoder noise and (reported only)
// the waveform.
//
// The checks are TestLTX23RealMatchesDiffusers' (ltx23ActEnv,
// ltx23FreeRun, ltx23Teacher): without the reference's LTX_REF_DIAG=1 pass
// the bars hold against its BF16 run; with it (ref_diag.safetensors) the
// yardstick is diffusers with F32 activations, and LIGHT_LTX2_F32_ACT
// picks Light's arithmetic as there. Then the teacher pass (on the whole
// card, unless LIGHT_REAL_TEACHER=0): every step again from the
// reference's latents before it, which tells one step's error (a bug)
// from the free run's growth (BF16 drift carried by the steps).
// LIGHT_PORT_TOL_SCALE scales the bars. With LIGHT_REAL_VRAM_GB the
// transformer streams its blocks and the text encoder runs on the CPU.
//
//	LIGHT_LTX25_REF=<out>/ltx25 [LIGHT_LTX25_PIPE=<folder or repo>] \
//	  go test ./diffusion -run TestLTX25RealMatchesDiffusers -v -timeout 180m
func TestLTX25RealMatchesDiffusers(t *testing.T) {
	r := newImageReal(t, "ltx25", "LIGHT_LTX25_REF", "LIGHT_LTX25_PIPE")
	act, freeRef := ltx23ActEnv(t, r, "one")
	lo := LTX2LoadOptions{Storage16: true, Sequential: true, F32Attention: act != "", ExactLinears: act == "exact"}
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
	// The reference's connector states for the free run (as
	// TestLTX23RealMatchesDiffusers: with LIGHT_LTX2_F32_ACT set, or
	// LIGHT_LTX2_FREE_TEXT=ref), and for the teacher pass.
	useRefText := func() error {
		cv, err1 := r.refAs("conn_video", p.prompt.video)
		ca, err2 := r.refAs("conn_audio", p.prompt.audio)
		if err1 != nil || err2 != nil {
			return fmt.Errorf("%v, %v", err1, err2)
		}
		p.prompt.video, p.prompt.audio = cv, ca
		return nil
	}
	if freeRef {
		if p.TextEncoder == nil {
			if err := p.loadEncoder(); err != nil {
				t.Fatal(err)
			}
		}
		v, a, err := p.EncodeIDs(ids, L)
		if err != nil {
			t.Fatal(err)
		}
		r.Compare("connector video states", v, "conn_video", portTol(realTolEmbeds))
		r.Compare("connector audio states", a, "conn_audio", portTol(realTolEmbeds))
		p.prompt = ltx2Prompt{video: v, audio: a, ids: ids, posKey: fmt.Sprint(ids, "|", L),
			key: fmt.Sprint(ids, "|", []int64(nil), "|", L), encodes: 1}
		if err := useRefText(); err != nil {
			t.Fatalf("free run on the reference's text states: %v", err)
		}
		t.Log("free run: on the reference's connector states (LIGHT_LTX2_FREE_TEXT=light for Light's)")
	}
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
	if !freeRef && p.prompt.video != nil {
		r.Compare("connector video states", p.prompt.video, "conn_video", portTol(realTolEmbeds))
		r.Compare("connector audio states", p.prompt.audio, "conn_audio", portTol(realTolEmbeds))
	}
	ltx23FreeRun(t, r, "one", act, res, audio)
	// The de-normalised final latents: enforced against the BF16 reference
	// only without the F32-activation yardstick (its free run keeps the
	// packed steps, whose last one these are).
	diag := r.Ref("f32_step0") != nil
	r.compareT("latents", res.Latents, "latents", "latents", portTol(realTolLatents), !diag)
	if _, err := SaveLTX2(filepath.Join(r.dir, "light"+r.suffix+".mp4"), res, o.FPS); err != nil {
		t.Log(err)
	}
	if r.lowMem || os.Getenv("LIGHT_REAL_TEACHER") == "0" {
		t.Log("teacher pass: off (LIGHT_REAL_TEACHER=0 or LIGHT_REAL_VRAM_GB)")
	} else {
		if p.prompt.video == nil {
			t.Log("teacher pass: the connector states were released, Light encodes again")
		} else if os.Getenv("LIGHT_LTX2_TEACHER_TEXT") != "light" {
			if err := useRefText(); err == nil {
				t.Log("teacher pass: on the reference's connector states (LIGHT_LTX2_TEACHER_TEXT=light for Light's)")
			} else {
				t.Logf("teacher pass: Light's connector states (%v)", err)
			}
		}
		// The duration head's pick, so the teacher's latents match the reference's.
		to := o
		to.Frames, to.MinSeconds, to.MaxSeconds = res.Frames, 0, 0
		ltx23Teacher(t, r, to, func(o LTX2Options) error { _, err := p.Generate(o); return err }, func() int { return 0 }, act == "exact")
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
