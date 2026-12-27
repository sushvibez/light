package models

import (
	"encoding/json"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// glm4vRefRun is one greedy run of scripts/verify/ref_glm4_voice_real.py.
type glm4vRefRun struct {
	Tokens  []int64   `json:"tokens"` // generated, the stop token last when it stopped
	Stop    *int64    `json:"stop"`
	TextIDs []int64   `json:"text_ids"`
	Speech  []int     `json:"speech"`
	Margins []float64 `json:"margins"`
	Text    string    `json:"text"`
	Seconds float64   `json:"seconds"`
}

// fed is what the run fed back: its tokens without the stop token.
func (r glm4vRefRun) fed() []int64 {
	if r.Stop != nil {
		return r.Tokens[:len(r.Tokens)-1]
	}
	return r.Tokens
}

// TestGLM4VoiceRealMatchesRelease replays scripts/verify/ref_glm4_voice_real.py
// (GLM-4-Voice's own code on zai-org/glm-4-voice-9b, -tokenizer and
// -decoder: the LM in BF16 as released and in F32, the tokenizer and the
// decoder in F32) on CUDA (else the CPU; LIGHT_GLM4_VOICE_CPU=1 forces it),
// the LM at BF16 (LIGHT_GLM4_VOICE_F32=1: F32), stage by stage on the
// reference's own inputs:
//
//   - tokenizer: the mel (relative RMS 1e-3) and the codes (equal, from the
//     reference mel and end to end);
//
//   - lm: one teacher-forced forward over the prompt and the tokens the
//     reference fed back: the prompt's last 8 rows and every step's logits.
//     At F32 against the release's F32 run (relative RMS 1e-3); at BF16
//     against an F32 forward on the release's BF16 tokens, at most 1.25
//     times the release's own BF16 error (also logged with the scores
//     rounded to BF16, LlamaConfig.F32Scores off). The argmax is equal
//     unless the F32 top-2 margin is under 0.02 (F32) or 0.5 (BF16), and
//     GenerateGLM4Voice's greedy reply equals the reference's or parts from
//     it only at such a near tie;
//
//   - decoder (F32; LIGHT_GLM4_VOICE_DECODER_CPU=1 runs it on the CPU): the
//     flow's mel from the reference's starting noise (1e-3), the F0 (1e-3),
//     the vocoder against the release's CPU vocoder with its draws (1e-3)
//     and, its sine phase summed as on CUDA, against the release's CUDA
//     vocoder (1e-3), every streamed chunk's flow call with its prompt
//     tokens and mel (1e-3), and web_demo.py's streamed decode end to end
//     with GLM4VoiceStream: each chunk's returned mel (1e-3) and speech
//     (1e-3 with the release's F0, 1e-2 with Light's own).
//
//     A run with HISTORY (a second turn) holds the earlier turn in its
//     prompt; one made with SKIP_DECODER=1 has no decoder stage (run
//     -run 'TestGLM4VoiceRealMatchesRelease/(tokenizer|lm)').
//
//     LIGHT_GLM4_VOICE_REF=<out> LIGHT_GLM4_VOICE_LM=<glm-4-voice-9b> LIGHT_GLM4_VOICE_TOKENIZER=<glm-4-voice-tokenizer> \
//     LIGHT_GLM4_VOICE_DECODER=<glm-4-voice-decoder> go test ./models -run TestGLM4VoiceRealMatchesRelease -v -timeout 60m
func TestGLM4VoiceRealMatchesRelease(t *testing.T) {
	dir := os.Getenv("LIGHT_GLM4_VOICE_REF")
	lmDir, tokDir, decDir := os.Getenv("LIGHT_GLM4_VOICE_LM"), os.Getenv("LIGHT_GLM4_VOICE_TOKENIZER"), os.Getenv("LIGHT_GLM4_VOICE_DECODER")
	if dir == "" || lmDir == "" || tokDir == "" || decDir == "" {
		t.Skip("set LIGHT_GLM4_VOICE_REF (scripts/verify/ref_glm4_voice_real.py's folder), LIGHT_GLM4_VOICE_LM, _TOKENIZER and _DECODER")
	}
	var meta struct {
		Prompt []int64     `json:"prompt"`
		BF16   glm4vRefRun `json:"bf16"`
		F32    glm4vRefRun `json:"f32"`
		Stream struct {
			Chunks []struct {
				Tokens       int  `json:"tokens"`
				PromptTokens int  `json:"prompt_tokens"`
				PromptFrames int  `json:"prompt_frames"`
				Finalize     bool `json:"finalize"`
			} `json:"chunks"`
		} `json:"stream"`
	}
	raw, err := os.ReadFile(filepath.Join(dir, "ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &meta); err != nil {
		t.Fatal(err)
	}
	ref, _, err := safetensors.LoadFiles([]string{filepath.Join(dir, "ref.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	dev := device.CPU()
	if device.CUDAAvailable() && os.Getenv("LIGHT_GLM4_VOICE_CPU") != "1" {
		if dev, err = device.CUDA(0); err != nil {
			t.Fatal(err)
		}
	}
	host := func(x *tensor.Tensor) []float32 {
		t.Helper()
		v, err := qwen25OmniHostF32(x)
		if err != nil {
			t.Fatal(err)
		}
		return v
	}
	f32 := func(name string) []float32 {
		t.Helper()
		x, ok := ref[name]
		if !ok {
			t.Fatalf("ref.safetensors has no %s", name)
		}
		return tensor.MustSlice[float32](x)
	}
	ints := func(name string) []int {
		t.Helper()
		x, ok := ref[name]
		if !ok {
			t.Fatalf("ref.safetensors has no %s", name)
		}
		var out []int
		for _, v := range tensor.MustSlice[int64](x) {
			out = append(out, int(v))
		}
		return out
	}
	check := func(t *testing.T, name string, got, want []float32, tol float64) float64 {
		t.Helper()
		if len(got) != len(want) {
			t.Errorf("%s: %d values, want %d", name, len(got), len(want))
			return -1
		}
		rel := breezeRelRMS(got, want)
		t.Logf("%s: relative RMS %.3g", name, rel)
		if !(rel <= tol) {
			t.Errorf("%s differs: relative RMS %.3g > %g", name, rel, tol)
		}
		return rel
	}

	t.Run("tokenizer", func(t *testing.T) {
		vq, err := LoadGLM4VoiceTokenizer(tokDir, dev)
		if err != nil {
			t.Fatal(err)
		}
		samples := f32("wav")
		segs, err := vq.SegmentMels(samples)
		if err != nil {
			t.Fatal(err)
		}
		// vq_mel: (segments, mels, frames), or (mels, frames) from runs of
		// one segment before the long-clip check.
		refMels := f32("vq_mel")
		S := 1
		segLens := []int{len(samples)}
		if ref["vq_mel"].Shape().Rank() == 3 {
			S = ref["vq_mel"].Dim(0)
			segLens = ints("vq_seg_samples")
		}
		if len(segs) != S {
			t.Fatalf("%d segments, want %d", len(segs), S)
		}
		frames := ref["vq_mel"].Dim(ref["vq_mel"].Shape().Rank() - 1)
		per := len(refMels) / S
		for i, sg := range segs {
			if sg.Frames != frames || sg.Samples != segLens[i] {
				t.Fatalf("segment %d: %d frames of %d samples, want %d of %d", i, sg.Frames, sg.Samples, frames, segLens[i])
			}
			check(t, "tokenizer mel, segment "+strconv.Itoa(i), sg.Mel, refMels[i*per:(i+1)*per], 1e-3)
		}
		t.Logf("%.1f s in %d segments", float64(len(samples))/16000, S)
		want := tensor.MustSlice[int64](ref["vq_codes"])
		margins := f32("vq_margin")
		codeCheck := func(what string, got []int64) {
			if len(got) != len(want) {
				t.Errorf("codes %s: %d, want %d", what, len(got), len(want))
				return
			}
			diff := 0
			for i := range got {
				if got[i] != want[i] {
					diff++
					t.Logf("codes %s: [%d] %d, want %d (VQ margin %.3g)", what, i, got[i], want[i], margins[i])
				}
			}
			t.Logf("codes %s: %d of %d equal", what, len(got)-diff, len(got))
			if diff > 0 {
				t.Errorf("codes %s: %d differ", what, diff)
			}
		}
		var codes []int64
		for i := range S {
			c, err := vq.TokenizeMel(refMels[i*per:(i+1)*per], frames, segLens[i])
			if err != nil {
				t.Fatal(err)
			}
			codes = append(codes, c...)
		}
		codeCheck("from the reference mel", codes)
		if codes, err = vq.Tokenize(samples); err != nil {
			t.Fatal(err)
		}
		codeCheck("end to end", codes)
		// The prompt holds these codes as <|audio_k|> between the audio marks.
		speech := make([]int, len(want))
		for i, c := range want {
			speech[i] = int(c)
		}
		span := GLM4VoiceSpeechPrompt(speech, GLM4VoiceAudio0, GLM4VoiceBeginAudio, GLM4VoiceEndAudio)
		b := -1 // this turn's span: the last one (a second turn holds the first's too)
		for i, id := range meta.Prompt {
			if id == GLM4VoiceBeginAudio {
				b = i
			}
		}
		if b < 0 || b+len(span) > len(meta.Prompt) || !slices.Equal(meta.Prompt[b:b+len(span)], span) {
			t.Errorf("the reference prompt does not hold the codes as GLM4VoiceSpeechPrompt builds them")
		}
	})

	t.Run("lm", func(t *testing.T) {
		f32Run := os.Getenv("LIGHT_GLM4_VOICE_F32") == "1"
		wdt, run, tf, tie := dtype.BF16, meta.BF16, "f32tf", 0.5
		if f32Run {
			wdt, run, tf, tie = dtype.F32, meta.F32, "f32", 0.02
			if len(meta.F32.Tokens) == 0 { // made with F32_GREEDY=0: the F32 forward on the BF16 run's tokens
				run, tf = meta.BF16, "f32tf"
			}
		}
		t0 := time.Now()
		m, err := LoadGLM4VoiceLM(lmDir, dev, wdt)
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("LM loaded in %.1f s on %v (%v)", time.Since(t0).Seconds(), dev, wdt)
		P := len(meta.Prompt)
		fed := run.fed()
		ids := append(slices.Clone(meta.Prompt), fed...)
		R := ref[tf+".prefill"].Dim(0)
		G := ref[tf+".steps"].Dim(0)
		if G != len(fed)+1 {
			t.Fatalf("%d step rows for %d fed tokens", G, len(fed))
		}
		pass := func(r, release float64) bool {
			if f32Run {
				return r <= 1e-3
			}
			return r <= 1.25*release
		}
		forward := func() ([]float32, int) {
			x, err := tensor.New(ids, []int{1, len(ids)}, dev)
			if err != nil {
				t.Fatal(err)
			}
			t1 := time.Now()
			out, err := m.ForwardWithCache(x, NewKVCache(m.NumLayers()))
			if err != nil {
				t.Fatal(err)
			}
			v := host(out)
			t.Logf("teacher-forced forward of %d positions in %.1f s (F32 scores %v)", len(ids), time.Since(t1).Seconds(), m.Cfg.F32Scores)
			return v, len(v) / len(ids)
		}
		lv, V := forward()
		pre := f32(tf + ".prefill")
		r := breezeRelRMS(lv[(P-R)*V:P*V], pre)
		rr := 0.0
		line := "prefill logits (last " + strconv.Itoa(R) + " rows): relative RMS " + strconv.FormatFloat(r, 'g', 3, 64)
		if !f32Run {
			rr = breezeRelRMS(f32("bf16.prefill"), pre)
			line += ", the release's BF16 " + strconv.FormatFloat(rr, 'g', 3, 64)
		}
		t.Log(line)
		if !pass(r, rr) {
			t.Errorf("prefill logits differ: relative RMS %.3g (the release's BF16 %.3g)", r, rr)
		}
		want := f32(tf + ".steps")
		stepRel := func(lv []float32) (rel, relRelease []float64, agree int) {
			for i := range G {
				g := lv[(P-1+i)*V : (P+i)*V]
				w := want[i*V : (i+1)*V]
				rel = append(rel, breezeRelRMS(g, w))
				if !f32Run {
					relRelease = append(relRelease, breezeRelRMS(f32("bf16.steps")[i*V:(i+1)*V], w))
				}
				ga, wa := argmax(g), argmax(w)
				if ga == wa {
					agree++
				} else if mg := kimiTop2Margin(w); mg > tie {
					t.Errorf("step %d: argmax %d, want %d (margin %.3g)", i, ga, wa, mg)
				} else {
					t.Logf("step %d: argmax %d, want %d at a near tie (margin %.3g)", i, ga, wa, mg)
				}
			}
			return rel, relRelease, agree
		}
		rel, relRelease, agree := stepRel(lv)
		mean, worst := kimiMeanMax(rel)
		rm, rw := kimiMeanMax(relRelease)
		line = strconv.Itoa(G) + " steps' logits: relative RMS mean " + strconv.FormatFloat(mean, 'g', 3, 64) +
			", worst " + strconv.FormatFloat(worst, 'g', 3, 64)
		if !f32Run {
			line += " (the release's BF16: mean " + strconv.FormatFloat(rm, 'g', 3, 64) + ", worst " + strconv.FormatFloat(rw, 'g', 3, 64) + ")"
		}
		t.Logf("%s; argmax equal at %d of %d", line, agree, G)
		if !pass(mean, rm) || !pass(worst, rw) {
			t.Errorf("step logits differ: relative RMS mean %.3g, worst %.3g (the release's BF16 %.3g, %.3g)", mean, worst, rm, rw)
		}
		if !f32Run {
			// For the record: the same forward with the scores rounded to BF16.
			m.Cfg.F32Scores = false
			lv2, _ := forward()
			rel2, _, _ := stepRel(lv2)
			m2, w2 := kimiMeanMax(rel2)
			t.Logf("with BF16 scores: prefill %.3g, steps mean %.3g, worst %.3g", breezeRelRMS(lv2[(P-R)*V:P*V], pre), m2, w2)
			m.Cfg.F32Scores = true
		}
		lv = nil
		runtime.GC()

		// GenerateGLM4Voice, greedy, as `light glm4-voice -temp 0`.
		t1 := time.Now()
		rep, err := GenerateGLM4Voice(m, meta.Prompt, GLM4VoiceGenOpts{MaxTokens: len(run.Tokens), Audio0: GLM4VoiceAudio0,
			Stop: []int64{GLM4VoiceUser, GLM4VoiceEndOfText, GLM4VoiceObservation}})
		if err != nil {
			t.Fatal(err)
		}
		el := time.Since(t1).Seconds()
		t.Logf("generated %d tokens (%d text, %d speech) in %.1f s, %.1f tokens/s (the release, no cache: %.1f s)", len(rep.Tokens),
			len(rep.Text), len(rep.Speech), el, float64(len(rep.Tokens))/el, run.Seconds)
		n := 0
		for n < len(rep.Tokens) && n < len(fed) && rep.Tokens[n] == fed[n] {
			n++
		}
		switch {
		case n == len(rep.Tokens) && n == len(fed):
			t.Logf("greedy reply: all %d tokens equal", n)
		case n < G && kimiTop2Margin(want[n*V:(n+1)*V]) <= tie:
			t.Logf("greedy reply parts at token %d of %d, a near tie in F32 (margin %.3g)", n, len(fed), kimiTop2Margin(want[n*V:(n+1)*V]))
		case f32Run && tf == "f32tf" && n < G && n < len(rep.Tokens) && int64(argmax(want[n*V:(n+1)*V])) == rep.Tokens[n]:
			// The yardstick is the release's BF16 reply: Light at F32 leaves
			// it where the release's own F32 forward does, for the same token.
			t.Logf("greedy reply parts from the release's BF16 reply at token %d of %d, where the release's F32 forward picks Light's token too", n, len(fed))
		default:
			t.Errorf("greedy reply parts at token %d:\n got  %v\n want %v", n, rep.Tokens, fed)
		}
		t.Logf("reference reply: %q", run.Text)
	})
	runtime.GC()

	t.Run("decoder", func(t *testing.T) {
		ddev := dev
		if os.Getenv("LIGHT_GLM4_VOICE_DECODER_CPU") == "1" {
			ddev = device.CPU()
		}
		t0 := time.Now()
		d, err := LoadGLM4VoiceDecoder(decDir, ddev)
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("decoder loaded in %.1f s on %v", time.Since(t0).Seconds(), ddev)
		tokens := ints("dec.tokens")
		t1 := time.Now()
		mel, frames, err := d.Flow.Mel(GLM4VoiceFlowInput{Tokens: tokens, Noise: f32("dec.noise")})
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("flow: %d tokens, %d frames in %.1f s", len(tokens), frames, time.Since(t1).Seconds())
		if w := ref["dec.mel"].Dim(1); frames != w {
			t.Fatalf("%d mel frames, want %d", frames, w)
		}
		check(t, "flow mel", mel, f32("dec.mel"), 1e-3)

		refMel := f32("dec.mel")
		x, err := tensor.New(refMel, []int{1, len(refMel) / frames, frames}, ddev)
		if err != nil {
			t.Fatal(err)
		}
		f0, err := d.HiFT.F0(x)
		if err != nil {
			t.Fatal(err)
		}
		check(t, "F0 (CUDA reference)", f0, f32("dec.f0"), 1e-3)
		check(t, "F0 (CPU reference)", f0, f32("deccpu.f0"), 1e-3)
		rnd := GLM4VoiceSourceNoise{Phase: f32("deccpu.phase"), Noise: f32("deccpu.sine_noise")}
		wav, err := d.HiFT.vocode(refMel, frames, rnd, f32("deccpu.f0"))
		if err != nil {
			t.Fatal(err)
		}
		check(t, "vocoder (the CPU reference's F0 and draws)", wav, f32("deccpu.wav"), 1e-3)
		t1 = time.Now()
		if wav, err = d.HiFT.Vocode(refMel, frames, rnd); err != nil {
			t.Fatal(err)
		}
		t.Logf("vocoder: %.2f s of speech in %.1f s", float64(len(wav))/GLM4VoiceSampleRate, time.Since(t1).Seconds())
		check(t, "vocoder (own F0, the CPU reference's draws)", wav, f32("deccpu.wav"), 1e-2)
		rndCUDA := GLM4VoiceSourceNoise{Phase: f32("dec.phase"), Noise: f32("dec.sine_noise")}
		if wav, err = d.HiFT.vocode(refMel, frames, rndCUDA, f32("dec.f0")); err != nil {
			t.Fatal(err)
		}
		t.Logf("against the release's CUDA vocoder (its F0 and draws), the phase summed as on the CPU: relative RMS %.3g",
			breezeRelRMS(wav, f32("dec.wav")))
		d.HiFT.CUDAPhase = true
		if wav, err = d.HiFT.vocode(refMel, frames, rndCUDA, f32("dec.f0")); err != nil {
			t.Fatal(err)
		}
		check(t, "vocoder (the CUDA reference's F0 and draws, the phase summed as on CUDA)", wav, f32("dec.wav"), 1e-3)
		d.HiFT.CUDAPhase = false

		for k, c := range meta.Stream.Chunks {
			p := "stream" + strconv.Itoa(k) + "."
			tok := ints(p + "tokens")
			var pt []int
			if c.PromptTokens > 0 {
				pt = ints(p + "prompt_tokens")
			}
			if len(tok) != c.Tokens || len(pt) != c.PromptTokens {
				t.Fatalf("chunk %d: %d and %d tokens, want %d and %d", k, len(tok), len(pt), c.Tokens, c.PromptTokens)
			}
			in := GLM4VoiceFlowInput{Tokens: tok, PromptTokens: pt, Noise: f32(p + "noise")}
			if c.PromptFrames > 0 {
				in.PromptMel = f32(p + "prompt_mel")
			}
			mel, _, err := d.Flow.Mel(in)
			if err != nil {
				t.Fatal(err)
			}
			check(t, "streamed chunk "+strconv.Itoa(k)+" flow mel ("+strconv.Itoa(c.Tokens)+" tokens after "+strconv.Itoa(c.PromptTokens)+
				", prompt mel "+strconv.Itoa(c.PromptFrames)+" frames)", mel, f32(p+"flow_mel"), 1e-3)
		}

		// web_demo.py's streamed decode end to end: GLM4VoiceStream over the
		// reference's chunks with its draws, each chunk's prompt (tokens and
		// mels), mel fade and source cache Light's own; the sine phase summed
		// as on CUDA, first with the release's F0 (the phase sums from the
		// same values), then with Light's own F0.
		if len(meta.Stream.Chunks) == 0 {
			return
		}
		for _, mode := range []struct {
			name  string
			ownF0 bool
			tol   float64
		}{{"the release's F0", false, 1e-3}, {"own F0", true, 1e-2}} {
			d.HiFT.CUDAPhase = true
			s := d.NewStream(0)
			if !mode.ownF0 {
				for k := range meta.Stream.Chunks {
					s.f0 = append(s.f0, f32("stream"+strconv.Itoa(k)+".f0"))
				}
			}
			t1 := time.Now()
			var all []float32
			for k, c := range meta.Stream.Chunks {
				p := "stream" + strconv.Itoa(k) + "."
				rnd := GLM4VoiceSourceNoise{Phase: f32(p + "phase"), Noise: f32(p + "sine_noise")}
				wav, mel, err := s.decode(ints(p+"tokens"), c.Finalize, f32(p+"noise"), 0, rnd)
				if err != nil {
					t.Fatal(err)
				}
				what := "streamed chunk " + strconv.Itoa(k) + " (" + mode.name + ")"
				check(t, what+" mel", mel, f32(p+"mel"), 1e-3)
				check(t, what+" speech", wav, f32(p+"wav"), mode.tol)
				all = append(all, wav...)
			}
			t.Logf("streamed %.2f s in %d chunks in %.1f s (%s)", float64(len(all))/GLM4VoiceSampleRate, len(meta.Stream.Chunks),
				time.Since(t1).Seconds(), mode.name)
			check(t, "streamed speech ("+mode.name+")", all, f32("stream.wav"), mode.tol)
		}
		d.HiFT.CUDAPhase = false
	})
}
