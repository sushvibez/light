package models

import (
	"encoding/json"
	"maps"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"testing"
	"time"

	"github.com/sushvibez/light/audio"
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// TestKimiAudioRealMatchesRelease replays scripts/verify/ref_kimi_audio_real.py
// (Kimi-Audio's own code on moonshotai/Kimi-Audio-7B-Instruct and
// THUDM/glm-4-voice-tokenizer: the decoder in BF16 as released and in
// F32, the tokenizers, the Whisper encoder and the detokenizer in F32) with
// LoadKimiAudio on CUDA (else the CPU; LIGHT_KIMI_AUDIO_CPU=1 forces it),
// the decoder at BF16 (LIGHT_KIMI_AUDIO_F32=1: F32), stage by stage on the
// reference's own inputs:
//
//   - per clip and 30-second segment (a clip over 30 s has several): the
//     GLM-4-Voice tokenizer's mel (relative RMS 1e-3) and codes (equal,
//     from the reference mel), Whisper's 30 s mel (1e-3) and the stacked
//     encoder features against the F32 encoder (1e-3 on the reference
//     mel); over the whole clip the codes (equal) and the features (5e-3)
//     end to end;
//
//   - per case (ref.json's messages: text, audio and spoken assistant
//     "audio-text" turns), the prompt ids equal; one teacher-forced forward over the
//     prompt and the tokens the reference fed back: the prefill's last rows
//     and every step's text and audio logits. At F32 against the release's
//     F32 run (relative RMS 1e-3); at BF16 against an F32 forward on the
//     release's BF16 tokens, at most 1.25 times the release's own BF16
//     error. The argmax is equal unless the F32 top-2 margin is under 0.02
//     (F32) or 0.5 (BF16), and Light's greedy generation equals the
//     reference's or parts from it only at such a near tie;
//
//   - the detokenizer (F32): one teacher-forced DiT forward (1e-3), the
//     vocoder on the first chunk's mel, every streamed chunk's mel from the
//     reference's starting noise and the speech.
//
//     LIGHT_KIMI_AUDIO_REF=<out> LIGHT_KIMI_AUDIO_REPO=<model dir> LIGHT_KIMI_AUDIO_TOKENIZER=<glm-4-voice-tokenizer dir> \
//     go test ./models -run TestKimiAudioRealMatchesRelease -v -timeout 60m
func TestKimiAudioRealMatchesRelease(t *testing.T) {
	dir, repo, glm := os.Getenv("LIGHT_KIMI_AUDIO_REF"), os.Getenv("LIGHT_KIMI_AUDIO_REPO"), os.Getenv("LIGHT_KIMI_AUDIO_TOKENIZER")
	if dir == "" || repo == "" || glm == "" {
		t.Skip("set LIGHT_KIMI_AUDIO_REF (scripts/verify/ref_kimi_audio_real.py's folder), LIGHT_KIMI_AUDIO_REPO and LIGHT_KIMI_AUDIO_TOKENIZER")
	}
	var meta struct {
		InstructionIDs []int64 `json:"instruction_ids"`
		Clips          map[string]struct {
			Codes    int `json:"codes"`
			Segments int `json:"segments"`
		} `json:"clips"`
		Cases map[string]struct {
			Output   string `json:"output"`
			Steps    int    `json:"steps"`
			Messages []struct {
				Role    string  `json:"role"`
				Type    string  `json:"type"`
				Clip    string  `json:"clip"`
				TextIDs []int64 `json:"text_ids"`
			} `json:"messages"`
			AudioIDs   []int64 `json:"audio_ids"`
			TextIDs    []int64 `json:"text_ids"`
			Continuous []int   `json:"continuous"`
			kimiRefRun
			F32 *kimiRefRun `json:"f32"`
		} `json:"cases"`
		Detok struct {
			Chunks      int `json:"chunks"`
			MaxKVTokens int `json:"max_kv_tokens"`
			LookAhead   int `json:"look_ahead"`
			ODESteps    int `json:"ode_steps"`
			Upsample    int `json:"upsample"`
			Chunk       int `json:"chunk"`
			DiTT        int `json:"dit_t"`
		} `json:"detok"`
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
	if device.CUDAAvailable() && os.Getenv("LIGHT_KIMI_AUDIO_CPU") != "1" {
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
	ints := func(name string) []int64 { return tensor.MustSlice[int64](ref[name]) }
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
	argmax := func(row []float32) int {
		best := 0
		for i, v := range row {
			if v > row[best] {
				best = i
			}
		}
		return best
	}
	f32Run := os.Getenv("LIGHT_KIMI_AUDIO_F32") == "1"
	wdt := dtype.BF16
	if f32Run {
		wdt = dtype.F32
	}

	matches, err := filepath.Glob(filepath.Join(repo, "model-*.safetensors"))
	if err != nil || len(matches) == 0 {
		t.Fatalf("no decoder shards in %s", repo)
	}
	vqw, err := filepath.Glob(filepath.Join(glm, "model*.safetensors"))
	if err != nil || len(vqw) == 0 {
		t.Fatalf("no tokenizer weights in %s", glm)
	}
	t0 := time.Now()
	m, err := LoadKimiAudio(KimiAudioFiles{
		Config: filepath.Join(repo, "config.json"), Weights: matches,
		WhisperConfig:  filepath.Join(repo, "whisper-large-v3", "config.json"),
		WhisperWeights: []string{filepath.Join(repo, "whisper-large-v3", "model.safetensors")},
		VQConfig:       filepath.Join(glm, "config.json"), VQWeights: vqw,
	}, dev, wdt)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("loaded in %.1f s on %v (decoder %v)", time.Since(t0).Seconds(), dev, wdt)

	clipNames := slices.Sorted(maps.Keys(meta.Clips))
	t.Run("audio_in", func(t *testing.T) {
		seg := audio.WhisperSampleRate * audio.WhisperChunkSec
		for _, clip := range clipNames {
			samples := f32(clip + ".wav")
			want := ints(clip + ".vq_codes")
			margins := f32(clip + ".vq_margin")
			feat32 := f32(clip + ".feat_f32")
			FD := ref[clip+".feat_f32"].Dim(1)
			codeCheck := func(what string, got, want []int64, from int) {
				if len(got) != len(want) {
					t.Errorf("%s codes %s: %d, want %d", clip, what, len(got), len(want))
					return
				}
				diff := 0
				for i := range got {
					if got[i] != want[i] {
						diff++
						t.Logf("%s codes %s: [%d] %d, want %d (VQ margin %.3g)", clip, what, from+i, got[i], want[i], margins[from+i])
					}
				}
				t.Logf("%s codes %s: %d of %d equal", clip, what, len(got)-diff, len(got))
				if diff > 0 {
					t.Errorf("%s codes %s: %d differ", clip, what, diff)
				}
			}
			nseg := meta.Clips[clip].Segments
			if want := (len(samples) + seg - 1) / seg; nseg != want {
				t.Fatalf("%s: %d segments in ref.json, %d from its %d samples", clip, nseg, want, len(samples))
			}
			at := 0 // the segment's first token
			for s := range nseg {
				cut := samples[s*seg : min(len(samples), (s+1)*seg)]
				name := clip + " segment " + strconv.Itoa(s)
				wantMel := ref[clip+".vq_mel."+strconv.Itoa(s)]
				vqMel, frames, err := m.VQ.VQMel(cut)
				if err != nil {
					t.Fatal(err)
				}
				if frames != wantMel.Dim(1) {
					t.Fatalf("%s vq mel: %d frames, want %d", name, frames, wantMel.Dim(1))
				}
				check(t, name+" tokenizer mel", vqMel, tensor.MustSlice[float32](wantMel), 1e-3)
				codes, err := m.VQ.TokenizeMel(tensor.MustSlice[float32](wantMel), frames, len(cut))
				if err != nil {
					t.Fatal(err)
				}
				n := len(codes)
				if at+n > len(want) {
					t.Fatalf("%s: %d codes after %d, the reference has %d", name, n, at, len(want))
				}
				codeCheck("of "+name+" from the reference mel", codes, want[at:at+n], at)

				wmel := f32(clip + ".whisper_mel." + strconv.Itoa(s))
				mel, err := audio.LogMel(cut, m.melFilters)
				if err != nil {
					t.Fatal(err)
				}
				check(t, name+" whisper mel", mel, wmel, 1e-3)
				feat, err := m.WhisperFeaturesMel(wmel, len(cut))
				if err != nil {
					t.Fatal(err)
				}
				if feat.Dim(0) != n {
					t.Fatalf("%s: %d feature rows for %d codes", name, feat.Dim(0), n)
				}
				check(t, name+" whisper feature (F32 encoder)", host(feat), feat32[at*FD:(at+n)*FD], 1e-3)
				at += n
			}
			if at != len(want) {
				t.Errorf("%s: %d codes over the segments, the reference %d", clip, at, len(want))
			}
			codes, err := m.VQ.Tokenize(samples)
			if err != nil {
				t.Fatal(err)
			}
			codeCheck("end to end", codes, want, 0)
			fe, err := m.WhisperFeatures(samples)
			if err != nil {
				t.Fatal(err)
			}
			fv := host(fe)
			check(t, clip+" whisper feature end to end", fv, feat32, 5e-3)
			t.Logf("%s: the release's BF16 feature is %.3g from its F32 one, Light's F32 %.3g", clip,
				breezeRelRMS(f32(clip+".feat_bf16"), feat32), breezeRelRMS(fv, f32(clip+".feat_bf16")))
		}
	})

	t.Run("decoder", func(t *testing.T) {
		// The decoder's input in the release: the BF16 Whisper features.
		clips := map[string]*KimiAudioClip{}
		for _, name := range clipNames {
			fr := ref[name+".feat_bf16"]
			feat, err := tensor.New(tensor.MustSlice[float32](fr), []int{fr.Dim(0), fr.Dim(1)}, dev)
			if err != nil {
				t.Fatal(err)
			}
			clips[name] = &KimiAudioClip{Codes: ints(name + ".vq_codes"), Feature: feat}
		}
		for _, name := range slices.Sorted(maps.Keys(meta.Cases)) {
			c := meta.Cases[name]
			t.Run(name, func(t *testing.T) {
				// BF16: Light and the release on the release's fed-back tokens,
				// both measured against the F32 forward on those tokens. F32:
				// Light against the release's F32 run.
				run, key, tf, tie := c.kimiRefRun, name, name+".f32tf", 0.5
				if f32Run {
					if c.F32 == nil {
						t.Fatal("ref.json has no F32 run")
					}
					run, key, tf, tie = *c.F32, name+".f32", name+".f32", 0.02
				}
				var msgs []KimiAudioMessage
				for _, d := range c.Messages {
					msg := KimiAudioMessage{Role: d.Role, Text: d.TextIDs}
					if d.Type != "text" {
						if msg.Audio = clips[d.Clip]; msg.Audio == nil {
							t.Fatalf("message %+v: no clip %q", d, d.Clip)
						}
					}
					if (d.Type == "audio") != (d.TextIDs == nil) || (d.Type != "text" && d.Type != "audio" && d.Type != "audio-text") {
						t.Fatalf("message %+v", d)
					}
					msgs = append(msgs, msg)
				}
				if len(msgs) == 0 {
					t.Fatal("ref.json's case has no messages")
				}
				p, err := m.Prompt(msgs, c.Output)
				if err != nil {
					t.Fatal(err)
				}
				cont := make([]int, len(p.Continuous))
				for i, b := range p.Continuous {
					if b {
						cont[i] = 1
					}
				}
				if !slices.Equal(p.AudioIDs, c.AudioIDs) || !slices.Equal(p.TextIDs, c.TextIDs) || !slices.Equal(cont, c.Continuous) {
					t.Fatalf("prompt differs\n audio %v\n text  %v\nwant\n audio %v\n text  %v", p.AudioIDs, p.TextIDs, c.AudioIDs, c.TextIDs)
				}
				P := len(p.AudioIDs)
				t.Logf("prompt: %d positions, equal", P)

				// Teacher forced: the prompt and the fed-back tokens in one forward.
				aIDs := append(slices.Clone(p.AudioIDs), run.FedAudio...)
				tIDs := append(slices.Clone(p.TextIDs), run.FedText...)
				tc := append(slices.Clone(p.Continuous), make([]bool, len(run.FedAudio))...)
				t1 := time.Now()
				tl, al, err := m.Step(aIDs, tIDs, tc, p.Features, nil, false)
				if err != nil {
					t.Fatal(err)
				}
				t.Logf("teacher-forced forward of %d positions in %.1f s", len(aIDs), time.Since(t1).Seconds())
				V := tl.Dim(1)
				tv, av := host(tl), host(al)
				R := ref[tf+".prefill_text"].Dim(0)
				G := ref[tf+".step_text"].Dim(0)
				if G != len(run.FedAudio)+1 {
					t.Fatalf("%d step rows for %d fed tokens", G, len(run.FedAudio))
				}
				// At F32 the bar is 1e-3; at BF16 Light's error against F32 may be at
				// most 1.25 times the release's own BF16 error on the same rows.
				pass := func(r, release float64) bool {
					if f32Run {
						return r <= 1e-3
					}
					return r <= 1.25*release
				}
				for _, s := range []struct {
					what string
					got  []float32
				}{{"text", tv}, {"audio", av}} {
					pre := f32(tf + ".prefill_" + s.what)
					r, rr := breezeRelRMS(s.got[(P-R)*V:P*V], pre), 0.0
					line := "prefill " + s.what + " logits (last " + strconv.Itoa(R) + " rows): relative RMS " + strconv.FormatFloat(r, 'g', 3, 64)
					if !f32Run {
						rr = breezeRelRMS(f32(key+".prefill_"+s.what), pre)
						line += ", the release's BF16 " + strconv.FormatFloat(rr, 'g', 3, 64)
					}
					t.Log(line)
					if !pass(r, rr) {
						t.Errorf("prefill %s logits differ: relative RMS %.3g (the release's BF16 %.3g)", s.what, r, rr)
					}
					want := f32(tf + ".step_" + s.what)
					var rel, relRelease []float64
					agree := 0
					for i := range G {
						g := s.got[(P-1+i)*V : (P+i)*V]
						w := want[i*V : (i+1)*V]
						rel = append(rel, breezeRelRMS(g, w))
						if !f32Run {
							relRelease = append(relRelease, breezeRelRMS(f32(key + ".step_" + s.what)[i*V:(i+1)*V], w))
						}
						ga, wa := argmax(g), argmax(w)
						if ga == wa {
							agree++
						} else if mg := kimiTop2Margin(w); mg > tie {
							t.Errorf("step %d %s: argmax %d, want %d (margin %.3g)", i, s.what, ga, wa, mg)
						} else {
							t.Logf("step %d %s: argmax %d, want %d at a near tie (margin %.3g)", i, s.what, ga, wa, mg)
						}
					}
					mean, worst := kimiMeanMax(rel)
					rm, rw := kimiMeanMax(relRelease)
					line = strconv.Itoa(G) + " steps, " + s.what + " logits: relative RMS mean " + strconv.FormatFloat(mean, 'g', 3, 64) +
						", worst " + strconv.FormatFloat(worst, 'g', 3, 64)
					if !f32Run {
						line += " (the release's BF16: mean " + strconv.FormatFloat(rm, 'g', 3, 64) + ", worst " + strconv.FormatFloat(rw, 'g', 3, 64) + ")"
					}
					t.Logf("%s; argmax equal at %d of %d", line, agree, G)
					if !pass(mean, rm) || !pass(worst, rw) {
						t.Errorf("%s step logits differ: relative RMS mean %.3g, worst %.3g (the release's BF16 %.3g, %.3g)", s.what, mean, worst, rm, rw)
					}
				}
				tl, al, tv, av = nil, nil, nil, nil
				runtime.GC()

				// Light's own greedy generation.
				t1 = time.Now()
				ga, gt, err := m.Generate(p, KimiAudioGenerateOptions{Output: c.Output, MaxNewTokens: c.Steps})
				if err != nil {
					t.Fatal(err)
				}
				t.Logf("generated in %.1f s (the release %.1f s)", time.Since(t1).Seconds(), run.GenerateS)
				prefix := func(a, b []int64) int {
					n := 0
					for n < len(a) && n < len(b) && a[n] == b[n] {
						n++
					}
					return n
				}
				for _, s := range []struct {
					what      string
					got, want []int64
					margins   []float64
					offset    int
				}{{"text", gt, run.GenText, kimiRowMargins(f32(tf+".step_text"), G), 0},
					{"audio", ga, run.GenAudio, kimiRowMargins(f32(tf+".step_audio"), G), m.Cfg.AudioDelay}} {
					n := prefix(s.got, s.want)
					t.Logf("greedy %s: %d tokens, %d equal from the start (the reference %d)", s.what, len(s.got), n, len(s.want))
					if n == len(s.got) && n == len(s.want) {
						continue
					}
					// Up to here Light saw the reference's tokens: the F32 row of
					// this step tells whether the pick is a near tie.
					if step := n + s.offset; step < len(s.margins) && s.margins[step] <= tie {
						t.Logf("greedy %s diverges at token %d, a near tie in F32 (margin %.3g)", s.what, n, s.margins[step])
					} else {
						t.Errorf("greedy %s diverges at token %d:\n got  %v\n want %v", s.what, n, s.got, s.want)
					}
				}
				t.Logf("reference text: %q", run.Text)
			})
		}
	})
	m = nil
	runtime.GC()

	t.Run("detokenizer", func(t *testing.T) {
		if meta.Detok.Chunks == 0 {
			t.Skip("the reference ran without the detokenizer (SKIP_DETOK=1)")
		}
		ddev := dev
		if os.Getenv("LIGHT_KIMI_AUDIO_DETOK_CPU") == "1" {
			ddev = device.CPU()
		}
		t0 := time.Now()
		d, err := LoadKimiDetokenizer(KimiDetokFiles{
			Config: filepath.Join(repo, "audio_detokenizer", "config.yaml"), Weights: filepath.Join(repo, "audio_detokenizer", "model.pt"),
			VocoderConfig: filepath.Join(repo, "vocoder", "config.json"), VocoderWeights: filepath.Join(repo, "vocoder", "model.pt")}, ddev)
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("detokenizer loaded in %.1f s on %v", time.Since(t0).Seconds(), ddev)
		md := meta.Detok
		if d.MaxKVTokens != md.MaxKVTokens || d.LookAhead != md.LookAhead || d.ODESteps != md.ODESteps || d.Upsample != md.Upsample ||
			d.FirstChunkTokens != md.Chunk || d.ChunkTokens != md.Chunk {
			t.Fatalf("streaming settings %d %d %d %d %d %d, want the release's %+v", d.MaxKVTokens, d.LookAhead, d.ODESteps, d.Upsample,
				d.FirstChunkTokens, d.ChunkTokens, md)
		}

		xr := ref["dit.x"]
		x, err := tensor.New(tensor.MustSlice[float32](xr), []int{1, xr.Dim(0), xr.Dim(1)}, ddev)
		if err != nil {
			t.Fatal(err)
		}
		v, _, _, err := d.velocity(x, ints("dit.codes"), 0, md.DiTT, nil, nil)
		if err != nil {
			t.Fatal(err)
		}
		vv := host(v)
		check(t, "DiT teacher-forced velocity (F32)", vv, f32("dit.v_f32"), 1e-3)
		t.Logf("the release's BF16 DiT is %.3g from its F32 one; Light %.3g from the BF16 one",
			breezeRelRMS(f32("dit.v_bf16"), f32("dit.v_f32")), breezeRelRMS(vv, f32("dit.v_bf16")))

		mel0 := ref["detok_mel0"]
		w0, err := d.vocode(tensor.MustSlice[float32](mel0), mel0.Dim(0))
		if err != nil {
			t.Fatal(err)
		}
		check(t, "vocoder on the first chunk's mel", w0, f32("voc_wav0"), 1e-3)

		next := 0
		d.Noise = func(n int) []float32 {
			x := ref["detok_noise"+strconv.Itoa(next)]
			next++
			if x == nil || x.NumElements() != n {
				t.Fatalf("noise %d: want %d values", next-1, n)
			}
			return tensor.MustSlice[float32](x)
		}
		chunk := 0
		d.onMel = func(mel []float32, frames int) {
			want := ref["detok_mel"+strconv.Itoa(chunk)]
			if want == nil || want.Dim(0) != frames {
				t.Fatalf("chunk %d: %d frames", chunk, frames)
			}
			check(t, "mel chunk "+strconv.Itoa(chunk), mel, tensor.MustSlice[float32](want), 1e-2)
			chunk++
		}
		t1 := time.Now()
		wav, err := d.Detokenize(ints("detok_codes"))
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("%d codes detokenized in %.1f s", len(ints("detok_codes")), time.Since(t1).Seconds())
		if chunk != md.Chunks {
			t.Errorf("%d chunks, want %d", chunk, md.Chunks)
		}
		check(t, "speech", wav, f32("detok_wav"), 2e-2)
	})
}

// kimiRefRun is one greedy run of scripts/verify/ref_kimi_audio_real.py.
type kimiRefRun struct {
	FedAudio     []int64   `json:"fed_audio"`
	FedText      []int64   `json:"fed_text"`
	GenAudio     []int64   `json:"gen_audio"`
	GenText      []int64   `json:"gen_text"`
	Text         string    `json:"text"`
	TextMargins  []float64 `json:"text_margins"`
	AudioMargins []float64 `json:"audio_margins"`
	GenerateS    float64   `json:"generate_s"`
}

func kimiTop2Margin(row []float32) float64 {
	a, b := float32(math.Inf(-1)), float32(math.Inf(-1))
	for _, v := range row {
		if v > a {
			a, b = v, a
		} else if v > b {
			b = v
		}
	}
	return float64(a - b)
}

func kimiMeanMax(v []float64) (mean, worst float64) {
	for _, x := range v {
		mean += x
		worst = math.Max(worst, x)
	}
	if len(v) > 0 {
		mean /= float64(len(v))
	}
	return mean, worst
}

// kimiRowMargins is the top-2 margin of each of the G rows of a (G, V) block.
func kimiRowMargins(rows []float32, G int) []float64 {
	V := len(rows) / G
	out := make([]float64, G)
	for i := range out {
		out[i] = kimiTop2Margin(rows[i*V : (i+1)*V])
	}
	return out
}
