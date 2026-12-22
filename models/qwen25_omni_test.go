package models

import (
	"encoding/json"
	"github.com/sushvibez/light/internal/testfix"
	"image"
	"math"
	"os"
	"slices"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// Reference: scripts/verify/ref_qwen25_omni.py (transformers 5.21, F32,
// CPU) with tiny random weights in testdata/qwen25-omni-tiny/model.
var qwen25OmniTiny = testfix.Path("testdata/qwen25-omni-tiny/")

type qwen25OmniCase struct {
	IDs             []int64   `json:"ids"`
	MelFrames       []int     `json:"mel_frames"`
	ImageGrid       []int     `json:"image_grid"`
	VideoGrid       []int     `json:"video_grid"`
	SecondPerGrid   float64   `json:"second_per_grid"`
	UseAudioInVideo bool      `json:"use_audio_in_video"`
	Pos             [][]int64 `json:"pos"`
	Delta           int64     `json:"delta"`
	Gen             []int64   `json:"gen"`
	ThinkerGen      []int64   `json:"thinker_gen"`
	Codes           []int64   `json:"codes"`
}

func qwen25OmniRef(t *testing.T) (map[string]qwen25OmniCase, map[string]*tensor.Tensor) {
	t.Helper()
	raw, err := os.ReadFile(qwen25OmniTiny + "cases.json")
	if err != nil {
		t.Fatal(err)
	}
	var cases map[string]qwen25OmniCase
	if err := json.Unmarshal(raw, &cases); err != nil {
		t.Fatal(err)
	}
	ref, _, err := safetensors.LoadFiles([]string{qwen25OmniTiny + "ref.safetensors"}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	return cases, ref
}

func qwen25OmniTinyConfig(t *testing.T) Qwen25OmniConfig {
	t.Helper()
	raw, err := os.ReadFile(qwen25OmniTiny + "model/config.json")
	if err != nil {
		t.Fatal(err)
	}
	cfg, err := ParseQwen25OmniConfig(raw, dtype.F32)
	if err != nil {
		t.Fatal(err)
	}
	return cfg
}

// qwen25OmniInput rebuilds a case's prompt from the reference tensors.
func qwen25OmniInput(t *testing.T, name string, c qwen25OmniCase, ref map[string]*tensor.Tensor) *Qwen25OmniInput {
	t.Helper()
	in := &Qwen25OmniInput{IDs: c.IDs, UseAudioInVideo: c.UseAudioInVideo}
	for i, f := range c.MelFrames {
		m := ref[name+".mel"+string(rune('0'+i))]
		if m == nil || m.Dim(1) != f {
			t.Fatalf("%s: mel %d missing or not %d frames", name, i, f)
		}
		in.Audio = append(in.Audio, Qwen25OmniAudioClip{Mel: tensor.MustSlice[float32](m), Frames: f})
	}
	if len(c.ImageGrid) == 3 {
		in.Images = []Qwen25OmniVisual{{Pixels: ref[name+".image"], Grid: [3]int(c.ImageGrid)}}
	}
	if len(c.VideoGrid) == 3 {
		in.Videos = []Qwen25OmniVisual{{Pixels: ref[name+".video"], Grid: [3]int(c.VideoGrid), SecondPerGrid: c.SecondPerGrid}}
	}
	return in
}

func qwen25OmniDevices() []device.Device {
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	return devs
}

// qwen25OmniCmp checks got against want to tol relative to want's largest
// magnitude (at least 1).
func qwen25OmniCmp(t *testing.T, name string, got, want *tensor.Tensor, tol float64) {
	t.Helper()
	if got == nil {
		t.Fatalf("%s: nil", name)
	}
	if got.NumElements() != want.NumElements() {
		t.Fatalf("%s: shape %v, want %v", name, got.Shape(), want.Shape())
	}
	g, err := got.To(device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	if g, err = g.Contiguous(); err != nil {
		t.Fatal(err)
	}
	qwen25OmniCmpSlice(t, name, tensor.MustSlice[float32](g), tensor.MustSlice[float32](want), tol)
}

func qwen25OmniCmpSlice(t *testing.T, name string, gv, wv []float32, tol float64) {
	t.Helper()
	if len(gv) != len(wv) {
		t.Fatalf("%s: %d values, want %d", name, len(gv), len(wv))
	}
	md, mx := 0.0, 1.0
	for i := range gv {
		md = math.Max(md, math.Abs(float64(gv[i]-wv[i])))
		mx = math.Max(mx, math.Abs(float64(wv[i])))
	}
	t.Logf("%s: max diff %.3g (scale %.3g)", name, md, mx)
	if md > tol*mx || math.IsNaN(md) {
		t.Errorf("%s differs by %.3g (scale %.3g)", name, md, mx)
	}
}

// TestQwen25OmniRopeIndex checks TMRoPE positions: audio only (plain
// positions), image + video + audio, and a video with its audio track
// interleaved in 2-second chunks; and the processor's interleaved run.
func TestQwen25OmniRopeIndex(t *testing.T) {
	testfix.Need(t)
	cfg := qwen25OmniTinyConfig(t)
	cases, ref := qwen25OmniRef(t)
	for _, name := range []string{"audio", "vision", "avideo"} {
		c := cases[name]
		in := qwen25OmniInput(t, name, c, ref)
		pos, delta, err := cfg.RopeIndex(in)
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		for s := range 3 {
			if !slices.Equal(pos[s], c.Pos[s]) {
				t.Errorf("%s stream %d:\n got %v\nwant %v", name, s, pos[s], c.Pos[s])
			}
		}
		if delta != c.Delta {
			t.Errorf("%s: delta %d, want %d", name, delta, c.Delta)
		}
	}
	c := cases["avideo"]
	run := cfg.VideoWithAudioIDs([3]int(c.VideoGrid), c.SecondPerGrid, c.MelFrames[0])
	if got := c.IDs[2 : 2+len(run)]; !slices.Equal(run, got) {
		t.Errorf("interleaved video+audio ids:\n got %v\nwant %v", run, got)
	}
}

// TestQwen25OmniThinker runs the thinker against the reference: audio,
// image and video features, the prompt logits and 5 greedy tokens for
// each case. CPU and WebGPU.
func TestQwen25OmniThinker(t *testing.T) {
	testfix.Need(t)
	cases, ref := qwen25OmniRef(t)
	for _, dev := range qwen25OmniDevices() {
		m, err := LoadQwen25Omni(qwen25OmniTiny+"model", dev, dtype.F32, Qwen25OmniLoadOpts{})
		if err != nil {
			t.Fatal(err)
		}
		for _, name := range []string{"audio", "vision", "avideo"} {
			t.Run(dev.String()+"/"+name, func(t *testing.T) {
				c := cases[name]
				in := qwen25OmniInput(t, name, c, ref)
				audio, image, video, err := m.Features(in)
				if err != nil {
					t.Fatal(err)
				}
				for _, f := range []struct {
					key string
					got *tensor.Tensor
				}{{"audio_feat", audio}, {"image_feat", image}, {"video_feat", video}} {
					if want := ref[name+"."+f.key]; want != nil {
						qwen25OmniCmp(t, f.key, f.got, want, 1e-4)
					}
				}
				out, err := m.Generate(in, Qwen25OmniGenOpts{MaxTokens: len(c.Gen)})
				if err != nil {
					t.Fatal(err)
				}
				qwen25OmniCmp(t, "logits", out.Prefill.Logits, ref[name+".logits"], 1e-4)
				if !slices.Equal(out.IDs, c.Gen) {
					t.Errorf("greedy tokens %v, want %v", out.IDs, c.Gen)
				}
			})
		}
	}
}

// TestQwen25OmniSpeech runs speech out against the reference: the thinker
// reply with its states, the talker's first logits and greedy codes
// (repetition penalty 1.05, codec bos suppressed), the speaker encoder,
// the first DiT pass, the RK4-sampled mel from the saved noise, and the
// BigVGAN waveform. CPU and WebGPU.
func TestQwen25OmniSpeech(t *testing.T) {
	testfix.Need(t)
	cases, ref := qwen25OmniRef(t)
	sp := cases["speech"]
	for _, dev := range qwen25OmniDevices() {
		t.Run(dev.String(), func(t *testing.T) {
			m, err := LoadQwen25Omni(qwen25OmniTiny+"model", dev, dtype.F32, Qwen25OmniLoadOpts{Speech: true})
			if err != nil {
				t.Fatal(err)
			}
			in := qwen25OmniInput(t, "audio", cases["audio"], ref)
			text, err := m.Generate(in, Qwen25OmniGenOpts{MaxTokens: len(sp.ThinkerGen), KeepStates: true})
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(text.IDs, sp.ThinkerGen) {
				t.Fatalf("thinker tokens %v, want %v", text.IDs, sp.ThinkerGen)
			}
			spk := &Qwen25OmniSpeaker{Name: "Tiny", BOS: 113, Cond: ref["speech.cond"], RefMel: ref["speech.ref_mel"]}
			var first []float32
			codes, err := m.Talk(in, text, spk, Qwen25OmniTalkOpts{MaxCodes: 12, EOS: []int64{42},
				Logits: func(step int, row []float32) {
					if step == 0 {
						first = slices.Clone(row)
					}
				}})
			if err != nil {
				t.Fatal(err)
			}
			qwen25OmniCmpSlice(t, "talker logits", first, tensor.MustSlice[float32](ref["speech.talker_logits0"]), 1e-4)
			if !slices.Equal(codes, sp.Codes) {
				t.Errorf("talker codes %v, want %v", codes, sp.Codes)
			}

			d := m.T2W.DiT
			refMel := tensor.MustSlice[float32](ref["speech.ref_mel"])
			refT := ref["speech.ref_mel"].Dim(1)
			cond := tensor.MustSlice[float32](ref["speech.cond"])
			spkEnc := append(d.Spk.forward(refMel, refT), d.Spk.forward(make([]float32, len(refMel)), refT)...)
			qwen25OmniCmpSlice(t, "speaker encoder", spkEnc, tensor.MustSlice[float32](ref["speech.spk_enc"]), 1e-4)
			pc, err := d.prepare(sp.Codes, cond, refMel, refT)
			if err != nil {
				t.Fatal(err)
			}
			noise, err := ref["speech.noise"].To(dev)
			if err != nil {
				t.Fatal(err)
			}
			xx, err := tensor.New(append(slices.Clone(tensor.MustSlice[float32](ref["speech.noise"])), tensor.MustSlice[float32](ref["speech.noise"])...),
				[]int{2, noise.Dim(1), noise.Dim(2)}, dev)
			if err != nil {
				t.Fatal(err)
			}
			v0, err := d.Forward(xx, 0, pc)
			if err != nil {
				t.Fatal(err)
			}
			qwen25OmniCmp(t, "dit first pass", v0, ref["speech.dit_out0"], 1e-4)
			mel, err := d.Sample(sp.Codes, cond, refMel, refT, Qwen25OmniT2WOpts{Noise: noise})
			if err != nil {
				t.Fatal(err)
			}
			qwen25OmniCmp(t, "mel", mel, ref["speech.mel"], 2e-4)
			melRef, err := ref["speech.mel"].To(dev)
			if err != nil {
				t.Fatal(err)
			}
			wav, err := m.T2W.Vocode(melRef)
			if err != nil {
				t.Fatal(err)
			}
			qwen25OmniCmpSlice(t, "waveform", wav, tensor.MustSlice[float32](ref["speech.wav"]), 1e-4)
		})
	}
}

// TestQwen25OmniTextLM loads the thinker's decoder through
// LoadCausalLMFromHF (text chat) and checks that a text prompt gives the
// thinker's logits.
func TestQwen25OmniTextLM(t *testing.T) {
	testfix.Need(t)
	dev := device.CPU()
	lm, err := LoadCausalLMFromHF(qwen25OmniTiny+"model", dev, dtype.F32)
	if err != nil {
		t.Fatal(err)
	}
	m, err := LoadQwen25Omni(qwen25OmniTiny+"model", dev, dtype.F32, Qwen25OmniLoadOpts{NoVision: true})
	if err != nil {
		t.Fatal(err)
	}
	ids := []int64{1, 5, 9, 20, 33, 7}
	pre, err := m.Prefill(&Qwen25OmniInput{IDs: ids})
	if err != nil {
		t.Fatal(err)
	}
	tok, err := tensor.New(ids, []int{1, len(ids)}, dev)
	if err != nil {
		t.Fatal(err)
	}
	logits, err := lm.ForwardWithCache(tok, NewKVCache(lm.Cfg.NumLayers))
	if err != nil {
		t.Fatal(err)
	}
	want, err := pre.Logits.Contiguous()
	if err != nil {
		t.Fatal(err)
	}
	qwen25OmniCmp(t, "text logits", logits, want, 1e-5)
}

// TestQwen25OmniMel checks the audio front end against the released
// feature extractor settings (WhisperFeatureExtractor, 128 bins, padded
// to 300 s).
func TestQwen25OmniMel(t *testing.T) {
	testfix.Need(t)
	_, ref := qwen25OmniRef(t)
	want := ref["frontend.mel"]
	clip, err := Qwen25OmniMel(tensor.MustSlice[float32](ref["frontend.wav"]), Qwen25OmniMelFilters(128))
	if err != nil {
		t.Fatal(err)
	}
	if clip.Frames != want.Dim(1) {
		t.Fatalf("%d frames, want %d", clip.Frames, want.Dim(1))
	}
	qwen25OmniCmpSlice(t, "mel", clip.Mel, tensor.MustSlice[float32](want), 2e-3)
}

// TestQwen25OmniKaiserFilter checks the alias-free resampling filter
// against kaiser_sinc_filter1d(0.25, 0.3, 12).
func TestQwen25OmniKaiserFilter(t *testing.T) {
	testfix.Need(t)
	_, ref := qwen25OmniRef(t)
	qwen25OmniCmpSlice(t, "kaiser", kaiserSincFilter(0.25, 0.3, 12), tensor.MustSlice[float32](ref["kaiser"]), 1e-6)
}

// TestQwen25OmniImagePatches checks ImagePatches against the released
// preprocessor (Qwen2VLImageProcessor, torchvision backend) on 50 x 70 of
// noise, resized to 56 x 56: up in x, down in y.
func TestQwen25OmniImagePatches(t *testing.T) {
	testfix.Need(t)
	_, ref := qwen25OmniRef(t)
	src := ref["frontend.image"]
	H, W := src.Dim(0), src.Dim(1)
	img := image.NewRGBA(image.Rect(0, 0, W, H))
	for i, v := range tensor.MustSlice[float32](src) {
		img.Pix[i/3*4+i%3] = uint8(v)
		if i%3 == 2 {
			img.Pix[i/3*4+3] = 255
		}
	}
	m := &Qwen25Omni{Cfg: Qwen25OmniConfig{Vision: Qwen25VisionConfig{PatchSize: 14, TemporalPatchSize: 2, SpatialMergeSize: 2, InChannels: 3}}}
	v, err := m.ImagePatches(img)
	if err != nil {
		t.Fatal(err)
	}
	if v.Grid != [3]int{1, 4, 4} {
		t.Fatalf("grid %v, want [1 4 4]", v.Grid)
	}
	qwen25OmniCmpSlice(t, "pixel values", tensor.MustSlice[float32](v.Pixels), tensor.MustSlice[float32](ref["frontend.pixel_values"]), 1e-5)
}
