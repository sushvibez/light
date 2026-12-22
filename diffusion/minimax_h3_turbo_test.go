package diffusion

import (
	"fmt"
	"github.com/sushvibez/light/internal/testfix"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/internal/testtmp"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

const h3LoRATestDir = "testdata/minimax-h3-lora/"

func h3LoRARef(t *testing.T) map[string]*tensor.Tensor {
	t.Helper()
	ref, _, err := safetensors.LoadFiles([]string{h3LoRATestDir + "ref.safetensors"}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	return ref
}

// h3Presets are the few-step adapters' fixtures and what each must run as.
var h3Presets = []struct {
	file             string
	schedule         string
	forwards         int
	video, audio     float64
	maxT, last       float64
	name, task, want string
}{
	{"larry/minimax_h3_turbo_v4_step600_ema.safetensors", "uniform", 6, 12, 3, 0, 0, "Turbo v4", "fl2va", ""},
	{"pika/pika_h3_flex_turbo_4step_fl2va_lite_r32.safetensors", "simple", 4, 6, 3, 0, 0, "Pika", "fl2va", ""},
	{"pika/pika_h3_flex_turbo_2step_fl2va_lite_r32.safetensors", "simple", 2, 6, 3, 0, 0, "Pika", "fl2va", ""},
	{"pi/pi_h3_1_5_4step_adapter/diffusion_pytorch_model.safetensors", "pi", 4, 12, 3, 1, 0.5, "pi-H3 1.5", "fl2va", ""},
	{"pi/pi_h3_1_5_2step_adapter/diffusion_pytorch_model.safetensors", "pi", 2, 12, 3, 1, 0.5, "pi-H3 1.5", "fl2va", ""},
	{"pi/pi_h3_4step_adapter/diffusion_pytorch_model.safetensors", "pi", 4, 12, 3, 0.96, 0.6, "pi-H3 1.0", "fl2va", ""},
	{"pi/pi_h3_2step_adapter/diffusion_pytorch_model.safetensors", "pi", 2, 12, 3, 0.93, 0.6, "pi-H3 1.0", "fl2va", ""},
}

// Each adapter picks its publisher's schedule; the sigmas of both streams
// equal the publishers' formulas (scripts/verify/ref_minimax_h3_lora.py).
func TestMiniMaxH3FewStepSchedules(t *testing.T) {
	ref := h3LoRARef(t)
	same := func(name string, s MiniMaxH3Sampling, shift float64, want *tensor.Tensor) {
		t.Helper()
		got, err := s.Sigmas(shift)
		if err != nil {
			t.Fatal(err)
		}
		w := minimaxF32(t, want)
		if len(got) != len(w) {
			t.Fatalf("%s: %d sigmas, want %d", name, len(got), len(w))
		}
		for i := range w {
			if d := math.Abs(float64(got[i] - w[i])); d > 1.5e-7 {
				t.Errorf("%s: sigma %d is %v, want %v", name, i, got[i], w[i])
			}
		}
	}
	for _, p := range h3Presets {
		ad, err := models.LoadMiniMaxH3LoRA(h3LoRATestDir + p.file)
		if err != nil {
			t.Fatal(err)
		}
		s, err := MiniMaxH3LoRASampling(h3LoRATestDir+p.file, ad)
		if err != nil || s == nil {
			t.Fatalf("%s: %v, %v", p.file, s, err)
		}
		if s.Schedule != p.schedule || s.Forwards != p.forwards || s.VideoShift != p.video || s.AudioShift != p.audio ||
			s.MaxT != p.maxT || s.FinalStep != p.last || s.Task != p.task || !strings.Contains(s.Name, p.name) {
			t.Errorf("%s: %+v", p.file, *s)
		}
		same(p.file, *s, s.VideoShift, ref[p.file+".sigmas"])
		same(p.file+" audio", *s, s.AudioShift, ref[p.file+".asigmas"])
		v, _ := s.Sigmas(s.VideoShift)
		t.Logf("%s: %s, video sigmas %.4f", p.file, s.Name, v)
	}
	for _, n := range []int{3, 6, 8} {
		same(fmt.Sprintf("simple %d", n), MiniMaxH3Sampling{Schedule: "simple", Forwards: n}, 6, ref[fmt.Sprintf("simple.%d", n)])
		same(fmt.Sprintf("uniform %d", n), MiniMaxH3Sampling{Forwards: n}, 12, ref[fmt.Sprintf("uniform.%d", n)])
		same(fmt.Sprintf("pi %d", n), MiniMaxH3Sampling{Schedule: "pi", Forwards: n, MaxT: 1, FinalStep: 0.5}, 12, ref[fmt.Sprintf("pi.%d", n)])
	}
	// The published names that have no fixture.
	plain := &models.MiniMaxH3LoRA{}
	for _, c := range []struct {
		file  string
		n     int
		shift float64
		task  string
	}{{"pika_h3_flex_turbo_2step_draft_ref2va.safetensors", 2, 12, "ref2va"}, {"pika_h3_flex_turbo_8step_hd_fl2va.safetensors", 8, 6, "fl2va"},
		{"pika_h3_flex_turbo_8step_hd_ref2va.safetensors", 8, 12, "ref2va"}, {"pika_h3_flex_turbo_4step_ref2va_lite_r32.safetensors", 4, 12, "ref2va"}} {
		s, err := MiniMaxH3LoRASampling(c.file, plain)
		if err != nil || s == nil || s.Forwards != c.n || s.VideoShift != c.shift || s.Task != c.task || s.Schedule != "simple" {
			t.Errorf("%s: %+v, %v", c.file, s, err)
		}
	}
	if s, err := MiniMaxH3LoRASampling("style.safetensors", plain); s != nil || err != nil {
		t.Errorf("an ordinary LoRA got the schedule %+v, %v", s, err)
	}
}

// A short t2va run per preset on the tiny pipeline, through LoadMiniMaxH3 and
// Generate with nothing set but the adapter, against the reference
// trajectories; the DiT streamed with its AdaLN rows on the host as a small
// card runs it, and resident. CPU and WebGPU (the decoded clip is not
// compared: TestMiniMaxH3PipelineTinyMatchesDiffusers does).
func TestMiniMaxH3FewStepTrajectories(t *testing.T) {
	testfix.Need(t)
	tj, err := hub.Download("MiniMaxAI/MiniMax-H3", "main", "tokenizer/tokenizer.json")
	if err != nil {
		t.Skipf("MiniMax-H3 tokenizer: %v", err)
	}
	in, _, err := safetensors.LoadFiles([]string{testfix.Path("testdata/minimax-h3-tiny.ref.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	ref := h3LoRARef(t)
	prompt := "A red fox runs through snow at dawn, its breath steaming; wind and soft crunching footsteps."
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	for _, dev := range devs {
		for k, pr := range h3Presets {
			if dev.Kind() != device.KindCPU && k != 0 && k != 1 && k != 3 { // a decode takes seconds there: one per publisher
				continue
			}
			low := k%2 == 0
			p, err := LoadMiniMaxH3(testfix.Path("testdata/minimax-h3-tiny-pipe"), dev, MiniMaxH3LoadOptions{TokenizerJSON: tj,
				Loras: []FluxLoRA{{Path: h3LoRATestDir + pr.file, Scale: 1}}, PiBase: h3LoRATestDir + "pi-h3-base.safetensors",
				StreamBlocks: low, HostAdaLN: low})
			if err != nil {
				t.Fatalf("%s: %v", pr.file, err)
			}
			steps := 0
			r, err := p.Generate(MiniMaxH3Options{Prompt: prompt, Width: 64, Height: 32, Frames: 22,
				VideoNoise: in["t2va_noise_v"], AudioNoise: in["t2va_noise_a"], OnStep: func(_, n int) { steps = n }})
			if err != nil {
				t.Fatalf("%s: %v", pr.file, err)
			}
			if steps != pr.forwards {
				t.Errorf("%s: %d transformer forwards, want %d", pr.file, steps, pr.forwards)
			}
			name := fmt.Sprintf("%v %s", dev, pr.file)
			if md := minimaxDiff(t, name+" video latents", r.Latents, ref[pr.file+".latents"]); md > 1e-4 {
				t.Errorf("%s: video latents differ by %.3g", name, md)
			}
			if md := minimaxDiff(t, name+" audio latents", r.AudioLatents, ref[pr.file+".audio_latents"]); md > 1e-4 {
				t.Errorf("%s: audio latents differ by %.3g", name, md)
			}
		}
	}
}

// Files that do not go with the run are refused before the model loads.
func TestMiniMaxH3LoRALoadRefusals(t *testing.T) {
	copyTo := func(src, name string) string {
		raw, err := os.ReadFile(h3LoRATestDir + src)
		if err != nil {
			t.Fatal(err)
		}
		p := filepath.Join(testtmp.Dir(t), name)
		if err := os.WriteFile(p, raw, 0o644); err != nil {
			t.Fatal(err)
		}
		return p
	}
	pi := h3LoRATestDir + "pi/pi_h3_1_5_4step_adapter/diffusion_pytorch_model.safetensors"
	larry := h3LoRATestDir + "larry/minimax_h3_turbo_v4_step600_ema.safetensors"
	base := h3LoRATestDir + "pi-h3-base.safetensors"
	for _, c := range []struct {
		name, want string
		o          MiniMaxH3LoadOptions
	}{
		{"fl2va file with references", "fl2va", MiniMaxH3LoadOptions{Ref: true, Loras: []FluxLoRA{{larry, 1}}}},
		{"ref2va file without", "ref2va", MiniMaxH3LoadOptions{Loras: []FluxLoRA{{copyTo("pika/pika_h3_flex_turbo_4step_fl2va_lite_r32.safetensors",
			"pika_h3_flex_turbo_4step_ref2va_lite_r32.safetensors"), 1}}}},
		{"pi-H3 at 0.8", "strength 1", MiniMaxH3LoadOptions{PiBase: base, Loras: []FluxLoRA{{pi, 0.8}}}},
		{"pi-H3 with references", "references", MiniMaxH3LoadOptions{Ref: true, Transformer: "x", PiBase: base, Loras: []FluxLoRA{{pi, 1}}}},
		{"pi-H3 renamed", "folder or name", MiniMaxH3LoadOptions{PiBase: base, Loras: []FluxLoRA{{copyTo("pi/pi_h3_4step_adapter/diffusion_pytorch_model.safetensors", "x.safetensors"), 1}}}},
		{"a FLUX LoRA", "MiniMax-H3", MiniMaxH3LoadOptions{Loras: []FluxLoRA{{"testdata/flux-tiny-lora.safetensors", 1}}}},
	} {
		if _, err := LoadMiniMaxH3("no-such-model", device.CPU(), c.o); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: %v, want an error about %q", c.name, err, c.want)
		}
	}
}

// MiniMaxH3RefRows / MiniMaxH3ClipRows against a packed layout: an image
// reference's rows are its latent patches plus its vision block.
func TestMiniMaxH3RowCounts(t *testing.T) {
	for _, c := range []struct{ w, h, short, tw, th int }{{1920, 1080, 0, 3648, 2048}, {1000, 2000, 1024, 1024, 2048}, {640, 480, 768, 1024, 768}} {
		tw, th, rows, err := MiniMaxH3RefRows(c.w, c.h, c.short)
		if err != nil || tw != c.tw || th != c.th {
			t.Fatalf("%+v: %dx%d, %v", c, tw, th, err)
		}
		clip, err := MiniMaxH3ClipRows(1344, 768, 124)
		if err != nil {
			t.Fatal(err)
		}
		vision := tw * th / 1024 // in the text part, between its two markers
		l, _, _, err := MiniMaxH3PackRef2VA(make([]int, vision+2), []h3RefBlock{{Kind: "image", F: 1, H: th / 16, W: tw / 16}},
			37, 48, 84, 207, 2, 2)
		if err != nil {
			t.Fatal(err)
		}
		if l.S() != clip+rows {
			t.Errorf("%+v: %d + %d rows, the layout has %d", c, clip, rows, l.S())
		}
	}
	if _, _, _, err := MiniMaxH3RefRows(100, 500, 768); err == nil {
		t.Error("a 1:5 reference was accepted")
	}
}
