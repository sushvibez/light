package diffusion

import (
	"github.com/sushvibez/light/internal/testfix"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/safetensors"
)

const h3AnyFlowDir = "testdata/minimax-h3-anyflow/"

// A 4-step t2va run with a random AnyFlow 2.0 adapter on the tiny pipeline,
// through LoadMiniMaxH3 and Generate with nothing set but the adapter,
// against AnyFlow's own head and scheduler
// (scripts/verify/ref_minimax_h3_anyflow.py); resident and streamed with the
// AdaLN rows on the host. CPU and WebGPU.
func TestMiniMaxH3AnyFlowTrajectory(t *testing.T) {
	testfix.Need(t)
	tj, err := hub.Download("MiniMaxAI/MiniMax-H3", "main", "tokenizer/tokenizer.json")
	if err != nil {
		t.Skipf("MiniMax-H3 tokenizer: %v", err)
	}
	in, _, err := safetensors.LoadFiles([]string{testfix.Path("testdata/minimax-h3-tiny.ref.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	ref, _, err := safetensors.LoadFiles([]string{h3AnyFlowDir + "ref.safetensors"}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	file := h3AnyFlowDir + "anyflow2_h3_t2va_33b_4step_bf16.safetensors"
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	prompt := "A red fox runs through snow at dawn, its breath steaming; wind and soft crunching footsteps."
	for _, dev := range devs {
		for _, low := range []bool{false, true} {
			p, err := LoadMiniMaxH3(testfix.Path("testdata/minimax-h3-tiny-pipe"), dev, MiniMaxH3LoadOptions{TokenizerJSON: tj,
				Loras: []FluxLoRA{{Path: file, Scale: 1}}, StreamBlocks: low, HostAdaLN: low})
			if err != nil {
				t.Fatal(err)
			}
			if s := p.Sampling; s == nil || !s.AnyFlow || s.Forwards != 4 || s.Task != "fl2va" || s.FinalStep != 0.5 {
				t.Fatalf("sampling %+v", s)
			}
			steps := 0
			r, err := p.Generate(MiniMaxH3Options{Prompt: prompt, Width: 64, Height: 32, Frames: 22,
				VideoNoise: in["t2va_noise_v"], AudioNoise: in["t2va_noise_a"], OnStep: func(_, n int) { steps = n }})
			if err != nil {
				t.Fatal(err)
			}
			if steps != 4 {
				t.Errorf("%d transformer forwards, want 4", steps)
			}
			if w := minimaxF32(t, ref["t2va.sigmas"]); len(r.Sigmas) != len(w) {
				t.Errorf("sigmas %v, want %v", r.Sigmas, w)
			} else {
				for i, s := range r.Sigmas {
					if d := s - w[i]; d > 1e-6 || d < -1e-6 {
						t.Errorf("sigma %d: %g, want %g", i, s, w[i])
					}
				}
			}
			name := dev.String()
			if low {
				name += " streamed"
			}
			if md := minimaxDiff(t, name+" video latents", r.Latents, ref["t2va.latents"]); md > 1e-4 {
				t.Errorf("%s: video latents differ by %.3g", name, md)
			}
			if md := minimaxDiff(t, name+" audio latents", r.AudioLatents, ref["t2va.audio_latents"]); md > 1e-4 {
				t.Errorf("%s: audio latents differ by %.3g", name, md)
			}
		}
	}
}
