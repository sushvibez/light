package cli

import (
	"image"
	"image/color"
	"image/png"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/sushvibez/light/audio"
	"github.com/sushvibez/light/engine"
	"github.com/sushvibez/light/internal/testfix"
	"github.com/sushvibez/light/internal/testtmp"
)

// light run -image -audio on the tiny random Qwen2.5-Omni (under
// engine/testdata/qwen25-omni-tok's character tokenizer) prints the reply
// the chat engine gives the same turn.
func TestRunQwen25OmniImageAudioTiny(t *testing.T) {
	testfix.Need(t)
	dir := testtmp.Dir(t)
	model, tok := testfix.Path("../models/testdata/qwen25-omni-tiny/model"), "../engine/testdata/qwen25-omni-tok"
	for _, f := range []string{filepath.Join(model, "config.json"), filepath.Join(model, "model.safetensors"),
		filepath.Join(tok, "tokenizer.json"), filepath.Join(tok, "tokenizer_config.json"), filepath.Join(tok, "chat_template.json")} {
		b, err := os.ReadFile(f)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, filepath.Base(f)), b, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	media := testtmp.Dir(t)
	img := image.NewRGBA(image.Rect(0, 0, 56, 40))
	for y := range 40 {
		for x := range 56 {
			img.Set(x, y, color.RGBA{uint8(x * 4), uint8(y * 6), uint8((x + y) * 2), 255})
		}
	}
	pngPath, wavPath := filepath.Join(media, "a.png"), filepath.Join(media, "a.wav")
	f, err := os.Create(pngPath)
	if err != nil {
		t.Fatal(err)
	}
	if err := png.Encode(f, img); err != nil {
		t.Fatal(err)
	}
	f.Close()
	clip := make([]float32, 9600)
	for i := range clip {
		s := float64(i) / 16000
		clip[i] = float32(0.4 * math.Sin(2*math.Pi*(220+400*s)*s))
	}
	if err := writeWAVAt(wavPath, clip, 16000); err != nil {
		t.Fatal(err)
	}

	out := runLight(t, cmdRun, "-device", "cpu", "-dtype", "f32", "-temp", "0", "-max-tokens", "8",
		"-image", pngPath, "-audio", wavPath, dir, "what is it?")

	rt := engine.NewRuntime()
	m, err := rt.Load(engine.Spec{ID: "omni", Repo: dir, DType: "f32", Device: "cpu"})
	if err != nil {
		t.Fatal(err)
	}
	pic, err := engine.LoadImage(pngPath)
	if err != nil {
		t.Fatal(err)
	}
	samples, _, err := audio.ReadWAV(wavPath)
	if err != nil {
		t.Fatal(err)
	}
	msgs := []engine.Message{{Role: "user", Content: "what is it?", Images: []image.Image{pic}, Audios: [][]float32{samples}}}
	want, st, err := m.Generate(t.Context(), msgs, engine.GenOpts{MaxTokens: 8}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if strings.TrimRight(out, "\n") != strings.TrimRight(want, "\n") {
		t.Errorf("light run printed %q, the engine replies %q", out, want)
	}
	if st.PromptTokens < 60 {
		t.Errorf("%d prompt tokens: the image and clip were not expanded", st.PromptTokens)
	}
	t.Logf("%d prompt tokens, reply %q", st.PromptTokens, want)

	// -video is refused, not dropped.
	if err := cmdRun([]string{"-device", "cpu", "-video", wavPath, dir, "x"}); err == nil || !strings.Contains(err.Error(), "video") {
		t.Errorf("-video: %v", err)
	}
}
