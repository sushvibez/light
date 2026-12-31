package engine

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"image"
	"image/color"
	"image/png"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"

	"github.com/sushvibez/light/audio"
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/testfix"
	"github.com/sushvibez/light/internal/testtmp"
	"github.com/sushvibez/light/models"
)

// tinyQwen25Omni is the tiny random Qwen2.5-Omni of models/testdata under
// testdata/qwen25-omni-tok's character tokenizer and the release's chat
// template, in a fresh folder; with it the picture and the clip
// qwen25OmniMedia makes.
func tinyQwen25Omni(t testing.TB, modelDir, tokDir string) string {
	t.Helper()
	dir := testtmp.Dir(t)
	for _, f := range []string{filepath.Join(modelDir, "config.json"), filepath.Join(modelDir, "model.safetensors"),
		filepath.Join(tokDir, "tokenizer.json"), filepath.Join(tokDir, "tokenizer_config.json"), filepath.Join(tokDir, "chat_template.json")} {
		b, err := os.ReadFile(f)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, filepath.Base(f)), b, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	return dir
}

// qwen25OmniMedia is a small gradient picture and 0.6 s of a gliding tone
// at 16 kHz, with their PNG and WAV encodings.
func qwen25OmniMedia(t testing.TB) (img image.Image, clip []float32, pngBytes, wavBytes []byte) {
	t.Helper()
	rgba := image.NewRGBA(image.Rect(0, 0, 56, 40))
	for y := range 40 {
		for x := range 56 {
			rgba.Set(x, y, color.RGBA{uint8(x * 4), uint8(y * 6), uint8((x + y) * 2), 255})
		}
	}
	var pb, wb bytes.Buffer
	if err := png.Encode(&pb, rgba); err != nil {
		t.Fatal(err)
	}
	clip = make([]float32, 9600)
	for i := range clip {
		s := float64(i) / 16000
		clip[i] = float32(0.4 * math.Sin(2*math.Pi*(220+400*s)*s))
	}
	if err := audio.WriteWAV16(&wb, clip, 16000); err != nil {
		t.Fatal(err)
	}
	// The WAV's 16-bit samples, as a reader of the file sees them.
	clip, _, err := audio.DecodeWAV(wb.Bytes())
	if err != nil {
		t.Fatal(err)
	}
	return rgba, clip, pb.Bytes(), wb.Bytes()
}

// A chat request with OpenAI content parts (an image_url and an
// input_audio) answers what Qwen25Omni.Generate does on the processor's
// input for the same conversation: the engine expands the template's
// placeholders, runs the encoders around its decoder and decodes at the
// TMRoPE positions.
func TestQwen25OmniChatImageAudio(t *testing.T) {
	testfix.Need(t)
	dir := tinyQwen25Omni(t, testfix.Path("../models/testdata/qwen25-omni-tiny/model"), "testdata/qwen25-omni-tok")
	img, clip, pngB, wavB := qwen25OmniMedia(t)
	rt := NewRuntime()
	m, err := rt.Load(Spec{ID: "omni", Repo: dir, DType: "f32", Device: "cpu"})
	if err != nil {
		t.Fatal(err)
	}
	srv := httptest.NewServer(OpenAIHandler(rt))
	defer srv.Close()
	const n = 8
	req := map[string]any{"temperature": 0, "max_tokens": n, "messages": []any{map[string]any{"role": "user", "content": []any{
		map[string]any{"type": "image_url", "image_url": map[string]any{"url": "data:image/png;base64," + base64.StdEncoding.EncodeToString(pngB)}},
		map[string]any{"type": "input_audio", "input_audio": map[string]any{"data": base64.StdEncoding.EncodeToString(wavB), "format": "wav"}},
		map[string]any{"type": "text", "text": "what is it?"},
	}}}}
	b, _ := json.Marshal(req)
	resp, err := http.Post(srv.URL+"/v1/chat/completions", "application/json", bytes.NewReader(b))
	if err != nil {
		t.Fatal(err)
	}
	raw, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if resp.StatusCode != 200 {
		t.Fatalf("status %d: %s", resp.StatusCode, raw)
	}
	var got struct {
		Choices []struct {
			Message Message `json:"message"`
		} `json:"choices"`
		Usage struct {
			Prompt int `json:"prompt_tokens"`
		} `json:"usage"`
	}
	if err := json.Unmarshal(raw, &got); err != nil || len(got.Choices) != 1 {
		t.Fatalf("%v: %s", err, raw)
	}

	// The model on its own, on the same rendered prompt.
	msgs := []Message{{Role: "user", Content: "what is it?", Images: []image.Image{img}, Audios: [][]float32{clip}}}
	ids, err := m.PromptIDs(msgs, GenOpts{})
	if err != nil {
		t.Fatal(err)
	}
	ref, err := models.LoadQwen25Omni(dir, device.CPU(), dtype.F32, models.Qwen25OmniLoadOpts{})
	if err != nil {
		t.Fatal(err)
	}
	in, err := ref.ExpandPrompt(toI64(ids), [][]float32{clip}, []image.Image{img})
	if err != nil {
		t.Fatal(err)
	}
	if want := len(in.IDs); got.Usage.Prompt != want {
		t.Errorf("prompt tokens %d, want %d", got.Usage.Prompt, want)
	}
	if len(in.Audio) != 1 || len(in.Images) != 1 {
		t.Fatalf("expanded %d clips, %d images", len(in.Audio), len(in.Images))
	}
	gen, err := ref.Generate(in, models.Qwen25OmniGenOpts{MaxTokens: n})
	if err != nil {
		t.Fatal(err)
	}
	var want []int32
	for _, id := range gen.IDs {
		if m.eos[id] {
			break
		}
		want = append(want, int32(id))
	}
	if s := m.Tok.Decode(want); got.Choices[0].Message.Content != s {
		t.Errorf("reply %q, want %q (tokens %v)", got.Choices[0].Message.Content, s, gen.IDs)
	}
	_, st, err := m.Generate(t.Context(), msgs, GenOpts{MaxTokens: n, IgnoreEOS: true}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(st.IDs) != len(gen.IDs) {
		t.Errorf("engine tokens %v, want %v", st.IDs, gen.IDs)
	} else {
		for i := range st.IDs {
			if int64(st.IDs[i]) != gen.IDs[i] {
				t.Errorf("engine tokens %v, want %v", st.IDs, gen.IDs)
				break
			}
		}
	}
	t.Logf("%d prompt tokens; tokens %v, reply %q", got.Usage.Prompt, gen.IDs, got.Choices[0].Message.Content)

	// A clip to a text-only model is refused.
	bad := []Message{{Role: "user", Content: "x", Audios: [][]float32{clip}}}
	tiny, err := NewRuntime().Load(Spec{ID: "tiny", Repo: "testdata/tiny-chat", DType: "f32", Device: "cpu"})
	if err != nil {
		t.Fatal(err)
	}
	if _, _, err := tiny.Generate(t.Context(), bad, GenOpts{MaxTokens: 2}, nil); err == nil {
		t.Error("audio to a text model: no error")
	}
}
