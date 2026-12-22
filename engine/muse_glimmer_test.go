package engine

import (
	"encoding/json"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"testing"

	"github.com/sushvibez/light/chattemplate"
	"github.com/sushvibez/light/tokenizer"
)

// Muse Glimmer 1.5's chat template with one image, tokenized and expanded
// as multimodalMuseGlimmer does, gives the ids of transformers'
// MuseGlimmerProcessor (a 4x6-patch image: 6 merged tokens). The template's
// current date is taken from the reference so the test does not age.
func TestMuseGlimmer15ImagePromptMatchesTransformers(t *testing.T) {
	const repo = "meta-models/Muse-Glimmer-1.5-30B"
	home, _ := os.UserHomeDir()
	files, _ := filepath.Glob(filepath.Join(home, ".cache/huggingface/hub/models--meta-models--Muse-Glimmer-1.5-30B/snapshots/*/tokenizer.json"))
	if len(files) == 0 {
		t.Skip(repo + " tokenizer not in HF cache")
	}
	os.Setenv("HF_HUB_OFFLINE", "1")
	var ref struct {
		Text string
		IDs  []int64
		Grid [3]int
	}
	raw, err := os.ReadFile("testdata/muse-glimmer-15/prompt.json")
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	tok, err := tokenizer.Load(files[0])
	if err != nil {
		t.Fatal(err)
	}
	ct, err := hfChatTemplate(repo)
	if err != nil {
		t.Fatal(err)
	}
	msgs := []chattemplate.Message{{Role: "user", Content: "What is in this picture?", Images: 1}}
	text, err := ct.Render(msgs, chattemplate.Options{AddGenerationPrompt: true})
	if err != nil {
		t.Fatal(err)
	}
	date := regexp.MustCompile(`Current date: [0-9-]+\.`)
	text = date.ReplaceAllString(text, date.FindString(ref.Text))
	if text != ref.Text {
		t.Fatalf("rendered %q\nwant     %q", text, ref.Text)
	}
	ids := tok.Encode(text)
	patch, start, end := tok.TokenToID(museImageToken), tok.TokenToID(museImageStart), tok.TokenToID(museImageEnd)
	got, err := museExpandImages(ids, int32(patch), int32(start), int32(end), []int{ref.Grid[1] * ref.Grid[2] / 4})
	if err != nil {
		t.Fatal(err)
	}
	want := ref.IDs
	if len(want) > 1 && want[0] == want[1] { // the processor adds a BOS before the template's own
		want = want[1:]
	}
	if !slices.Equal(got, want) {
		t.Fatalf("ids %v\nwant %v", got, want)
	}
}
