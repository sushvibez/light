package engine

import (
	"encoding/json"
	"fmt"
	"image"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"testing"

	"github.com/sushvibez/light/chattemplate"
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/npy"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/tokenizer"
)

// The drawn clip of scripts/verify/ref_muse_glimmer_video.py, 6 fps.
const museClipDir = "../models/testdata/muse-glimmer-video/"

func museClipFrames(t *testing.T, path string) []image.Image {
	t.Helper()
	a, err := npy.ReadFile(path, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	T, H, W := a.Dim(0), a.Dim(1), a.Dim(2)
	px := tensor.MustSlice[uint8](a)
	var out []image.Image
	for f := range T {
		im := image.NewRGBA(image.Rect(0, 0, W, H))
		for i := range H * W {
			s := px[(f*H*W+i)*3:]
			im.Pix[4*i], im.Pix[4*i+1], im.Pix[4*i+2], im.Pix[4*i+3] = s[0], s[1], s[2], 255
		}
		out = append(out, im)
	}
	return out
}

// museVideoText is the processor's replacement text of a video layout.
func museVideoText(l museVideoLayout) string {
	var b strings.Builder
	b.WriteString(museVideoStart)
	for i, ts := range l.timestamps {
		b.WriteString(fmt.Sprintf(models.MuseGlimmerFrameTimestampFormat, ts))
		b.WriteString(strings.Repeat(museVideoToken, l.perGroup))
		if i < len(l.timestamps)-1 {
			b.WriteString(museVideoSep)
		} else {
			b.WriteString(museVideoEnd)
		}
	}
	return b.String()
}

// The clip's layout (sampled frames, groups, timestamps) gives the text
// MuseGlimmerProcessor.replace_video_token writes, sampled and with an odd
// frame count padded.
func TestMuseGlimmerVideoLayoutMatchesProcessor(t *testing.T) {
	var ref struct {
		Sampled, Unsampled struct {
			Grid        [3]int
			Replacement string
		}
	}
	raw, err := os.ReadFile(museClipDir + "video.json")
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	frames := museClipFrames(t, museClipDir+"frames.npy")
	cfg := models.MuseGlimmerVisionConfig{PatchSize: 2, PatchTemporal: 2, MergeSize: 2}
	no := false
	for _, c := range []struct {
		name   string
		v      Video
		vc     models.MuseGlimmerVideoConfig
		grid   [3]int
		replac string
	}{
		{"sampled", Video{Frames: frames, FPS: 6}, models.MuseGlimmerVideoConfig{FPS: 2, NumFrames: 600, MaxFrameTokens: 12, TemporalPatch: 2}, ref.Sampled.Grid, ref.Sampled.Replacement},
		{"5 frames", Video{Frames: frames[:5], FPS: 6}, models.MuseGlimmerVideoConfig{FPS: 2, NumFrames: 600, MaxFrameTokens: 12, TemporalPatch: 2, SampleFrames: &no}, ref.Unsampled.Grid, ref.Unsampled.Replacement},
	} {
		_, grid, ts, err := MuseGlimmerVideoInput(c.v, cfg, c.vc)
		if err != nil {
			t.Fatal(err)
		}
		if grid != c.grid {
			t.Fatalf("%s: grid %v, want %v", c.name, grid, c.grid)
		}
		if got := museVideoText(museVideoLayout{timestamps: ts, perGroup: grid[1] * grid[2] / 4}); got != c.replac {
			t.Errorf("%s:\n got %q\nwant %q", c.name, got, c.replac)
		}
	}
}

// Muse Glimmer 1.5's chat template with one video, tokenized and expanded
// as multimodalMuseGlimmer does, gives the ids of transformers'
// MuseGlimmerProcessor with the release's processor settings.
func TestMuseGlimmer15VideoPromptMatchesTransformers(t *testing.T) {
	const repo = "meta-models/Muse-Glimmer-1.5-30B"
	hubDir := os.Getenv("HF_HOME")
	if hubDir == "" {
		home, _ := os.UserHomeDir()
		hubDir = filepath.Join(home, ".cache/huggingface")
	}
	files, _ := filepath.Glob(filepath.Join(hubDir, "hub/models--meta-models--Muse-Glimmer-1.5-30B/snapshots/*/tokenizer.json"))
	if len(files) == 0 {
		t.Skip(repo + " tokenizer not in HF cache")
	}
	os.Setenv("HF_HUB_OFFLINE", "1")
	var ref struct {
		Text string
		IDs  []int64
		Grid [3]int
	}
	raw, err := os.ReadFile("testdata/muse-glimmer-15/prompt_video.json")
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
	msgs := []chattemplate.Message{{Role: "user", Content: "What moves in this clip?", Videos: 1}}
	text, err := ct.Render(msgs, chattemplate.Options{AddGenerationPrompt: true})
	if err != nil {
		t.Fatal(err)
	}
	date := regexp.MustCompile(`Current date: [0-9-]+\.`)
	text = date.ReplaceAllString(text, date.FindString(ref.Text))
	if text != ref.Text {
		t.Fatalf("rendered %q\nwant     %q", text, ref.Text)
	}
	// The release's processor settings, from its processor_config.json.
	vc := models.MuseGlimmerVideoConfig{FPS: 2, NumFrames: 600, MaxFrameTokens: 256, TemporalPatch: 2}
	cfg := models.MuseGlimmerVisionConfig{PatchSize: 14, PatchTemporal: 2, MergeSize: 2}
	_, grid, ts, err := MuseGlimmerVideoInput(Video{Frames: museClipFrames(t, museClipDir+"frames.npy"), FPS: 6}, cfg, vc)
	if err != nil {
		t.Fatal(err)
	}
	if grid != ref.Grid {
		t.Fatalf("grid %v, want %v", grid, ref.Grid)
	}
	k, err := museTokens(tok)
	if err != nil {
		t.Fatal(err)
	}
	got, err := museExpand(tok.Encode(text), k, nil, []museVideoLayout{{timestamps: ts, perGroup: grid[1] * grid[2] / 4}}, tok)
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
