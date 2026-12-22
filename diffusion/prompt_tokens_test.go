package diffusion

import (
	"github.com/sushvibez/light/internal/testfix"
	"github.com/sushvibez/light/internal/testtmp"
	"os"
	"strings"
	"testing"
)

func TestPromptTokens(t *testing.T) {
	testfix.Need(t)
	home, _ := os.UserHomeDir()
	cached := func(repo string) bool { // only repos already in the Hub cache: no downloads from a test
		_, err := os.Stat(home + "/.cache/huggingface/hub/models--" + strings.ReplaceAll(repo, "/", "--"))
		return err == nil
	}
	for _, c := range []struct {
		repo    string
		limit   int // 0: a chat template takes part of the 512
		encoder string
		short   int // most tokens "a red bicycle" may take
	}{
		{testfix.Path("testdata/flux-tiny-pipe"), 511, "T5-XXL", 20},    // a tiny vocabulary
		{testfix.Path("testdata/krea2-tiny/pipe"), 507, "Qwen3-VL", 12}, // 512 with the 5-token suffix
		{testfix.Path("testdata/minimax-h3-image-tiny/pipe"), 4096, "Qwen3-VL", 12},
		{"black-forest-labs/FLUX.1-schnell", 511, "T5-XXL", 5},
		{"black-forest-labs/FLUX.2-klein-4B", 0, "Qwen3", 5},
		{"Tongyi-MAI/Z-Image-Turbo", 0, "Qwen3", 5},
		{"runwayml/stable-diffusion-v1-5", 75, "CLIP", 5},
	} {
		if _, err := os.Stat(c.repo); err != nil && !cached(c.repo) {
			t.Logf("skip %s: not here", c.repo)
			continue
		}
		empty, err := PromptTokens(c.repo, "", "")
		if err != nil {
			t.Fatalf("%s: %v", c.repo, err)
		}
		short, _ := PromptTokens(c.repo, "", "a red bicycle")
		long, _ := PromptTokens(c.repo, "", strings.Repeat("a red bicycle leaning on a wall, ", 200))
		t.Logf("%s: %s, limit %d, tokens %d / %d / %d", c.repo, short.Encoder, short.Limit, empty.Tokens, short.Tokens, long.Tokens)
		if empty.Tokens != 0 || short.Tokens < 1 || short.Tokens > c.short || short.Encoder != c.encoder {
			t.Errorf("%s: empty %+v, short %+v", c.repo, empty, short)
		}
		if c.limit != 0 && short.Limit != c.limit {
			t.Errorf("%s: limit %d, want %d", c.repo, short.Limit, c.limit)
		}
		if short.Limit <= 400 || short.Limit > 512 && c.limit == 0 || long.Tokens <= long.Limit {
			if c.limit != 75 || short.Limit != 75 {
				t.Errorf("%s: limit %d, long prompt %d tokens", c.repo, short.Limit, long.Tokens)
			}
		}
	}
	if _, err := PromptTokens(testtmp.Dir(t), "", "x"); err == nil {
		t.Error("a folder without a pipeline must be an error")
	}
}

func TestDefaultsOf(t *testing.T) {
	testfix.Need(t)
	home, _ := os.UserHomeDir()
	for _, c := range []struct {
		repo           string
		w, steps, mult int
		guidance       float32
		used           bool
	}{
		{testfix.Path("testdata/flux-tiny-pipe"), 1024, 4, 16, 0, false},
		{testfix.Path("testdata/flux-fill-tiny-pipe"), 1024, 50, 16, 30, true},
		{testfix.Path("testdata/krea2-tiny/pipe"), 1024, 8, 16, 0, true},
		{testfix.Path("testdata/minimax-h3-image-tiny/pipe"), 2048, 6, 1, 0, false},
		{"black-forest-labs/FLUX.1-dev", 1024, 28, 16, 3.5, true},
		{"black-forest-labs/FLUX.2-klein-4B", 1024, 4, 16, 0, false},
		{"Tongyi-MAI/Z-Image-Turbo", 1024, 8, 16, 0, true},
		{"runwayml/stable-diffusion-v1-5", 512, 50, 8, 7.5, true},
	} {
		if _, err := os.Stat(c.repo); err != nil {
			if _, err := os.Stat(home + "/.cache/huggingface/hub/models--" + strings.ReplaceAll(c.repo, "/", "--")); err != nil {
				t.Logf("skip %s: not here", c.repo)
				continue
			}
		}
		d, err := DefaultsOf(c.repo, "")
		if err != nil {
			t.Fatalf("%s: %v", c.repo, err)
		}
		if d.Width != c.w || d.Height != c.w || d.Steps != c.steps || d.Multiple != c.mult || d.Guidance != c.guidance || d.GuidanceUsed != c.used {
			t.Errorf("%s: %+v", c.repo, d)
		}
	}
}
