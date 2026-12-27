package engine

import (
	"context"
	"strings"
	"testing"
)

type fakeGen struct {
	reply string
	got   []Message
	opts  GenOpts
}

func (f *fakeGen) Generate(_ context.Context, msgs []Message, opts GenOpts, _ func(string)) (string, Stats, error) {
	f.got, f.opts = msgs, opts
	return f.reply, Stats{}, nil
}

// Each pipeline's rewriter builds its official conversation, decodes
// greedily, and its reply is cleaned (reasoning, labels, quotes) and
// finished as the source does (Qwen-Image: one line + its suffix).
func TestRewriteStyles(t *testing.T) {
	ctx := context.Background()
	for _, c := range []struct {
		class, reply, want string
		check              func(t *testing.T, m []Message)
	}{
		{"Flux2KleinPipeline", "<think>plan</think>\n\"A red fox in snow.\"", "A red fox in snow.", func(t *testing.T, m []Message) {
			if m[0].Role != "system" || !strings.HasPrefix(m[0].Content, "You are an expert prompt engineer for FLUX.2") || m[1].Content != "a fox" {
				t.Errorf("FLUX.2 conversation %+v", m)
			}
		}},
		{"QwenImage21Pipeline", "Rewritten Prompt: A fox.\nSnow falls.", "A fox. Snow falls.Ultra HD, 4K, cinematic composition", func(t *testing.T, m []Message) {
			if m[0].Content != "You are a helpful assistant." || !strings.HasSuffix(m[1].Content, "User Input: a fox\n\n Rewritten Prompt:") ||
				!strings.HasPrefix(strings.TrimSpace(m[1].Content), "You are a Prompt optimizer") {
				t.Errorf("Qwen-Image conversation %q", m[1].Content[len(m[1].Content)-60:])
			}
		}},
		{"ZImagePipeline", "一只红狐狸", "一只红狐狸", func(t *testing.T, m []Message) {
			if !strings.HasSuffix(strings.TrimSpace(m[0].Content), "用户输入 prompt: a fox") || m[1].Content != " " {
				t.Errorf("Z-Image conversation: system ends %q, user %q", m[0].Content[len(m[0].Content)-30:], m[1].Content)
			}
		}},
		{"StableDiffusionXLPipeline", "A fox, detailed.", "A fox, detailed.", func(t *testing.T, m []Message) {
			if m[0].Content != rewriteGeneric {
				t.Error("SDXL: not the generic instruction")
			}
		}},
	} {
		g := &fakeGen{reply: c.reply}
		st := RewriteStyleFor(c.class, false)
		got, err := RewritePrompt(ctx, g, st, "a fox", 0)
		if err != nil {
			t.Fatal(err)
		}
		if got != c.want {
			t.Errorf("%s: %q, want %q", c.class, got, c.want)
		}
		if g.opts.Temperature != 0 || g.opts.MaxTokens != 512 {
			t.Errorf("%s: options %+v (greedy, 512 tokens)", c.class, g.opts)
		}
		c.check(t, g.got)
	}
	if st := RewriteStyleFor("Flux2Pipeline", true); !strings.Contains(st.Messages("x")[0].Content, "image-editing expert") {
		t.Error("FLUX.2 editing rewriter not picked")
	}
	if _, err := RewritePrompt(ctx, &fakeGen{reply: "<think>only thinking"}, RewriteStyleFor("ZImagePipeline", false), "x", 0); err == nil {
		t.Error("an empty rewrite should be an error")
	}
}

// A real (tiny, random) ChatML model from engine/testdata/tiny-chat
// (scripts/verify/make_tiny_chat.py) rewrites through the engine: the
// same prompt gives the same rewrite (greedy), so the image pipelines'
// prompt caches, keyed on the final text, hit again.
func TestRewriteTinyChatModel(t *testing.T) {
	m, err := Load(Spec{ID: "tiny-chat", Repo: "testdata/tiny-chat", DType: "f32", Device: "cpu"})
	if err != nil {
		t.Fatal(err)
	}
	st := RewriteStyleFor("Flux2KleinPipeline", false)
	a, err := RewritePrompt(context.Background(), m, st, "a red fox", 24)
	if err != nil {
		t.Fatal(err)
	}
	b, err := RewritePrompt(context.Background(), m, st, "a red fox", 24)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("family %s; rewrite %q", m.Spec.Family, a)
	if a != b || a == "" {
		t.Errorf("rewrites %q and %q", a, b)
	}
}
