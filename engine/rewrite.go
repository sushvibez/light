package engine

import (
	"context"
	"errors"
	"regexp"
	"strings"
)

// Generator is what RewritePrompt needs of a chat model (*Model,
// *Runtime, a Lease).
type Generator interface {
	Generate(ctx context.Context, msgs []Message, opts GenOpts, onToken func(string)) (string, Stats, error)
}

// RewriteStyle is how an image pipeline's official prompt rewriter talks to
// its chat model: a system message, the user turn built around the
// prompt, and what is done to the reply.
type RewriteStyle struct {
	Name string // where the instructions come from (shown to users)
	// Messages builds the conversation for a prompt.
	Messages func(prompt string) []Message
	// Suffix is appended to the reply (Qwen-Image's "magic prompt").
	Suffix string
	// OneLine joins the reply's lines with spaces (Qwen-Image).
	OneLine bool
	// NoThink asks a reasoning chat model for a direct answer
	// (GenOpts.NoThink).
	NoThink bool
}

// rewriteGeneric is Light's own instruction for pipelines without an
// official rewriter (SD 1.5 / SDXL / SD3 / FLUX.1).
const rewriteGeneric = `You rewrite short prompts for a text-to-image model into one detailed image description. Keep the subject, count, actions and any quoted text exactly as given; add concrete visual detail: composition, setting, lighting, colours, materials, style. Write plain descriptive prose, at most 120 words, with no lists, no commentary and no quality tags. Output only the rewritten prompt.`

// RewriteStyleFor picks the rewriter for a pipeline class (a
// model_index.json _class_name); edit selects FLUX.2's editing variant
// when reference images are given.
func RewriteStyleFor(class string, edit bool) RewriteStyle {
	sys := func(name, system string) RewriteStyle {
		return RewriteStyle{Name: name, Messages: func(p string) []Message {
			return []Message{{Role: "system", Content: system}, {Role: "user", Content: p}}
		}}
	}
	switch class {
	case "Flux2KleinPipeline", "Flux2Pipeline":
		if edit {
			return sys("FLUX.2 prompt upsampling (image editing)", rewriteFlux2I2I)
		}
		return sys("FLUX.2 prompt upsampling", rewriteFlux2T2I)
	case "Flux3ModularPipeline":
		// No FLUX 3 rewriter is published; its model wants full scene
		// captions, which FLUX.2's upsampling instruction writes.
		return sys("FLUX.2 prompt upsampling (for FLUX 3)", rewriteFlux2T2I)
	case "QwenImage21Pipeline", "QwenImagePipeline":
		return RewriteStyle{Name: "Qwen-Image prompt polishing", OneLine: true, Suffix: "Ultra HD, 4K, cinematic composition",
			Messages: func(p string) []Message {
				return []Message{{Role: "system", Content: "You are a helpful assistant."},
					{Role: "user", Content: rewriteQwenImage + "\n\nUser Input: " + strings.TrimSpace(p) + "\n\n Rewritten Prompt:"}}
			}}
	case "ZImagePipeline":
		return RewriteStyle{Name: "Z-Image prompt enhancer", Messages: func(p string) []Message {
			return []Message{{Role: "system", Content: strings.Replace(rewriteZImage, "{prompt}", p, 1)}, {Role: "user", Content: " "}}
		}}
	}
	return sys("Light's generic rewriter", rewriteGeneric)
}

var thinkBlock = regexp.MustCompile(`(?s)<think>.*?</think>`)

// CleanRewrite is a chat reply reduced to the prompt: reasoning blocks
// (<think>…</think>, an unclosed one dropped whole) and a
// "Rewritten Prompt:" label removed, surrounding quotes stripped, then the
// style's joining and suffix.
func CleanRewrite(reply string, st RewriteStyle) string {
	s := thinkBlock.ReplaceAllString(reply, "")
	if i := strings.Index(s, "<think>"); i >= 0 {
		s = s[:i]
	}
	s = strings.TrimSpace(s)
	for _, label := range []string{"Rewritten Prompt:", "Revised prompt:", "Prompt:"} {
		if len(s) >= len(label) && strings.EqualFold(s[:len(label)], label) {
			s = strings.TrimSpace(s[len(label):])
		}
	}
	if len(s) >= 2 && (s[0] == '"' && s[len(s)-1] == '"') {
		s = strings.TrimSpace(s[1 : len(s)-1])
	}
	if st.OneLine {
		s = strings.ReplaceAll(s, "\n", " ")
	}
	return s + st.Suffix
}

// RewritePrompt expands prompt with g in style st, greedily (the same
// prompt always gives the same rewrite, so the pipelines' prompt caches
// keep working); maxTokens 0 is 512. An empty result is an error.
func RewritePrompt(ctx context.Context, g Generator, st RewriteStyle, prompt string, maxTokens int) (string, error) {
	if maxTokens <= 0 {
		maxTokens = 512
	}
	reply, _, err := g.Generate(ctx, st.Messages(prompt), GenOpts{MaxTokens: maxTokens, NoThink: st.NoThink}, nil)
	if err != nil {
		return "", err
	}
	out := CleanRewrite(reply, st)
	if strings.TrimSpace(strings.TrimSuffix(out, st.Suffix)) == "" {
		return "", errors.New("rewrite: the chat model returned no prompt")
	}
	return out, nil
}
