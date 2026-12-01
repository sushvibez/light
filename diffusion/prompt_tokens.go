package diffusion

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sync"

	"light/hub"
	"light/tokenizer"
)

// PromptCount is how much of a pipeline's prompt window a prompt takes.
type PromptCount struct {
	// Tokens is the prompt's own token count (the chat template or the
	// special tokens a pipeline wraps around it are not counted).
	Tokens int `json:"tokens"`
	// Limit is the room for the prompt: the pipeline's sequence length
	// less what it adds itself. Tokens past it are cut off. 0 = no limit.
	Limit int `json:"limit"`
	// Encoder names the tokenizer's text encoder ("T5-XXL", "Qwen3", ...).
	Encoder string `json:"encoder"`
	// Note, when set, is a second, smaller window worth knowing about.
	Note string `json:"note,omitempty"`
}

var promptToks sync.Map // path -> tokenizer.Tokenizer or *tokenizer.CLIPTokenizer

// repoFile is a small file of a pipeline: in the folder, or from the Hub
// cache (fetched if missing; never the weights).
func repoFile(repo, rel string) (string, error) {
	if st, err := os.Stat(repo); err == nil && st.IsDir() {
		return filepath.Join(repo, filepath.FromSlash(rel)), nil
	}
	return hub.Download(repo, "main", rel)
}

func promptTokenizer(repo, rel string) (tokenizer.Tokenizer, error) {
	p, err := repoFile(repo, rel)
	if err != nil {
		return nil, err
	}
	if t, ok := promptToks.Load(p); ok {
		return t.(tokenizer.Tokenizer), nil
	}
	t, err := tokenizer.Load(p)
	if err != nil {
		return nil, err
	}
	promptToks.Store(p, t)
	return t, nil
}

func promptCLIP(repo, sub string) (*tokenizer.CLIPTokenizer, error) {
	vp, err := repoFile(repo, sub+"/vocab.json")
	if err != nil {
		return nil, err
	}
	if t, ok := promptToks.Load(vp); ok {
		return t.(*tokenizer.CLIPTokenizer), nil
	}
	mp, err := repoFile(repo, sub+"/merges.txt")
	if err != nil {
		return nil, err
	}
	v, err := os.Open(vp)
	if err != nil {
		return nil, err
	}
	defer v.Close()
	m, err := os.Open(mp)
	if err != nil {
		return nil, err
	}
	defer m.Close()
	t, err := tokenizer.LoadCLIPTokenizer(v, m)
	if err != nil {
		return nil, err
	}
	promptToks.Store(vp, t)
	return t, nil
}

// clipCount is the number of BPE pieces of text (without BOS / EOS).
func clipCount(t *tokenizer.CLIPTokenizer, text string) int {
	ids := t.Encode(text, 4096)
	for i := 1; i < len(ids); i++ {
		if ids[i] == t.EOS() {
			return i - 1
		}
	}
	return len(ids) - 1
}

// PromptTokens counts prompt against the prompt window of the pipeline in
// repo (a Hub repo in the cache or a folder), reading only its tokenizer:
// the same tokenization, template and default sequence length the
// pipeline's Generate applies. class is the pipeline class when known
// ("" = read it from the repo's model index).
func PromptTokens(repo, class, prompt string) (PromptCount, error) {
	if class == "" {
		class = promptClass(repo)
	}
	// wrapped counts a chat-templated prompt: the template's own tokens
	// come off both the count and the window.
	wrapped := func(rel string, tmpl func(string) string, window int, enc string) (PromptCount, error) {
		t, err := promptTokenizer(repo, rel)
		if err != nil {
			return PromptCount{}, err
		}
		own := len(t.Encode(tmpl("")))
		return PromptCount{Tokens: max(len(t.Encode(tmpl(prompt)))-own, 0), Limit: max(window-own, 0), Encoder: enc}, nil
	}
	switch class {
	case "FluxPipeline", "FluxFillPipeline", "FluxKontextPipeline", "FluxControlPipeline":
		t, err := promptTokenizer(repo, "tokenizer_2/tokenizer.json")
		if err != nil {
			return PromptCount{}, err
		}
		c := PromptCount{Tokens: len(t.Encode(prompt)), Limit: 511, Encoder: "T5-XXL"} // 512 with </s>
		if ct, err := promptCLIP(repo, "tokenizer"); err == nil {
			if n := clipCount(ct, prompt); n > 75 {
				c.Note = fmt.Sprintf("CLIP-L (the pooled embedding) reads only the first 75 of its %d tokens", n)
			}
		}
		return c, nil
	case "Flux2KleinPipeline":
		return wrapped("tokenizer/tokenizer.json", qwen3Prompt, 512, "Qwen3")
	case "Flux2Pipeline":
		return wrapped("tokenizer/tokenizer.json", mistralFlux2Prompt, 512, "Mistral-Small-3")
	case "ZImagePipeline":
		return wrapped("tokenizer/tokenizer.json", qwen3ThinkingPrompt, 512, "Qwen3")
	case "Flux3ModularPipeline":
		return wrapped("text_encoder/tokenizer.json", qwen3VLPrompt, 8192, "Qwen3-VL")
	case "QwenImage21Pipeline":
		t, err := promptTokenizer(repo, "processor/tokenizer.json")
		if err != nil {
			return PromptCount{}, err
		}
		return PromptCount{Tokens: len(t.Encode(prompt)), Encoder: "Qwen-VL"}, nil // the whole prompt is read
	case "StableDiffusionPipeline", "StableDiffusionXLPipeline":
		t, err := promptCLIP(repo, "tokenizer")
		if err != nil {
			return PromptCount{}, err
		}
		return PromptCount{Tokens: clipCount(t, prompt), Limit: 75, Encoder: "CLIP"}, nil // 77 with BOS / EOS
	}
	return PromptCount{}, fmt.Errorf("%s: no prompt window known for pipeline %q", repo, class)
}

// promptClass reads the pipeline class from model_index.json, or names
// FLUX 3's modular pipeline by its index file.
func promptClass(repo string) string {
	if p, err := repoFile(repo, "model_index.json"); err == nil {
		if b, err := os.ReadFile(p); err == nil {
			var idx struct {
				Class string `json:"_class_name"`
			}
			if json.Unmarshal(b, &idx) == nil && idx.Class != "" {
				return idx.Class
			}
		}
	}
	if p, err := repoFile(repo, "modular_model_index.json"); err == nil {
		if _, err := os.Stat(p); err == nil {
			return "Flux3ModularPipeline"
		}
	}
	return ""
}
