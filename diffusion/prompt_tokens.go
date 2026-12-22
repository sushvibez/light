package diffusion

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sync"

	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/tokenizer"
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
	case "Krea2Pipeline": // the prefix's 34 tokens are outside the window
		return wrapped("tokenizer/tokenizer.json", func(s string) string { return s + krea2Suffix }, 512, "Qwen3-VL")
	case MiniMaxH3ImageClass:
		return wrapped("tokenizer/tokenizer.json", func(s string) string { return s }, minimaxH3ImageTokens, "Qwen3-VL")
	case MingImageClass: // the whole prompt is read
		c, err := wrapped("mllm/tokenizer.json", mingPrompt, 0, "Ling")
		c.Limit = 0
		return c, err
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
// FLUX 3's modular pipeline by its index file and Ming-Image by its configs.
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
	if IsMingImage(repo) {
		return MingImageClass
	}
	return ""
}

// PipelineDefaults is what a pipeline's Generate uses for options left at
// zero, and the size rule it enforces.
type PipelineDefaults struct {
	Class  string `json:"class"`
	Width  int    `json:"width"`
	Height int    `json:"height"`
	Steps  int    `json:"steps"`
	// Guidance is the default scale; GuidanceUsed is false for checkpoints
	// that take none (step-distilled ones, FLUX 3, Qwen-Image 2.1).
	Guidance     float32 `json:"guidance"`
	GuidanceUsed bool    `json:"guidance_used"`
	// Multiple is what width and height must be multiples of.
	Multiple int `json:"multiple"`
	// Note says what a zero or a special value means, when not obvious.
	Note string `json:"note,omitempty"`
}

// DefaultsOf reads the defaults of the pipeline in repo from its config
// files alone (class "" = from the model index), matching what each
// pipeline's Generate fills in.
func DefaultsOf(repo, class string) (PipelineDefaults, error) {
	if class == "" {
		class = promptClass(repo)
	}
	readJSON := func(rel string, v any) bool {
		p, err := repoFile(repo, rel)
		if err != nil {
			return false
		}
		b, err := os.ReadFile(p)
		return err == nil && json.Unmarshal(b, v) == nil
	}
	d := PipelineDefaults{Class: class, Width: 1024, Height: 1024, Multiple: 16}
	switch class {
	case "FluxPipeline", "FluxFillPipeline", "FluxKontextPipeline", "FluxControlPipeline":
		var c struct {
			GuidanceEmbeds bool `json:"guidance_embeds"`
			In             int  `json:"in_channels"`
			Out            int  `json:"out_channels"`
		}
		readJSON("transformer/config.json", &c)
		switch {
		case !c.GuidanceEmbeds:
			d.Steps, d.Note = 4, "Step-distilled (schnell): 4 steps, no guidance."
		case c.Out != 0 && c.In > c.Out: // Fill
			d.Steps, d.Guidance, d.GuidanceUsed = 50, 30, true
		default:
			d.Steps, d.Guidance, d.GuidanceUsed = 28, 3.5, true
		}
	case "Flux2KleinPipeline", "Flux2Pipeline":
		var idx struct {
			Distilled bool `json:"is_distilled"`
		}
		readJSON("model_index.json", &idx)
		if idx.Distilled {
			d.Steps, d.Note = 4, "Step-distilled: 4 steps, no guidance."
		} else {
			d.Steps, d.Guidance, d.GuidanceUsed = 50, 4, true
		}
	case "ZImagePipeline":
		d.Steps, d.GuidanceUsed, d.Note = 8, true, "Guidance 0 turns classifier-free guidance off, as Turbo expects."
	case "Flux3ModularPipeline":
		d.Steps = 16
	case "Krea2Pipeline":
		var idx krea2Index
		readJSON("model_index.json", &idx)
		d.Steps, d.GuidanceUsed = krea2Steps(idx.Distilled), true
		if idx.Distilled {
			d.Note = "Step-distilled (Turbo): 8 steps, no guidance. Above 0 adds classifier-free guidance against the negative prompt, at twice the time a step."
		} else {
			d.Guidance = krea2Guidance
			d.Note = "Krea-2-Raw's card uses 52 steps at guidance 3.5. Guidance below 0 turns it off."
		}
	case MiniMaxH3ImageClass:
		d.Width, d.Height, d.Multiple, d.Steps = 2048, 2048, 1, 6
		d.Note = "Always 6 steps, no guidance. A size below 2048 x 2048 pixels is generated at that area and resized down."
	case MingImageClass:
		d.Width, d.Height, d.Multiple, d.Steps, d.Guidance, d.GuidanceUsed = 2048, 2048, 1, mingSteps, 1, true
		d.Note = "Distilled: 12 steps, guidance 1 (off); above 1 doubles the time a step. The image is generated at the nearest of the model's own sizes (about 1 or 4 megapixels, sides up to 4:1) and resized."
	case "QwenImage21Pipeline":
		var idx qwenImage21Index
		readJSON("model_index.json", &idx)
		d.Steps, d.Multiple, d.Guidance, d.GuidanceUsed = idx.steps(), 32, 1, true
		d.Note = "Guidance 1 is the model's own setting; above 1 adds classifier-free guidance against the negative prompt, at twice the time a step."
	case "StableDiffusionPipeline":
		d.Width, d.Height, d.Steps, d.Guidance, d.GuidanceUsed, d.Multiple = 512, 512, 50, 7.5, true, 8
	case "StableDiffusionXLPipeline":
		d.Steps, d.Guidance, d.GuidanceUsed, d.Multiple = 30, 5, true, 8
	default:
		return PipelineDefaults{}, fmt.Errorf("%s: no defaults known for pipeline %q", repo, class)
	}
	return d, nil
}
