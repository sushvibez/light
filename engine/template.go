package engine

import (
	"image"
	"strings"

	"github.com/sushvibez/light/chattemplate"
	"github.com/sushvibez/light/tokenizer"
)

// Message is one chat turn. Role is "system", "user" or "assistant".
type Message struct {
	Role    string `json:"role"`
	Content string `json:"content"`
	// Images attached to the turn (shown before the text). Decoded from
	// OpenAI-style content parts ({"type": "image_url"}) by UnmarshalJSON.
	Images []image.Image `json:"-"`
	// Videos attached to the turn (after the images, before the text);
	// for the models that take video (Muse Glimmer 1.5).
	Videos []Video `json:"-"`
	// Audios are clips attached to the turn (after the videos, before the
	// text), each 16 kHz mono samples; for the models that hear
	// (Qwen2.5-Omni). Decoded from {"type": "input_audio"} parts.
	Audios [][]float32 `json:"-"`
}

// Video is a clip for Message.Videos: its frames, all one size, and its
// frame rate (0: unknown; the processor then assumes 24). The model samples
// the frames it reads: from Frames (every frame of the clip), or, when
// Frames is nil, from Source, a clip of Total frames.
type Video struct {
	Frames []image.Image
	FPS    float64
	Total  int
	Source VideoSource
}

// VideoSource decodes the frames at the given indices (ascending) of a clip.
type VideoSource interface {
	ReadFrames(indices []int) ([]image.Image, error)
}

// Template renders a conversation into the prompt string a model family
// was trained on, ending with the assistant prefix so generation starts at
// the reply. When the checkpoint ships a chat_template (HF
// tokenizer_config.json / chat_template.jinja, or GGUF
// tokenizer.chat_template) that renders, Load executes it through
// light/chattemplate (Source "jinja", byte-identical to transformers'
// apply_chat_template); otherwise the hand-ported family template below is
// used (Source "builtin").
type Template struct {
	Family string
	Render func(msgs []Message) string
	// Stop lists extra end-of-turn strings whose ids are added to EOS.
	Stop []string
	// Encode, when set, gives the prompt's token ids directly, under the
	// request's thinking settings (Qwen4: one tokenization of Render's text
	// would take control tokens written by a user for real ones).
	Encode func(msgs []Message, o GenOpts) ([]int32, error)
	// Source is "jinja", "builtin" or "qwen4".
	Source string
	// Jinja is the model's compiled chat template when Source is "jinja".
	Jinja *chattemplate.Template
}

var templates = map[string]Template{
	// Jais 3 (inception42/Jais-3-*): its jinja template raises on an
	// assistant turn without a thinking field, which Light's messages never
	// carry, so multi-turn chats fall back here: the same layout with an
	// empty think block on past replies, reasoning effort "high".
	"jais3": {
		Family: "jais3", Stop: []string{"<|ifm|im_end|>", "<|endoftext|>"},
		Render: func(msgs []Message) string {
			var b strings.Builder
			b.WriteString("<|begin_of_text|>")
			for _, m := range msgs {
				switch m.Role {
				case "assistant":
					b.WriteString("<|ifm|im_start|>assistant\n<ifm|think>\n</ifm|think>" + m.Content + "<|ifm|im_end|>")
				default:
					b.WriteString("<|ifm|im_start|>" + m.Role + "\n" + m.Content + "<|ifm|im_end|>")
				}
			}
			b.WriteString("<|ifm|im_start|>assistant\n<ifm|think>\n")
			return b.String()
		},
	},
	"chatml": {
		Family: "chatml", Stop: []string{"<|im_end|>"},
		Render: func(msgs []Message) string {
			var b strings.Builder
			for _, m := range msgs {
				b.WriteString("<|im_start|>" + m.Role + "\n" + m.Content + "<|im_end|>\n")
			}
			b.WriteString("<|im_start|>assistant\n")
			return b.String()
		},
	},
	"llama3": {
		Family: "llama3", Stop: []string{"<|eot_id|>", "<|end_of_text|>"},
		Render: func(msgs []Message) string {
			var b strings.Builder
			b.WriteString("<|begin_of_text|>")
			for _, m := range msgs {
				b.WriteString("<|start_header_id|>" + m.Role + "<|end_header_id|>\n\n" + strings.TrimSpace(m.Content) + "<|eot_id|>")
			}
			b.WriteString("<|start_header_id|>assistant<|end_header_id|>\n\n")
			return b.String()
		},
	},
	"phi3": {
		Family: "phi3", Stop: []string{"<|end|>", "<|endoftext|>"},
		Render: func(msgs []Message) string {
			var b strings.Builder
			for _, m := range msgs {
				b.WriteString("<|" + m.Role + "|>\n" + m.Content + "<|end|>\n")
			}
			b.WriteString("<|assistant|>\n")
			return b.String()
		},
	},
	// Phi-4 (mini/reasoning): the Phi-3 markers without the newlines.
	"phi4": {
		Family: "phi4", Stop: []string{"<|end|>", "<|endoftext|>"},
		Render: func(msgs []Message) string {
			var b strings.Builder
			for _, m := range msgs {
				b.WriteString("<|" + m.Role + "|>" + m.Content + "<|end|>")
			}
			b.WriteString("<|assistant|>")
			return b.String()
		},
	},
	// Mistral / Llama-2 instruct: system folded into the first user turn.
	"mistral": {
		Family: "mistral", Stop: []string{"</s>"},
		Render: func(msgs []Message) string {
			var b strings.Builder
			b.WriteString("<s>")
			system := ""
			for _, m := range msgs {
				switch m.Role {
				case "system":
					system = m.Content
				case "user":
					c := m.Content
					if system != "" {
						c = system + "\n\n" + c
						system = ""
					}
					b.WriteString("[INST] " + c + " [/INST]")
				case "assistant":
					b.WriteString(" " + m.Content + "</s>")
				}
			}
			return b.String()
		},
	},
	// Gemma 4: <|turn>role\n…<turn|>\n, system is a turn of its own.
	"gemma4": {
		Family: "gemma4", Stop: []string{"<turn|>"},
		Render: func(msgs []Message) string {
			var b strings.Builder
			b.WriteString("<bos>")
			for _, m := range msgs {
				role := m.Role
				if role == "assistant" {
					role = "model"
				}
				b.WriteString("<|turn>" + role + "\n" + m.Content + "<turn|>\n")
			}
			b.WriteString("<|turn>model\n")
			return b.String()
		},
	},
	"gemma": {
		Family: "gemma", Stop: []string{"<end_of_turn>"},
		Render: func(msgs []Message) string {
			var b strings.Builder
			b.WriteString("<bos>")
			system := ""
			for _, m := range msgs {
				role := m.Role
				if role == "system" {
					system = m.Content
					continue
				}
				if role == "assistant" {
					role = "model"
				}
				c := m.Content
				if system != "" && role == "user" {
					c = system + "\n\n" + c
					system = ""
				}
				b.WriteString("<start_of_turn>" + role + "\n" + c + "<end_of_turn>\n")
			}
			b.WriteString("<start_of_turn>model\n")
			return b.String()
		},
	},
	// RWKV World (v5 Eagle, v6 Finch): "Role: text" turns separated by a
	// blank line, as ChatRWKV writes them; a blank line inside a turn would
	// end it, so it becomes one newline. The reply ends at the next blank
	// line, whose token Load adds to the stop ids.
	"rwkv": {
		Family: "rwkv",
		Render: func(msgs []Message) string {
			var b strings.Builder
			for _, m := range msgs {
				c := strings.TrimSpace(m.Content)
				for strings.Contains(c, "\n\n") {
					c = strings.ReplaceAll(c, "\n\n", "\n")
				}
				switch m.Role {
				case "system":
					b.WriteString("System: " + c + "\n\n")
				case "user":
					b.WriteString("User: " + c + "\n\n")
				case "assistant":
					b.WriteString("Assistant: " + c + "\n\n")
				}
			}
			b.WriteString("Assistant:")
			return b.String()
		},
	},
}

// TemplateFor picks the chat template by the special tokens present in the
// vocabulary; falls back to a plain "User:/Assistant:" transcript.
func TemplateFor(tok *tokenizer.BPE) Template {
	t := builtinFor(tok)
	t.Source = "builtin"
	return t
}

func builtinFor(tok *tokenizer.BPE) Template {
	has := func(s string) bool { return tok.TokenToID(s) >= 0 }
	switch {
	case has("<|ifm|im_start|>"):
		return templates["jais3"]
	case has("<|im_start|>"):
		return templates["chatml"]
	case has("<|start_header_id|>"):
		return templates["llama3"]
	case has("<|user|>") && has("<|end|>") && has("<|tool|>"):
		return templates["phi4"] // Phi-4-mini adds the tool-call markers; Phi-3.5 has none
	case has("<|user|>") && has("<|end|>"):
		return templates["phi3"]
	case has("<|turn>") && has("<turn|>"):
		return templates["gemma4"]
	case has("<start_of_turn>"):
		return templates["gemma"]
	case has("[INST]") || has("<s>"):
		return templates["mistral"]
	}
	return Template{
		Family: "plain", Stop: []string{"\nUser:"},
		Render: func(msgs []Message) string {
			var b strings.Builder
			for _, m := range msgs {
				switch m.Role {
				case "system":
					b.WriteString(m.Content + "\n\n")
				case "user":
					b.WriteString("User: " + m.Content + "\n")
				case "assistant":
					b.WriteString("Assistant: " + m.Content + "\n")
				}
			}
			b.WriteString("Assistant:")
			return b.String()
		},
	}
}
