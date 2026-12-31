package engine

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"unicode"

	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/tokenizer"
)

// Qwen4Tokenizer is where the Qwen4 repos keep a tokenizer.json, next to the
// tiktoken.model their own code reads. Both have the same vocabulary.
const Qwen4Tokenizer = "tokenizer-compat/tokenizer.json"

// isRWKV reports the RWKV v5 / v6 model types, which use the RWKV World
// vocabulary file instead of a tokenizer.json.
func isRWKV(modelType string) bool { return modelType == "rwkv5" || modelType == "rwkv6" }

// rwkvVocabRepo ships the RWKV World vocabulary file that BlinkDL's .pth
// repos (BlinkDL/rwkv-6-world, ...) leave out; every v5 / v6 model uses it.
const rwkvVocabRepo = "RWKV/v6-Finch-1B6-HF"

// rwkvVocab finds the RWKV World vocabulary of repo: the repo's (or the
// folder's) own copy, the copy beside a .pth file, else rwkvVocabRepo's.
func rwkvVocab(ctx context.Context, repo string) (string, error) {
	if file, ok := models.RWKVPth(repo); ok {
		if p := filepath.Join(filepath.Dir(file), tokenizer.RWKVWorldVocab); fileExists(p) {
			return p, nil
		}
	} else if p, err := hub.DownloadContext(ctx, repo, "main", tokenizer.RWKVWorldVocab); err == nil {
		return p, nil
	} else if ctx.Err() != nil {
		return "", err
	}
	return hub.DownloadContext(ctx, rwkvVocabRepo, "main", tokenizer.RWKVWorldVocab)
}

func isQwen4(modelType string) bool {
	return modelType == "qwen4_moe" || modelType == "qwen4_moe_text"
}

// tokenizerFile is the tokenizer.json of a repo of the given model type.
func tokenizerFile(repo, modelType string) (string, error) {
	if isQwen4(modelType) {
		if p, err := hub.Download(repo, "main", Qwen4Tokenizer); err == nil {
			return p, nil
		}
	}
	p, err := hub.Download(repo, "main", "tokenizer.json")
	if err != nil && models.IsMistral5(repo) {
		return hub.Download(repo, "main", "tekken.json")
	}
	return p, err
}

// qwen4Segment is a piece of a Qwen4 prompt, tokenized on its own. Only the
// protocol's text may hold control tokens; in data (what people, tools and
// the model wrote) "<|im_end|>" is ordinary characters.
type qwen4Segment struct {
	text string
	data bool
}

// qwen4Efforts are the thinking levels, as the repo's encoding_qwen4.py has them.
var qwen4Efforts = map[string]bool{"xhigh": true, "high": true, "low": true, "off": true}

// qwen4Effort is the thinking level of a request: "high" unless it says.
func qwen4Effort(o GenOpts) (string, error) {
	switch {
	case o.Effort == "" && o.NoThink:
		return "off", nil
	case o.Effort == "":
		return "high", nil
	case !qwen4Efforts[o.Effort]:
		return "", fmt.Errorf("%w: reasoning effort %q: Qwen4 has xhigh, high, low and off", ErrOptions, o.Effort)
	case o.NoThink && o.Effort != "off":
		return "", fmt.Errorf("%w: thinking is switched off and its effort set to %s", ErrOptions, o.Effort)
	}
	return o.Effort, nil
}

// qwen4Prompt is encoding_qwen4.py's encode up to the reply, without tools.
// An assistant turn's reasoning is what its content has before </think>.
func qwen4Prompt(msgs []Message, effort string) ([]qwen4Segment, error) {
	var out []qwen4Segment
	add := func(s string, data bool) {
		if s != "" {
			out = append(out, qwen4Segment{s, data})
		}
	}
	control := func(s string) { add(s, false) }
	turn := func(role string, m Message, end string) {
		control("<|im_start|>" + role + "\n")
		for range m.Images {
			control("<|vision_start|><|image_pad|><|vision_end|>")
		}
		add(m.Content, true)
		control(end + "<|im_end|>\n")
	}
	turn("system", Message{Content: "Reasoning effort is set to " + effort + "."}, "")
	for _, m := range msgs {
		switch m.Role {
		case "system", "developer":
			turn("system", m, "")
		case "user":
			turn("user", m, "")
		case "tool":
			turn("tool", m, "\n")
		case "assistant":
			if len(m.Images) > 0 {
				return nil, fmt.Errorf("%w: images in an assistant turn", ErrOptions)
			}
			think, text, ok := strings.Cut(m.Content, "</think>")
			if !ok {
				think, text = "", m.Content
			}
			control("<|im_start|>assistant\n")
			control("<think>")
			add(pyStrip(strings.TrimPrefix(pyStrip(think), "<think>")), true)
			control("</think>")
			add(pyStrip(text), true)
			control("<|im_end|>")
			control("\n")
		default:
			return nil, fmt.Errorf("%w: message role %q: Qwen4 has system, user, assistant and tool", ErrOptions, m.Role)
		}
	}
	control("<|im_start|>assistant\n")
	control("<think>")
	if effort == "off" {
		control("</think>")
	}
	return out, nil
}

// pyStrip is Python's str.strip.
func pyStrip(s string) string {
	return strings.TrimFunc(s, func(r rune) bool { return unicode.IsSpace(r) || r >= 0x1c && r <= 0x1f })
}

// qwen4Template is the chat format of Qwen4: the ids come from the segments,
// and Render is their text.
func qwen4Template(tok *tokenizer.BPE) Template {
	segments := func(msgs []Message, o GenOpts) ([]qwen4Segment, error) {
		effort, err := qwen4Effort(o)
		if err != nil {
			return nil, err
		}
		return qwen4Prompt(msgs, effort)
	}
	return Template{Family: "qwen4", Source: "qwen4", Stop: []string{"<|im_end|>", "<|endoftext|>"},
		Render: func(msgs []Message) string {
			segs, err := segments(msgs, GenOpts{})
			if err != nil {
				return ""
			}
			var b strings.Builder
			for _, s := range segs {
				b.WriteString(s.text)
			}
			return b.String()
		},
		Encode: func(msgs []Message, o GenOpts) ([]int32, error) {
			segs, err := segments(msgs, o)
			if err != nil {
				return nil, err
			}
			var ids []int32
			for _, s := range segs {
				if s.data {
					ids = append(ids, tok.EncodePlain(s.text)...)
				} else {
					ids = append(ids, tok.Encode(s.text)...)
				}
			}
			return ids, nil
		},
	}
}

// qwen4Reserved names the ids between the tokenizer.json's last special token
// and the end of the vocabulary, as tokenization_qwen4.py does.
func qwen4Reserved(tok *tokenizer.BPE, vocab int) {
	for id := tok.TokenToID("<|endoftext|>"); id >= 0 && int(id) < vocab; id++ {
		if tok.IDToToken(id) == "" {
			tok.RegisterSpecial(fmt.Sprintf("<|reserved_token_%d|>", id), id)
		}
	}
}

// hasTokenizer reports whether a snapshot has a tokenizer.json we read.
func hasTokenizer(dir, modelType string) bool {
	if _, err := os.Stat(dir + "/tokenizer.json"); err == nil {
		return true
	}
	_, err := os.Stat(dir + "/" + Qwen4Tokenizer)
	return err == nil && isQwen4(modelType)
}
