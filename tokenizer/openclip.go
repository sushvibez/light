package tokenizer

import (
	"html"
	"regexp"
	"strings"
)

var openCLIPPattern = regexp.MustCompile(`<\|startoftext\|>|<\|endoftext\|>|(?i:'s|'t|'re|'ve|'m|'ll|'d)|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+`)

// EncodeOpenCLIP is OpenCLIP's 77-token, zero-padded byte-BPE sequence.
// Unlike the legacy SD tokenizer path, UTF-8 bytes pass through CLIP's
// byte-to-Unicode alphabet and contractions are separate pre-tokens.
// Well-formed Unicode is supported; Python ftfy's mojibake repair is not.
func (t *CLIPTokenizer) EncodeOpenCLIP(text string) []int64 {
	var alphabet [256]rune
	buildByteEncoder(&alphabet, map[rune]byte{})
	text = strings.ToLower(collapseWhitespace(strings.TrimSpace(html.UnescapeString(html.UnescapeString(text)))))
	out := []int64{int64(t.bos)}
	for _, part := range openCLIPPattern.FindAllString(text, -1) {
		if part == "<|startoftext|>" || part == "<|endoftext|>" {
			out = append(out, int64(t.vocab[part]))
		} else {
			var encoded strings.Builder
			for _, v := range []byte(part) {
				encoded.WriteRune(alphabet[v])
			}
			for _, p := range t.bpe(encoded.String() + "</w>") {
				out = append(out, int64(t.vocab[p]))
			}
		}
	}
	if len(out) > 76 {
		out = out[:76]
	}
	out = append(out, int64(t.eos))
	for len(out) < 77 {
		out = append(out, 0)
	}
	return out
}
