package tokenizer

import (
	"bufio"
	"fmt"
	"io"
	"os"
	"strconv"
	"strings"
	"unicode/utf8"
)

// RWKVWorldVocab is the RWKV World vocabulary file of the v5 / v6 / v7
// models (BlinkDL's .pth releases and the RWKV/*-HF repos).
const RWKVWorldVocab = "rwkv_vocab_v20230424.txt"

// LoadRWKVWorldFile reads an RWKV World vocabulary file; see LoadRWKVWorld.
func LoadRWKVWorldFile(path string) (*BPE, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	return LoadRWKVWorld(f)
}

// LoadRWKVWorld reads the RWKV World tokenizer (rwkv_vocab_v20230424.txt:
// one `id repr len` line per token, repr a Python str or bytes literal) as
// a BPE whose encoder is BlinkDL's TRIE_TOKENIZER: the longest vocabulary
// entry matching the UTF-8 bytes at each position, no pre-tokenization and
// no merges. Id 0 (end of text) has no entry: it decodes to nothing.
func LoadRWKVWorld(r io.Reader) (*BPE, error) {
	var enc [256]rune
	dec := map[rune]byte{}
	buildByteEncoder(&enc, dec)
	raw := map[string]int32{}
	vocab := map[string]int32{}
	longest := 0
	sc := bufio.NewScanner(r)
	sc.Buffer(make([]byte, 1<<16), 1<<20)
	line := 0
	for sc.Scan() {
		line++
		l := strings.TrimRight(sc.Text(), "\r")
		if l == "" {
			continue
		}
		sp, rsp := strings.IndexByte(l, ' '), strings.LastIndexByte(l, ' ')
		if sp < 0 || rsp <= sp {
			return nil, fmt.Errorf("rwkv vocab: line %d: want \"id repr len\"", line)
		}
		id, err := strconv.Atoi(l[:sp])
		if err != nil {
			return nil, fmt.Errorf("rwkv vocab: line %d: %w", line, err)
		}
		n, err := strconv.Atoi(l[rsp+1:])
		if err != nil {
			return nil, fmt.Errorf("rwkv vocab: line %d: %w", line, err)
		}
		tok, err := pyLiteral(strings.TrimSpace(l[sp+1 : rsp]))
		if err != nil {
			return nil, fmt.Errorf("rwkv vocab: line %d: %w", line, err)
		}
		if len(tok) != n {
			return nil, fmt.Errorf("rwkv vocab: line %d: %d bytes, the line says %d", line, len(tok), n)
		}
		raw[tok] = int32(id)
		var b strings.Builder
		for i := 0; i < len(tok); i++ {
			b.WriteRune(enc[tok[i]])
		}
		vocab[b.String()] = int32(id)
		longest = max(longest, len(tok))
	}
	if err := sc.Err(); err != nil {
		return nil, err
	}
	if len(raw) == 0 {
		return nil, fmt.Errorf("rwkv vocab: no tokens")
	}
	b, err := NewBPE(vocab, nil)
	if err != nil {
		return nil, err
	}
	b.longestVocab, b.longestLen = raw, longest
	return b, nil
}

// encodeLongest is TRIE_TOKENIZER.encodeBytes: at each position the longest
// vocabulary entry that matches. A byte no entry starts with is skipped
// (the World vocabulary has all 256).
func (b *BPE) encodeLongest(text string) []int32 {
	var out []int32
	for i := 0; i < len(text); {
		n := min(b.longestLen, len(text)-i)
		for ; n > 0; n-- {
			if id, ok := b.longestVocab[text[i:i+n]]; ok {
				out = append(out, id)
				break
			}
		}
		i += max(n, 1)
	}
	return out
}

// pyLiteral decodes a Python str ('...' or "...") or bytes (b'...')
// literal as repr writes them, to its UTF-8 / raw bytes.
func pyLiteral(s string) (string, error) {
	isBytes := strings.HasPrefix(s, "b")
	if isBytes {
		s = s[1:]
	}
	if len(s) < 2 || (s[0] != '\'' && s[0] != '"') || s[len(s)-1] != s[0] {
		return "", fmt.Errorf("not a Python string literal: %q", s)
	}
	s = s[1 : len(s)-1]
	var out []byte
	for i := 0; i < len(s); {
		c := s[i]
		if c != '\\' {
			out = append(out, c)
			i++
			continue
		}
		if i+1 >= len(s) {
			return "", fmt.Errorf("trailing backslash")
		}
		e := s[i+1]
		i += 2
		hex := func(n int) (uint64, error) {
			if i+n > len(s) {
				return 0, fmt.Errorf("short \\%c escape", e)
			}
			v, err := strconv.ParseUint(s[i:i+n], 16, 32)
			i += n
			return v, err
		}
		switch e {
		case '\\', '\'', '"':
			out = append(out, e)
		case 'n':
			out = append(out, '\n')
		case 't':
			out = append(out, '\t')
		case 'r':
			out = append(out, '\r')
		case 'a':
			out = append(out, '\a')
		case 'b':
			out = append(out, '\b')
		case 'f':
			out = append(out, '\f')
		case 'v':
			out = append(out, '\v')
		case 'x':
			v, err := hex(2)
			if err != nil {
				return "", err
			}
			if isBytes {
				out = append(out, byte(v))
			} else {
				out = utf8.AppendRune(out, rune(v))
			}
		case 'u', 'U':
			n := 4
			if e == 'U' {
				n = 8
			}
			v, err := hex(n)
			if err != nil {
				return "", err
			}
			out = utf8.AppendRune(out, rune(v))
		default:
			return "", fmt.Errorf("unsupported escape \\%c", e)
		}
	}
	return string(out), nil
}
