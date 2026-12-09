package tokenizer

import (
	"bufio"
	"encoding/base64"
	"fmt"
	"io"
	"sort"
	"strconv"
	"strings"
)

// GLM4PreTokenPattern is ChatGLM4Tokenizer's pat_str (the Llama 3 split).
const GLM4PreTokenPattern = reLlama3

// NewBPEFromTiktoken builds a byte-level BPE from a tiktoken rank file
// (one "<base64 token> <rank>" per line, ranks used as ids, as
// GLM-4's tokenizer.model) and its pre-token pattern. A pair merges with
// the rank of the token it makes, so the BPE reproduces tiktoken's
// lowest-rank-first merging; a pre-token that is itself a token is kept
// whole (tiktoken's shortcut). Specials are added with RegisterSpecial.
func NewBPEFromTiktoken(r io.Reader, pattern string) (*BPE, error) {
	var enc [256]rune
	dec := map[rune]byte{}
	buildByteEncoder(&enc, dec)
	toUni := func(b []byte) string {
		var sb strings.Builder
		for _, c := range b {
			sb.WriteRune(enc[c])
		}
		return sb.String()
	}
	vocab := map[string]int32{}
	var raw [][]byte
	sc := bufio.NewScanner(r)
	sc.Buffer(make([]byte, 1<<16), 1<<20)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		f := strings.Fields(line)
		if len(f) != 2 {
			return nil, fmt.Errorf("tiktoken: malformed line %q", line)
		}
		b, err := base64.StdEncoding.DecodeString(f[0])
		if err != nil {
			return nil, fmt.Errorf("tiktoken: %w", err)
		}
		rank, err := strconv.Atoi(f[1])
		if err != nil {
			return nil, fmt.Errorf("tiktoken: %w", err)
		}
		vocab[toUni(b)] = int32(rank)
		raw = append(raw, b)
	}
	if err := sc.Err(); err != nil {
		return nil, err
	}
	type merge struct {
		a, b       string
		rank, left int32
	}
	var ms []merge
	for _, b := range raw {
		if len(b) < 2 {
			continue
		}
		rank := vocab[toUni(b)]
		for i := 1; i < len(b); i++ {
			l, r := toUni(b[:i]), toUni(b[i:])
			lr, okL := vocab[l]
			_, okR := vocab[r]
			if okL && okR {
				ms = append(ms, merge{l, r, rank, lr})
			}
		}
	}
	sort.Slice(ms, func(i, j int) bool {
		if ms[i].rank != ms[j].rank {
			return ms[i].rank < ms[j].rank
		}
		return ms[i].left < ms[j].left
	})
	merges := make([]string, len(ms))
	for i, m := range ms {
		merges[i] = m.a + " " + m.b
	}
	b, err := NewBPE(vocab, merges)
	if err != nil {
		return nil, err
	}
	split, err := newRegexChain([]string{pattern})
	if err != nil {
		return nil, err
	}
	b.SetPreTokenizer(split)
	b.SetIgnoreMerges(true)
	return b, nil
}
