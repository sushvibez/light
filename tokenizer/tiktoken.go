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

// LoadTiktoken reads a tiktoken BPE file (one "base64-token rank" per
// line, as tiktoken.model / *.tiktoken) into a byte-level BPE whose ids
// are the ranks. The merges are recovered as transformers'
// TikTokenConverter does (every split of a token into two tokens, ordered
// by the merged token's rank), which reproduces tiktoken's lowest-rank
// merging; a piece that is itself a token is emitted whole, as tiktoken
// does. pattern is the encoding's pat_str; specials map control tokens
// to their ids (matched atomically by Encode, verbatim in Decode; use
// EncodePlain for tiktoken's encode_ordinary).
func LoadTiktoken(r io.Reader, pattern string, specials map[string]int32) (*BPE, error) {
	ranks := map[string]int32{}
	sc := bufio.NewScanner(r)
	sc.Buffer(make([]byte, 1<<16), 1<<20)
	line := 0
	for sc.Scan() {
		line++
		f := strings.Fields(sc.Text())
		if len(f) == 0 {
			continue
		}
		if len(f) != 2 {
			return nil, fmt.Errorf("tiktoken: line %d: want \"token rank\"", line)
		}
		tok, err := base64.StdEncoding.DecodeString(f[0])
		if err != nil {
			return nil, fmt.Errorf("tiktoken: line %d: %w", line, err)
		}
		rank, err := strconv.Atoi(f[1])
		if err != nil {
			return nil, fmt.Errorf("tiktoken: line %d: %w", line, err)
		}
		ranks[string(tok)] = int32(rank)
	}
	if err := sc.Err(); err != nil {
		return nil, err
	}
	return newRankedBPE(ranks, 0, pattern, specials)
}

// newRankedBPE builds the byte-level BPE of tiktoken mergeable ranks (raw
// token bytes -> rank); a token's id is its rank plus offset.
func newRankedBPE(ranks map[string]int32, offset int32, pattern string, specials map[string]int32) (*BPE, error) {
	if len(ranks) == 0 {
		return nil, fmt.Errorf("tiktoken: no tokens")
	}
	var enc [256]rune
	dec := map[rune]byte{}
	buildByteEncoder(&enc, dec)
	byteLevel := func(raw string) string {
		var sb strings.Builder
		for i := 0; i < len(raw); i++ {
			sb.WriteRune(enc[raw[i]])
		}
		return sb.String()
	}
	vocab := make(map[string]int32, len(ranks))
	type merge struct {
		a, b         string
		rank, ra, rb int32
	}
	var ms []merge
	for raw, rank := range ranks {
		vocab[byteLevel(raw)] = rank + offset
		for i := 1; i < len(raw); i++ {
			ra, okA := ranks[raw[:i]]
			rb, okB := ranks[raw[i:]]
			if okA && okB {
				ms = append(ms, merge{raw[:i], raw[i:], rank, ra, rb})
			}
		}
	}
	sort.Slice(ms, func(i, j int) bool {
		x, y := ms[i], ms[j]
		if x.rank != y.rank {
			return x.rank < y.rank
		}
		if x.ra != y.ra {
			return x.ra < y.ra
		}
		return x.rb < y.rb
	})
	lines := make([]string, len(ms))
	for i, m := range ms {
		lines[i] = byteLevel(m.a) + " " + byteLevel(m.b)
	}
	b, err := NewBPE(vocab, lines)
	if err != nil {
		return nil, err
	}
	split, err := newRegexChain([]string{pattern})
	if err != nil {
		return nil, fmt.Errorf("tiktoken: pattern: %w", err)
	}
	b.SetPreTokenizer(split)
	b.SetIgnoreMerges(true)
	names := make([]string, 0, len(specials))
	for s := range specials {
		names = append(names, s)
	}
	sort.Strings(names)
	for _, s := range names {
		b.RegisterSpecial(s, specials[s])
	}
	return b, nil
}
