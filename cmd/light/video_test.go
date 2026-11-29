package main

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// light video end to end on the tiny WanPipeline fixture (diffusion/
// testdata/wan-tiny-pipe: 4-channel latents, a 2-layer DiT, a 1000-token
// UMT5) with a small Unigram tokenizer: 2 guided steps at 64 x 64 x 9
// frames on the CPU, written as GIF and AVI.
func TestVideoCommandTiny(t *testing.T) {
	dir := t.TempDir()
	var b strings.Builder
	b.WriteString(`{"version":"1.0","model":{"type":"Unigram","unk_id":2,"byte_fallback":false,"vocab":[["<pad>",0.0],["</s>",0.0],["<unk>",0.0],["▁",-3.0]`)
	for i, w := range []string{"a", "fox", "in", "the", "snow", "blurry"} {
		fmt.Fprintf(&b, `,["▁%s",%d.0]`, w, -1-i)
	}
	for _, c := range "abcdefghijklmnopqrstuvwxyz" {
		fmt.Fprintf(&b, `,["%c",-9.0]`, c)
	}
	b.WriteString(`]},"added_tokens":[{"id":0,"content":"<pad>","special":true},{"id":1,"content":"</s>","special":true},{"id":2,"content":"<unk>","special":true}],"normalizer":null,`)
	b.WriteString(`"pre_tokenizer":{"type":"Metaspace","replacement":"▁","prepend_scheme":"always","split":true},`)
	b.WriteString(`"post_processor":{"type":"TemplateProcessing","single":[{"Sequence":{"id":"A","type_id":0}},{"SpecialToken":{"id":"</s>","type_id":0}}],"pair":[],"special_tokens":{"</s>":{"id":"</s>","ids":[1],"tokens":["</s>"]}}}}`)
	tok := filepath.Join(dir, "tokenizer.json")
	if err := os.WriteFile(tok, []byte(b.String()), 0o644); err != nil {
		t.Fatal(err)
	}
	pipe, err := filepath.Abs("../../diffusion/testdata/wan-tiny-pipe")
	if err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"clip.gif", "clip.avi"} {
		out := filepath.Join(dir, name)
		if err := cmdVideo([]string{"-device", "cpu", "-tokenizer", tok, "-width", "64", "-height", "64", "-frames", "9",
			"-steps", "2", "-negative", "blurry", "-o", out, pipe, "a fox in the snow"}); err != nil {
			t.Fatal(err)
		}
		if st, err := os.Stat(out); err != nil || st.Size() < 100 {
			t.Fatalf("%s: %v", name, err)
		}
	}
}
