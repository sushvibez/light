package cli

import (
	"bytes"
	"github.com/sushvibez/light/internal/testfix"
	"path/filepath"
	"sort"
	"strings"
	"testing"

	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/internal/testtmp"
)

// Prompt rewriting in light image with a tiny random chat model
// (engine/testdata/tiny-chat) on the tiny FLUX.2 klein pipeline: the
// session's /rewrite MODEL turns it on and prints the rewrite (FLUX.2's
// upsampling instruction), a repeated prompt reuses it without reloading,
// /rewrite off goes back to the typed prompt; a one-shot -rewrite run
// gives the image the session's rewritten prompt gave, and -rewrite off
// is the plain prompt's image.
func TestImageRewriteTinyChat(t *testing.T) {
	testfix.Need(t)
	tj, err := hub.Download("black-forest-labs/FLUX.2-klein-4B", "main", "tokenizer/tokenizer.json")
	if err != nil {
		t.Skip(err)
	}
	dir := testtmp.Dir(t)
	pipe := filepath.Join(dir, "pipe")
	copyTree(t, testfix.Path("../diffusion/testdata/flux2-tiny-pipe"), pipe)
	copyTree(t, filepath.Dir(tj), filepath.Join(pipe, "tokenizer"))
	chat := "../engine/testdata/tiny-chat"
	base := []string{"-device", "cpu", "-rewrite-device", "cpu", "-steps", "2", "-width", "64", "-height", "64", "-guidance", "3",
		"-text-layers", "1,2,3", "-seed", "0"}
	sess := filepath.Join(dir, "s.png")
	msg := runImageSession(t, "/rewrite "+chat+"\n"+tinyPrompt+"\n"+tinyPrompt+"\n/rewrite off\n"+tinyPrompt+"\n/q\n",
		append(append([]string{}, base...), "-o", sess, pipe)...)
	if strings.Count(msg, "rewritten prompt (FLUX.2 prompt upsampling") != 1 || strings.Count(msg, "rewritten prompt (cached)") != 1 ||
		strings.Count(msg, "loaded "+chat+" for prompt rewriting") != 1 || !strings.Contains(msg, "rewrite: off") {
		t.Fatalf("session log:\n%s", msg)
	}
	one := oneShot(t, filepath.Join(dir, "one.png"), append(append([]string{}, base...), "-rewrite", chat, pipe, tinyPrompt)...)
	plain := oneShot(t, filepath.Join(dir, "plain.png"), append(append([]string{}, base...), pipe, tinyPrompt)...)
	outs, _ := filepath.Glob(filepath.Join(dir, "s*.png"))
	sort.Strings(outs)
	if len(outs) != 3 {
		t.Fatalf("session wrote %v", outs)
	}
	first, off := readFile(t, outs[0]), readFile(t, outs[2])
	if !bytes.Equal(first, readFile(t, outs[1])) {
		t.Error("the cached rewrite gave another image")
	}
	if !bytes.Equal(one, first) {
		t.Error("the one-shot -rewrite image differs from the session's rewritten one")
	}
	if !bytes.Equal(plain, off) {
		t.Error("after /rewrite off the image differs from the plain prompt's")
	}
	if bytes.Equal(one, plain) {
		t.Error("the rewrite did not change the image")
	}
}
