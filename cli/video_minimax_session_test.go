package cli

import (
	"bytes"
	"github.com/sushvibez/light/internal/testfix"
	"io"
	"path/filepath"
	"strings"
	"testing"

	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/internal/testtmp"
)

// light video without a prompt on the tiny MiniMax-H3 pipeline: one load,
// then a clip per prompt line. Each clip equals the one-shot run with the
// session's settings at the time (/seed, /seconds, /o), a """ block is one
// prompt, bad commands leave the session running, and more than two
// arguments (an unquoted or curly-quoted prompt) is refused with a hint.
func TestVideoCommandMiniMaxH3Session(t *testing.T) {
	testfix.Need(t)
	tj, err := hub.Download("MiniMaxAI/MiniMax-H3", "main", "tokenizer/tokenizer.json")
	if err != nil {
		t.Skipf("MiniMax-H3 tokenizer: %v", err)
	}
	pipe := testfix.Path("../diffusion/testdata/minimax-h3-tiny-pipe")
	dir := testtmp.Dir(t)
	base := []string{"-device", "cpu", "-width", "64", "-height", "32", "-steps", "3", "-tokenizer", tj}
	run := func(args ...string) (string, error) {
		return captureStderr(t, func() error { return cmdVideo(append(append([]string{}, base...), args...)) })
	}
	single := func(name string, args ...string) []byte {
		t.Helper()
		out := filepath.Join(dir, name+".gif")
		if log, err := run(append(args, "-o", out, pipe, "a red fox in snow")...); err != nil {
			t.Fatalf("%s: %v\n%s", name, err, log)
		}
		return readFile(t, out)
	}

	defer func(r io.Reader) { videoStdin = r }(videoStdin)
	named := filepath.Join(dir, "named.gif")
	videoStdin = strings.NewReader(strings.Join([]string{
		"a red fox in snow",
		"/seed 3",
		"/seconds 20",
		"/seconds 7",
		"/size 50x32",
		"/bogus",
		`"""a red fox`,
		`in snow"""`,
		"/o " + named,
		"/seconds 5",
		"a red fox in snow",
		"/show",
		"/q",
		"never generated",
	}, "\n"))
	out := filepath.Join(dir, "s.gif")
	log, err := run("-seed", "5", "-seconds", "5", "-o", out, pipe)
	if err != nil {
		t.Fatalf("session: %v\n%s", err, log)
	}
	if n := strings.Count(log, "loaded in"); n != 1 {
		t.Errorf("the pipeline loaded %d times, want once:\n%s", n, log)
	}
	stem := strings.TrimSuffix(out, ".gif")
	if !bytes.Equal(readFile(t, stem+"_001.gif"), single("s5", "-seed", "5", "-frames", "124")) {
		t.Error("clip 1 (the flags' seed) differs from the one-shot run")
	}
	if !bytes.Equal(readFile(t, stem+"_002.gif"), single("s3long", "-seed", "3", "-seconds", "7")) {
		t.Error("clip 2 (/seed 3, /seconds 7, a \"\"\" block) differs from the one-shot run")
	}
	if !bytes.Equal(readFile(t, named), single("s3", "-seed", "3", "-frames", "124")) {
		t.Error("clip 3 (/o, /seconds 5) differs from the one-shot run")
	}
	for _, w := range []string{"5 to 15 s", "usage: /size", "unknown command /bogus", "175 frames (7.29 s)", "output: " + filepath.Join(dir, "named_NNN.gif")} {
		if !strings.Contains(log, w) {
			t.Errorf("session output lacks %q:\n%s", w, log)
		}
	}
	if strings.Contains(log, "never generated") || strings.Count(log, "wrote ") != 3 {
		t.Errorf("want three clips and nothing after /q:\n%s", log)
	}

	// a prompt split by the shell (curly quotes) is refused before any load
	if _, err := run(pipe, "“a", "red", "fox”"); err == nil || !strings.Contains(err.Error(), "curly quotes") {
		t.Errorf("a split prompt: %v", err)
	}
}
