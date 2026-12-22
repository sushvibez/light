package cli

import (
	"bufio"
	"bytes"
	"github.com/sushvibez/light/internal/testfix"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"

	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/internal/testtmp"
)

// runImageSession runs light image as an interactive session with script
// as its stdin and returns what the session printed.
func runImageSession(t *testing.T, script string, args ...string) string {
	t.Helper()
	defer func(r io.Reader, w io.Writer) { imageStdin, imageMsg = r, w }(imageStdin, imageMsg)
	var msg bytes.Buffer
	imageStdin, imageMsg = strings.NewReader(script), &msg
	if err := cmdImage(args); err != nil {
		t.Fatalf("session: %v\n%s", err, msg.String())
	}
	return msg.String()
}

// oneShot runs light image once and returns the PNG's bytes.
func oneShot(t *testing.T, out string, args ...string) []byte {
	t.Helper()
	if err := cmdImage(append([]string{"-o", out}, args...)); err != nil {
		t.Fatal(err)
	}
	b, err := os.ReadFile(out)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

func readFile(t *testing.T, p string) []byte {
	t.Helper()
	b, err := os.ReadFile(p)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

const tinyPrompt = "a red cube on a blue table"

// /lora and /nolora on the tiny FLUX.1 pipeline, resident, with streamed
// blocks and loaded per image (-keep-loaded=false): each session image equals the one-shot run with the
// LoRAs active at the time (none, the LoRA at 0.7, then at 0.3 after /lora
// with a new strength, none after /nolora NAME, and none after /nolora of a
// LoRA given with -lora at the start). /lora alone lists the active ones.
func TestImageSessionTinyLoRA(t *testing.T) {
	testfix.Need(t)
	dir := testtmp.Dir(t)
	dd := "../diffusion/testdata/"
	pipe, lora := dd+"flux-tiny-pipe", dd+"flux-tiny-lora.safetensors"
	common := []string{"-device", "cpu", "-steps", "2", "-width", "32", "-height", "32", "-guidance", "3.5", "-seed", "3"}
	for _, mode := range []struct {
		name  string
		extra []string
	}{{"resident", nil}, {"stream", []string{"-stream"}}, {"in-turn", []string{"-keep-loaded=false"}}} {
		t.Run(mode.name, func(t *testing.T) {
			flags := append(append([]string{}, common...), mode.extra...)
			shot := func(name string, extra ...string) []byte {
				return oneShot(t, filepath.Join(dir, mode.name+"-"+name+".png"), append(append(append([]string{}, flags...), extra...), pipe, tinyPrompt)...)
			}
			base, l7, l3 := shot("base"), shot("l7", "-lora", lora+":0.7"), shot("l3", "-lora", lora+":0.3")
			if bytes.Equal(base, l7) || bytes.Equal(l7, l3) {
				t.Fatal("the LoRA does not change the tiny image")
			}
			out := filepath.Join(dir, mode.name+"-s.png")
			msg := runImageSession(t, strings.Join([]string{
				tinyPrompt,
				"/lora " + lora + ":0.7",
				tinyPrompt,
				"/lora " + lora + ":0.3", // the same file: a new strength
				"/lora",
				tinyPrompt,
				"/nolora flux-tiny-lora",
				tinyPrompt,
				"/nolora", // none left
			}, "\n")+"\n", append(append([]string{}, flags...), "-o", out, pipe)...)
			for _, want := range []string{"LoRA flux-tiny-lora added at strength 0.7 (1 active)", "LoRA flux-tiny-lora now at strength 0.3 (1 active)",
				"1. flux-tiny-lora at strength 0.3", "LoRAs: none", "no LoRA is active"} {
				if !strings.Contains(msg, want) {
					t.Errorf("session output lacks %q:\n%s", want, msg)
				}
			}
			stem := strings.TrimSuffix(out, ".png")
			for i, want := range [][]byte{base, l7, l3, base} {
				if got := readFile(t, stem+"_00"+string(rune('1'+i))+".png"); !bytes.Equal(got, want) {
					t.Errorf("session image %d differs from its one-shot run", i+1)
				}
			}
			// Started with -lora, then removed by its number.
			out2 := filepath.Join(dir, mode.name+"-t.png")
			runImageSession(t, tinyPrompt+"\n/nolora 1\n"+tinyPrompt+"\n", append(append([]string{}, flags...), "-lora", lora+":0.7", "-o", out2, pipe)...)
			stem2 := strings.TrimSuffix(out2, ".png")
			if !bytes.Equal(readFile(t, stem2+"_001.png"), l7) || !bytes.Equal(readFile(t, stem2+"_002.png"), base) {
				t.Error("a session started with -lora: images differ from the one-shot runs")
			}
		})
	}
}

// tinyFlux2 is the tiny FLUX.2 klein pipeline with the klein tokenizer
// (from the Hub cache) copied in; its 4-layer text encoder takes
// -text-layers 1,2,3.
func tinyFlux2(t *testing.T, dir string) string {
	t.Helper()
	tok, err := hub.Download("black-forest-labs/FLUX.2-klein-4B", "main", "tokenizer/tokenizer.json")
	if err != nil {
		t.Skip(err)
	}
	pipe := filepath.Join(dir, "flux2")
	copyTree(t, testfix.Path("../diffusion/testdata/flux2-tiny-pipe"), pipe)
	if err := os.MkdirAll(filepath.Join(pipe, "tokenizer"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(pipe, "tokenizer", "tokenizer.json"), readFile(t, tok), 0o644); err != nil {
		t.Fatal(err)
	}
	return pipe
}

// FLUX.2 in a session: /lora and /nolora swap the BFL-layout LoRA on the
// resident transformer (the prompt embeddings stay cached: a LoRA only
// touches the transformer), and /image last makes the previous output (the
// LoRA image) the reference image, then /strength the init image: each
// image equals its one-shot run.
func TestImageSessionTinyFlux2(t *testing.T) {
	testfix.Need(t)
	dir := testtmp.Dir(t)
	pipe := tinyFlux2(t, dir)
	lora := "../diffusion/testdata/flux2-tiny-lora/bfl.safetensors"
	flags := []string{"-device", "cpu", "-steps", "2", "-width", "32", "-height", "32", "-guidance", "3", "-seed", "4", "-text-layers", "1,2,3"}
	shot := func(name string, extra ...string) []byte {
		return oneShot(t, filepath.Join(dir, name+".png"), append(append(append([]string{}, flags...), extra...), pipe, tinyPrompt)...)
	}
	base, withLoRA := shot("base"), shot("lora", "-lora", lora+":0.7")
	if bytes.Equal(base, withLoRA) {
		t.Fatal("the LoRA does not change the tiny image")
	}
	out := filepath.Join(dir, "s.png")
	stem := strings.TrimSuffix(out, ".png")
	msg := runImageSession(t, strings.Join([]string{
		tinyPrompt,
		"/lora " + lora + ":0.7",
		tinyPrompt,
		"/nolora bfl",
		"/image last",
		tinyPrompt,
		"/strength 0.5",
		tinyPrompt,
		"/noimage",
		"/show",
		"/help",
	}, "\n")+"\n", append(append([]string{}, flags...), "-o", out, pipe)...)
	if !strings.Contains(msg, "reusing prompt embeddings") {
		t.Errorf("the session re-encoded the prompt after a LoRA change:\n%s", msg)
	}
	for _, want := range []string{"reference image: " + stem + "_002.png", "init image strength 0.5", "image: none (text-to-image)",
		"/strength S  use the image as the init image", "/lora FILE[:S]", "seed: 4 for every image"} {
		if !strings.Contains(msg, want) {
			t.Errorf("session output lacks %q:\n%s", want, msg)
		}
	}
	if !bytes.Equal(readFile(t, stem+"_001.png"), base) || !bytes.Equal(readFile(t, stem+"_002.png"), withLoRA) {
		t.Error("FLUX.2 session images with / without the LoRA differ from the one-shot runs")
	}
	if got, want := readFile(t, stem+"_003.png"), shot("ref", "-image", stem+"_002.png"); !bytes.Equal(got, want) {
		t.Error("/image last differs from the one-shot run with that reference image")
	}
	if got, want := readFile(t, stem+"_004.png"), shot("i2i", "-image", stem+"_002.png", "-strength", "0.5"); !bytes.Equal(got, want) {
		t.Error("/image last + /strength differs from the one-shot image-to-image run")
	}
	// Streamed blocks: /lora and /nolora rebuild them with / without it.
	sb, sl := shot("sbase", "-stream"), shot("slora", "-stream", "-lora", lora+":0.7")
	so := filepath.Join(dir, "st.png")
	runImageSession(t, tinyPrompt+"\n/lora "+lora+":0.7\n"+tinyPrompt+"\n/nolora\n"+tinyPrompt+"\n", append(append([]string{}, flags...), "-stream", "-o", so, pipe)...)
	sst := strings.TrimSuffix(so, ".png")
	for i, want := range [][]byte{sb, sl, sb} {
		if !bytes.Equal(readFile(t, sst+"_00"+string(rune('1'+i))+".png"), want) {
			t.Errorf("streamed session image %d differs from its one-shot run", i+1)
		}
	}
}

// FLUX.1 /image last + /strength is the one-shot -image -strength run;
// multi-line prompts (a \ continuation, a """ block over lines, a """
// block on one line) are the single-line prompt; a fixed -seed stays
// fixed; /seed random prints a new seed each image, and each matches the
// one-shot run with that seed; -out is -o.
func TestImageSessionTinyFlux1(t *testing.T) {
	testfix.Need(t)
	dir := testtmp.Dir(t)
	pipe := testfix.Path("../diffusion/testdata/flux-tiny-pipe")
	flags := []string{"-device", "cpu", "-steps", "2", "-width", "32", "-height", "32", "-guidance", "3.5"}
	shot := func(name string, extra ...string) []byte {
		return oneShot(t, filepath.Join(dir, name+".png"), append(append(append([]string{}, flags...), extra...), pipe, tinyPrompt)...)
	}
	out := filepath.Join(dir, "s.png")
	stem := strings.TrimSuffix(out, ".png")
	msg := runImageSession(t, strings.Join([]string{
		tinyPrompt,
		`a red cube \`,
		`  on a blue table`,
		`"""`,
		`a red cube`,
		`on a blue`,
		`table"""`,
		`"""a red cube on a blue table"""`,
		"/image last",
		"/strength 0.5",
		tinyPrompt,
		"/noimage",
		"/seed random",
		tinyPrompt,
		tinyPrompt,
		"/seed",
	}, "\n")+"\n", append(append([]string{}, flags...), "-seed", "6", "-out", out, pipe)...)
	single := shot("single", "-seed", "6")
	for i := 1; i <= 4; i++ {
		if !bytes.Equal(readFile(t, stem+"_00"+string(rune('0'+i))+".png"), single) {
			t.Errorf("session image %d (seed 6, the prompt on one or several lines) differs from the one-shot run", i)
		}
	}
	if got, want := readFile(t, stem+"_005.png"), shot("i2i", "-seed", "6", "-image", stem+"_004.png", "-strength", "0.5"); !bytes.Equal(got, want) {
		t.Error("/image last + /strength 0.5 differs from the one-shot -image -strength run")
	}
	seeds := regexp.MustCompile(`(?m)(?:^|> )seed (\d+)$`).FindAllStringSubmatch(msg, -1)
	if len(seeds) != 7 {
		t.Fatalf("%d seed lines, want 7:\n%s", len(seeds), msg)
	}
	for i := range 5 {
		if seeds[i][1] != "6" {
			t.Errorf("image %d: seed %s, want the fixed 6", i+1, seeds[i][1])
		}
	}
	if seeds[5][1] == seeds[6][1] {
		t.Errorf("/seed random gave seed %s twice", seeds[5][1])
	}
	for i, n := range []int{6, 7} {
		if got, want := readFile(t, stem+"_00"+string(rune('0'+n))+".png"), shot("rand", "-seed", seeds[5+i][1]); !bytes.Equal(got, want) {
			t.Errorf("random-seed image %d differs from the one-shot run with its printed seed %s", n, seeds[5+i][1])
		}
	}
	if !strings.Contains(msg, "seed: a new random one for each image") {
		t.Errorf("/seed did not report the random mode:\n%s", msg)
	}
	// -out alias in a one-shot run.
	if !bytes.Equal(oneShot(t, filepath.Join(dir, "o.png"), append(append([]string{}, flags...), "-seed", "6", pipe, tinyPrompt)...), single) {
		t.Error("-o run differs")
	}
	alias := filepath.Join(dir, "alias.png")
	if err := cmdImage(append(append([]string{}, flags...), "-seed", "6", "-out", alias, pipe, tinyPrompt)); err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(readFile(t, alias), single) {
		t.Error("-out wrote a different image")
	}
}

// SD 1.5: seed 0 is a seed like any other (it used to draw a random one),
// so two runs with -seed 0 match, and a session's /image last + /strength
// is the one-shot image-to-image run.
func TestImageSessionTinySD(t *testing.T) {
	testfix.Need(t)
	dir := testtmp.Dir(t)
	pipe := testfix.Path("../models/testdata/sd-tiny-pipe")
	flags := []string{"-device", "cpu", "-steps", "2", "-width", "48", "-height", "32"}
	a := oneShot(t, filepath.Join(dir, "a.png"), append(append([]string{}, flags...), "-seed", "0", pipe, tinyPrompt)...)
	b := oneShot(t, filepath.Join(dir, "b.png"), append(append([]string{}, flags...), "-seed", "0", pipe, tinyPrompt)...)
	if !bytes.Equal(a, b) {
		t.Error("two SD runs with -seed 0 differ")
	}
	out := filepath.Join(dir, "s.png")
	stem := strings.TrimSuffix(out, ".png")
	msg := runImageSession(t, tinyPrompt+"\n/image last\n/strength 0.5\n"+tinyPrompt+"\n/lora x.safetensors\n/help\n",
		append(append([]string{}, flags...), "-seed", "0", "-o", out, pipe)...)
	if !bytes.Equal(readFile(t, stem+"_001.png"), a) {
		t.Error("the session's seed-0 image differs from the one-shot run")
	}
	want := oneShot(t, filepath.Join(dir, "i2i.png"), append(append([]string{}, flags...), "-seed", "0", "-image", stem+"_001.png", "-strength", "0.5", pipe, tinyPrompt)...)
	if !bytes.Equal(readFile(t, stem+"_002.png"), want) {
		t.Error("SD /image last + /strength differs from the one-shot run")
	}
	for _, w := range []string{"this pipeline takes no LoRA", "/image last  use the last image as the init image"} {
		if !strings.Contains(msg, w) {
			t.Errorf("session output lacks %q:\n%s", w, msg)
		}
	}
	if strings.Contains(msg, "/lora FILE") {
		t.Error("/help lists /lora for SD")
	}
}

// SD3: a session's /image last + /strength is the one-shot -image
// -strength run (StableDiffusion3Img2ImgPipeline), and /help lists the
// init-image commands.
func TestImageSessionTinySD3(t *testing.T) {
	testfix.Need(t)
	dir := testtmp.Dir(t)
	pipe := testfix.Path("../diffusion/testdata/sd3-tiny-pipe")
	flags := []string{"-device", "cpu", "-steps", "3", "-width", "32", "-height", "24", "-seed", "2"}
	out := filepath.Join(dir, "s.png")
	stem := strings.TrimSuffix(out, ".png")
	msg := runImageSession(t, tinyPrompt+"\n/image last\n/strength 0.6\n"+tinyPrompt+"\n/help\n",
		append(append([]string{}, flags...), "-o", out, pipe)...)
	want := oneShot(t, filepath.Join(dir, "i2i.png"), append(append([]string{}, flags...), "-image", stem+"_001.png", "-strength", "0.6", pipe, tinyPrompt)...)
	if !bytes.Equal(readFile(t, stem+"_002.png"), want) {
		t.Error("SD3 /image last + /strength differs from the one-shot run")
	}
	if bytes.Equal(readFile(t, stem+"_001.png"), want) {
		t.Error("the image-to-image run equals the text-to-image one")
	}
	if !strings.Contains(msg, "/image last  use the last image as the init image") {
		t.Errorf("/help lacks the init-image commands:\n%s", msg)
	}
}

// readPrompt: single lines are unchanged; \ continues; """ blocks join
// their lines; a command is never continued; the input's end closes an
// open block.
func TestReadPrompt(t *testing.T) {
	in := "plain line\n/seed 3\nfirst \\\nsecond\n\"\"\"\nx\n\n y \n\"\"\"\n\"\"\"one\"\"\"\n\"\"\"open\nend"
	r := bufio.NewReader(strings.NewReader(in))
	var got []string
	for {
		l, err := readPrompt(r, func() {})
		if err != nil {
			break
		}
		if l.command {
			got = append(got, "CMD "+l.text)
		} else {
			got = append(got, l.text)
		}
	}
	want := []string{"plain line", "CMD /seed 3", "first second", "x y", "one", "open end"}
	if strings.Join(got, "|") != strings.Join(want, "|") {
		t.Errorf("got %q, want %q", got, want)
	}
}
