package cli

import (
	"bufio"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/sushvibez/light/engine"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/tokenizer"
)

const translateUsage = `usage: light translate [flags] [text ...]

Translate text with a Marian model (Helsinki-NLP/opus-mt-*, MarianMTModel):
each argument is one sentence, or with none each line of stdin. Decoding
follows the model's generation config (beam search with its num_beams,
usually 4); -beams 1 is greedy. Multilingual targets take the language
token first, as in ">>fra<< Hello".

Examples:
  light translate -model Helsinki-NLP/opus-mt-en-hi "How are you?"
  echo Good morning | light translate -model Helsinki-NLP/opus-mt-en-de

flags:`

func cmdTranslate(args []string) error {
	fs := flag.NewFlagSet("translate", flag.ContinueOnError)
	model := fs.String("model", "Helsinki-NLP/opus-mt-en-hi", "a Marian repo (Helsinki-NLP/opus-mt-*) or folder")
	beams := fs.Int("beams", 0, "beam width (0: the generation config's, 1: greedy)")
	maxLen := fs.Int("max-length", 0, "longest output in tokens (0: the generation config's)")
	lp := fs.Float64("length-penalty", 0, "beam score / length^p (0: the generation config's)")
	asJSON := fs.Bool("json", false, "write one JSON object per sentence")
	dev := fs.String("device", "", "cpu, webgpu or gpu (default: CUDA when present, else cpu)")
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, translateUsage)
		fs.PrintDefaults()
	}
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	texts := fs.Args()
	if len(texts) == 0 {
		sc := bufio.NewScanner(os.Stdin)
		sc.Buffer(make([]byte, 1<<16), 1<<20)
		for sc.Scan() {
			if s := strings.TrimSpace(sc.Text()); s != "" {
				texts = append(texts, s)
			}
		}
		if err := sc.Err(); err != nil {
			return err
		}
	}
	if len(texts) == 0 {
		fs.Usage()
		return fmt.Errorf("no text to translate")
	}
	d, err := engine.PickDevice(*dev)
	if err != nil {
		return err
	}
	dir, err := marianSnapshot(*model)
	if err != nil {
		return err
	}
	t0 := time.Now()
	tok, err := tokenizer.LoadMarian(dir)
	if err != nil {
		return err
	}
	m, err := models.LoadMarian(dir, d)
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "Marian %s: loaded in %.1f s on %v\n", *model, time.Since(t0).Seconds(), d)
	opt := models.MarianGenOptions{NumBeams: *beams, MaxLength: *maxLen}
	if *lp != 0 {
		opt.LengthPenalty = lp
	}
	enc := json.NewEncoder(os.Stdout)
	enc.SetEscapeHTML(false)
	for _, text := range texts {
		t1 := time.Now()
		ids := tok.Encode(text)
		h, err := m.Encode(ids)
		if err != nil {
			return err
		}
		out, err := m.Generate(h, opt)
		if err != nil {
			return err
		}
		res := tok.Decode(out)
		if *asJSON {
			if err := enc.Encode(map[string]any{"text": text, "translation": res, "tokens": len(out) - 1, "ms": time.Since(t1).Milliseconds()}); err != nil {
				return err
			}
			continue
		}
		fmt.Println(res)
	}
	return nil
}

// marianSnapshot returns a folder with a Marian checkpoint's config,
// tokenizer files and weights, downloading them for an HF repo.
func marianSnapshot(repo string) (string, error) {
	if st, err := os.Stat(repo); err == nil && st.IsDir() {
		return repo, nil
	}
	files, err := hub.ListFiles(repo, "main")
	if err != nil {
		return "", err
	}
	has := map[string]bool{}
	for _, f := range files {
		has[f.Name] = true
	}
	want := []string{"config.json", "vocab.json", "source.spm", "target.spm"}
	for _, n := range []string{"generation_config.json", "tokenizer_config.json", "target_vocab.json"} {
		if has[n] {
			want = append(want, n)
		}
	}
	switch {
	case has["model.safetensors"]:
		want = append(want, "model.safetensors")
	case has["pytorch_model.bin"]:
		want = append(want, "pytorch_model.bin")
	default:
		return "", fmt.Errorf("%s: no model.safetensors or pytorch_model.bin", repo)
	}
	dir := ""
	for _, n := range want {
		p, err := hub.Download(repo, "main", n)
		if err != nil {
			return "", fmt.Errorf("%s: %w", n, err)
		}
		dir = filepath.Dir(p)
	}
	return dir, nil
}
