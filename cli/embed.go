package cli

import (
	"bufio"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/sushvibez/light/engine"
	"github.com/sushvibez/light/models"
)

func cmdEmbed(args []string) error {
	fs := flag.NewFlagSet("embed", flag.ContinueOnError)
	model := fs.String("model", "", "embedding repo, folder or catalog id: Qwen/Qwen3-Embedding-0.6B, nomic-ai/modernbert-embed-base, sentence-transformers/all-distilroberta-v1, nvidia/Nemotron-3.5-Embed-1B-BF16, BAAI/bge-small-en-v1.5, unsloth/embeddinggemma-2 ... (default: the first embedding model on disk)")
	dev := fs.String("device", "", "cpu, webgpu or gpu (default: CUDA when present, else cpu)")
	dt := fs.String("dtype", "", "weights of the decoder embedders (Qwen3, Nemotron, EmbeddingGemma): bf16 or f32 (default bf16; f32 on WebGPU)")
	prompt := fs.String("prompt", "", "a named prompt of the model's config_sentence_transformers.json put in front of every text, e.g. query or document (Qwen3-Embedding's query instruction, Nemotron's \"query: \" / \"passage: \")")
	prefix := fs.String("prefix", "", "a literal prefix for every text, e.g. \"search_query: \" for nomic-ai/modernbert-embed-base")
	instruct := fs.String("instruct", "", "Qwen3-Embedding: a task description; texts become \"Instruct: <task>\\nQuery:<text>\"")
	dim := fs.Int("dim", 0, "keep the first N dimensions and re-normalise (Matryoshka models such as Qwen3-Embedding and Nemotron Embed)")
	asJSON := fs.Bool("json", false, "print an OpenAI-style JSON list instead of one vector per line")
	sim := fs.Bool("sim", false, "print the cosine-similarity matrix of the texts instead of the vectors")
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, "usage: light embed [flags] <text> [text ...]\n\nSentence embeddings, one L2-normalised vector per text (BERT, RoBERTa, ModernBERT, Qwen3-Embedding,\nNemotron 3.5 Embed, EmbeddingGemma 2). Without texts, one text per line is read from stdin.\nVectors print one per line (space-separated), or with -json, or as a similarity matrix with -sim.\n\nflags:")
		fs.PrintDefaults()
	}
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	texts := fs.Args()
	if len(texts) == 0 {
		sc := bufio.NewScanner(os.Stdin)
		sc.Buffer(make([]byte, 1<<20), 64<<20)
		for sc.Scan() {
			if l := strings.TrimRight(sc.Text(), "\r"); strings.TrimSpace(l) != "" {
				texts = append(texts, l)
			}
		}
		if err := sc.Err(); err != nil && err != io.EOF {
			return err
		}
	}
	if len(texts) == 0 {
		fs.Usage()
		return fmt.Errorf("want at least one text")
	}
	n := 0
	for _, s := range []string{*prompt, *prefix, *instruct} {
		if s != "" {
			n++
		}
	}
	if n > 1 {
		return fmt.Errorf("use one of -prompt, -prefix and -instruct")
	}
	spec, err := embedSpec(*model)
	if err != nil {
		return err
	}
	spec.Device, spec.DType = *dev, *dt
	t0 := time.Now()
	e, err := engine.LoadEmbedder(spec)
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "loaded %s (%s, %d dims) in %.1f s\n", spec.Repo, e.Spec.Family, e.Dim(), time.Since(t0).Seconds())
	pre := *prefix
	if *instruct != "" {
		pre = "Instruct: " + *instruct + "\nQuery:"
	}
	if *prompt != "" {
		p, ok := e.Prompts[*prompt]
		if !ok {
			names := make([]string, 0, len(e.Prompts))
			for k := range e.Prompts {
				names = append(names, k)
			}
			sort.Strings(names)
			return fmt.Errorf("%s has no prompt %q (prompts: %s)", spec.Repo, *prompt, strings.Join(names, ", "))
		}
		pre = p
	}
	t1 := time.Now()
	vecs, tokens, err := e.EmbedPrefixed(texts, pre, 0)
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "%d texts, %d tokens in %.2f s\n", len(texts), tokens, time.Since(t1).Seconds())
	if *dim > 0 {
		for i, v := range vecs {
			if *dim < len(v) {
				v = v[:*dim]
				models.NormalizeVector(v)
				vecs[i] = v
			}
		}
	}
	w := bufio.NewWriter(os.Stdout)
	defer w.Flush()
	switch {
	case *sim:
		for i := range vecs {
			for j := range vecs {
				var s float64
				for k := range vecs[i] {
					s += float64(vecs[i][k]) * float64(vecs[j][k])
				}
				fmt.Fprintf(w, "%8.4f", s)
			}
			fmt.Fprintf(w, "  %s\n", clipText(texts[i], 60))
		}
	case *asJSON:
		type item struct {
			Object    string    `json:"object"`
			Index     int       `json:"index"`
			Embedding []float32 `json:"embedding"`
		}
		data := make([]item, len(vecs))
		for i, v := range vecs {
			data[i] = item{Object: "embedding", Index: i, Embedding: v}
		}
		enc := json.NewEncoder(w)
		return enc.Encode(map[string]any{"object": "list", "data": data, "model": spec.Repo,
			"usage": map[string]int{"prompt_tokens": tokens, "total_tokens": tokens}})
	default:
		buf := make([]byte, 0, 16)
		for _, v := range vecs {
			for k, x := range v {
				if k > 0 {
					w.WriteByte(' ')
				}
				buf = strconv.AppendFloat(buf[:0], float64(x), 'g', 7, 32)
				w.Write(buf)
			}
			w.WriteByte('\n')
		}
	}
	return nil
}

// embedSpec resolves -model: a folder or org/repo is used as it is; any
// other name is looked up among the catalog's embedding models (none: the
// first of them).
func embedSpec(name string) (engine.Spec, error) {
	if name != "" {
		if fi, err := os.Stat(name); (err == nil && fi.IsDir()) || strings.Count(name, "/") == 1 && !strings.ContainsAny(name, `\:`) {
			return engine.Spec{ID: name, Repo: name}, nil
		}
	}
	entries, err := catalog()
	if err != nil {
		return engine.Spec{}, err
	}
	if name == "" {
		for _, e := range entries {
			if e.Kind == "embedding" {
				return e.Spec, nil
			}
		}
		return engine.Spec{}, fmt.Errorf("no embedding model on disk: name one with -model (e.g. -model Qwen/Qwen3-Embedding-0.6B)")
	}
	e, err := resolve(entries, name, map[string]bool{"embedding": true})
	if err != nil {
		return engine.Spec{}, err
	}
	return e.Spec, nil
}

// clipText shortens s to n runes for a table row (newlines as spaces).
func clipText(s string, n int) string {
	s = strings.ReplaceAll(s, "\n", " ")
	r := []rune(s)
	if len(r) <= n {
		return s
	}
	return string(r[:n-1]) + "…"
}
