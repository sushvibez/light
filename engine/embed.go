package engine

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/tokenizer"
)

// embedTypes are the HF model_types the Embedder loads on their own;
// qwen3 (Qwen3-Embedding) and mistral3 (Nemotron 3.5 Embed) count only
// with a sentence-transformers Pooling module (isSentenceEmbedder).
var embedTypes = map[string]bool{"embedding_gemma2": true, "bert": true, "roberta": true, "xlm-roberta": true, "modernbert": true}

// isSentenceEmbedder reports whether a snapshot folder is a
// sentence-transformers checkpoint (modules.json with a Pooling module).
func isSentenceEmbedder(dir string) bool {
	raw, err := os.ReadFile(filepath.Join(dir, "modules.json"))
	return err == nil && strings.Contains(string(raw), "sentence_transformers.models.Pooling")
}

// Embedder is a loaded text-embedding checkpoint with its tokenizer.
// EmbeddingGemma 2 runs its own pipeline (<bos> … <eos>, mean pool,
// projection, normalise); the others run models.TextEmbedder (BERT,
// RoBERTa, ModernBERT, Qwen3-Embedding, Nemotron 3.5 Embed) after the
// tokenizer's post-processor template.
type Embedder struct {
	Spec     Spec
	Model    *models.EmbeddingGemma2 // EmbeddingGemma 2, else nil
	Text     *models.TextEmbedder    // the other families, else nil
	Tok      tokenizer.Tokenizer
	LoadTime time.Duration
	// Prompts are the named prefixes of config_sentence_transformers.json
	// ("query", "document", ...), for callers that pick one by name.
	Prompts  map[string]string
	bos, eos int64
	mu       sync.Mutex
}

// LoadEmbedder loads an embedding repo or folder. Spec.DType picks the
// weight precision of the decoder families (bf16 default; f32 on WebGPU);
// the BERT family loads at F32.
func LoadEmbedder(spec Spec) (*Embedder, error) {
	t0 := time.Now()
	dev, err := pickDevice(spec.Device)
	if err != nil {
		return nil, err
	}
	if spec.Repo == "" {
		return nil, errors.New("engine: embedder spec needs Repo")
	}
	mt, err := hfModelType(spec.Repo)
	if err != nil {
		return nil, err
	}
	arch := ""
	if mt != "embedding_gemma2" {
		if arch = models.TextEmbedArch(spec.Repo); arch == "" {
			return nil, fmt.Errorf("engine: model_type %q is not an embedding model", mt)
		}
	}
	tokPath, err := hub.Download(spec.Repo, "main", "tokenizer.json")
	if err != nil {
		return nil, err
	}
	var tok tokenizer.Tokenizer
	if arch == "" {
		f, err := os.Open(tokPath)
		if err != nil {
			return nil, err
		}
		tok, err = tokenizer.LoadBPE(f)
		f.Close()
		if err != nil {
			return nil, err
		}
	} else {
		// tokenizer_config.json (added tokens) is read beside it when present.
		_, _ = hub.Download(spec.Repo, "main", "tokenizer_config.json")
		if tok, err = tokenizer.Load(tokPath); err != nil {
			return nil, err
		}
	}
	wdt := dtype.BF16
	if strings.EqualFold(spec.DType, "f32") || dev.Kind() == device.KindWebGPU {
		wdt = dtype.F32
	}
	e := &Embedder{Spec: spec, Tok: tok, Prompts: sentencePrompts(spec.Repo)}
	if arch == "" {
		err = loadWeights(false, 0, func() (err error) { e.Model, err = models.LoadEmbeddingGemma2FromHF(spec.Repo, dev, wdt); return })
		if err != nil {
			return nil, err
		}
		e.bos, e.eos = int64(tok.TokenToID("<bos>")), int64(tok.TokenToID("<eos>"))
		e.Spec.Family = "embedding_gemma2"
	} else {
		err = loadWeights(false, 0, func() (err error) { e.Text, err = models.LoadTextEmbedder(spec.Repo, dev, wdt); return })
		if err != nil {
			return nil, err
		}
		e.Spec.Family = arch
	}
	e.LoadTime = time.Since(t0)
	return e, nil
}

// sentencePrompts reads config_sentence_transformers.json's prompts.
func sentencePrompts(repo string) map[string]string {
	p, err := hub.Download(repo, "main", "config_sentence_transformers.json")
	if err != nil {
		return nil
	}
	raw, err := os.ReadFile(p)
	if err != nil {
		return nil
	}
	var c struct {
		Prompts map[string]string `json:"prompts"`
	}
	if json.Unmarshal(raw, &c) != nil {
		return nil
	}
	return c.Prompts
}

// Dim is the embedding width (768 for EmbeddingGemma 2).
func (e *Embedder) Dim() int {
	if e.Text != nil {
		return e.Text.Dim
	}
	return e.Model.EmbeddingDim()
}

// Encode tokenizes one text as the checkpoint expects, truncated to the
// model's context: EmbeddingGemma 2 wraps it in <bos> … <eos>; the others
// apply the tokenizer's post-processor template (BERT [CLS] … [SEP],
// RoBERTa <s> … </s>, Qwen3-Embedding … <|endoftext|>). Nemotron 3.5 Embed
// takes no specials; see EncodePrefixed for its prefix.
func (e *Embedder) Encode(text string) []int64 {
	return e.EncodePrefixed(text, "")
}

// EncodePrefixed is Encode with a prompt prefix ("query: ", Qwen3's
// "Instruct: …\nQuery:"), which sentence-transformers joins to the text.
// For Nemotron 3.5 Embed it follows the model's retrieval chat template:
// the prefix without trailing spaces, one space, then the text with a
// zero-width non-joiner after every "[" and "<".
func (e *Embedder) EncodePrefixed(text, prefix string) []int64 {
	if e.Text == nil {
		return e.encodeGemma(prefix + text)
	}
	if e.Text.Arch == "nemotron" {
		marked := strings.NewReplacer("[", "[‌", "<", "<‌").Replace(text)
		if prefix != "" {
			marked = strings.TrimRight(prefix, " ") + " " + marked
		}
		return toI64(clip(e.Tok.Encode(marked), e.Text.MaxTokens))
	}
	text = prefix + text
	plain := e.Tok.Encode(text)
	te, ok := e.Tok.(tokenizer.TemplateEncoder)
	if !ok {
		return toI64(clip(plain, e.Text.MaxTokens))
	}
	full := te.EncodeWithSpecial(text)
	if len(full) <= e.Text.MaxTokens {
		return toI64(full)
	}
	// Truncate the text, keep the template's specials (HF truncation).
	pre := 0
	for pre < len(full) && !slices.Equal(full[pre:min(len(full), pre+len(plain))], plain) {
		pre++
	}
	if pre == len(full) {
		return toI64(clip(full, e.Text.MaxTokens))
	}
	suf := full[pre+len(plain):]
	keep := max(0, e.Text.MaxTokens-pre-len(suf))
	out := append(append(append([]int32(nil), full[:pre]...), plain[:keep]...), suf...)
	return toI64(clip(out, e.Text.MaxTokens))
}

func (e *Embedder) encodeGemma(text string) []int64 {
	ids := make([]int64, 0, 16)
	if e.bos >= 0 {
		ids = append(ids, e.bos)
	}
	for _, id := range e.Tok.Encode(text) {
		ids = append(ids, int64(id))
	}
	if max := e.Model.MaxContext() - 1; len(ids) > max {
		ids = ids[:max]
	}
	if e.eos >= 0 {
		ids = append(ids, e.eos)
	}
	return ids
}

func clip(ids []int32, n int) []int32 {
	if n > 0 && len(ids) > n {
		return ids[:n]
	}
	return ids
}

// ErrEmbedTooLarge is returned by EmbedLimit for a batch over its budget.
var ErrEmbedTooLarge = errors.New("engine: embedding batch too large")

// Embed returns one L2-normalised embedding per text and the total token
// count. Texts are run as one padded batch.
func (e *Embedder) Embed(texts []string) ([][]float32, int, error) {
	return e.EmbedLimit(texts, 0)
}

// EmbedLimit is Embed that refuses (ErrEmbedTooLarge) a batch whose padded
// size, texts × longest tokenized text, exceeds maxPadded (0: no limit),
// before running the model.
func (e *Embedder) EmbedLimit(texts []string, maxPadded int) ([][]float32, int, error) {
	return e.EmbedPrefixed(texts, "", maxPadded)
}

// EmbedPrefixed is EmbedLimit with a prompt prefix on every text (see
// EncodePrefixed).
func (e *Embedder) EmbedPrefixed(texts []string, prefix string, maxPadded int) ([][]float32, int, error) {
	if len(texts) == 0 {
		return nil, 0, errors.New("engine: no input")
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	ids := make([][]int64, len(texts))
	T, total := 0, 0
	for i, s := range texts {
		ids[i] = e.EncodePrefixed(s, prefix)
		if len(ids[i]) == 0 {
			return nil, 0, fmt.Errorf("engine: input %d has no tokens", i)
		}
		T = max(T, len(ids[i]))
		total += len(ids[i])
	}
	B := len(ids)
	if maxPadded > 0 && B*T > maxPadded {
		return nil, 0, fmt.Errorf("%w: %d inputs × %d tokens exceeds %d padded tokens", ErrEmbedTooLarge, B, T, maxPadded)
	}
	if e.Text != nil {
		vecs, err := e.Text.Embed(ids)
		return vecs, total, err
	}
	flat, keep := make([]int64, B*T), make([]int64, B*T)
	for b, s := range ids {
		copy(flat[b*T:], s)
		for j := range s {
			keep[b*T+j] = 1
		}
	}
	dev := e.Model.TokenEmb.Weight.Device()
	tk, err := tensor.New(flat, []int{B, T}, dev)
	if err != nil {
		return nil, 0, err
	}
	var mk *tensor.Tensor
	if B > 1 {
		if mk, err = tensor.New(keep, []int{B, T}, dev); err != nil {
			return nil, 0, err
		}
	}
	emb, err := e.Model.Embed(tk, mk)
	if err != nil {
		return nil, 0, err
	}
	if emb, err = emb.To(device.CPU()); err != nil {
		return nil, 0, err
	}
	all := tensor.MustSlice[float32](emb)
	D := e.Dim()
	out := make([][]float32, B)
	for b := range out {
		out[b] = append([]float32(nil), all[b*D:(b+1)*D]...)
	}
	return out, total, nil
}
