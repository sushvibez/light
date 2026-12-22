package models

import (
	"bytes"
	"encoding/json"
	"fmt"
	"image"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/tokenizer"
)

// ZeroShotClassifier is zero-shot image classification with a CLIP or
// SigLIP model, as transformers' zero-shot-image-classification pipeline
// runs it: each label put into a template ("This is a photo of {}."), the
// image preprocessed by the model's processor, logits_per_image, then a
// softmax over the labels (CLIP) or a sigmoid per label (SigLIP).
type ZeroShotClassifier struct {
	Model *ImageText
	Proc  ImageProcessorConfig
	// Tokenize returns a label's token ids and the number of real tokens
	// to mask the rest with (0: no attention mask, what both pipelines do).
	Tokenize func(text string) ([]int32, int)
	dev      device.Device
}

// ZeroShotScore is one label's result.
type ZeroShotScore struct {
	Label       string
	Logit, Prob float32
}

// LoadZeroShot loads a CLIPModel or SiglipModel folder with its tokenizer
// (CLIP: vocab.json + merges.txt; SigLIP: spiece.model) and
// preprocessor_config.json.
func LoadZeroShot(dir string, dev device.Device) (*ZeroShotClassifier, error) {
	m, err := LoadImageText(dir, dev)
	if err != nil {
		return nil, err
	}
	if m.Text == nil || m.Vision == nil {
		return nil, fmt.Errorf("zero-shot: %s needs both the text and the vision tower (a CLIPModel / SiglipModel)", dir)
	}
	z := &ZeroShotClassifier{Model: m, dev: dev}
	fam := "clip"
	if m.SigLIP {
		fam = "siglip"
	}
	if z.Proc, err = LoadImageProcessor(dir, fam); err != nil {
		return nil, err
	}
	if m.SigLIP {
		tok, err := tokenizer.LoadSentencePieceModel(filepath.Join(dir, "spiece.model"))
		if err != nil {
			return nil, err
		}
		z.Tokenize = siglipTokenize(tok, len(m.Text.pos)/m.Text.Cfg.HiddenSize)
	} else {
		vocab, merges, err := clipTokenizerFiles(dir)
		if err != nil {
			return nil, err
		}
		tok, err := tokenizer.LoadCLIPTokenizer(bytes.NewReader(vocab), bytes.NewReader(merges))
		if err != nil {
			return nil, err
		}
		maxLen := len(m.Text.pos) / m.Text.Cfg.HiddenSize
		z.Tokenize = func(text string) ([]int32, int) {
			ids := tok.Encode(text, maxLen)
			for i, id := range ids {
				if i > 0 && id == tok.EOS() {
					return ids[:i+1], 0
				}
			}
			return ids, 0
		}
	}
	return z, nil
}

// clipTokenizerFiles returns vocab.json and merges.txt, taken from
// tokenizer.json's BPE model when the folder has only that (transformers
// 5's save_pretrained).
func clipTokenizerFiles(dir string) (vocab, merges []byte, err error) {
	vocab, err = os.ReadFile(filepath.Join(dir, "vocab.json"))
	if err == nil {
		merges, err = os.ReadFile(filepath.Join(dir, "merges.txt"))
		return vocab, merges, err
	}
	raw, err := os.ReadFile(filepath.Join(dir, "tokenizer.json"))
	if err != nil {
		return nil, nil, fmt.Errorf("clip tokenizer: no vocab.json + merges.txt or tokenizer.json in %s", dir)
	}
	var tj struct {
		Model struct {
			Vocab  json.RawMessage   `json:"vocab"`
			Merges []json.RawMessage `json:"merges"`
		} `json:"model"`
	}
	if err := json.Unmarshal(raw, &tj); err != nil {
		return nil, nil, fmt.Errorf("tokenizer.json: %w", err)
	}
	var b strings.Builder
	for _, m := range tj.Model.Merges {
		var s string
		var pair []string
		if json.Unmarshal(m, &s) == nil {
			b.WriteString(s)
		} else if json.Unmarshal(m, &pair) == nil && len(pair) == 2 {
			b.WriteString(pair[0] + " " + pair[1])
		} else {
			return nil, nil, fmt.Errorf("tokenizer.json: merge %s", m)
		}
		b.WriteByte('\n')
	}
	return tj.Model.Vocab, []byte(b.String()), nil
}

var siglipPunct = regexp.MustCompile("[" + regexp.QuoteMeta("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~") + "]")
var siglipSpaces = regexp.MustCompile(`\s+`)

// siglipTokenize is SiglipTokenizer with padding="max_length": the text
// canonicalised (punctuation removed, whitespace collapsed), lower-cased,
// SentencePiece-encoded, then </s> appended and padded with </s> to the
// model's length.
func siglipTokenize(tok *tokenizer.SentencePieceModel, maxLen int) func(string) ([]int32, int) {
	eos := tok.TokenToID("</s>")
	return func(text string) ([]int32, int) {
		text = siglipPunct.ReplaceAllString(strings.ToLower(text), "")
		text = strings.TrimSpace(siglipSpaces.ReplaceAllString(text, " "))
		ids := tok.Encode(text)
		if len(ids) > maxLen-1 {
			ids = ids[:maxLen-1]
		}
		ids = append(ids, eos)
		for len(ids) < maxLen {
			ids = append(ids, eos)
		}
		// No attention mask: SiglipTokenizer returns none, so the model
		// attends to the padding as it was trained (checked on
		// google/siglip-base-patch16-224).
		return ids, 0
	}
}

// Classify scores labels for img; template's "{}" takes each label (empty:
// "This is a photo of {}.", the pipeline's default). Results come sorted
// by probability.
func (z *ZeroShotClassifier) Classify(img image.Image, labels []string, template string) ([]ZeroShotScore, error) {
	if len(labels) == 0 {
		return nil, fmt.Errorf("zero-shot: no labels")
	}
	if template == "" {
		template = "This is a photo of {}."
	}
	p, err := PreprocessImage(img, z.Proc)
	if err != nil {
		return nil, err
	}
	px, err := tensor.New(p.Pixels, []int{1, 3, p.H, p.W}, z.dev)
	if err != nil {
		return nil, err
	}
	ie, err := z.Model.ImageEmbeds(px)
	if err != nil {
		return nil, err
	}
	ids := make([][]int32, len(labels))
	valid := make([]int, len(labels))
	for i, l := range labels {
		ids[i], valid[i] = z.Tokenize(strings.ReplaceAll(template, "{}", l))
	}
	te, err := z.Model.TextEmbeds(ids, valid)
	if err != nil {
		return nil, err
	}
	lg, err := z.Model.Logits(ie, te)
	if err != nil {
		return nil, err
	}
	pr := z.Model.Probs(lg[0])
	out := make([]ZeroShotScore, len(labels))
	for i, l := range labels {
		out[i] = ZeroShotScore{Label: l, Logit: lg[0][i], Prob: pr[i]}
	}
	sort.SliceStable(out, func(a, b int) bool { return out[a].Prob > out[b].Prob })
	return out, nil
}
