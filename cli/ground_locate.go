package cli

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/sushvibez/light/engine"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/tokenizer"
)

// isLocateAnything reports whether a `light ground` model argument is a
// LocateAnything checkpoint: its name, or a folder whose config.json says
// model_type locateanything; cmdGround hands these to groundLocate.
func isLocateAnything(model string) bool {
	if strings.Contains(strings.ToLower(model), "locateanything") {
		return true
	}
	raw, err := os.ReadFile(filepath.Join(model, "config.json"))
	if err != nil {
		return false
	}
	var c struct {
		ModelType string `json:"model_type"`
	}
	return json.Unmarshal(raw, &c) == nil && c.ModelType == "locateanything"
}

// locateOpts are `light ground`'s settings for a LocateAnything model.
type locateOpts struct {
	device, task, query, prompt, mode, out string
	maxTok, limit                          int
	temp, topP, rep                        float64
	seed                                   uint64
}

// groundLocate is LocateAnything grounding for cmdGround: detection,
// referring, pointing, OCR and GUI elements as boxes / points in JSON.
func groundLocate(model, image string, o locateOpts) error {
	question := o.prompt
	if question == "" {
		var err error
		if question, err = models.LocateAnythingQuestion(o.task, o.query); err != nil {
			return err
		}
	}
	img, err := engine.LoadImage(image)
	if err != nil {
		return err
	}
	d, err := engine.PickDevice(o.device)
	if err != nil {
		return err
	}
	dir, err := visionSnapshot(model)
	if err != nil {
		return err
	}
	tok, err := locateTokenizer(dir)
	if err != nil {
		return fmt.Errorf("locateanything tokenizer: %w", err)
	}
	t0 := time.Now()
	m, err := models.LoadLocateAnything(dir, d)
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "loaded %s in %.1f s on %v\n", model, time.Since(t0).Seconds(), d)

	rgb, W, H := models.ImageRGB(img)
	pix, gh, gw, err := models.LocateAnythingPixels(rgb, W, H, m.Cfg.Vision.PatchSize, o.limit)
	if err != nil {
		return err
	}
	t1 := time.Now()
	feats, err := m.ImageFeatures(pix, gh, gw)
	if err != nil {
		return err
	}
	var ids []int
	for _, t := range tok.Encode(models.LocateAnythingPrompt(question, feats.Dim(0))) {
		ids = append(ids, int(t))
	}
	maxLen := 0 // the tokenizer's model_max_length caps prompt + reply
	if raw, err := os.ReadFile(filepath.Join(dir, "tokenizer_config.json")); err == nil {
		var tc struct {
			MaxLen float64 `json:"model_max_length"`
		}
		if json.Unmarshal(raw, &tc) == nil && tc.MaxLen > 0 && tc.MaxLen < 1e9 {
			maxLen = int(tc.MaxLen)
		}
	}
	steps, pbd := 0, 0
	gen, err := m.Generate(ids, feats, models.LocateAnythingOptions{Mode: o.mode, MaxNewTokens: o.maxTok, MaxLength: maxLen, RepetitionPenalty: o.rep,
		TopP: o.topP, Temperature: o.temp, Seed: o.seed, OnStep: func(s models.LocateAnythingStep) {
			steps++
			if s.PBD {
				pbd++
			}
		}})
	if err != nil {
		return err
	}
	g32 := make([]int32, len(gen))
	for i, t := range gen {
		g32[i] = int32(t)
	}
	reply := strings.TrimSpace(tok.Decode(g32))
	fmt.Fprintf(os.Stderr, "%d image tokens (%d x %d patches), %d tokens in %d forwards (%d parallel) in %.1f s\n",
		feats.Dim(0), gw, gh, len(gen), steps, pbd, time.Since(t1).Seconds())

	res := struct {
		Model       string                       `json:"model"`
		Task        string                       `json:"task"`
		Prompt      string                       `json:"prompt"`
		Mode        string                       `json:"mode"`
		Reply       string                       `json:"reply"`
		Width       int                          `json:"width"`
		Height      int                          `json:"height"`
		Predictions []models.LocateAnythingLabel `json:"predictions"`
	}{Model: model, Task: o.task, Prompt: question, Mode: o.mode, Reply: reply, Width: W, Height: H,
		Predictions: models.ParseLocateAnything(reply, W, H)}
	if res.Predictions == nil {
		res.Predictions = []models.LocateAnythingLabel{}
	}
	js, err := json.MarshalIndent(res, "", "  ")
	if err != nil {
		return err
	}
	if o.out != "" {
		return os.WriteFile(o.out, append(js, '\n'), 0o644)
	}
	fmt.Println(string(js))
	return nil
}

// locateTokenizer builds the Qwen2 byte-level BPE from vocab.json and
// merges.txt with the added tokens of tokenizer_config.json (the release
// ships no tokenizer.json), as omniTokenizer does for a Hub repo.
func locateTokenizer(dir string) (tokenizer.Tokenizer, error) {
	if _, err := os.Stat(filepath.Join(dir, "tokenizer.json")); err == nil {
		return tokenizer.Load(filepath.Join(dir, "tokenizer.json"))
	}
	vocab, err := os.ReadFile(filepath.Join(dir, "vocab.json"))
	if err != nil {
		return nil, err
	}
	mraw, err := os.ReadFile(filepath.Join(dir, "merges.txt"))
	if err != nil {
		return nil, err
	}
	var merges []string
	for _, l := range strings.Split(strings.ReplaceAll(string(mraw), "\r\n", "\n"), "\n") {
		if l != "" && !strings.HasPrefix(l, "#version") {
			merges = append(merges, l)
		}
	}
	conf, err := os.ReadFile(filepath.Join(dir, "tokenizer_config.json"))
	if err != nil {
		return nil, err
	}
	var c struct {
		Decoder map[string]struct {
			Content string `json:"content"`
			Special bool   `json:"special"`
		} `json:"added_tokens_decoder"`
	}
	if err := json.Unmarshal(conf, &c); err != nil {
		return nil, fmt.Errorf("tokenizer_config.json: %w", err)
	}
	var added []map[string]any
	for id, a := range c.Decoder {
		var n int
		if _, err := fmt.Sscan(id, &n); err != nil {
			continue
		}
		added = append(added, map[string]any{"id": n, "content": a.Content, "single_word": false, "lstrip": false,
			"rstrip": false, "normalized": false, "special": a.Special})
	}
	doc := map[string]any{
		"added_tokens": added,
		"normalizer":   map[string]any{"type": "NFC"},
		"pre_tokenizer": map[string]any{"type": "Sequence", "pretokenizers": []any{
			map[string]any{"type": "Split", "pattern": map[string]any{"Regex": `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`},
				"behavior": "Isolated", "invert": false},
			map[string]any{"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false},
		}},
		"decoder": map[string]any{"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false},
		"model": map[string]any{"type": "BPE", "vocab": json.RawMessage(vocab), "merges": merges,
			"byte_fallback": false, "ignore_merges": false},
	}
	data, err := json.Marshal(doc)
	if err != nil {
		return nil, err
	}
	return tokenizer.Parse(data)
}
