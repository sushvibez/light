package diffusion

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"

	"github.com/sushvibez/light/hub"
)

const (
	jeverationRepo                  = "linlinlinlinsdada/Jeveration"
	jeverationRevision              = "48c66dceebe76fbfa588072547d5360f8029ee29"
	jeverationBackboneRepo          = "Qwen/Qwen3.5-4B"
	jeverationBackboneRevision      = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
	jeverationTokenizerRepo         = "turkeyju/tokenizer_tatitok_bl128_vq"
	jeverationTokenizerRevision     = "7650d466a955c754265d20e57513518a4e049f00"
	jeverationCLIPRepo              = "timm/vit_large_patch14_clip_336.openai"
	jeverationCLIPRevision          = "81e38efc4637de5023b10e75a7f9bd1c6fa6b010"
	jeverationCLIPTokenizerRepo     = "openai/clip-vit-large-patch14"
	jeverationCLIPTokenizerRevision = "32bd64288804d66eefd0ccbe215aa642df71cc41"
)

// ResolveJeverationAssets fills omitted folders using immutable snapshots in
// the shared Hugging Face Hub cache. Missing files use the regular Hub
// downloader; HF_HUB_OFFLINE makes cache misses errors without network access.
// Explicit local folders are preserved. CLIP weights and vocabulary belong
// to separate repositories and therefore retain separate snapshot folders.
func ResolveJeverationAssets(ctx context.Context, o JeverationOptions) (JeverationOptions, error) {
	if err := ctx.Err(); err != nil {
		return o, err
	}
	fetch := func(repo, rev string, names ...string) (string, error) {
		var dir string
		for _, name := range names {
			p, err := hub.DownloadContext(ctx, repo, rev, name)
			if err != nil {
				return "", fmt.Errorf("jeveration asset %s/%s: %w", repo, name, err)
			}
			if dir == "" {
				dir = filepath.Dir(p)
			}
		}
		return dir, nil
	}
	var err error
	if o.Weights == "" {
		o.Weights, err = fetch(jeverationRepo, jeverationRevision, "jeveration.pt", "decoder512.pt")
		if err != nil {
			return o, err
		}
	}
	if o.Backbone == "" {
		o.Backbone, err = fetch(jeverationBackboneRepo, jeverationBackboneRevision, "config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "model.safetensors.index.json")
		if err != nil {
			return o, err
		}
		raw, err := os.ReadFile(filepath.Join(o.Backbone, "model.safetensors.index.json"))
		if err != nil {
			return o, err
		}
		var index struct {
			WeightMap map[string]string `json:"weight_map"`
		}
		if err = json.Unmarshal(raw, &index); err != nil {
			return o, err
		}
		if len(index.WeightMap) == 0 {
			return o, fmt.Errorf("jeveration: empty backbone weight map")
		}
		unique := map[string]bool{}
		for _, name := range index.WeightMap {
			unique[name] = true
		}
		names := make([]string, 0, len(unique))
		for name := range unique {
			names = append(names, name)
		}
		sort.Strings(names)
		if _, err = fetch(jeverationBackboneRepo, jeverationBackboneRevision, names...); err != nil {
			return o, err
		}
	}
	if o.Tokenizer == "" {
		o.Tokenizer, err = fetch(jeverationTokenizerRepo, jeverationTokenizerRevision, "model.safetensors", "config.json")
		if err != nil {
			return o, err
		}
	}
	// Preserve the earlier --clip DIR convention for folders containing both
	// OpenCLIP weights and the two tokenizer files.
	if o.CLIPTokenizer == "" && o.CLIP != "" {
		_, v := os.Stat(filepath.Join(o.CLIP, "vocab.json"))
		_, m := os.Stat(filepath.Join(o.CLIP, "merges.txt"))
		if v == nil && m == nil {
			o.CLIPTokenizer = o.CLIP
		}
	}
	if o.CLIP == "" {
		o.CLIP, err = fetch(jeverationCLIPRepo, jeverationCLIPRevision, "open_clip_model.safetensors")
		if err != nil {
			return o, err
		}
	}
	if o.CLIPTokenizer == "" {
		o.CLIPTokenizer, err = fetch(jeverationCLIPTokenizerRepo, jeverationCLIPTokenizerRevision, "vocab.json", "merges.txt")
		if err != nil {
			return o, err
		}
	}
	return o, nil
}
