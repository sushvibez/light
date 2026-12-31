package engine

import (
	"context"
	"fmt"
	"os"

	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/tokenizer"
)

// prefetchSpec downloads, under ctx, the Hub files a chat load of spec
// reads: config.json, the tokenizer files, generation_config.json and
// (unless a GGUF provides the weights) the safetensors weights, single
// file or index + shards (less the shards of parts a text-only load does
// not read: models.TextOnlySkippedTensors). The per-model loaders fetch through the
// context-free hub wrappers; after this they find everything in the cache,
// so the long, network-bound part of a load is the cancelable one.
//
// Only a context error, or a config.json the loader refuses, is returned. Any
// other failure (a file the repo does not ship, a non-safetensors layout,
// offline) is left for the loader to meet and report as it always has.
// Canceling leaves a resumable .part file (see hub.DownloadContext).
func prefetchSpec(ctx context.Context, spec Spec) error {
	if err := ctx.Err(); err != nil {
		return fmt.Errorf("engine: load %s: %w", spec.ID, err)
	}
	if spec.Repo == "" {
		return nil
	}
	if _, err := os.Stat(spec.Repo); err == nil {
		return nil // a local checkpoint directory (or BlinkDL .pth file): nothing to fetch
	}
	files := []string{"config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json"}
	for _, f := range files {
		if f == "tokenizer.json" {
			if spec.TokenizerPath != "" {
				continue
			}
			if mt, err := models.HFModelType(spec.Repo); err == nil && isQwen4(mt) {
				f = Qwen4Tokenizer
			} else if err == nil && isRWKV(mt) {
				f = tokenizer.RWKVWorldVocab
			}
		}
		_, _ = hub.DownloadContext(ctx, spec.Repo, "main", f)
		if err := ctx.Err(); err != nil {
			return fmt.Errorf("engine: load %s: fetching %s: %w", spec.ID, f, err)
		}
	}
	if spec.GGUF == "" {
		if err := models.CheckHFConfig(spec.Repo); err != nil {
			return fmt.Errorf("engine: load %s: %w", spec.ID, err)
		}
		var skip []string // parts a text-only load leaves out (Apertus 1.5's vision and audio tokenizers)
		if mt, err := models.HFModelType(spec.Repo); err == nil {
			skip = models.TextOnlySkippedTensors(mt)
		}
		_, _ = hub.DownloadModelSafetensorsSkipping(ctx, spec.Repo, "main", skip)
		if err := ctx.Err(); err != nil {
			return fmt.Errorf("engine: load %s: fetching weights: %w", spec.ID, err)
		}
	}
	return nil
}
