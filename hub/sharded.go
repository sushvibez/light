package hub

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"sort"
	"strings"
)

// indexJSON mirrors HuggingFace's `model.safetensors.index.json` layout.
type indexJSON struct {
	Metadata  map[string]any    `json:"metadata"`
	WeightMap map[string]string `json:"weight_map"` // tensor name → shard filename
}

// DownloadModelSafetensors fetches a model's safetensors weights, transparently
// handling both single-file and sharded layouts. Returns the list of local
// paths to feed into `safetensors.LoadFiles` (in load order).
//
// Resolution rules, matching the HuggingFace Python client:
//
//  1. Try `model.safetensors`; if the repo ships one, use it.
//  2. Otherwise download `model.safetensors.index.json` and every shard it
//     names (`model-00001-of-NNNNN.safetensors`, …).
//  3. Otherwise fail with both probe errors so the user sees the layout.
//
// Each underlying file is cached on disk via `Download`.
func DownloadModelSafetensors(repo, revision string) ([]string, error) {
	return DownloadModelSafetensorsContext(context.Background(), repo, revision)
}

// DownloadModelSafetensorsContext is DownloadModelSafetensors with a
// context (see DownloadContext).
func DownloadModelSafetensorsContext(ctx context.Context, repo, revision string) ([]string, error) {
	return DownloadModelSafetensorsSkipping(ctx, repo, revision, nil)
}

// DownloadModelSafetensorsSkipping is DownloadModelSafetensorsContext that,
// in the sharded layout, leaves out every shard whose tensors all start
// with one of skip (tensor-name prefixes, e.g. a multimodal checkpoint's
// "model.vision_tokenizer." when only its language model is loaded). A
// single-file checkpoint is fetched whole.
func DownloadModelSafetensorsSkipping(ctx context.Context, repo, revision string, skip []string) ([]string, error) {
	if revision == "" {
		revision = "main"
	}
	// Try the single-file form first. On a 404 we fall through to the sharded
	// layout; other errors (auth, network) bubble up. Offline, a single file
	// missing from the cache likewise falls through to cached shards.
	p, sha, err := downloadAt(ctx, repo, revision, "model.safetensors", nil)
	if err == nil {
		return []string{p}, nil
	}
	if !isHTTPNotFound(err) && !errors.Is(err, ErrOffline) {
		return nil, err
	}
	if sha != "" {
		revision = sha // the probe's commit: the whole load stays on it
	}
	// Sharded layout: index.json names every shard.
	// Shards are then fetched from the commit the index came from, so a
	// branch moving mid-load cannot mix commits.
	var idxPath string
	idxPath, sha, err = downloadAt(ctx, repo, revision, "model.safetensors.index.json", nil)
	if err != nil {
		return nil, fmt.Errorf("DownloadModelSafetensors: neither single nor sharded weights found for %s: %w", repo, err)
	}
	raw, err := os.ReadFile(idxPath)
	if err != nil {
		return nil, err
	}
	var idx indexJSON
	if err := json.Unmarshal(raw, &idx); err != nil {
		return nil, fmt.Errorf("DownloadModelSafetensors: parse index: %w", err)
	}
	if len(idx.WeightMap) == 0 {
		return nil, fmt.Errorf("DownloadModelSafetensors: empty weight_map in %s", repo)
	}
	uniq := make(map[string]struct{}, 8)
	needed := make(map[string]bool, 8) // shard → holds a tensor not skipped
	for name, shard := range idx.WeightMap {
		// Shard names are checkpoint-controlled: reject traversal before
		// fetching anything.
		if _, err := artifactPath(shard); err != nil {
			return nil, fmt.Errorf("DownloadModelSafetensors: %s index: %w", repo, err)
		}
		uniq[shard] = struct{}{}
		if !hasAnyPrefix(name, skip) {
			needed[shard] = true
		}
	}
	for s := range uniq {
		if !needed[s] {
			delete(uniq, s)
		}
	}
	if len(uniq) == 0 {
		return nil, fmt.Errorf("DownloadModelSafetensors: every shard of %s is skipped", repo)
	}
	if sha != "" {
		revision = sha
	}
	shards := make([]string, 0, len(uniq))
	for s := range uniq {
		shards = append(shards, s)
	}
	sort.Strings(shards) // deterministic load order
	paths := make([]string, len(shards))
	for i, shard := range shards {
		p, _, err := downloadAt(ctx, repo, revision, shard, nil)
		if err != nil {
			return nil, fmt.Errorf("DownloadModelSafetensors: shard %s: %w", shard, err)
		}
		paths[i] = p
	}
	return paths, nil
}

func hasAnyPrefix(s string, prefixes []string) bool {
	for _, p := range prefixes {
		if strings.HasPrefix(s, p) {
			return true
		}
	}
	return false
}
