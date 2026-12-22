package engine

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/sushvibez/light/hub"
)

// ErrNotAllowed is returned (wrapped) when an HTTP request names a model
// that is neither allowed nor fully cached and downloads are off.
var ErrNotAllowed = errors.New("downloads are disabled (start light serve with -allow-download)")

// mayLoad reports whether a request may load spec: always with
// AllowDownload, for ids / repos in Allow (the models given on the
// command line), for local files and folders, and for Hub repos whose
// weights are all in the cache. Anything else would start a download a
// client chose, so it is refused.
func (l Limits) mayLoad(spec Spec) error {
	if l.AllowDownload {
		return nil
	}
	for _, a := range l.Allow {
		if a != "" && (a == spec.ID || a == spec.Repo) {
			return nil
		}
	}
	if spec.GGUF != "" {
		if _, err := os.Stat(spec.GGUF); err != nil {
			return fmt.Errorf("model %q: %s is missing", spec.ID, spec.GGUF)
		}
		if spec.Repo == "" || spec.TokenizerPath != "" {
			return nil
		}
	}
	if spec.Repo == "" || repoCached(spec.Repo) {
		return nil
	}
	return fmt.Errorf("model %q is not fully cached locally: %w", spec.ID, ErrNotAllowed)
}

// weightExts are the checkpoint file types repoCached looks for.
var weightExts = map[string]bool{".safetensors": true, ".gguf": true, ".pth": true, ".pt": true, ".bin": true, ".onnx": true}

// repoCached reports whether repo is a local folder, or a Hub repo whose
// cached snapshot (refs/main, else any) holds weights and, when
// it has a *.safetensors.index.json, every shard the index names.
func repoCached(repo string) bool {
	if fi, err := os.Stat(repo); err == nil && fi.IsDir() {
		return true
	}
	if strings.Count(repo, "/") != 1 || strings.Contains(repo, "..") || strings.ContainsAny(repo, `\:`) {
		return false
	}
	root, err := hub.CacheDir()
	if err != nil {
		return false
	}
	repoDir := filepath.Join(root, "models--"+strings.ReplaceAll(repo, "/", "--"))
	var snaps []string
	if sha, err := os.ReadFile(filepath.Join(repoDir, "refs", "main")); err == nil {
		snaps = append(snaps, filepath.Join(repoDir, "snapshots", strings.TrimSpace(string(sha))))
	}
	more, _ := filepath.Glob(filepath.Join(repoDir, "snapshots", "*"))
	snaps = append(snaps, more...)
	for _, snap := range snaps {
		if snapshotComplete(snap) {
			return true
		}
	}
	return false
}

// snapshotComplete: at least one weight file, and every shard of every
// safetensors index present.
func snapshotComplete(snap string) bool {
	weights := false
	err := filepath.WalkDir(snap, func(p string, d os.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			return nil
		}
		name := d.Name()
		if strings.HasSuffix(name, ".safetensors.index.json") {
			raw, err := os.ReadFile(p)
			if err != nil {
				return err
			}
			var idx struct {
				WeightMap map[string]string `json:"weight_map"`
			}
			if err := json.Unmarshal(raw, &idx); err != nil {
				return err
			}
			for _, shard := range idx.WeightMap {
				if _, err := os.Stat(filepath.Join(filepath.Dir(p), filepath.FromSlash(shard))); err != nil {
					return err
				}
			}
			return nil
		}
		if weightExts[strings.ToLower(filepath.Ext(name))] {
			if _, err := os.Stat(p); err != nil { // a dangling symlink is not cached
				return err
			}
			weights = true
		}
		return nil
	})
	return err == nil && weights
}
