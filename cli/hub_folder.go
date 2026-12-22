package cli

import (
	"errors"
	"fmt"
	"os"
	"path"
	"path/filepath"
	"strings"

	"github.com/sushvibez/light/hub"
)

// resolveFolder resolves a component folder: spec itself when it exists,
// else a folder of a Hub repo, "org/repo/folder" (or "org/repo" for its
// root), whose files are downloaded into the Hub cache. A repo of
// `light convert` outputs (scripts/colab/convert_fp8.py) is read this way.
func resolveFolder(spec string) (string, error) {
	_, statErr := os.Stat(spec)
	if statErr == nil {
		return spec, nil
	}
	if !errors.Is(statErr, os.ErrNotExist) || filepath.IsAbs(spec) {
		return "", statErr
	}
	parts := strings.Split(strings.Trim(filepath.ToSlash(spec), "/"), "/")
	if len(parts) < 2 || strings.HasPrefix(spec, "/") || parts[0] == "" || strings.ContainsAny(parts[0][:1], ".~") {
		return "", statErr
	}
	repo, folder := parts[0]+"/"+parts[1], path.Join(parts[2:]...)
	files, err := hub.ListFiles(repo, "main")
	if err != nil {
		return "", fmt.Errorf("no such folder, and from the Hub: %w", err)
	}
	var names []string
	config, weights := false, false
	for _, f := range files {
		dir, name := path.Split(f.Name)
		if strings.Trim(dir, "/") != folder {
			continue
		}
		switch {
		case strings.HasSuffix(name, ".safetensors"):
			weights = true
		case name == "config.json":
			config = true
		case !strings.HasSuffix(name, ".json"):
			continue // README, .gitattributes
		}
		names = append(names, f.Name)
	}
	if !config || !weights {
		return "", fmt.Errorf("%s has no config.json with .safetensors weights in %q", repo, "/"+folder)
	}
	var dir string
	for _, n := range names {
		p, err := hub.Download(repo, "main", n)
		if err != nil {
			return "", err
		}
		dir = filepath.Dir(p)
	}
	return dir, nil
}
