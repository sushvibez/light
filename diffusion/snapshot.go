package diffusion

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/sushvibez/light/hub"
)

// Snapshot returns a local directory holding a diffusers pipeline: repo
// itself when it is a directory, else the Hub snapshot of repo with every
// component folder named in model_index.json downloaded (weights in
// safetensors only; root-level single-file checkpoints are skipped).
func Snapshot(repo string) (string, error) {
	return SnapshotWithProgress(repo, nil)
}

// DownloadProgress reports a component file's download (done of total
// bytes; total 0 if unknown). Files already cached are not reported.
type DownloadProgress func(file string, done, total int64)

// SnapshotWithProgress is Snapshot reporting each file as it downloads.
func SnapshotWithProgress(repo string, progress DownloadProgress) (string, error) {
	return snapshot(repo, progress, nil)
}

// SnapshotExcept is SnapshotWithProgress without the weights of the
// components in skip: what a caller fetches ahead of a load that takes
// those components from converted folders.
func SnapshotExcept(repo string, progress DownloadProgress, skip map[string]string) (string, error) {
	return snapshot(repo, progress, skip)
}

// snapshotExcept is Snapshot without the weights of the components in
// skip (their config files still come), for components loaded from
// elsewhere (a separately converted FP8 transformer folder).
func snapshotExcept(repo string, skip map[string]string) (string, error) {
	return snapshot(repo, nil, skip)
}

func snapshot(repo string, progress DownloadProgress, skip map[string]string) (string, error) {
	if st, err := os.Stat(repo); err == nil && st.IsDir() {
		return repo, nil
	}
	idx, err := hub.Download(repo, "main", "model_index.json")
	if err != nil {
		// Modular pipelines (FLUX 3 Image Klein) ship modular_model_index.json
		// instead; its keys name the component folders just the same.
		var merr error
		if idx, merr = hub.Download(repo, "main", "modular_model_index.json"); merr != nil {
			if IsMingImage(repo) { // no index at all
				return mingImageFiles(repo, progress, skip)
			}
			return "", fmt.Errorf("diffusion: %s: %w", repo, err)
		}
	}
	raw, err := os.ReadFile(idx)
	if err != nil {
		return "", err
	}
	var index map[string]any
	if err := json.Unmarshal(raw, &index); err != nil {
		return "", fmt.Errorf("diffusion: model_index.json: %w", err)
	}
	if index["_class_name"] == MiniMaxH3ImageClass { // two layouts of each model, and another repo's text encoder
		dir, _, err := minimaxH3ImageFiles(repo, progress, skip)
		return dir, err
	}
	files, err := hub.ListFiles(repo, "main")
	if err != nil {
		return "", err
	}
	safetensors := map[string]bool{} // component folders that ship safetensors
	for _, f := range files {
		if dir, _, ok := strings.Cut(f.Name, "/"); ok && strings.HasSuffix(f.Name, ".safetensors") {
			safetensors[dir] = true
		}
	}
	for _, f := range files {
		dir, _, ok := strings.Cut(f.Name, "/")
		if !ok {
			continue // root files: README, single-file checkpoints
		}
		if _, isComponent := index[dir]; !isComponent {
			continue
		}
		if safetensors[dir] && (strings.HasSuffix(f.Name, ".bin") || strings.HasSuffix(f.Name, ".pt")) {
			continue
		}
		if skip[dir] != "" && (strings.HasSuffix(f.Name, ".safetensors") || strings.HasSuffix(f.Name, ".bin") || strings.HasSuffix(f.Name, ".pt")) {
			continue // loaded from skip[dir] instead
		}
		if strings.HasSuffix(f.Name, ".msgpack") || strings.HasSuffix(f.Name, ".h5") || strings.HasSuffix(f.Name, ".onnx") {
			continue
		}
		// Large files over flaky connections: retry, resuming the partial file.
		var derr error
		for attempt := range 4 {
			if attempt > 0 {
				time.Sleep(time.Duration(attempt) * 2 * time.Second)
			}
			var p hub.Progress
			if progress != nil {
				name := f.Name
				p = func(done, total int64) { progress(name, done, total) }
			}
			if _, derr = hub.DownloadWithProgress(repo, "main", f.Name, p); derr == nil {
				break
			}
		}
		if derr != nil {
			return "", fmt.Errorf("diffusion: %s/%s: %w", repo, f.Name, derr)
		}
	}
	return filepath.Dir(idx), nil
}
