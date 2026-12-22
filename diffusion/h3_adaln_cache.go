package diffusion

import (
	"bufio"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// The AdaLN rows of a MiniMax-H3 schedule depend on the DiT's weights, its
// adapters and the steps' timesteps, not on the prompt, the seed or the
// size. Computing them reads 26 GB of projections, so they are kept on disk
// (about 80 MB a step).
const (
	h3AdaCacheMax   = 1 << 30 // bytes of one schedule: longer ones are not kept
	h3AdaCacheFiles = 12      // the most recently used ones (FP8 / NVFP4, adapters and schedules each take one)
)

// H3AdaLNCacheDir is where `light` keeps them: $LIGHT_H3_ADALN_CACHE, else
// ~/.cache/light/minimax-h3-adaln.
func H3AdaLNCacheDir() string {
	if d := os.Getenv("LIGHT_H3_ADALN_CACHE"); d != "" {
		return d
	}
	home, err := os.UserHomeDir()
	if err != nil {
		return ""
	}
	return filepath.Join(home, ".cache", "light", "minimax-h3-adaln")
}

// h3AdaLNRows fills m's rows for sets (PrecomputeAdaLN) from cacheDir or,
// when they are not there, computes and keeps them. tdir is the DiT's folder.
// A cache that cannot be read or written only costs the time.
func h3AdaLNRows(m *models.MiniMaxH3Transformer, cacheDir, tdir string, loras []FluxLoRA, storage string, sets [][]float32) error {
	cfg := m.Cfg
	rows, cols := 0, 18*cfg.Hidden
	for _, s := range sets {
		rows += len(s)
	}
	path := ""
	if size := 4 * int64(rows) * int64(cols) * int64(cfg.NumLayers); cacheDir != "" && m.AdaLNRows() != nil && len(m.AdaLNRows()) == 0 && size <= h3AdaCacheMax {
		if key, err := h3AdaKey(tdir, loras, storage, sets); err == nil {
			path = filepath.Join(cacheDir, key+".safetensors")
		}
	}
	if path != "" {
		if t := readH3AdaRows(path, sets, cfg.NumLayers, cols); t != nil {
			now := time.Now()
			_ = os.Chtimes(path, now, now)
			m.SetAdaLNRows(t)
		}
	}
	had := len(m.AdaLNRows())
	if err := m.PrecomputeAdaLN(sets); err != nil {
		return err
	}
	if path != "" && had == 0 && len(m.AdaLNRows()) > 0 {
		if writeH3AdaRows(path, m.AdaLNRows()) == nil {
			pruneH3AdaCache(cacheDir)
		}
	}
	return nil
}

func h3AdaKey(tdir string, loras []FluxLoRA, storage string, sets [][]float32) (string, error) {
	files, err := filepath.Glob(filepath.Join(tdir, "*.safetensors"))
	if err != nil || len(files) == 0 {
		return "", fmt.Errorf("no weights in %s", tdir)
	}
	h := sha256.New()
	fmt.Fprintf(h, "v1 %s %v\n", storage, sets)
	add := func(p string) error {
		if p, err = filepath.EvalSymlinks(p); err != nil {
			return err
		}
		if p, err = filepath.Abs(p); err != nil {
			return err
		}
		st, err := os.Stat(p)
		if err != nil {
			return err
		}
		fmt.Fprintf(h, "%q %d %d\n", p, st.Size(), st.ModTime().UnixNano())
		return nil
	}
	for _, f := range files {
		if err := add(f); err != nil {
			return "", err
		}
	}
	for _, l := range loras {
		fmt.Fprintf(h, "lora %g ", l.Scale)
		if err := add(l.Path); err != nil {
			return "", err
		}
	}
	return fmt.Sprintf("%x", h.Sum(nil)[:16]), nil
}

// readH3AdaRows returns the kept rows, or nil unless all are there.
func readH3AdaRows(path string, sets [][]float32, layers, cols int) map[string][]*tensor.Tensor {
	if _, err := os.Stat(path); err != nil {
		return nil
	}
	ts, meta, err := safetensors.LoadFiles([]string{path}, device.CPU())
	if err != nil {
		return nil
	}
	var keys []string
	if json.Unmarshal([]byte(meta["sets"]), &keys) != nil || len(keys) == 0 {
		return nil
	}
	want := map[string]int{}
	for _, s := range sets {
		want[models.H3TimestepKey(s)] = len(s)
	}
	out := map[string][]*tensor.Tensor{}
	for j, k := range keys {
		for i := range layers {
			t := ts[fmt.Sprintf("%d.%d", j, i)]
			if t == nil || t.DType() != dtype.F32 || t.Rank() != 2 || t.Dim(0) != want[k] || t.Dim(1) != cols {
				return nil
			}
			out[k] = append(out[k], t)
		}
	}
	if len(out) != len(want) {
		return nil
	}
	return out
}

func writeH3AdaRows(path string, rows map[string][]*tensor.Tensor) error {
	var keys []string
	for k := range rows {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	ts := map[string]*tensor.Tensor{}
	for j, k := range keys {
		for i, t := range rows[k] {
			c, err := tensor.New(slices.Clone(tensor.MustSlice[float32](t)), t.Shape().Dims(), device.CPU())
			if err != nil {
				return err
			}
			ts[fmt.Sprintf("%d.%d", j, i)] = c
		}
	}
	meta, err := json.Marshal(keys)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	f, err := os.CreateTemp(filepath.Dir(path), "rows-*.partial")
	if err != nil {
		return err
	}
	w := bufio.NewWriterSize(f, 1<<20)
	err = safetensors.Write(w, ts, map[string]string{"sets": string(meta)})
	if err == nil {
		err = w.Flush()
	}
	if cerr := f.Close(); err == nil {
		err = cerr
	}
	if err == nil {
		err = os.Rename(f.Name(), path)
	}
	if err != nil {
		_ = os.Remove(f.Name())
	}
	return err
}

func pruneH3AdaCache(dir string) {
	files, _ := filepath.Glob(filepath.Join(dir, "*.safetensors"))
	at := map[string]time.Time{}
	for _, f := range files {
		if st, err := os.Stat(f); err == nil {
			at[f] = st.ModTime()
		}
	}
	slices.SortFunc(files, func(a, b string) int { return at[b].Compare(at[a]) })
	for _, f := range files[min(len(files), h3AdaCacheFiles):] {
		_ = os.Remove(f)
	}
}
