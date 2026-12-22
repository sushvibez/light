package diffusion

import (
	"bufio"
	"context"
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/pth"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// Converted snapshot. The released generator and decoder are F32 torch
// pickles and OpenCLIP / TA-TiTok are F32 safetensors of which a sliver is
// used, so every load parses and casts gigabytes. ConvertJeveration writes,
// once, the tensors text-to-image reads at the dtypes it computes with
// (Storage16), as aligned safetensors that load by mapping them in place:
//
//	generator.safetensors  jeveration.pt: heads F32, LoRA factors Aᵀ / Bᵀ
//	                       F32, lat_mean / lat_std (3.9 GB)
//	decoder.safetensors    decoder512.pt: matrices F16, the rest F32 (0.6 GB)
//	clip_text.safetensors  OpenCLIP's text tower: matrices F16, rest F32
//	codebook.safetensors   TA-TiTok's quantize.embedding.weight, F32
//	manifest.json          format, sources (repo, revision, path, size,
//	                       mtime), outputs (size, dtype per tensor)
//
// under JeverationConvertedRoot()/<key>: the three pinned revisions
// (<generator>-<tatitok>-<clip>, 12 hex digits each) when the folders are
// the pinned cache snapshots, else local-<hash of the source paths>. The
// snapshot is written in a temporary folder and renamed into place; it is
// used only while every source still has the recorded size and mtime and
// every output its recorded size, and rewritten otherwise. The heads stay
// F32: at F16 they alone move the code logits by 1.8e-2 (vs 2.3e-4).
const jeverationConvertedFormat = 1

var jevConvertedFiles = []string{"generator.safetensors", "decoder.safetensors", "clip_text.safetensors", "codebook.safetensors"}

// JeverationConvertedRoot is where converted snapshots live:
// $LIGHT_JEVERATION_CACHE, or ~/.cache/light/jeveration.
func JeverationConvertedRoot() (string, error) {
	if d := os.Getenv("LIGHT_JEVERATION_CACHE"); d != "" {
		return d, nil
	}
	home, err := os.UserHomeDir()
	if err != nil {
		return "", err
	}
	return filepath.Join(home, ".cache", "light", "jeveration"), nil
}

type jevSource struct {
	Repo     string `json:"repo,omitempty"`
	Revision string `json:"revision,omitempty"`
	Path     string `json:"path"`
	Size     int64  `json:"size"`
	ModTime  int64  `json:"mtime_unix_nano"`
}

type jevOutput struct {
	Source  string            `json:"source"`
	Size    int64             `json:"size"`
	Tensors map[string]string `json:"tensors"` // name → dtype
}

type jevManifest struct {
	Format  int                  `json:"format"`
	Created string               `json:"created"`
	Sources map[string]jevSource `json:"sources"`
	Outputs map[string]jevOutput `json:"outputs"`
}

// jevSources lists the released files a snapshot is converted from, as
// they are now. pinned: the folders are the pinned cache snapshots.
func jevSources(o JeverationOptions, pinned bool) (map[string]jevSource, error) {
	srcs := map[string]jevSource{
		"jeveration.pt":               {Repo: jeverationRepo, Revision: jeverationRevision, Path: filepath.Join(o.Weights, "jeveration.pt")},
		"decoder512.pt":               {Repo: jeverationRepo, Revision: jeverationRevision, Path: filepath.Join(o.Weights, "decoder512.pt")},
		"open_clip_model.safetensors": {Repo: jeverationCLIPRepo, Revision: jeverationCLIPRevision, Path: filepath.Join(o.CLIP, "open_clip_model.safetensors")},
		"model.safetensors":           {Repo: jeverationTokenizerRepo, Revision: jeverationTokenizerRevision, Path: filepath.Join(o.Tokenizer, "model.safetensors")},
	}
	for k, s := range srcs {
		if !pinned {
			s.Repo, s.Revision = "", ""
		}
		abs, err := filepath.Abs(s.Path)
		if err != nil {
			return nil, err
		}
		st, err := os.Stat(abs)
		if err != nil {
			return nil, err
		}
		s.Path, s.Size, s.ModTime = abs, st.Size(), st.ModTime().UnixNano()
		srcs[k] = s
	}
	return srcs, nil
}

func jevSnapshotKey(srcs map[string]jevSource, pinned bool) string {
	if pinned {
		return jeverationRevision[:12] + "-" + jeverationTokenizerRevision[:12] + "-" + jeverationCLIPRevision[:12]
	}
	h := sha256.New()
	for _, k := range []string{"jeveration.pt", "decoder512.pt", "open_clip_model.safetensors", "model.safetensors"} {
		fmt.Fprintf(h, "%s\x00", srcs[k].Path)
	}
	return "local-" + hex.EncodeToString(h.Sum(nil))[:16]
}

// jevSnapshotValid reports whether dir holds a complete snapshot of srcs.
func jevSnapshotValid(dir string, srcs map[string]jevSource) bool {
	raw, err := os.ReadFile(filepath.Join(dir, "manifest.json"))
	if err != nil {
		return false
	}
	var m jevManifest
	if json.Unmarshal(raw, &m) != nil || m.Format != jeverationConvertedFormat || len(m.Sources) != len(srcs) || len(m.Outputs) != len(jevConvertedFiles) {
		return false
	}
	for k, s := range srcs {
		if m.Sources[k] != s {
			return false
		}
	}
	for _, name := range jevConvertedFiles {
		out, ok := m.Outputs[name]
		st, err := os.Stat(filepath.Join(dir, name))
		if !ok || err != nil || st.Size() != out.Size {
			return false
		}
	}
	return true
}

// jevPinned reports whether the asset folders are left to the pinned cache
// snapshots (checked before ResolveJeverationAssets fills them).
func jevPinned(o JeverationOptions) bool { return o.Weights == "" && o.Tokenizer == "" && o.CLIP == "" }

// jeverationConvertedDir is the snapshot folder for o's (resolved) assets
// and their current state; pinned as for ConvertJeveration.
func jeverationConvertedDir(o JeverationOptions, pinned bool) (string, map[string]jevSource, error) {
	srcs, err := jevSources(o, pinned)
	if err != nil {
		return "", nil, err
	}
	root, err := JeverationConvertedRoot()
	if err != nil {
		return "", nil, err
	}
	return filepath.Join(root, jevSnapshotKey(srcs, pinned)), srcs, nil
}

// ConvertJeveration writes the converted snapshot for o's assets (pinned
// cache snapshots for omitted folders, resolved as GenerateJeveration
// resolves them) unless a valid one exists, and returns its folder.
// GenerateJeveration calls it on first use; `light jeveration -convert`
// runs it alone.
func ConvertJeveration(ctx context.Context, o JeverationOptions) (string, error) {
	pinned := jevPinned(o)
	o, err := ResolveJeverationAssets(ctx, o)
	if err != nil {
		return "", err
	}
	return convertJeveration(ctx, o, pinned)
}

func convertJeveration(ctx context.Context, o JeverationOptions, pinned bool) (string, error) {
	dir, srcs, err := jeverationConvertedDir(o, pinned)
	if err != nil {
		return "", err
	}
	if jevSnapshotValid(dir, srcs) {
		return dir, nil
	}
	var nonce [6]byte
	if _, err = rand.Read(nonce[:]); err != nil {
		return "", err
	}
	tmp := dir + ".tmp-" + hex.EncodeToString(nonce[:])
	if err = os.MkdirAll(tmp, 0o755); err != nil {
		return "", err
	}
	defer os.RemoveAll(tmp) // a no-op once renamed
	man := jevManifest{Format: jeverationConvertedFormat, Created: time.Now().UTC().Format(time.RFC3339), Sources: srcs, Outputs: map[string]jevOutput{}}
	write := func(name, source string, entries []safetensors.Entry) error {
		out := jevOutput{Source: source, Tensors: map[string]string{}}
		for i, e := range entries {
			out.Tensors[e.Name] = e.DType.String()
			data := e.Data
			entries[i].Data = func() (*tensor.Tensor, error) {
				if err := ctx.Err(); err != nil {
					return nil, err
				}
				return data()
			}
		}
		meta := map[string]string{"format": "light-jeveration", "source": source, "source_revision": srcs[source].Revision}
		if out.Size, err = jevWriteFile(filepath.Join(tmp, name), entries, meta); err != nil {
			return fmt.Errorf("jeveration: convert %s: %w", source, err)
		}
		man.Outputs[name] = out
		return nil
	}

	gen, err := pth.Open(srcs["jeveration.pt"].Path, "")
	if err != nil {
		return "", err
	}
	defer gen.Close()
	entries, err := models.JeverationEntries(gen, "ema.", false, true)
	if err != nil {
		return "", err
	}
	for _, n := range []string{"lat_mean", "lat_std"} {
		entries = append(entries, models.JeverationEntry(gen, n, n, dtype.F32, false))
	}
	if err = write("generator.safetensors", "jeveration.pt", entries); err != nil {
		return "", err
	}

	dec, err := models.OpenJeverationDecoder(srcs["decoder512.pt"].Path)
	if err != nil {
		return "", err
	}
	defer dec.Close()
	if entries, err = models.JeverationEntries(dec, "", true, false); err != nil {
		return "", err
	}
	if err = write("decoder.safetensors", "decoder512.pt", entries); err != nil {
		return "", err
	}

	if entries, err = jevSafetensorsEntries(srcs["open_clip_model.safetensors"].Path, jevCLIPText, true); err != nil {
		return "", err
	}
	if err = write("clip_text.safetensors", "open_clip_model.safetensors", entries); err != nil {
		return "", err
	}
	if entries, err = jevSafetensorsEntries(srcs["model.safetensors"].Path, func(n string) bool { return n == jevCodebook }, false); err != nil {
		return "", err
	}
	if err = write("codebook.safetensors", "model.safetensors", entries); err != nil {
		return "", err
	}

	raw, err := json.MarshalIndent(man, "", "  ")
	if err != nil {
		return "", err
	}
	if err = os.WriteFile(filepath.Join(tmp, "manifest.json"), append(raw, '\n'), 0o644); err != nil {
		return "", err
	}
	if _, err = os.Stat(dir); err == nil {
		if err = os.RemoveAll(dir); err != nil { // stale: sources changed
			return "", err
		}
	}
	if err = os.Rename(tmp, dir); err != nil {
		if jevSnapshotValid(dir, srcs) { // a concurrent conversion won
			return dir, nil
		}
		return "", err
	}
	return dir, nil
}

// jevWriteFile streams entries to path, returning its size.
func jevWriteFile(path string, entries []safetensors.Entry, meta map[string]string) (int64, error) {
	f, err := os.Create(path)
	if err != nil {
		return 0, err
	}
	bw := bufio.NewWriterSize(f, 8<<20)
	err = safetensors.WriteStream(bw, entries, meta)
	if err == nil {
		err = bw.Flush()
	}
	if err == nil {
		err = f.Sync()
	}
	if cerr := f.Close(); err == nil {
		err = cerr
	}
	if err != nil {
		return 0, err
	}
	st, err := os.Stat(path)
	if err != nil {
		return 0, err
	}
	return st.Size(), nil
}

const jevCodebook = "quantize.embedding.weight"

// jevCLIPText keeps OpenCLIP's text tower: everything but the vision tower
// and the contrastive heads.
func jevCLIPText(n string) bool {
	return !strings.HasPrefix(n, "visual.") && n != "text_projection" && n != "logit_scale" && n != "logit_bias"
}

// jevSafetensorsEntries lists the tensors of a safetensors file that keep
// selects, renamed and stored as loadJeverationCLIP stores them.
func jevSafetensorsEntries(path string, keep func(string) bool, storage16 bool) ([]safetensors.Entry, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	header, _, err := safetensors.Header(f)
	f.Close()
	if err != nil {
		return nil, err
	}
	var out []safetensors.Entry
	for name, info := range header {
		if !keep(name) {
			continue
		}
		dt := models.JeverationStorageDType(name, len(info.Shape), storage16)
		out = append(out, safetensors.Entry{Name: jevCLIPName(name), DType: dt, Shape: info.Shape, Data: func() (*tensor.Tensor, error) {
			f, err := os.Open(path)
			if err != nil {
				return nil, err
			}
			defer f.Close()
			t, err := safetensors.LoadTensor(f, name, device.CPU())
			if err != nil {
				return nil, err
			}
			if t.DType() != dt {
				return ops.Cast(t, dt)
			}
			return t, nil
		}})
	}
	if len(out) == 0 {
		return nil, errors.New("no tensors selected")
	}
	return out, nil
}

func jevCLIPName(n string) string {
	n = strings.ReplaceAll(n, ".in_proj_weight", ".in_proj.weight")
	return strings.ReplaceAll(n, ".in_proj_bias", ".in_proj.bias")
}

// jevLoadConverted maps one file of a converted snapshot.
func jevLoadConverted(dir, name string) (map[string]*tensor.Tensor, error) {
	t, _, err := safetensors.LoadFiles([]string{filepath.Join(dir, name)}, device.CPU())
	return t, err
}
