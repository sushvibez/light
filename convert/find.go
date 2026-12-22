package convert

import (
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"regexp"
	"sort"
	"strings"

	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/safetensors"
)

// Found is a converted component folder on disk.
type Found struct {
	Path      string `json:"path"`
	Component string `json:"component"` // Transformer, TransformerRef or TextEncoder
	// Source is what the folder says it was cast from: its manifest, or the
	// note the converter (and scripts/verify/make_*_fp8_real.py before it)
	// leaves in the weights' metadata. "" when it says nothing.
	Source string `json:"source"`
	Class  string `json:"class"`
	Scaled bool   `json:"scaled"`
	Format string `json:"format"` // FormatFP8 or FormatNVFP4
	Bytes  int64  `json:"bytes"`
	// Recorded: Component comes from the folder's manifest, not from the
	// file names.
	Recorded bool `json:"recorded"`
}

// Dirs are the folders searched for converted weights, in order:
// $LIGHT_CONVERTED_DIRS (a path list) when set, else the model library's
// converted/ (where `light convert` writes) and checkpoints/ folders and
// ~/ck. Each holds one folder per converted component.
func Dirs() []string {
	if v := os.Getenv("LIGHT_CONVERTED_DIRS"); v != "" {
		return filepath.SplitList(v)
	}
	home, _ := os.UserHomeDir()
	lib := libraryDir()
	return []string{filepath.Join(lib, "converted"), filepath.Join(lib, "checkpoints"), filepath.Join(home, "ck")}
}

// libraryDir is engine.LibraryDir (not imported: the engine uses this
// package).
func libraryDir() string {
	if d := os.Getenv("LIGHT_MODELS_DIR"); d != "" {
		return d
	}
	home, _ := os.UserHomeDir()
	return filepath.Join(home, ".cache", "light", "models")
}

// DefaultOut is where `light convert` writes a source's component:
// <library>/converted/<org>--<name>-<component>-fp8.
func DefaultOut(source, component string) string {
	return DefaultOutFormat(source, component, FormatFP8)
}

// DefaultOutFormat is DefaultOut for a format: the folder ends in -fp8 or
// -nvfp4.
func DefaultOutFormat(source, component, format string) string {
	name := strings.Trim(source, "/")
	if isDir(source) {
		name = filepath.Base(filepath.Clean(source))
	}
	name = strings.NewReplacer("/", "--", "\\", "--", ":", "-").Replace(name)
	return filepath.Join(libraryDir(), "converted", name+"-"+strings.ReplaceAll(component, "_", "-")+"-"+formatName(format))
}

var castOf = regexp.MustCompile(`cast of (\S+)`)

// Inspect describes a folder if it holds FP8 weights (ok false otherwise).
func Inspect(dir string) (Found, bool) {
	files, _ := filepath.Glob(filepath.Join(dir, "*.safetensors"))
	if len(files) == 0 {
		return Found{}, false
	}
	sort.Strings(files)
	if isFile(filepath.Join(dir, progressName)) {
		return Found{}, false // a conversion in progress, or interrupted
	}
	f := Found{Path: dir, Class: configClass(dir), Component: Transformer, Format: FormatFP8}
	if strings.HasPrefix(filepath.Base(files[0]), "model") {
		f.Component = TextEncoder
	}
	fp8 := false
	note := ""
	for i, p := range files {
		if st, err := os.Stat(p); err == nil {
			f.Bytes += st.Size()
		}
		if i > 0 && fp8 {
			continue // sizes only: the first file answers the rest
		}
		r, err := os.Open(p)
		if err != nil {
			continue
		}
		infos, meta, err := safetensors.Header(r)
		r.Close()
		if err != nil {
			continue
		}
		for name, in := range infos {
			fp8 = fp8 || strings.HasPrefix(in.DType, "F8")
			if strings.HasSuffix(name, ".weight_scale_2") {
				f.Format = FormatNVFP4
			}
			f.Scaled = f.Scaled || strings.HasSuffix(name, ".weight_scale")
		}
		if note == "" {
			note = meta["light"]
		}
	}
	if !fp8 {
		return Found{}, false
	}
	var m Manifest
	if b, err := os.ReadFile(filepath.Join(dir, ManifestName)); err == nil && json.Unmarshal(b, &m) == nil && m.Source != "" {
		f.Source, f.Component, f.Recorded = m.Source, m.Component, true
		return f, true
	}
	if note == "" { // sharded folders carry the note in their index
		for _, idx := range []string{indexName(Transformer), indexName(TextEncoder)} {
			var x struct {
				Metadata struct {
					Light string `json:"light"`
				} `json:"metadata"`
			}
			if b, err := os.ReadFile(filepath.Join(dir, idx)); err == nil && json.Unmarshal(b, &x) == nil && x.Metadata.Light != "" {
				note = x.Metadata.Light
			}
		}
	}
	if m := castOf.FindStringSubmatch(note); m != nil {
		f.Source = m[1]
	}
	return f, true
}

// InspectPath is Inspect for a folder or a single .safetensors file.
func InspectPath(p string) (Found, bool) {
	if st, err := os.Stat(p); err == nil && !st.IsDir() {
		return inspectFile(p)
	}
	return Inspect(p)
}

// inspectFile describes a single .safetensors file of FP8 weights: a
// transformer, matched by the source its metadata names.
func inspectFile(p string) (Found, bool) {
	if !strings.HasSuffix(p, ".safetensors") {
		return Found{}, false
	}
	r, err := os.Open(p)
	if err != nil {
		return Found{}, false
	}
	defer r.Close()
	infos, meta, err := safetensors.Header(r)
	if err != nil {
		return Found{}, false
	}
	f := Found{Path: p, Component: Transformer, Format: FormatFP8}
	fp8 := false
	for name, in := range infos {
		fp8 = fp8 || strings.HasPrefix(in.DType, "F8")
		f.Scaled = f.Scaled || strings.HasSuffix(name, ".weight_scale")
		if strings.HasSuffix(name, ".weight_scale_2") {
			f.Format = FormatNVFP4
		}
	}
	if !fp8 {
		return Found{}, false
	}
	if st, err := r.Stat(); err == nil {
		f.Bytes = st.Size()
	}
	if m := castOf.FindStringSubmatch(meta["light"]); m != nil {
		f.Source = m[1]
	}
	return f, f.Source != "" // without a source there is nothing to match it by
}

// Find lists the converted weights under dirs (Dirs() when nil): each
// dir's subfolders, and single-file FP8 transformers, in name order.
func Find(dirs []string) []Found {
	if dirs == nil {
		dirs = Dirs()
	}
	var out []Found
	seen := map[string]bool{}
	for _, d := range dirs {
		ents, err := os.ReadDir(d)
		if err != nil {
			continue
		}
		for _, e := range ents {
			p := filepath.Join(d, e.Name())
			if real, err := filepath.EvalSymlinks(p); err == nil {
				if seen[real] {
					continue
				}
				seen[real] = true
			}
			if !isDir(p) {
				// A single-file FP8 transformer (FLUX.1's community layout).
				if f, ok := inspectFile(p); ok {
					out = append(out, f)
				}
				continue
			}
			if f, ok := Inspect(p); ok {
				out = append(out, f)
			}
		}
	}
	return out
}

// isRepoID reports whether s reads as a Hub repo ("org/name") rather than
// a path.
func isRepoID(s string) bool {
	return strings.Count(s, "/") == 1 && !strings.HasPrefix(s, ".") && !strings.HasPrefix(s, "/") && !strings.HasPrefix(s, "~") && !isDir(s)
}

// Match picks the converted folder for a pipeline's component from found:
// one that names repo as its source, else one that names no Hub repo (no
// note, or a folder path) and whose config.json equals the pipeline's
// component config. A folder cast from a different repo never matches,
// whatever its config: equal architectures are not equal weights. how is
// "source" or "config".
func Match(repo, component string, found []Found) (f Found, how string, ok bool) {
	return MatchFormat(repo, component, FormatFP8, found)
}

// MatchFormat is Match among the folders of one format.
func MatchFormat(repo, component, format string, found []Found) (f Found, how string, ok bool) {
	if component == TextEncoder {
		repo = TextEncoderRepo(repo)
	}
	var byConfig []Found
	for _, c := range found {
		if c.Component != component || (c.Format != format && (c.Format != "" || format != FormatFP8)) {
			continue
		}
		switch {
		case c.Source != "" && strings.EqualFold(strings.Trim(c.Source, "/"), strings.Trim(repo, "/")):
			return c, "source", true
		case c.Source != "" && isRepoID(c.Source):
			// cast from another repo
		default:
			byConfig = append(byConfig, c)
		}
	}
	if len(byConfig) == 0 {
		return Found{}, "", false
	}
	want := componentConfig(repo, component)
	if want == nil {
		return Found{}, "", false
	}
	for _, c := range byConfig {
		if got := readConfig(filepath.Join(c.Path, "config.json")); got != nil && reflect.DeepEqual(got, want) {
			return c, "config", true
		}
	}
	return Found{}, "", false
}

// componentConfig reads <repo>/<component>/config.json (a folder, or the
// Hub cache; fetched if missing), without the keys that record where a
// copy was saved from rather than what the model is.
func componentConfig(repo, component string) map[string]any {
	if isDir(repo) {
		return readConfig(filepath.Join(componentDir(repo, component), "config.json"))
	}
	p, err := hub.Download(repo, "main", component+"/config.json")
	if err != nil && component == TextEncoder {
		p, err = hub.Download(repo, "main", mingFolder+"/config.json")
	}
	if err != nil {
		return nil
	}
	return readConfig(p)
}

func readConfig(path string) map[string]any {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil
	}
	var m map[string]any
	if json.Unmarshal(b, &m) != nil {
		return nil
	}
	for _, k := range []string{"_name_or_path", "_diffusers_version", "transformers_version", "torch_dtype", "dtype", "light_kept_layers"} {
		delete(m, k)
	}
	return m
}
