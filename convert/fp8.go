// Package convert rewrites checkpoints into the forms Light runs from
// less memory. FP8 is the weight-only cast the community "fp8" files and
// ComfyUI use: every linear weight stored as float8_e4m3fn (optionally
// with a per-tensor scale), everything else as the source stored it, so a
// 16-bit transformer or text encoder halves on disk and on the card and
// is widened inside each matmul. `light convert` is the command; `light
// image -fp8` picks the result up (Match).
package convert

import (
	"bufio"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"sync"
	"time"

	"light/device"
	"light/dtype"
	"light/hub"
	"light/ops"
	"light/safetensors"
	"light/tensor"
)

// Components a pipeline repo can have converted.
const (
	Transformer = "transformer"
	TextEncoder = "text_encoder"
)

// ManifestName is the file a conversion leaves in its folder: where the
// weights came from, so a later run can find them again.
const ManifestName = "light_convert.json"

const fp8Max = 448.0

// Manifest describes a converted folder.
type Manifest struct {
	Source    string `json:"source"` // Hub repo or folder the weights came from
	Revision  string `json:"revision,omitempty"`
	Component string `json:"component"` // Transformer or TextEncoder
	Format    string `json:"format"`    // "fp8_e4m3"
	Scaled    bool   `json:"scaled"`    // per-tensor <name>.weight_scale tensors
	Class     string `json:"class,omitempty"`
	Created   string `json:"created,omitempty"`
}

// Options describes one FP8 conversion.
type Options struct {
	// Source is a Hub repo ("org/name": only the component's files are
	// fetched, or read from the cache) or a folder: a pipeline with the
	// component as a subfolder, or the component's own folder.
	Source    string
	Revision  string // Hub revision (default "main")
	Component string // Transformer (default) or TextEncoder
	Out       string // output folder
	// Scale is "on" (per-tensor scales: the largest weight maps to 448),
	// "off" (a plain cast) or "auto" / "": plain for FLUX.1 and FLUX.2
	// transformers, as their community FP8 files are, scaled otherwise.
	Scale string
	// Force replaces the weights of an earlier conversion in Out.
	Force bool
	// ShardBytes caps one output file (default 4 GB).
	ShardBytes int64
	// Progress reports source bytes converted so far; Download a file
	// being fetched from the Hub.
	Progress func(done, total int64)
	Download func(file string, done, total int64)
}

// Result is what a conversion wrote.
type Result struct {
	Out       string
	Files     []string // weight files, in order
	Params    int64    // parameters in all
	ParamsFP8 int64    // of them stored at 8 bits
	InBytes   int64
	OutBytes  int64
	Scaled    bool
	// RelErr is the relative RMS error of the FP8 weights against the
	// source (sqrt(Σ|W − Ŵ|² / Σ|W|²) over the converted tensors).
	RelErr float64
}

type item struct {
	file  string
	name  string
	dt    dtype.DType
	shape []int
	bytes int64
	fp8   bool
}

// isLinearWeight reports whether a tensor is cast to FP8: the 2-D float
// weights of the transformer; for a text encoder also not the token
// embedding nor a VLM's vision tower, which keep their stored values. Of
// Krea 2 only the blocks' weights are cast: the release keeps the rest
// (embedders, the modulation all blocks share, the 1 x 12 text projector,
// the output layer; 2.5 % of the parameters) at F32.
func isLinearWeight(component, class, name string, dt dtype.DType, shape []int) bool {
	if len(shape) != 2 || !strings.HasSuffix(name, ".weight") {
		return false
	}
	switch dt {
	case dtype.F16, dtype.BF16, dtype.F32, dtype.F64:
	default:
		return false
	}
	if component == Transformer && class == "Krea2Transformer2DModel" && !strings.Contains(name, "blocks.") {
		return false
	}
	if component == TextEncoder {
		for _, skip := range []string{"embed_tokens", "visual.", "vision_tower.", "multi_modal_projector."} {
			if strings.Contains(name, skip) {
				return false
			}
		}
	}
	return true
}

// sourceDir resolves Options.Source to the component's folder, fetching
// its files from the Hub if needed.
func sourceDir(o Options) (string, error) {
	if st, err := os.Stat(o.Source); err == nil && st.IsDir() {
		if sub := filepath.Join(o.Source, o.Component); isDir(sub) {
			return sub, nil
		}
		return o.Source, nil
	}
	if strings.Count(o.Source, "/") != 1 || strings.HasPrefix(o.Source, ".") || strings.HasPrefix(o.Source, "/") {
		return "", fmt.Errorf("convert: %q is neither a folder nor a Hub repo (org/name)", o.Source)
	}
	rev := o.Revision
	if rev == "" {
		rev = "main"
	}
	files, err := hub.ListFiles(o.Source, rev)
	if err != nil {
		return "", err
	}
	dir := ""
	for _, f := range files {
		if path.Dir(f.Name) != o.Component {
			continue
		}
		switch path.Ext(f.Name) {
		case ".safetensors", ".json", ".jinja", ".model", ".txt":
		default:
			continue
		}
		name := f.Name
		var pr hub.Progress
		if o.Download != nil {
			pr = func(done, total int64) { o.Download(name, done, total) }
		}
		p, err := hub.DownloadWithProgress(o.Source, rev, name, pr)
		if err != nil {
			return "", err
		}
		dir = filepath.Dir(p)
	}
	if dir == "" {
		return "", fmt.Errorf("convert: %s has no %s/ folder", o.Source, o.Component)
	}
	return dir, nil
}

func isDir(p string) bool {
	st, err := os.Stat(p)
	return err == nil && st.IsDir()
}

// configClass reads _class_name (diffusers) or the first of architectures
// (transformers) from a component's config.json.
func configClass(dir string) string {
	b, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return ""
	}
	var c struct {
		Class string   `json:"_class_name"`
		Arch  []string `json:"architectures"`
	}
	_ = json.Unmarshal(b, &c)
	if c.Class == "" && len(c.Arch) > 0 {
		return c.Arch[0]
	}
	return c.Class
}

// FP8 converts a component to a weight-only FP8 folder, one tensor in
// memory at a time.
func FP8(o Options) (*Result, error) {
	if o.Component == "" {
		o.Component = Transformer
	}
	if o.Component == "text-encoder" {
		o.Component = TextEncoder
	}
	if o.Component != Transformer && o.Component != TextEncoder {
		return nil, fmt.Errorf("convert: component %q: %s or %s", o.Component, Transformer, TextEncoder)
	}
	if o.Out == "" {
		return nil, errors.New("convert: no output folder")
	}
	if o.ShardBytes <= 0 {
		o.ShardBytes = 4 << 30
	}
	dir, err := sourceDir(o)
	if err != nil {
		return nil, err
	}
	if abs, _ := filepath.Abs(dir); abs == mustAbs(o.Out) {
		return nil, errors.New("convert: the output folder is the source")
	}
	class := configClass(dir)
	var scaled bool
	switch strings.ToLower(o.Scale) {
	case "on", "true", "yes":
		scaled = true
	case "off", "false", "no":
	case "", "auto":
		// The FLUX.1 / FLUX.2 transformer loaders read plain casts (their
		// weights sit well inside E4M3's range); the others take scales.
		scaled = !(o.Component == Transformer && (class == "FluxTransformer2DModel" || class == "Flux2Transformer2DModel"))
	default:
		return nil, fmt.Errorf("convert: scale %q: on, off or auto", o.Scale)
	}

	shards, err := filepath.Glob(filepath.Join(dir, "*.safetensors"))
	if err != nil || len(shards) == 0 {
		return nil, fmt.Errorf("convert: no .safetensors files in %s", dir)
	}
	sort.Strings(shards)
	res := &Result{Out: o.Out, Scaled: scaled}
	var items []item
	for _, sh := range shards {
		f, err := os.Open(sh)
		if err != nil {
			return nil, err
		}
		infos, _, err := safetensors.Header(f)
		f.Close()
		if err != nil {
			return nil, fmt.Errorf("%s: %w", sh, err)
		}
		names := make([]string, 0, len(infos))
		for n := range infos {
			names = append(names, n)
		}
		sort.Strings(names)
		for _, n := range names {
			in := infos[n]
			dt, err := safetensors.ParseDType(in.DType)
			if err != nil {
				return nil, fmt.Errorf("%s: %s: %w", sh, n, err)
			}
			if dt == dtype.F8E4M3 {
				return nil, fmt.Errorf("convert: %s is already FP8 (%s)", dir, n)
			}
			it := item{file: sh, name: n, dt: dt, shape: in.Shape, bytes: int64(in.DataOffsets[1] - in.DataOffsets[0])}
			it.fp8 = isLinearWeight(o.Component, class, n, dt, in.Shape)
			count := int64(1)
			for _, d := range in.Shape {
				count *= int64(d)
			}
			res.Params += count
			if it.fp8 {
				res.ParamsFP8 += count
			}
			res.InBytes += it.bytes
			items = append(items, it)
		}
	}
	if res.ParamsFP8 == 0 {
		return nil, fmt.Errorf("convert: %s has no linear weights to cast", dir)
	}

	if err := os.MkdirAll(o.Out, 0o755); err != nil {
		return nil, err
	}
	if old, _ := filepath.Glob(filepath.Join(o.Out, "*.safetensors")); len(old) > 0 {
		if !o.Force {
			return nil, fmt.Errorf("convert: %s already holds weights (-force replaces them)", o.Out)
		}
		for _, f := range old {
			if err := os.Remove(f); err != nil {
				return nil, err
			}
		}
		_ = os.Remove(filepath.Join(o.Out, indexName(o.Component)))
	}

	// Plan the output files: tensors in source order, a new file when the
	// next tensor would pass the cap.
	outBytes := func(it item) int64 {
		if !it.fp8 {
			return it.bytes
		}
		n := int64(it.shape[0]) * int64(it.shape[1])
		if scaled {
			n += 4
		}
		return n
	}
	var plan [][]item
	var size int64
	for _, it := range items {
		nb := outBytes(it)
		if len(plan) == 0 || (size > 0 && size+nb > o.ShardBytes) {
			plan = append(plan, nil)
			size = 0
		}
		plan[len(plan)-1] = append(plan[len(plan)-1], it)
		size += nb
	}
	prefix := "diffusion_pytorch_model"
	if o.Component == TextEncoder {
		prefix = "model"
	}
	single := len(plan) == 1 && o.Component == Transformer

	c := &caster{scaled: scaled, scales: map[string]float32{}, progress: o.Progress, total: res.InBytes}
	weightMap := map[string]string{}
	for i, part := range plan {
		name := fmt.Sprintf("%s-%05d.safetensors", prefix, i+1)
		if single {
			name = prefix + ".safetensors"
		}
		var entries []safetensors.Entry
		for _, it := range part {
			it := it
			if !it.fp8 {
				entries = append(entries, safetensors.Entry{Name: it.name, DType: it.dt, Shape: it.shape, Data: func() (*tensor.Tensor, error) { return c.passThrough(it) }})
				weightMap[it.name] = name
				continue
			}
			entries = append(entries, safetensors.Entry{Name: it.name, DType: dtype.F8E4M3, Shape: it.shape, Data: func() (*tensor.Tensor, error) { return c.codes(it) }})
			weightMap[it.name] = name
			if scaled {
				sn := strings.TrimSuffix(it.name, ".weight") + ".weight_scale"
				entries = append(entries, safetensors.Entry{Name: sn, DType: dtype.F32, Shape: []int{1}, Data: func() (*tensor.Tensor, error) {
					s, err := c.scale(it)
					if err != nil {
						return nil, err
					}
					return tensor.New([]float32{s}, []int{1}, device.CPU())
				}})
				weightMap[sn] = name
			}
		}
		note := "fp8 weight-only cast of " + o.Source
		if scaled {
			note += " (per-tensor scales)"
		}
		n, err := writeFile(filepath.Join(o.Out, name), entries, map[string]string{"format": "pt", "light": note})
		if err != nil {
			return nil, err
		}
		res.Files = append(res.Files, name)
		res.OutBytes += n
	}
	if c.ww > 0 {
		res.RelErr = math.Sqrt(c.ee / c.ww)
	}

	if !single {
		idx := map[string]any{"metadata": map[string]any{"total_size": res.OutBytes, "light": "fp8 weight-only cast of " + o.Source}, "weight_map": weightMap}
		if err := writeJSON(filepath.Join(o.Out, indexName(o.Component)), idx); err != nil {
			return nil, err
		}
	}
	// The component's config, tokenizer and template files come along.
	ents, _ := os.ReadDir(dir)
	for _, e := range ents {
		n := e.Name()
		switch filepath.Ext(n) {
		case ".json", ".jinja", ".model", ".txt":
		default:
			continue
		}
		if e.IsDir() || strings.HasSuffix(n, ".index.json") || n == ManifestName {
			continue
		}
		if err := copyFile(filepath.Join(dir, n), filepath.Join(o.Out, n)); err != nil {
			return nil, err
		}
	}
	m := Manifest{Source: o.Source, Revision: o.Revision, Component: o.Component, Format: "fp8_e4m3", Scaled: scaled, Class: class,
		Created: time.Now().UTC().Format(time.RFC3339)}
	if err := writeJSON(filepath.Join(o.Out, ManifestName), m); err != nil {
		return nil, err
	}
	return res, nil
}

func indexName(component string) string {
	if component == TextEncoder {
		return "model.safetensors.index.json"
	}
	return "diffusion_pytorch_model.safetensors.index.json"
}

func mustAbs(p string) string {
	a, _ := filepath.Abs(p)
	return a
}

func writeFile(path string, entries []safetensors.Entry, meta map[string]string) (int64, error) {
	tmp := path + ".partial"
	f, err := os.Create(tmp)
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
	if err == nil {
		err = os.Rename(tmp, path)
	}
	if err != nil {
		os.Remove(tmp)
		return 0, err
	}
	st, err := os.Stat(path)
	if err != nil {
		return 0, err
	}
	return st.Size(), nil
}

func writeJSON(path string, v any) error {
	b, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(path, append(b, '\n'), 0o644)
}

func copyFile(src, dst string) error {
	in, err := os.Open(src)
	if err != nil {
		return err
	}
	defer in.Close()
	out, err := os.Create(dst)
	if err != nil {
		return err
	}
	if _, err := io.Copy(out, in); err != nil {
		out.Close()
		return err
	}
	return out.Close()
}

// caster reads source tensors and casts them. The writer asks for the F32
// scales of a file before its FP8 codes (it orders tensors by element
// size), so a weight is read twice when scaled: once for its largest
// magnitude, once for the codes.
type caster struct {
	scaled   bool
	mu       sync.Mutex
	scales   map[string]float32
	ee, ww   float64 // Σ|W − Ŵ|², Σ|W|² over the converted weights
	done     int64
	total    int64
	progress func(done, total int64)
}

func (c *caster) advance(n int64) {
	c.done += n
	if c.progress != nil {
		c.progress(c.done, c.total)
	}
}

func load(it item) (*tensor.Tensor, error) {
	f, err := os.Open(it.file)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	t, err := safetensors.LoadTensor(f, it.name, device.CPU())
	if err != nil {
		return nil, fmt.Errorf("%s: %s: %w", it.file, it.name, err)
	}
	return t.Contiguous()
}

func loadF32(it item) ([]float32, error) {
	t, err := load(it)
	if err != nil {
		return nil, err
	}
	if t.DType() != dtype.F32 {
		if t, err = ops.Cast(t, dtype.F32); err != nil {
			return nil, err
		}
		if t, err = t.Contiguous(); err != nil {
			return nil, err
		}
	}
	return tensor.MustSlice[float32](t), nil
}

func (c *caster) passThrough(it item) (*tensor.Tensor, error) {
	t, err := load(it)
	if err == nil {
		c.advance(it.bytes)
	}
	return t, err
}

// parallel runs f over [0, n) in chunks on every core.
func parallel(n int, f func(lo, hi int)) {
	workers := runtime.GOMAXPROCS(0)
	if n < 1<<16 || workers < 2 {
		f(0, n)
		return
	}
	var wg sync.WaitGroup
	step := (n + workers - 1) / workers
	for lo := 0; lo < n; lo += step {
		hi := min(lo+step, n)
		wg.Add(1)
		go func() {
			defer wg.Done()
			f(lo, hi)
		}()
	}
	wg.Wait()
}

func (c *caster) scale(it item) (float32, error) {
	c.mu.Lock()
	s, ok := c.scales[it.name]
	c.mu.Unlock()
	if ok {
		return s, nil
	}
	w, err := loadF32(it)
	if err != nil {
		return 0, err
	}
	s = scaleOf(w)
	c.mu.Lock()
	c.scales[it.name] = s
	c.mu.Unlock()
	return s, nil
}

// scaleOf maps the largest magnitude to 448, E4M3's largest value.
func scaleOf(w []float32) float32 {
	var mu sync.Mutex
	var amax float32
	parallel(len(w), func(lo, hi int) {
		var m float32
		for _, v := range w[lo:hi] {
			if v < 0 {
				v = -v
			}
			if v > m {
				m = v
			}
		}
		mu.Lock()
		if m > amax {
			amax = m
		}
		mu.Unlock()
	})
	if amax < 1e-12 {
		amax = 1e-12
	}
	return amax / fp8Max
}

func (c *caster) codes(it item) (*tensor.Tensor, error) {
	w, err := loadF32(it)
	if err != nil {
		return nil, err
	}
	s := float32(1)
	if c.scaled {
		if s, err = c.scale(it); err != nil {
			return nil, err
		}
	}
	out := make([]byte, len(w))
	var mu sync.Mutex
	parallel(len(w), func(lo, hi int) {
		var ee, ww float64
		for i := lo; i < hi; i++ {
			v := w[i]
			q := dtype.F8FromF32(v / s)
			out[i] = byte(q)
			d := float64(q.ToF32()*s) - float64(v)
			ee += d * d
			ww += float64(v) * float64(v)
		}
		mu.Lock()
		c.ee += ee
		c.ww += ww
		mu.Unlock()
	})
	c.advance(it.bytes)
	return tensor.FromBytes(out, dtype.F8E4M3, it.shape, device.CPU())
}
