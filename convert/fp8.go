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
	"regexp"
	"runtime"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// Components a pipeline repo can have converted.
const (
	Transformer = "transformer"
	TextEncoder = "text_encoder"
	// TransformerRef is MiniMax-H3's second transformer (ref2va).
	TransformerRef = "transformer_ref"
)

// ManifestName is the file a conversion leaves in its folder: where the
// weights came from, so a later run can find them again.
const ManifestName = "light_convert.json"

const fp8Max = 448.0

// Manifest describes a converted folder.
type Manifest struct {
	Source    string `json:"source"` // Hub repo or folder the weights came from
	Revision  string `json:"revision,omitempty"`
	Component string `json:"component"`        // Transformer, TransformerRef or TextEncoder
	Format    string `json:"format"`           // FormatFP8 or FormatNVFP4
	Layers    int    `json:"layers,omitempty"` // decoder layers kept of a text encoder (0: all)
	Scaled    bool   `json:"scaled"`           // per-tensor <name>.weight_scale tensors
	Class     string `json:"class,omitempty"`
	Created   string `json:"created,omitempty"`
}

// Options describes one conversion.
type Options struct {
	// Source is a Hub repo ("org/name": only the component's files are
	// fetched, or read from the cache) or a folder: a pipeline with the
	// component as a subfolder, or the component's own folder.
	Source    string
	Revision  string // Hub revision (default "main")
	Component string // Transformer (default), TransformerRef or TextEncoder
	Out       string // output folder
	// Format is FormatFP8 (default) or FormatNVFP4: 4-bit codes with an 8-bit
	// scale per 16 weights (0.56 bytes a weight), for the transformers of
	// MiniMax-H3 and Wan. Scale is for FP8.
	Format string
	// Scale is "on" (per-tensor scales: the largest weight maps to 448),
	// "off" (a plain cast) or "auto" / "": plain for FLUX.1 and FLUX.2
	// transformers, as their community FP8 files are, scaled otherwise.
	Scale string
	// Force replaces the weights of an earlier conversion in Out.
	Force bool
	// DeleteSource removes each of a Hub repo's weight files from the cache
	// once it is converted, files that were there before included. The files
	// are then fetched and converted one at a time (as a MiniMax-H3 or
	// Ming-Image text encoder's always are), so the disk holds one of them at a time; an
	// interrupted conversion goes on where it stopped.
	DeleteSource bool
	// ShardBytes caps one output file (default 4 GB).
	ShardBytes int64
	// Layers is how many decoder layers of a text encoder are written, with
	// no LM head: 0 (the default) the ones the pipeline runs for the hidden
	// states Light reads (FLUX.2 klein 27, dev 30, FLUX 3 32, Z-Image all
	// but the last, MiniMax-H3 50; other pipelines all of them), -1 all of
	// them, N the first N. config.json keeps the real num_hidden_layers and
	// records the kept count as light_kept_layers; loading the folder for a
	// deeper layer is an error.
	Layers int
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
	ParamsFP8 int64    // of them stored at 8 bits (4 with FormatNVFP4)
	InBytes   int64
	OutBytes  int64
	Scaled    bool
	Layers    int    // decoder layers kept of a text encoder (0: all)
	Pipeline  string // the source pipeline's class ("": a component's own folder)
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
	fp4   bool // with fp8: NVFP4 (a row a multiple of the 32 values its GEMM needs), else FP8
}

// isLinearWeight reports whether a tensor is cast to FP8: the 2-D float
// weights of the transformer; for a text encoder also not the token
// embedding nor a VLM's vision tower, which keep their stored values. Of
// Krea 2 only the blocks' weights are cast: the release keeps the rest
// (embedders, the modulation all blocks share, the 1 x 12 text projector,
// the output layer; 2.5 % of the parameters) at F32. Of Qwen-Image 2.1 too:
// the rest, the one modulation all blocks share with it, is 1.9 %. Of GLM-Image too:
// the rest is 1.9 %, the image-token embedding included. Of MiniMax-H3 (video and
// image) only the blocks' attention and feed-forward are: their AdaLN
// projections stay on the host anyway, and the rest is 2 GB.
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
	if component == Transformer && (class == "QwenImage21Transformer2DModel" || class == "GlmImageTransformer2DModel") && !strings.HasPrefix(name, "transformer_blocks.") {
		return false
	}
	if strings.HasPrefix(class, "MiniMaxH3") && component != TextEncoder && (!strings.HasPrefix(name, "transformer_blocks.") || strings.Contains(name, ".adaln_proj.")) {
		return false
	}
	if component == TextEncoder && class == mingClass {
		return mingCasts(name)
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

// source is the component's folder and its weight files.
type source struct {
	dir    string     // holds the config files
	files  [][]string // weight files, converted one batch after the other
	fetch  func(file string) (string, error)
	layers int    // decoder layers to keep (0: all)
	ming   bool   // Ming-Image's text encoder
	class  string // the pipeline's
	total  int64  // bytes of the files (0: not known ahead)
}

// trimmedLayer is the number of a text encoder's decoder layer: under the
// prefixes the Go loaders read (a causal LM's model.layers, a bare base
// model's layers, a VLM's language_model.model.layers or
// model.language_model.layers: models.decoderLayerKey), or MiniMax-H3's
// language_model.layers anywhere in the name. A vision tower's layers
// (vision_tower.transformer.layers) are not decoder layers.
var trimmedLayer = regexp.MustCompile(`^(?:model\.|language_model\.|language_model\.model\.|model\.language_model\.)?layers\.(\d+)\.|(?:^|\.)language_model\.layers\.(\d+)\.`)

// keeps reports whether a tensor is converted: with layers, the decoder
// layers from there on and the LM head are not.
func (s *source) keeps(name string) bool {
	if s.ming {
		return mingKeeps(name)
	}
	if s.layers == 0 {
		return true
	}
	if strings.HasPrefix(name, "lm_head.") || strings.HasPrefix(name, "language_model.lm_head.") {
		return false
	}
	m := trimmedLayer.FindStringSubmatch(name)
	if m == nil {
		return true
	}
	n := m[1]
	if n == "" {
		n = m[2]
	}
	i, _ := strconv.Atoi(n)
	return i < s.layers
}

// pipelineDepth is how many decoder layers of its n a pipeline's text
// encoder runs for the hidden states Light reads by default (0: all, or not
// known): FLUX.2 klein the first 27 (states 9, 18, 27), FLUX.2 dev 30,
// FLUX 3 Image Klein 32 (4, 8, ..., 32), Z-Image all but the last (the
// second-to-last state), as make_flux2_encoder_fp8_real.py trims them.
func pipelineDepth(class string, n int) int {
	d := 0
	switch {
	case class == "Flux2KleinPipeline":
		d = 27
	case class == "Flux2Pipeline":
		d = 30
	case class == "Flux3ModularPipeline":
		d = 32
	case class == "ZImagePipeline":
		d = n - 1
	}
	if d <= 0 || d >= n {
		return 0
	}
	return d
}

// configLayers is a text encoder's num_hidden_layers (a VLM's text_config's;
// 0 when its config does not say).
func configLayers(dir string) int {
	b, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return 0
	}
	var c struct {
		N    int `json:"num_hidden_layers"`
		Text struct {
			N int `json:"num_hidden_layers"`
		} `json:"text_config"`
	}
	if json.Unmarshal(b, &c) != nil {
		return 0
	}
	if c.N > 0 {
		return c.N
	}
	return c.Text.N
}

// trim settles how many decoder layers of a text encoder are written once
// its config is at hand: Options.Layers, else the pipeline's (readPipeline:
// MiniMax-H3; pipelineDepth: FLUX.2, FLUX 3, Z-Image); all of them when
// that is every layer.
func (s *source) trim(o Options) error {
	if o.Component != TextEncoder || s.ming {
		if o.Layers != 0 {
			return errors.New("convert: Layers is for the text encoders of FLUX.2, FLUX 3, Z-Image and MiniMax-H3")
		}
		return nil
	}
	n := configLayers(s.dir)
	if s.layers == 0 {
		s.layers = pipelineDepth(s.class, n)
	}
	switch {
	case o.Layers < 0:
		s.layers = 0
	case o.Layers > 0:
		if n > 0 && o.Layers > n {
			return fmt.Errorf("convert: %d layers: the text encoder has %d", o.Layers, n)
		}
		s.layers = o.Layers
	}
	if n > 0 && s.layers >= n {
		s.layers = 0
	}
	return nil
}

// readPipeline sets the pipeline's class and what it reads of its text
// encoder from model_index.json: MiniMax-H3 and MiniMax-H3-Image condition
// on the hidden state after layer 50 of 64. A FLUX 3 modular_model_index.json
// names Flux3ModularPipeline (as diffusion's promptClass does), when no
// model_index.json named a class.
func (s *source) readPipeline(index, component string) {
	b, err := os.ReadFile(index)
	if err != nil {
		return
	}
	var c struct {
		Class string `json:"_class_name"`
		Layer int    `json:"light_text_encoder_layer"` // the tiny test pipelines'
	}
	if json.Unmarshal(b, &c) != nil {
		return
	}
	if filepath.Base(index) == "modular_model_index.json" {
		if s.class != "" || !strings.HasPrefix(c.Class, "Flux3") {
			return
		}
		c.Class, c.Layer = "Flux3ModularPipeline", 0
	}
	s.class = c.Class
	if component == TextEncoder && strings.HasPrefix(c.Class, "MiniMaxH3") {
		s.layers = 50
		if c.Layer > 0 {
			s.layers = c.Layer
		}
	}
}

// openSource resolves Options.Source to the component's folder, fetching
// its files from the Hub if needed. The weights of a Hub repo are left to
// source.fetch when they are converted one file at a time.
func openSource(o Options) (*source, error) {
	s := &source{fetch: func(f string) (string, error) { return f, nil }}
	if st, err := os.Stat(o.Source); err == nil && st.IsDir() {
		if o.DeleteSource {
			return nil, errors.New("convert: deleting the source files is for Hub repos, not a folder")
		}
		s.dir = o.Source
		index := filepath.Join(o.Source, "model_index.json")
		if sub := componentDir(o.Source, o.Component); isDir(sub) {
			s.dir = sub
		} else if !isFile(index) {
			index = filepath.Join(filepath.Dir(filepath.Clean(o.Source)), "model_index.json")
		}
		s.readPipeline(index, o.Component)
		s.readPipeline(filepath.Join(filepath.Dir(index), "modular_model_index.json"), o.Component)
		shards, err := filepath.Glob(filepath.Join(s.dir, "*.safetensors"))
		if err != nil || len(shards) == 0 {
			return nil, fmt.Errorf("convert: no .safetensors files in %s", s.dir)
		}
		sort.Strings(shards)
		s.files = [][]string{shards}
		s.ming = o.Component == TextEncoder && configClass(s.dir) == mingClass
		if err := s.trim(o); err != nil {
			return nil, err
		}
		return s, nil
	}
	if strings.Count(o.Source, "/") != 1 || strings.HasPrefix(o.Source, ".") || strings.HasPrefix(o.Source, "/") {
		return nil, fmt.Errorf("convert: %q is neither a folder nor a Hub repo (org/name)", o.Source)
	}
	rev := o.Revision
	if rev == "" {
		rev = "main"
	}
	repo, folder := o.Source, o.Component
	if o.Component == TextEncoder && rev == "main" {
		repo = TextEncoderSource(repo)
	}
	files, err := hub.ListFiles(repo, rev)
	if err != nil {
		return nil, err
	}
	for _, f := range files {
		if path.Dir(f.Name) == o.Component+diffusersSuffix {
			folder = o.Component + diffusersSuffix
		}
		if f.Name == mingFolder+"/config.json" && o.Component == TextEncoder {
			folder = mingFolder
		}
	}
	s.fetch = func(name string) (string, error) {
		var pr hub.Progress
		if o.Download != nil {
			pr = func(done, total int64) { o.Download(name, done, total) }
		}
		return hub.DownloadWithProgress(repo, rev, name, pr)
	}
	var weights []string
	size := map[string]int64{}
	for _, f := range files {
		if f.Name == "model_index.json" || f.Name == "modular_model_index.json" && o.Component == TextEncoder {
			p, err := s.fetch(f.Name)
			if err != nil {
				return nil, err
			}
			s.readPipeline(p, o.Component)
		}
		if path.Dir(f.Name) != folder {
			continue
		}
		switch path.Ext(f.Name) {
		case ".safetensors":
			weights = append(weights, f.Name)
			size[f.Name] = f.Size
		case ".json", ".jinja", ".model", ".txt":
			p, err := s.fetch(f.Name)
			if err != nil {
				return nil, err
			}
			s.dir = filepath.Dir(p)
		}
	}
	if len(weights) == 0 {
		return nil, fmt.Errorf("convert: %s has no %s/ folder with .safetensors files", repo, folder)
	}
	sort.Strings(weights)
	s.ming = o.Component == TextEncoder && s.dir != "" && configClass(s.dir) == mingClass
	if err := s.trim(o); err != nil {
		return nil, err
	}
	if s.layers == 0 && !s.ming && !o.DeleteSource {
		// All of them in one batch, as a folder's.
		for i, w := range weights {
			if weights[i], err = s.fetch(w); err != nil {
				return nil, err
			}
			s.dir = filepath.Dir(weights[i])
		}
		s.fetch = func(f string) (string, error) { return f, nil }
		s.files = [][]string{weights}
		return s, nil
	}
	if s.dir == "" {
		return nil, fmt.Errorf("convert: %s: no config in %s/", repo, folder)
	}
	// One file at a time, without those that hold only dropped layers.
	var idx struct {
		WeightMap map[string]string `json:"weight_map"`
	}
	if b, err := os.ReadFile(filepath.Join(s.dir, indexName(o.Component))); err == nil {
		if err := json.Unmarshal(b, &idx); err != nil {
			return nil, fmt.Errorf("convert: %s: %w", indexName(o.Component), err)
		}
	}
	need := map[string]bool{}
	for name, file := range idx.WeightMap {
		if s.keeps(name) {
			need[folder+"/"+file] = true
		}
	}
	for _, w := range weights {
		if len(idx.WeightMap) > 0 && !need[w] {
			continue
		}
		s.files = append(s.files, []string{w})
		s.total += size[w]
	}
	if len(s.files) == 0 {
		return nil, fmt.Errorf("convert: %s: %s names none of the %s files", repo, indexName(o.Component), folder)
	}
	return s, nil
}

// removeCached deletes a converted file from the Hub cache, with the blob a
// huggingface_hub snapshot links to.
func removeCached(p string) error {
	real, err := filepath.EvalSymlinks(p)
	if err != nil {
		return err
	}
	if real != p {
		if err := os.Remove(real); err != nil {
			return err
		}
	}
	if err := os.Remove(p); err != nil && !errors.Is(err, os.ErrNotExist) {
		return err
	}
	return nil
}

func isFile(p string) bool {
	st, err := os.Stat(p)
	return err == nil && !st.IsDir()
}

// progressName is the record of a conversion that goes file by file, until
// it is complete.
const progressName = "light_convert.partial.json"

// partial is what a file-by-file conversion has done so far.
type partial struct {
	Source    string            `json:"source"`
	Revision  string            `json:"revision,omitempty"`
	Component string            `json:"component"`
	Scaled    bool              `json:"scaled"`
	Format    string            `json:"format,omitempty"`
	Layers    int               `json:"layers,omitempty"`
	Done      []string          `json:"done"` // source files
	Files     []string          `json:"files"`
	WeightMap map[string]string `json:"weight_map"`
	Params    int64             `json:"params"`
	ParamsFP8 int64             `json:"params_fp8"`
	InBytes   int64             `json:"in_bytes"`
	OutBytes  int64             `json:"out_bytes"`
	SumErr    float64           `json:"sum_err"`
	SumSq     float64           `json:"sum_sq"`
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
	o.Component = strings.ReplaceAll(o.Component, "-", "_")
	if o.Component != Transformer && o.Component != TransformerRef && o.Component != TextEncoder {
		return nil, fmt.Errorf("convert: component %q: %s, %s or %s", o.Component, Transformer, TransformerRef, TextEncoder)
	}
	switch o.Format {
	case "":
		o.Format = FormatFP8
	case FormatFP8, FormatNVFP4:
	default:
		return nil, fmt.Errorf("convert: format %q: %s or %s", o.Format, FormatFP8, FormatNVFP4)
	}
	fp4 := o.Format == FormatNVFP4
	if fp4 && o.Component == TextEncoder {
		return nil, errors.New("convert: text encoders convert to FP8, not NVFP4")
	}
	if o.Out == "" {
		return nil, errors.New("convert: no output folder")
	}
	if o.ShardBytes <= 0 {
		o.ShardBytes = 4 << 30
	}
	if o.Component == TextEncoder {
		o.Source = TextEncoderRepo(o.Source)
	}
	src, err := openSource(o)
	if err != nil {
		return nil, err
	}
	dir := src.dir
	if abs, _ := filepath.Abs(dir); abs == mustAbs(o.Out) {
		return nil, errors.New("convert: the output folder is the source")
	}
	class := configClass(dir)
	if fp4 && !nvfp4Class(class) {
		return nil, fmt.Errorf("convert: NVFP4 is for the transformers of MiniMax-H3 and Wan, not %s", class)
	}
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

	scaled = scaled || fp4
	if err := os.MkdirAll(o.Out, 0o755); err != nil {
		return nil, err
	}
	byFile := src.total > 0 || len(src.files) > 1
	st := partial{Source: o.Source, Revision: o.Revision, Component: o.Component, Scaled: scaled, Format: o.Format, Layers: src.layers, WeightMap: map[string]string{}}
	progressFile := filepath.Join(o.Out, progressName)
	resumed := false
	if b, err := os.ReadFile(progressFile); byFile && !o.Force && err == nil {
		var old partial
		if json.Unmarshal(b, &old) == nil && old.Source == st.Source && old.Revision == st.Revision && old.Component == st.Component &&
			old.Scaled == st.Scaled && (old.Format == st.Format || old.Format == "" && !fp4) && old.Layers == st.Layers && old.WeightMap != nil {
			st, resumed = old, true
		}
	}
	old, _ := filepath.Glob(filepath.Join(o.Out, "*.safetensors"))
	if len(old) > 0 && !resumed && !o.Force {
		return nil, fmt.Errorf("convert: %s already holds weights (-force replaces them)", o.Out)
	}
	// The earlier weights go once the source's files have been read.
	begin := func() error {
		if resumed {
			return nil
		}
		resumed = true
		for _, f := range old {
			if err := os.Remove(f); err != nil {
				return err
			}
		}
		_ = os.Remove(filepath.Join(o.Out, indexName(o.Component)))
		_ = os.Remove(progressFile)
		return nil
	}

	c := &caster{scaled: scaled, scales: map[string]float32{}, progress: o.Progress, total: src.total, done: st.InBytes, ee: st.SumErr, ww: st.SumSq}
	single := false
	for _, batch := range src.files {
		if byFile && slices.Contains(st.Done, batch[0]) {
			continue
		}
		paths := make([]string, len(batch))
		for i, f := range batch {
			if paths[i], err = src.fetch(f); err != nil {
				return nil, err
			}
		}
		n := len(st.Files)
		if err := convertFiles(o, src, class, paths, c, &st, byFile, begin); err != nil {
			return nil, err
		}
		single = !byFile && len(st.Files)-n == 1 && o.Component != TextEncoder
		st.Done, st.SumErr, st.SumSq = append(st.Done, batch...), c.ee, c.ww
		if !byFile {
			continue
		}
		if err := writeJSON(progressFile, st); err != nil {
			return nil, err
		}
		if o.DeleteSource {
			for _, p := range paths {
				if err := removeCached(p); err != nil {
					return nil, fmt.Errorf("convert: deleting the converted source file: %w", err)
				}
			}
		}
	}
	if st.ParamsFP8 == 0 {
		return nil, fmt.Errorf("convert: %s has no linear weights to cast", dir)
	}
	res := &Result{Out: o.Out, Scaled: scaled, Files: st.Files, Params: st.Params, ParamsFP8: st.ParamsFP8, InBytes: st.InBytes, OutBytes: st.OutBytes,
		Layers: src.layers, Pipeline: src.class}
	if c.ww > 0 {
		res.RelErr = math.Sqrt(c.ee / c.ww)
	}

	if !single {
		idx := map[string]any{"metadata": map[string]any{"total_size": res.OutBytes, "light": formatName(o.Format) + " weight-only cast of " + o.Source}, "weight_map": st.WeightMap}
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
		if e.IsDir() || strings.HasSuffix(n, ".index.json") || n == ManifestName || n == progressName {
			continue
		}
		if err := copyFile(filepath.Join(dir, n), filepath.Join(o.Out, n)); err != nil {
			return nil, err
		}
	}
	if src.layers > 0 {
		// num_hidden_layers stays: the final norm belongs to that layer alone.
		if err := setConfig(filepath.Join(o.Out, "config.json"), "light_kept_layers", src.layers); err != nil {
			return nil, err
		}
	}
	m := Manifest{Source: o.Source, Revision: o.Revision, Component: o.Component, Format: o.Format, Scaled: scaled, Class: class, Layers: src.layers,
		Created: time.Now().UTC().Format(time.RFC3339)}
	if err := writeJSON(filepath.Join(o.Out, ManifestName), m); err != nil {
		return nil, err
	}
	_ = os.Remove(progressFile)
	return res, nil
}

// convertFiles writes the kept tensors of some source files to new output
// files and adds them to st.
func convertFiles(o Options, src *source, class string, shards []string, c *caster, st *partial, byFile bool, begin func() error) error {
	scaled := c.scaled
	var items []item
	var kept int64
	for _, sh := range shards {
		f, err := os.Open(sh)
		if err != nil {
			return err
		}
		infos, _, err := safetensors.Header(f)
		f.Close()
		if err != nil {
			return fmt.Errorf("%s: %w", sh, err)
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
				return fmt.Errorf("%s: %s: %w", sh, n, err)
			}
			if dt == dtype.F8E4M3 {
				return fmt.Errorf("convert: %s is already FP8 (%s)", src.dir, n)
			}
			it := item{file: sh, name: n, dt: dt, shape: in.Shape, bytes: int64(in.DataOffsets[1] - in.DataOffsets[0])}
			if !src.keeps(n) {
				if byFile {
					c.advance(it.bytes) // counted in the total
				}
				continue
			}
			it.fp8 = isLinearWeight(o.Component, class, n, dt, in.Shape)
			it.fp4 = it.fp8 && o.Format == FormatNVFP4 && in.Shape[1]%32 == 0 && strings.Contains(n, "blocks.")
			count := int64(1)
			for _, d := range in.Shape {
				count *= int64(d)
			}
			st.Params += count
			if it.fp8 {
				st.ParamsFP8 += count
			}
			kept += it.bytes
			items = append(items, it)
		}
	}
	st.InBytes += kept
	if !byFile {
		c.total += kept
		if st.ParamsFP8 == 0 {
			return fmt.Errorf("convert: %s has no linear weights to cast", src.dir)
		}
	}
	if err := begin(); err != nil {
		return err
	}

	// Plan the output files: tensors in source order, a new file when the
	// next tensor would pass the cap.
	outBytes := func(it item) int64 {
		if !it.fp8 {
			return it.bytes
		}
		n := int64(it.shape[0]) * int64(it.shape[1])
		if it.fp4 {
			return n/2 + n/16 + 4
		}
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
	for _, part := range plan {
		name := fmt.Sprintf("%s-%05d.safetensors", prefix, len(st.Files)+1)
		if len(plan) == 1 && !byFile && o.Component != TextEncoder {
			name = prefix + ".safetensors"
		}
		var entries []safetensors.Entry
		for _, it := range part {
			it := it
			if !it.fp8 {
				entries = append(entries, safetensors.Entry{Name: it.name, DType: it.dt, Shape: it.shape, Data: func() (*tensor.Tensor, error) { return c.passThrough(it) }})
				st.WeightMap[it.name] = name
				continue
			}
			if it.fp4 { // Model Optimizer's names
				sn := it.name + "_scale"
				entries = append(entries,
					safetensors.Entry{Name: it.name, DType: dtype.U8, Shape: []int{it.shape[0], it.shape[1] / 2}, Data: func() (*tensor.Tensor, error) { return c.fp4Codes(it) }},
					safetensors.Entry{Name: sn, DType: dtype.F8E4M3, Shape: []int{it.shape[0], it.shape[1] / 16}, Data: func() (*tensor.Tensor, error) { return c.fp4Scales(it) }},
					safetensors.Entry{Name: sn + "_2", DType: dtype.F32, Shape: []int{1}, Data: func() (*tensor.Tensor, error) {
						s, err := c.scale(it)
						if err != nil {
							return nil, err
						}
						return tensor.New([]float32{s / 6}, []int{1}, device.CPU())
					}})
				st.WeightMap[it.name], st.WeightMap[sn], st.WeightMap[sn+"_2"] = name, name, name
				continue
			}
			entries = append(entries, safetensors.Entry{Name: it.name, DType: dtype.F8E4M3, Shape: it.shape, Data: func() (*tensor.Tensor, error) { return c.codes(it) }})
			st.WeightMap[it.name] = name
			if scaled {
				sn := strings.TrimSuffix(it.name, ".weight") + ".weight_scale"
				entries = append(entries, safetensors.Entry{Name: sn, DType: dtype.F32, Shape: []int{1}, Data: func() (*tensor.Tensor, error) {
					s, err := c.scale(it)
					if err != nil {
						return nil, err
					}
					return tensor.New([]float32{s}, []int{1}, device.CPU())
				}})
				st.WeightMap[sn] = name
			}
		}
		note := formatName(o.Format) + " weight-only cast of " + o.Source
		if scaled && o.Format == FormatFP8 {
			note += " (per-tensor scales)"
		}
		n, err := writeFile(filepath.Join(o.Out, name), entries, map[string]string{"format": "pt", "light": note})
		if err != nil {
			return err
		}
		st.Files = append(st.Files, name)
		st.OutBytes += n
	}
	return nil
}

func formatName(f string) string {
	if f == FormatNVFP4 {
		return "nvfp4"
	}
	return "fp8"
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

// setConfig adds a key to a JSON file's object.
func setConfig(path, key string, v any) error {
	b, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	m := map[string]json.RawMessage{}
	if err := json.Unmarshal(b, &m); err != nil {
		return fmt.Errorf("%s: %w", path, err)
	}
	if m[key], err = json.Marshal(v); err != nil {
		return err
	}
	return writeJSON(path, m)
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
	blocks   map[string][]byte // NVFP4 block scales not written yet
	ee, ww   float64           // Σ|W − Ŵ|², Σ|W|² over the converted weights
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
