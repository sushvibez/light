package diffusion

import (
	"encoding/json"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"

	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/safetensors"
)

// PipelineSizes are a two-model pipeline's device memory needs (bytes),
// from the checkpoint headers and the load options (Flux2Footprint,
// Flux3Footprint, ZImageFootprint): what light image's interactive session
// weighs against the free device memory to pick a Residency.
type PipelineSizes struct {
	// Encoder is the text encoder as the pipeline holds it resident: the
	// layers up to the deepest one used, the embedding and the norms (no
	// LM head). EncoderEmbed is its token embedding (in host memory when
	// streamed) and EncoderLayer its largest decoder layer.
	Encoder, EncoderEmbed, EncoderLayer int64
	// EncoderLayers is how many decoder layers run per prompt.
	EncoderLayers int
	Transformer   int64
}

// StreamedEncoder is the device memory of a streamed text encoder while it
// runs: two layers (the running one and the next) plus the norms.
func (s PipelineSizes) StreamedEncoder() int64 { return 2 * s.EncoderLayer }

// StreamedBytes is what a streamed encoder uploads per prompt.
func (s PipelineSizes) StreamedBytes() int64 { return s.Encoder - s.EncoderEmbed }

// Flux2Sizes are FLUX.2's PipelineSizes.
type Flux2Sizes = PipelineSizes

var layerIndex = regexp.MustCompile(`(?:^|\.)layers\.(\d+)\.`)

// Flux2Footprint estimates Flux2Sizes for LoadFlux2(repo, o) without
// loading any weight (the snapshot's configs and safetensors headers).
func Flux2Footprint(repo string, o Flux2LoadOptions) (Flux2Sizes, error) {
	dir, err := snapshotExcept(repo, o.Components)
	if err != nil {
		return Flux2Sizes{}, err
	}
	raw, err := os.ReadFile(filepath.Join(dir, "model_index.json"))
	if err != nil {
		return Flux2Sizes{}, err
	}
	var idx struct {
		Class string `json:"_class_name"`
	}
	if err := json.Unmarshal(raw, &idx); err != nil {
		return Flux2Sizes{}, err
	}
	p := &Flux2{dir: dir, opts: o, Mistral: idx.Class == "Flux2Pipeline"}
	return pipelineSizes(p.sub("text_encoder"), slices.Max(p.defaultLayers()), p.sub("transformer"), o.Storage16, o.KeepFP8)
}

// pipelineSizes weighs a text encoder folder held with its first depth
// decoder layers (no LM head or vision tower) and a transformer folder,
// at 16-bit storage when s16 (FP8 transformer weights at 8 bits when
// keepFP8; FP8 encoder linears always stay 8-bit under 16-bit storage).
func pipelineSizes(encDir string, depth int, trDir string, s16, keepFP8 bool) (PipelineSizes, error) {
	var s PipelineSizes
	seen := map[int]int64{}
	err := eachTensor(encDir, func(name, dt string, n int64, rank int) {
		if strings.Contains(name, "lm_head.") || strings.Contains(name, "vision_tower.") || strings.Contains(name, "multi_modal_projector.") ||
			strings.Contains(name, "visual.") {
			return
		}
		b := deviceBytes(dt, n, rank, s16, true)
		if m := layerIndex.FindStringSubmatch(name); m != nil {
			i, _ := strconv.Atoi(m[1])
			if i >= depth {
				return
			}
			seen[i] += b
		} else if strings.Contains(name, "embed_tokens.") {
			s.EncoderEmbed += b
		}
		s.Encoder += b
	})
	if err != nil {
		return PipelineSizes{}, err
	}
	s.EncoderLayers = len(seen)
	for _, b := range seen {
		s.EncoderLayer = max(s.EncoderLayer, b)
	}
	err = eachTensor(trDir, func(name, dt string, n int64, rank int) {
		s.Transformer += deviceBytes(dt, n, rank, s16, keepFP8)
	})
	return s, err
}

// deviceBytes is a tensor's size as the loaders hold it: with 16-bit
// storage, matmul weights at 16 bits (FP8 at 8 when kept), else F32.
func deviceBytes(dt string, n int64, rank int, s16, keepFP8 bool) int64 {
	switch {
	case dt == "U8" && rank == 2: // NVFP4 codes, two weights a byte
		return n
	case dt == "BYTES": // eachTensor's GGUF entries: n is the stored size
		return n
	case !s16 || rank < 2:
		return 4 * n
	case strings.HasPrefix(dt, "F8") && keepFP8:
		return n
	}
	return 2 * n
}

// eachTensor calls f for every tensor of the safetensors files in dir (or
// of dir itself when it is a file).
func eachTensor(dir string, f func(name, dtype string, elems int64, rank int)) error {
	if models.IsGGUF(dir) { // a quantized encoder: sizes as stored ("BYTES")
		return models.GGUFTensorBytes(dir, func(name string, b int64) { f(name, "BYTES", b, 2) })
	}
	files, err := filepath.Glob(filepath.Join(dir, "*.safetensors"))
	if err != nil {
		return err
	}
	files = models.IndexedFiles(dir, files)
	if st, serr := os.Stat(dir); serr == nil && !st.IsDir() {
		files = []string{dir}
	}
	for _, path := range files {
		r, err := os.Open(path)
		if err != nil {
			return err
		}
		infos, _, err := safetensors.Header(r)
		r.Close()
		if err != nil {
			return err
		}
		for name, in := range infos {
			n := int64(1)
			for _, d := range in.Shape {
				n *= int64(d)
			}
			f(name, in.DType, n, len(in.Shape))
		}
	}
	return nil
}
