package diffusion

import (
	"encoding/json"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"

	"light/safetensors"
)

// Flux2Sizes are a FLUX.2 pipeline's device memory needs (bytes), from the
// checkpoint headers and the load options: what light image's interactive
// session weighs against the free device memory to pick a Residency.
type Flux2Sizes struct {
	// Encoder is the text encoder as LoadFlux2 holds it resident: the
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
func (s Flux2Sizes) StreamedEncoder() int64 { return 2 * s.EncoderLayer }

// StreamedBytes is what a streamed encoder uploads per prompt.
func (s Flux2Sizes) StreamedBytes() int64 { return s.Encoder - s.EncoderEmbed }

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
	depth := slices.Max(p.defaultLayers())
	var s Flux2Sizes
	seen := map[int]int64{}
	err = eachTensor(p.sub("text_encoder"), func(name, dt string, n int64, rank int) {
		if strings.Contains(name, "lm_head.") || strings.Contains(name, "vision_tower.") || strings.Contains(name, "multi_modal_projector.") {
			return
		}
		b := deviceBytes(dt, n, rank, o.Storage16, true)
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
		return Flux2Sizes{}, err
	}
	s.EncoderLayers = len(seen)
	for _, b := range seen {
		s.EncoderLayer = max(s.EncoderLayer, b)
	}
	err = eachTensor(p.sub("transformer"), func(name, dt string, n int64, rank int) {
		s.Transformer += deviceBytes(dt, n, rank, o.Storage16, o.KeepFP8)
	})
	return s, err
}

// deviceBytes is a tensor's size as the loaders hold it: with 16-bit
// storage, matmul weights at 16 bits (FP8 at 8 when kept), else F32.
func deviceBytes(dt string, n int64, rank int, s16, keepFP8 bool) int64 {
	switch {
	case !s16 || rank < 2:
		return 4 * n
	case strings.HasPrefix(dt, "F8") && keepFP8:
		return n
	}
	return 2 * n
}

// eachTensor calls f for every tensor of the safetensors files in dir.
func eachTensor(dir string, f func(name, dtype string, elems int64, rank int)) error {
	files, err := filepath.Glob(filepath.Join(dir, "*.safetensors"))
	if err != nil {
		return err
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
