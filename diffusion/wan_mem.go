package diffusion

import (
	"fmt"
	"regexp"
	"strconv"
	"strings"

	"github.com/sushvibez/light/models"
)

// WanExpertSize is one Wan transformer folder's device footprint as
// LoadWanTransformerOpts would hold it.
type WanExpertSize struct {
	Blocks   int   // DiT blocks
	PerBlock int64 // bytes of the largest block
	Rest     int64 // embeddings, output head, tables
	// Wide is the 16-bit size of the block weights the checkpoint stores
	// at F32 (with s16: narrowed at every load of a streamed block, or once
	// with WanLoadOptions.HostCast).
	Wide int64
}

// Total is the whole transformer's bytes.
func (s WanExpertSize) Total() int64 { return s.Rest + int64(s.Blocks)*s.PerBlock }

var wanBlockIndex = regexp.MustCompile(`^blocks\.(\d+)\.`)

// WanExpertFootprint reads the safetensors headers of a Wan transformer
// folder: weights at 16 bits with s16 (else F32), FP8 weights at 8 bits
// with keepFP8; biases, norms and tables at F32.
func WanExpertFootprint(dir string, s16, keepFP8 bool) (WanExpertSize, error) {
	var s WanExpertSize
	blocks := map[int]int64{}
	err := eachTensor(dir, func(name, dt string, n int64, rank int) {
		if strings.HasSuffix(name, ".weight_scale") || strings.HasSuffix(name, ".scale_weight") {
			return
		}
		b := 4 * n
		switch {
		case rank < 2 || strings.HasSuffix(name, "scale_shift_table"):
		case strings.HasPrefix(dt, "F8") && keepFP8:
			b = n
		case s16:
			b = 2 * n
		}
		if m := wanBlockIndex.FindStringSubmatch(name); m != nil {
			i, _ := strconv.Atoi(m[1])
			blocks[i] += b
			if s16 && dt == "F32" && rank == 2 && strings.HasSuffix(name, ".weight") {
				s.Wide += 2 * n
			}
			return
		}
		s.Rest += b
	})
	if err != nil {
		return s, err
	}
	s.Blocks = len(blocks)
	for _, b := range blocks {
		s.PerBlock = max(s.PerBlock, b)
	}
	if s.Blocks == 0 {
		return s, fmt.Errorf("wan: no blocks in %s", dir)
	}
	return s, nil
}

// WanActivationBytes estimates the device memory one DiT forward of batch
// elements needs beyond the weights at width x height x frames (VAE scale
// 8, 2 x 2 patches): per token the F32 residual and GEMM outputs and the
// 16-bit normed input (10·D bytes) and the FFN's F32 hidden state and its
// 16-bit activation (6·ffn), plus a quarter for the attention projections
// and allocator slack.
func WanActivationBytes(cfg models.WanConfig, width, height, frames, batch int) int64 {
	S := int64((frames-1)/4+1) * int64(height/16) * int64(width/16)
	D := int64(cfg.NumHeads * cfg.HeadDim)
	per := 10*D + 6*int64(cfg.FFNDim)
	return int64(batch) * S * per * 5 / 4
}

// WanStreamMargin is the device memory a streamed plan leaves for the CUDA
// context, cuBLAS / cuDNN workspaces, the resident VAE and FP8 scratch.
const WanStreamMargin = int64(2) << 30

// WanResidentBlocks is how many blocks of an expert fit in free device
// bytes next to act bytes of activations, with slots streamed blocks in
// flight; all of them (no streaming) when the whole expert fits.
func WanResidentBlocks(s WanExpertSize, free, act int64, slots int) int {
	room := free - WanStreamMargin - act - s.Rest
	if room >= int64(s.Blocks)*s.PerBlock {
		return s.Blocks
	}
	room -= int64(slots) * s.PerBlock
	if room <= 0 || s.PerBlock == 0 {
		return 0
	}
	return int(min(int64(s.Blocks), room/s.PerBlock))
}
