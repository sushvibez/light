package diffusion

import (
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"

	"github.com/sushvibez/light/models"
)

// LTX2Size is the device memory of an LTX-2 DiT as Light loads it (BF16
// linears, FP8 ones kept at 8 bits, F32 biases, norms and tables): the
// largest block and everything outside the blocks.
type LTX2Size struct {
	PerBlock, Rest int64
}

var ltx2BlockIndex = regexp.MustCompile(`^transformer_blocks\.(\d+)\.`)

// LTX2Footprint sizes the transformer in dir from its safetensors headers,
// or from cfg alone (BF16) when the folder has no weights yet.
func LTX2Footprint(dir string, cfg models.LTX2Config) (LTX2Size, error) {
	var s LTX2Size
	if files, _ := filepath.Glob(filepath.Join(dir, "*.safetensors")); len(files) > 0 {
		blocks := map[int]int64{}
		err := eachTensor(dir, func(name, dt string, n int64, rank int) {
			if strings.HasSuffix(name, ".weight_scale") || strings.HasSuffix(name, ".scale_weight") {
				return
			}
			b := 4 * n
			switch {
			case rank < 2 || strings.HasSuffix(name, "scale_shift_table") || strings.HasSuffix(name, "learnable_registers"):
			case strings.HasPrefix(dt, "F8"):
				b = n
			default:
				b = 2 * n
			}
			if m := ltx2BlockIndex.FindStringSubmatch(name); m != nil {
				i, _ := strconv.Atoi(m[1])
				blocks[i] += b
				return
			}
			s.Rest += b
		})
		for _, b := range blocks {
			s.PerBlock = max(s.PerBlock, b)
		}
		if err == nil && len(blocks) > 0 {
			return s, nil
		}
	} else if _, err := os.Stat(dir); err != nil && !os.IsNotExist(err) {
		return s, err
	}
	D, Da := int64(cfg.NumHeads*cfg.HeadDim), int64(cfg.AudioNumHeads*cfg.AudioHeadDim)
	C := int64(cfg.CaptionChannels)
	s.PerBlock = 2*(16*D*D+4*D*Da+20*Da*Da) + 4*(40*D+40*Da)
	s.Rest = 2 * (C*D + D*D + C*Da + Da*Da + // caption projections
		256*D + 7*D*D + 256*Da + 7*Da*Da + // time embeddings (6 modulations)
		256*D + 5*D*D + 256*Da + 5*Da*Da + // cross-modal scale / shift (4)
		256*D + 2*D*D + 256*Da + 2*Da*Da + // cross-modal gates (1)
		int64(cfg.InChannels+cfg.OutChannels)*D + int64(cfg.AudioInChannels+cfg.AudioOutChannels)*Da)
	return s, nil
}

// LTX2ActivationBytes estimates the device memory one DiT forward of batch
// elements needs beyond the weights at width x height x frames (VAE 32x,
// 8x): about 64 bytes per video token and model width (F32 residual,
// norms, q / k / v and their rotated copies, the FFN's F32 hidden state
// and activation), plus the chunked cross-attention scores and slack.
func LTX2ActivationBytes(cfg models.LTX2Config, w, h, frames, batch int) int64 {
	S := int64((frames-1)/8+1) * int64(h/32) * int64(w/32)
	D := int64(cfg.NumHeads * cfg.HeadDim)
	return int64(batch)*S*64*D + 768<<20
}
