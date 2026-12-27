package models

import (
	"fmt"
	"image"
	"math"
)

// Qwen3OmniVideoConfig is how Qwen3-Omni's processor turns a clip into
// vision patches: transformers' Qwen2VLVideoProcessor (configured from the
// checkpoint's preprocessor_config.json) with the size Qwen3OmniMoeProcessor
// passes for videos, frames sampled at FPS as sample_frames does.
type Qwen3OmniVideoConfig struct {
	FPS                  float64 // frames sampled a second (2, as the model card's recipe)
	MinFrames, MaxFrames int     // sample_frames' bounds (4, 768)
	MinPixels, MaxPixels int     // per frame (128·32², 768·32²: the processor's videos_kwargs size)
}

// DefaultQwen3OmniVideoConfig is the released processor's video recipe.
func DefaultQwen3OmniVideoConfig() Qwen3OmniVideoConfig {
	return Qwen3OmniVideoConfig{FPS: 2, MinFrames: 4, MaxFrames: 768, MinPixels: 128 * 32 * 32, MaxPixels: 768 * 32 * 32}
}

// QwenSampleFrames is Qwen2VLVideoProcessor.sample_frames with fps: about
// fps frames a second of a clip of total frames at srcFPS (0: 24), at
// least minFrames and at most maxFrames (and total), floored to a multiple
// of temporal; the indices torch.arange(0, total, total / n).int() gives
// (the steps in float64, each value rounded to float32, then truncated).
func QwenSampleFrames(total int, srcFPS, fps float64, minFrames, maxFrames, temporal int) []int {
	if total <= 0 {
		return nil
	}
	if srcFPS <= 0 {
		srcFPS = 24
	}
	maxF := float64(min(maxFrames, total) / temporal * temporal)
	n := float64(total) / srcFPS * fps
	n = math.Min(math.Min(math.Max(n, float64(minFrames)), maxF), float64(total))
	num := int(math.Floor(n/float64(temporal))) * temporal
	if num <= 0 {
		// transformers asks for an empty arange here (step inf); keep one frame
		// per temporal patch instead, as short clips need.
		num = min(temporal, total)
	}
	step := float64(total) / float64(num)
	size := int(math.Ceil(float64(total) / step))
	idx := make([]int, size)
	for i := range idx {
		idx[i] = int(float32(float64(i) * step))
	}
	return idx
}

// QwenVideoPatches is Qwen2VLVideoProcessor._preprocess for one clip of
// sampled frames (all one size): each frame resized as torchvision's
// antialiased bicubic on uint8 to the smart_resize size (factor patch ×
// merge, area within [MinPixels, MaxPixels]), normalised, the frame count
// padded to a multiple of the temporal patch with the last frame, and cut
// into patches in the processor's order (group, merged row, merged column,
// row in the merge, column in the merge), each laid out (channel, time, y,
// x). Returns the rows (N, C·T·P·P) and the grid (t, h, w) in patches.
func QwenVideoPatches(frames []image.Image, c Qwen35ImageConfig) ([]float32, [3]int, error) {
	if len(frames) == 0 {
		return nil, [3]int{}, fmt.Errorf("qwen video: no frames")
	}
	P, T, M := c.PatchSize, c.TemporalPatchSize, c.MergeSize
	b0 := frames[0].Bounds()
	w, h := b0.Dx(), b0.Dy()
	rh, rw, err := qwenSmartResize(h, w, P*M, c.MinPixels, c.MaxPixels)
	if err != nil {
		return nil, [3]int{}, err
	}
	rgbs := make([][]uint8, 0, len(frames)+T)
	for i, f := range frames {
		rgb, fw, fh := rgbBytes(f)
		if fw != w || fh != h {
			return nil, [3]int{}, fmt.Errorf("qwen video: frame %d is %dx%d, frame 0 %dx%d", i, fw, fh, w, h)
		}
		if rh != h || rw != w {
			rgb = TorchResizeRGB(rgb, w, h, rw, rh, true)
		}
		rgbs = append(rgbs, rgb)
	}
	for len(rgbs)%T != 0 {
		rgbs = append(rgbs, rgbs[len(rgbs)-1])
	}
	var sub, div [3]float32
	for ch := range 3 {
		sub[ch], div[ch] = 127.5, 127.5
		if c.Mean != nil {
			sub[ch], div[ch] = float32(c.Mean[ch]*255), float32(c.Std[ch]*255)
		}
	}
	G, gh, gw := len(rgbs)/T, rh/P, rw/P
	dim := 3 * T * P * P
	out := make([]float32, G*gh*gw*dim)
	n := 0
	for g := range G {
		for bh := range gh / M {
			for bw := range gw / M {
				for mh := range M {
					for mw := range M {
						py0, px0 := (bh*M+mh)*P, (bw*M+mw)*P
						o := out[n*dim : (n+1)*dim]
						for ch := range 3 {
							for t := range T {
								rgb := rgbs[g*T+t]
								for y := range P {
									for x := range P {
										v := float32(rgb[((py0+y)*rw+px0+x)*3+ch])
										o[((ch*T+t)*P+y)*P+x] = (v - sub[ch]) / div[ch]
									}
								}
							}
						}
						n++
					}
				}
			}
		}
	}
	return out, [3]int{G, gh, gw}, nil
}

// Qwen3OmniVideoPlaceholders is the prompt run Qwen3OmniMoeProcessor puts
// in place of a video's <|video_pad|> (between <|vision_start|> and
// <|vision_end|>, which it does not include): one video token per merged
// patch, or, with audioTokens > 0 (the clip's own sound, use_audio_in_video),
// <|audio_start|>, the video and audio tokens interleaved by time (each
// temporal group at t · secondsPerGrid · perSecond positions, before the
// audio tokens from that position on, one audio token per position), then
// <|audio_end|>.
func Qwen3OmniVideoPlaceholders(tk Qwen3OmniTokens, grid [3]int, merge int, secondsPerGrid, perSecond float64, audioTokens int) []int64 {
	per := grid[1] / merge * (grid[2] / merge)
	nv := grid[0] * per
	if audioTokens <= 0 {
		out := make([]int64, nv)
		for i := range out {
			out[i] = tk.Video
		}
		return out
	}
	out := make([]int64, 0, nv+audioTokens+2)
	out = append(out, tk.AudioStart)
	v, a := 0, 0
	for v < nv && a < audioTokens {
		if float64(v/per)*secondsPerGrid*perSecond <= float64(a) {
			out = append(out, tk.Video)
			v++
		} else {
			out = append(out, tk.Audio)
			a++
		}
	}
	for ; v < nv; v++ {
		out = append(out, tk.Video)
	}
	for ; a < audioTokens; a++ {
		out = append(out, tk.Audio)
	}
	return append(out, tk.AudioEnd)
}
