package models

import (
	"encoding/json"
	"fmt"
	"image"
	"os"

	"github.com/sushvibez/light/hub"
)

// MuseGlimmerVideoConfig is the video_processor of Muse Glimmer 1.5's
// processor_config.json (transformers' MuseGlimmerVideoProcessor).
type MuseGlimmerVideoConfig struct {
	FPS            float64 `json:"fps"`
	NumFrames      int     `json:"num_frames"`
	MaxFrameTokens int     `json:"max_video_frame_tokens"`
	TemporalPatch  int     `json:"temporal_patch_size"`
	SampleFrames   *bool   `json:"do_sample_frames"`
}

// withDefaults fills what the file leaves out with the class's defaults.
func (v MuseGlimmerVideoConfig) withDefaults() MuseGlimmerVideoConfig {
	if v.FPS == 0 {
		v.FPS = 2
	}
	if v.NumFrames == 0 {
		v.NumFrames = 96
	}
	if v.MaxFrameTokens == 0 {
		v.MaxFrameTokens = 144
	}
	if v.TemporalPatch == 0 {
		v.TemporalPatch = 2
	}
	return v
}

// loadMuseGlimmerVideoConfig reads the repo's processor_config.json
// (video_processor), or the class defaults when the repo has none.
func loadMuseGlimmerVideoConfig(repo string) MuseGlimmerVideoConfig {
	var c struct {
		Video MuseGlimmerVideoConfig `json:"video_processor"`
	}
	if p, err := hub.Download(repo, "main", "processor_config.json"); err == nil {
		if raw, err := os.ReadFile(p); err == nil {
			json.Unmarshal(raw, &c)
		}
	}
	return c.Video.withDefaults()
}

// MuseGlimmerFrameTimestampFormat is the processor's frame_timestamp_format
// ("Time: {timestamp:.1f}s"), written before each temporal group's tokens.
const MuseGlimmerFrameTimestampFormat = "Time: %.1fs"

// MuseGlimmerSampleFrames is MuseGlimmerVideoProcessor.sample_frames: the
// indices of the frames kept from a video of total frames at srcFPS (0: 24,
// as the processor assumes), about fps a second, at most maxFrames, a
// multiple of temporal. torch.linspace in float32, truncated.
func MuseGlimmerSampleFrames(total int, srcFPS, fps float64, maxFrames, temporal int) []int {
	if srcFPS <= 0 {
		srcFPS = 24
	}
	n := min(int(float64(total)*fps/srcFPS), maxFrames, total)
	n = max(temporal, n/temporal*temporal)
	n = min(n, total)
	return torchLinspaceLong(0, float32(total-1), n)
}

// torchLinspaceLong is torch.linspace(start, end, steps) (float32, CPU)
// then .long(): the first half counts up from start, the second down from end.
func torchLinspaceLong(start, end float32, steps int) []int {
	out := make([]int, steps)
	if steps == 1 {
		out[0] = int(start)
		return out
	}
	step := (end - start) / float32(steps-1)
	half := steps / 2
	for i := range steps {
		var v float32
		if i < half {
			v = start + step*float32(i)
		} else {
			v = end - step*float32(steps-i-1)
		}
		out[i] = int(v)
	}
	return out
}

// MuseGlimmerVideoTimestamps is the timestamp of each temporal group, as
// MuseGlimmerProcessor.replace_video_token takes them: every temporal-th
// sampled frame's index / srcFPS (0: 24), padded with the last.
func MuseGlimmerVideoTimestamps(indices []int, srcFPS float64, temporal, groups int) []float64 {
	if srcFPS <= 0 {
		srcFPS = 24
	}
	var ts []float64
	for i := 0; i < len(indices) && len(ts) < groups; i += temporal {
		ts = append(ts, float64(indices[i])/srcFPS)
	}
	for len(ts) < groups {
		last := 0.0
		if len(ts) > 0 {
			last = ts[len(ts)-1]
		}
		ts = append(ts, last)
	}
	return ts
}

// MuseGlimmerVideoPatches is MuseGlimmerVideoProcessor._preprocess for one
// video of already sampled frames (all one size): each frame resized
// (Lanczos) to the smart_resize grid of at most maxTokens merged tokens,
// scaled to [-1, 1], the frame count padded to a multiple of the temporal
// patch by repeating the last frame, and cut into patches ordered (group,
// row, column), each laid out (time, channel, y, x). It returns the rows
// (N, PatchDim) and the grid (groups, h, w) in patches.
func MuseGlimmerVideoPatches(frames []image.Image, c MuseGlimmerVisionConfig, maxTokens int) ([]float32, [3]int, error) {
	if len(frames) == 0 {
		return nil, [3]int{}, fmt.Errorf("muse glimmer video: no frames")
	}
	if maxTokens <= 0 {
		maxTokens = 144
	}
	P, T := c.PatchSize, c.PatchTemporal
	b0 := frames[0].Bounds()
	w, h := b0.Dx(), b0.Dy()
	rh, rw := MuseGlimmerImageSize(h, w, P*c.MergeSize, maxTokens)
	var rgbs [][]uint8
	for i, f := range frames {
		rgb, fw, fh := rgbBytes(f)
		if fw != w || fh != h {
			return nil, [3]int{}, fmt.Errorf("muse glimmer video: frame %d is %dx%d, frame 0 %dx%d", i, fw, fh, w, h)
		}
		if rh != h || rw != w {
			rgb = ResizeRGBLanczos(rgb, w, h, rw, rh)
		}
		rgbs = append(rgbs, rgb)
	}
	for len(rgbs)%T != 0 {
		rgbs = append(rgbs, rgbs[len(rgbs)-1])
	}
	G, gh, gw := len(rgbs)/T, rh/P, rw/P
	dim := c.PatchDim()
	out := make([]float32, G*gh*gw*dim)
	for g := range G {
		for py := range gh {
			for px := range gw {
				o := out[((g*gh+py)*gw+px)*dim:]
				for t := range T {
					rgb := rgbs[g*T+t]
					for ch := range 3 {
						for y := range P {
							for x := range P {
								v := rgb[((py*P+y)*rw+px*P+x)*3+ch]
								o[((t*3+ch)*P+y)*P+x] = (float32(v) - 127.5) / 127.5
							}
						}
					}
				}
			}
		}
	}
	return out, [3]int{G, gh, gw}, nil
}
