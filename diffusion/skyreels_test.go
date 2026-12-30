package diffusion

import (
	"encoding/json"
	"fmt"
	"image"
	_ "image/png"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/internal/testfix"
	"github.com/sushvibez/light/internal/testtmp"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// skyReelsTinyPipe assembles the tiny SkyReels-V2 DF pipeline folder
// (scripts/verify/ref_skyreels_pipe.py): testdata/skyreels-tiny's
// model_index.json, scheduler and DiT with light-testdata's tiny UMT5 and
// Wan2.1 VAE.
func skyReelsTinyPipe(t *testing.T) string {
	t.Helper()
	testfix.Need(t)
	dir := testtmp.Dir(t)
	md := testfix.Path(filepath.Join("..", "models", "testdata"))
	copies := map[string]string{
		"model_index.json":                                "testdata/skyreels-tiny/model_index.json",
		"scheduler/scheduler_config.json":                 "testdata/skyreels-tiny/scheduler/scheduler_config.json",
		"transformer/config.json":                         "testdata/skyreels-tiny/transformer/config.json",
		"transformer/diffusion_pytorch_model.safetensors": "testdata/skyreels-tiny/transformer/diffusion_pytorch_model.safetensors",
		"text_encoder/config.json":                        filepath.Join(md, "umt5-tiny", "config.json"),
		"text_encoder/model.safetensors":                  filepath.Join(md, "umt5-tiny", "model.safetensors"),
		"vae/config.json":                                 filepath.Join(md, "wan-vae-tiny", "wan21", "config.json"),
		"vae/diffusion_pytorch_model.safetensors":         filepath.Join(md, "wan-vae-tiny", "wan21", "diffusion_pytorch_model.safetensors"),
	}
	for dst, src := range copies {
		b, err := os.ReadFile(src)
		if err != nil {
			t.Fatal(err)
		}
		p := filepath.Join(dir, dst)
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, b, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	return dir
}

func skyReelsRef(t *testing.T) map[string]*tensor.Tensor {
	t.Helper()
	ref, _, err := safetensors.LoadFiles([]string{"testdata/skyreels-tiny/ref.safetensors"}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	return ref
}

func maxAbsDiff(t *testing.T, got, want *tensor.Tensor) float64 {
	t.Helper()
	c, err := got.To(device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(c.Shape().Dims(), want.Shape().Dims()) {
		t.Fatalf("shape %v, want %v", c.Shape(), want.Shape())
	}
	g, w := tensor.MustSlice[float32](c), tensor.MustSlice[float32](want)
	md := 0.0
	for i := range w {
		md = math.Max(md, math.Abs(float64(g[i]-w[i])))
	}
	return md
}

// The tiny SkyReels DiT against diffusers: per-frame timesteps (diffusion
// forcing) at fps 24 and 16, block-causal attention over 2-frame blocks,
// and one timestep for all frames.
func TestSkyReelsTransformerTinyMatchesDiffusers(t *testing.T) {
	ref := skyReelsRef(t)
	m, err := models.LoadWanTransformer("testdata/skyreels-tiny/transformer", device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	x, txt := ref["dit_latents"], ref["dit_text"]
	var ft []float32
	for _, v := range tensor.MustSlice[int64](ref["dit_frame_t"]) {
		ft = append(ft, float32(v))
	}
	for _, c := range []struct {
		name   string
		ts     []float32
		fps    int
		blocks int
	}{{"dit_df_fps24", ft, 24, 1}, {"dit_df_fps16", ft, 16, 1}, {"dit_t", []float32{937}, 24, 1}, {"dit_df_causal2", ft, 24, 2}} {
		m.SampleFPS, m.Cfg.NumFramePerBlock = c.fps, c.blocks
		got, err := m.Forward(x, c.ts, txt)
		if err != nil {
			t.Fatal(err)
		}
		if md := maxAbsDiff(t, got, ref[c.name]); md > 1e-4 {
			t.Errorf("%s: max diff %.3g", c.name, md)
		} else {
			t.Logf("%s: max diff %.3g", c.name, md)
		}
	}
}

// SkyReelsTimestepMatrix against generate_timestep_matrix: synchronous,
// asynchronous (ar_step), with clean prefix frames and in causal blocks.
func TestSkyReelsTimestepMatrix(t *testing.T) {
	ref := skyReelsRef(t)
	var meta struct {
		Matrices map[string][4]int `json:"matrices"`
	}
	raw, err := os.ReadFile("testdata/skyreels-tiny/ref.json")
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &meta); err != nil {
		t.Fatal(err)
	}
	steps := tensor.MustSlice[int64](ref["matrix_timesteps"])
	s := NewFlowUniPC(8)
	s.SetTimesteps(len(steps))
	if !slices.Equal(s.Timesteps, steps) {
		t.Fatalf("timesteps %v, want %v", s.Timesteps, steps)
	}
	for name, a := range meta.Matrices {
		rows, up := SkyReelsTimestepMatrix(a[0], steps, a[1], a[2], a[3])
		want, wmask := ref["matrix_"+name], tensor.MustSlice[int64](ref["matrix_"+name+"_mask"])
		if len(rows) != want.Dim(0) {
			t.Fatalf("%s: %d rows, want %d", name, len(rows), want.Dim(0))
		}
		wv := tensor.MustSlice[int64](want)
		for i, r := range rows {
			for f, v := range r {
				k := i*a[0] + f
				if v != wv[k] || up[i][f] != (wmask[k] == 1) {
					t.Fatalf("%s row %d frame %d: %d %v, want %d %v", name, i, f, v, up[i][f], wv[k], wmask[k] == 1)
				}
			}
		}
		t.Logf("%s: %d rows match", name, len(rows))
	}
}

// The tiny SkyReels-V2 DF pipelines against diffusers from the
// reference's random draws: synchronous text-to-video (latents and video),
// the asynchronous mode in causal blocks of 2, a long video in three
// overlapping windows with noised history, and image-to-video.
func TestSkyReelsPipelineTinyMatchesDiffusers(t *testing.T) {
	ref := skyReelsRef(t)
	var meta struct {
		Cases map[string]struct {
			Frames  int     `json:"num_frames"`
			Base    int     `json:"base_num_frames"`
			AR      int     `json:"ar_step"`
			Block   int     `json:"causal_block_size"`
			Overlap int     `json:"overlap_history"`
			Noise   float64 `json:"addnoise_condition"`
			FPS     int     `json:"fps"`
			Draws   int     `json:"draws"`
		} `json:"cases"`
	}
	raw, err := os.ReadFile("testdata/skyreels-tiny/ref.json")
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &meta); err != nil {
		t.Fatal(err)
	}
	p, err := LoadSkyReels(skyReelsTinyPipe(t), device.CPU(), WanLoadOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if !p.DF {
		t.Fatal("not a DF pipeline")
	}
	f, err := os.Open("testdata/skyreels-tiny/image.png")
	if err != nil {
		t.Fatal(err)
	}
	img, _, err := image.Decode(f)
	f.Close()
	if err != nil {
		t.Fatal(err)
	}
	ids, neg := tensor.MustSlice[int64](ref["ids"]), tensor.MustSlice[int64](ref["neg_ids"])
	for _, name := range []string{"t2v", "async", "long", "i2v"} {
		c := meta.Cases[name]
		t.Run(name, func(t *testing.T) {
			n := 0
			o := SkyReelsOptions{PromptIDs: ids, NegativeIDs: neg, Width: 64, Height: 64, Frames: c.Frames, BaseFrames: c.Base,
				OverlapHistory: c.Overlap, AddNoiseCondition: c.Noise, ARStep: c.AR, CausalBlockSize: c.Block, FPS: c.FPS,
				Steps: 4, Guidance: 5, Shift: 8, MaxSequenceLength: 16,
				Draw: func(shape []int) (*tensor.Tensor, error) {
					d, ok := ref[fmt.Sprintf("%s_draw_%d", name, n)]
					n++
					if !ok || !slices.Equal(d.Shape().Dims(), shape) {
						return nil, fmt.Errorf("draw %d: %v, reference %v", n-1, shape, d)
					}
					return d, nil
				}}
			if name == "i2v" {
				o.Image = img
			}
			res, err := p.Generate(o)
			if err != nil {
				t.Fatal(err)
			}
			if n != c.Draws {
				t.Errorf("%d draws, the reference made %d", n, c.Draws)
			}
			if md := maxAbsDiff(t, res.Latents, ref[name+"_latents"]); md > 1e-4 {
				t.Errorf("latents differ by %.3g", md)
			} else {
				t.Logf("latents %v: max diff %.3g", res.Latents.Shape(), md)
			}
			if v, ok := ref[name+"_video"]; ok {
				if md := maxAbsDiff(t, res.Video, v); md > 1e-4 {
					t.Errorf("video differs by %.3g", md)
				} else {
					t.Logf("video: max diff %.3g", md)
				}
			}
		})
	}
}

// PixelHistory (the release's extension through the VAE) on the tiny
// pipeline: 25 frames from 13-frame windows, overlap 5, come out whole.
func TestSkyReelsPixelHistoryTiny(t *testing.T) {
	ref := skyReelsRef(t)
	p, err := LoadSkyReels(skyReelsTinyPipe(t), device.CPU(), WanLoadOptions{})
	if err != nil {
		t.Fatal(err)
	}
	ids, neg := tensor.MustSlice[int64](ref["ids"]), tensor.MustSlice[int64](ref["neg_ids"])
	var chunks []int
	res, err := p.Generate(SkyReelsOptions{PromptIDs: ids, NegativeIDs: neg, Width: 64, Height: 64, Frames: 25, BaseFrames: 13,
		OverlapHistory: 5, AddNoiseCondition: 20, Steps: 3, Guidance: 5, MaxSequenceLength: 16, PixelHistory: true,
		OnFrames: func(f *tensor.Tensor) error { chunks = append(chunks, f.Dim(2)); return nil }})
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(chunks, []int{13, 8, 4}) || res.Latents != nil {
		t.Fatalf("frames per window %v (latents %v), want [13 8 4]", chunks, res.Latents)
	}
}
