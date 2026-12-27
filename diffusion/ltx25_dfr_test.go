package diffusion

import (
	"encoding/json"
	"fmt"
	"image"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/internal/testfix"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

type ltx25DFRMeta struct {
	IDs           []int64
	L             int
	Height, Width int
	FPS           float64
	Frames        int
	SrcH          int       `json:"src_height"`
	SrcW          int       `json:"src_width"`
	S1Sigmas      []float32 `json:"s1_sigmas"`
	S2Sigmas      []float32 `json:"s2_sigmas"`
	SESigmas      []float32 `json:"se_sigmas"`
	Conditions    []struct {
		Index    int
		Strength float32
		Frames   int
	}
	S1Positions []int `json:"s1_positions"`
	S2Positions []int `json:"s2_positions"`
	RPositions  []int `json:"r_positions"`
	Canvas      int
	Refined     int
	EpSeams     []int `json:"ep_seams"`
	Layout      struct {
		Canvas []struct {
			Frames, Ratio, Canvas, Segment int
			Positions                      []int
		}
		Temporal []struct {
			Seams                []int
			Frames, Tiles, Ratio int
			Plan                 []struct {
				Start, End, Left int
				PixelStart       int `json:"pixel_start"`
				PixelEnd         int `json:"pixel_end"`
				Anchors, Slots   []int
			}
		}
		Epilogue []struct {
			Shape []int
			Tiles int
			Seams []int
			Plan  []struct {
				F, H, W []int
				Weight  []float32 // the small canvases only
				Sum     float64
				Sumsq   float64
			}
		}
	}
}

func loadLTX25DFRMeta(t *testing.T) ltx25DFRMeta {
	t.Helper()
	raw, err := os.ReadFile("testdata/ltx25-dfr.json")
	if err != nil {
		t.Skip("testdata/ltx25-dfr.json: run scripts/verify/ref_ltx25_dfr.py")
	}
	var m ltx25DFRMeta
	if err := json.Unmarshal(raw, &m); err != nil {
		t.Fatal(err)
	}
	return m
}

// The DFR canvas layout (resolve_canvas, temporal_tile_plan,
// epilogue_tiles with their blend windows) against diffusers' dfr_layout.
func TestLTX25DFRLayoutMatchesDiffusers(t *testing.T) {
	m := loadLTX25DFRMeta(t)
	ly := m.Layout
	for _, c := range ly.Canvas {
		n, s, pos, err := LTX2DFRCanvas(c.Frames, c.Ratio)
		if err != nil || n != c.Canvas || s != c.Segment || !slices.Equal(pos, c.Positions) {
			t.Errorf("canvas(%d, %d) = %d, %d, %v, %v; want %d, %d, %v", c.Frames, c.Ratio, n, s, pos, err, c.Canvas, c.Segment, c.Positions)
		}
	}
	for _, c := range ly.Temporal {
		got, err := LTX2DFRTemporalTiles(c.Seams, c.Frames, c.Tiles, c.Ratio)
		if err != nil || len(got) != len(c.Plan) {
			t.Errorf("temporal %v: %d tiles (%v), want %d", c.Seams, len(got), err, len(c.Plan))
			continue
		}
		for i, w := range c.Plan {
			g := got[i]
			if g.Start != w.Start || g.End != w.End || g.LeftRamp != w.Left || g.PixelStart != w.PixelStart ||
				g.PixelEnd != w.PixelEnd || !slices.Equal(g.Anchors, w.Anchors) || !slices.Equal(g.Slots, w.Slots) {
				t.Errorf("temporal %v / %d tiles, tile %d: %+v, want %+v", c.Seams, c.Tiles, i, g, w)
			}
		}
	}
	for _, c := range ly.Epilogue {
		got, err := LTX2DFREpilogueTiles(c.Shape[0], c.Shape[1], c.Shape[2], c.Tiles, c.Seams)
		if err != nil || len(got) != len(c.Plan) {
			t.Errorf("epilogue %v: %d tiles (%v), want %d", c.Shape, len(got), err, len(c.Plan))
			continue
		}
		for i, w := range c.Plan {
			g := got[i]
			if g.F0 != w.F[0] || g.F1 != w.F[1] || g.H0 != w.H[0] || g.H1 != w.H[1] || g.W0 != w.W[0] || g.W1 != w.W[1] {
				t.Errorf("epilogue %v tile %d: %+v, want %v %v %v", c.Shape, i, g, w.F, w.H, w.W)
				continue
			}
			if w.Weight != nil && len(w.Weight) != len(g.Weight) {
				t.Errorf("epilogue %v tile %d: %d weights, want %d", c.Shape, i, len(g.Weight), len(w.Weight))
				continue
			}
			md := 0.0
			for j, v := range w.Weight {
				md = max(md, math.Abs(float64(g.Weight[j]-v)))
			}
			var sum, sq float64
			for _, v := range g.Weight {
				sum, sq = sum+float64(v), sq+float64(v)*float64(v)
			}
			if md > 1e-6 || math.Abs(sum-w.Sum) > 1e-5*max(w.Sum, 1) || math.Abs(sq-w.Sumsq) > 1e-5*max(w.Sumsq, 1) {
				t.Errorf("epilogue %v tile %d: weights differ by %.3g, sum %g (want %g), sum of squares %g (want %g)",
					c.Shape, i, md, sum, w.Sum, sq, w.Sumsq)
			}
		}
	}
	t.Logf("%d canvases, %d temporal plans, %d epilogue tilings", len(ly.Canvas), len(ly.Temporal), len(ly.Epilogue))
}

// The tiny LTX-2.5 DFR recipe (scripts/verify/ref_ltx25_dfr.py) against
// diffusers' LTX2DFRPipeline / LTX2DFRTemporalRefinePipeline with the
// draws they made: stage 1 (an image at latent frame 0, a video appended,
// slots on the padded canvas), stage 2 from diffusers' upsampled latents
// and slots with the stage-1 latents as the reference, a temporal refine
// round (two tiles, ancestral Euler), the epilogue's keyframes rebuilt
// through RGB, and the tiled epilogue with pinned keyframes and frozen
// audio. Each stage starts from diffusers' inputs.
func TestLTX25DFRTinyMatchesDiffusers(t *testing.T) {
	testfix.Need(t)
	m := loadLTX25DFRMeta(t)
	refs, _, err := safetensors.LoadFiles([]string{"testdata/ltx25-dfr.safetensors"}, device.CPU())
	if err != nil {
		t.Skip("testdata/ltx25-dfr.safetensors: run scripts/verify/ref_ltx25_dfr.py")
	}
	get := func(name string) []float32 {
		t.Helper()
		x := refs[name]
		if x == nil {
			t.Fatalf("reference has no %s", name)
		}
		return refF32(t, x)
	}
	var conds []LTX2Keyframe
	for k, c := range m.Conditions {
		var frames []image.Image
		for f := range c.Frames {
			img := image.NewRGBA(image.Rect(0, 0, m.SrcW, m.SrcH))
			for y := range m.SrcH {
				for x := range m.SrcW {
					for ch := range 3 {
						v := x*(7+ch) + y*(13-2*ch) + f*(11+5*ch) + ((x*y+3*k)%7)*9 + 40*k
						img.Pix[(y*m.SrcW+x)*4+ch] = uint8(v % 256)
					}
					img.Pix[(y*m.SrcW+x)*4+3] = 255
				}
			}
			frames = append(frames, img)
		}
		kf := LTX2Keyframe{Index: c.Index, Strength: c.Strength}
		if c.Frames == 1 {
			kf.Image = frames[0]
		} else {
			kf.Video = frames
		}
		conds = append(conds, kf)
	}
	dir := ltx25Pipe(t)
	if err := os.RemoveAll(filepath.Join(dir, "transformer")); err != nil {
		t.Fatal(err)
	}
	if err := os.CopyFS(filepath.Join(dir, "transformer"), os.DirFS("testdata/ltx25-dfr-transformer")); err != nil {
		t.Fatal(err)
	}
	lo := LTX2LoadOptions{Upsampler: testfix.Path("testdata/ltx2-tiny-pipe/latent_upsampler"),
		TemporalUpsampler: testfix.Path("testdata/ltx2-upsample-tiny/temporal_upsampler")}
	for _, dev := range ltx2Devices(t) {
		t.Run(dev.String(), func(t *testing.T) {
			p, err := LoadLTX2(dir, dev, lo)
			if err != nil {
				t.Fatal(err)
			}
			ref := func(name string) *tensor.Tensor {
				t.Helper()
				x, err := tensor.New(get(name), refs[name].Shape().Dims(), device.CPU())
				if err != nil {
					t.Fatal(err)
				}
				return x
			}
			check := func(name string, got *tensor.Tensor, want string, tol float64) {
				t.Helper()
				w := get(want)
				if got == nil || got.Shape().NumElements() != len(w) {
					t.Fatalf("%s: %v, want %v", name, got, refs[want].Shape())
				}
				if md := ltx2MaxDiff(t, got, w); md > tol {
					t.Errorf("%s differ by %.3g", name, md)
				} else {
					t.Logf("%s: max diff %.3g", name, md)
				}
			}
			r1, err := p.GenerateDFR(LTX2DFROptions{PromptIDs: m.IDs, MaxSequenceLength: m.L, Width: m.Width / 2,
				Height: m.Height / 2, Frames: m.Frames, FPS: m.FPS, Conditions: conds, Sigmas: m.S1Sigmas,
				Noise: get("s1_noise"), AudioNoise: get("s1_anoise")})
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(r1.SlotPositions, m.S1Positions) || r1.Frames != m.Canvas {
				t.Errorf("stage 1: slots at %v on %d frames, want %v on %d", r1.SlotPositions, r1.Frames, m.S1Positions, m.Canvas)
			}
			check("stage 1 latents", r1.Latents, "s1_latents", 1e-4)
			check("stage 1 slots", r1.Slots, "s1_keyframes", 1e-4)
			check("stage 1 audio", r1.AudioLatents, "s1_audio", 1e-4)

			r2, err := p.GenerateDFR(LTX2DFROptions{PromptIDs: m.IDs, MaxSequenceLength: m.L, Width: m.Width,
				Height: m.Height, Frames: m.Frames, FPS: m.FPS, Conditions: conds, Sigmas: m.S2Sigmas,
				Latents: ref("upv"), AudioLatents: ref("s1_audio"), SlotLatents: ref("upk"),
				SlotPositions: m.S1Positions, Reference: ref("s1_latents"),
				Noise: get("s2_noise"), AudioNoise: get("s2_anoise")})
			if err != nil {
				t.Fatal(err)
			}
			check("stage 2 latents", r2.Latents, "s2_latents", 1e-4)
			check("stage 2 slots", r2.Slots, "s2_keyframes", 1e-4)
			check("stage 2 audio", r2.AudioLatents, "s2_audio", 1e-4)

			tu, err := p.UpsampleTemporal(ref("s2_latents"), LTX2UpsampleOptions{})
			if err != nil {
				t.Fatal(err)
			}
			check("temporal upsampler", tu, "r_temporal_up", 1e-4)
			r3, err := p.RefineDFRRound(LTX2DFRRoundOptions{PromptIDs: m.IDs, MaxSequenceLength: m.L,
				Latents: ref("s2_latents"), Slots: ref("s2_keyframes"), SlotPositions: m.S2Positions,
				AudioLatents: ref("s1_audio"), Conditions: conds, ConditionFrames: m.Frames, FPS: m.FPS,
				SourceSeconds: float64(m.Canvas) / m.FPS,
				TileNoise: func(k, n int) []float32 {
					v := get(fmt.Sprintf("r_tile%d_noise", k))
					if len(v) != n {
						t.Fatalf("tile %d: %d noise values, Light wants %d", k, len(v), n)
					}
					return v
				},
				StepNoise: func(k, i, n int) []float32 { return get(fmt.Sprintf("r_tile%d_step%d_noise", k, i)) }})
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(r3.SlotPositions, m.RPositions) {
				t.Errorf("round: keyframes at %v, want %v", r3.SlotPositions, m.RPositions)
			}
			check("round latents", r3.Latents, "r_latents", 1e-4)
			check("round keyframes", r3.Slots, "r_keyframes", 1e-4)

			kf, err := p.RebuildDFRKeyframes(ref("r_keyframes"))
			if err != nil {
				t.Fatal(err)
			}
			// Through 8-bit RGB: a pixel on a rounding boundary may land one
			// level (2/255) off diffusers', which moves the re-encoded
			// latents by a few 1e-3.
			check("rebuilt keyframes", kf, "ep_keyframes", 1e-2)
			F := (m.Refined-1)/p.VAE.TemporalScale() + 1
			ss := p.VAE.SpatialScale()
			tiles, err := LTX2DFREpilogueTiles(F, 2*m.Height/ss, 2*m.Width/ss, 2, m.EpSeams)
			if err != nil {
				t.Fatal(err)
			}
			r4, err := p.GenerateDFR(LTX2DFROptions{PromptIDs: m.IDs, MaxSequenceLength: m.L, Width: 2 * m.Width,
				Height: 2 * m.Height, Frames: m.Refined, FPS: 2 * m.FPS, Conditions: conds, Sigmas: m.SESigmas,
				Latents: ref("ep_upv"), AudioLatents: ref("s1_audio"), NoSlots: true, Guidance: ref("ep_keyframes"),
				GuidancePositions: m.RPositions, Reference: ref("r_latents"), FreezeAudio: true, Tiles: tiles,
				Noise: get("ep_noise"), AudioNoise: get("ep_anoise")})
			if err != nil {
				t.Fatal(err)
			}
			check("epilogue latents", r4.Latents, "ep_latents", 1e-4)
			check("epilogue audio", r4.AudioLatents, "ep_audio", 1e-4)
		})
	}
}
