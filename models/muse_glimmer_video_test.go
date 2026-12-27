package models

import (
	"encoding/json"
	"image"
	"os"
	"slices"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/npy"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// Fixtures from scripts/verify/ref_muse_glimmer_video.py.
const museVideoDir = "testdata/muse-glimmer-video/"

// Frame sampling matches MuseGlimmerVideoProcessor.sample_frames.
func TestMuseGlimmerSampleFramesMatchTransformers(t *testing.T) {
	var cases []struct {
		Total     int     `json:"total"`
		SrcFPS    float64 `json:"src_fps"`
		FPS       float64 `json:"fps"`
		NumFrames int     `json:"num_frames"`
		Indices   []int   `json:"indices"`
	}
	raw, err := os.ReadFile(museVideoDir + "sample.json")
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &cases); err != nil {
		t.Fatal(err)
	}
	for _, c := range cases {
		got := MuseGlimmerSampleFrames(c.Total, c.SrcFPS, c.FPS, c.NumFrames, 2)
		if !slices.Equal(got, c.Indices) {
			t.Errorf("%d frames at %g fps: %v\nwant %v", c.Total, c.SrcFPS, got, c.Indices)
		}
	}
}

// museVideoFrames reads the drawn clip (T, H, W, 3) as images.
func museVideoFrames(t *testing.T) []image.Image {
	t.Helper()
	a, err := npy.ReadFile(museVideoDir+"frames.npy", device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	T, H, W := a.Dim(0), a.Dim(1), a.Dim(2)
	px := tensor.MustSlice[uint8](a)
	var out []image.Image
	for f := range T {
		im := image.NewRGBA(image.Rect(0, 0, W, H))
		for i := range H * W {
			s := px[(f*H*W+i)*3:]
			im.Pix[4*i], im.Pix[4*i+1], im.Pix[4*i+2], im.Pix[4*i+3] = s[0], s[1], s[2], 255
		}
		out = append(out, im)
	}
	return out
}

// The video preprocessing (sampling, Lanczos resize, temporal patches,
// padding of an odd frame count) matches MuseGlimmerVideoProcessor.
func TestMuseGlimmerVideoPatchesMatchTransformers(t *testing.T) {
	var ref struct {
		Sampled struct {
			Indices []int
			Grid    [3]int
		}
		Unsampled struct{ Grid [3]int }
	}
	raw, err := os.ReadFile(museVideoDir + "video.json")
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	frames := museVideoFrames(t)
	cfg := MuseGlimmerVisionConfig{PatchSize: 2, PatchTemporal: 2, MergeSize: 2}
	idx := MuseGlimmerSampleFrames(len(frames), 6, 2, 600, 2)
	if !slices.Equal(idx, ref.Sampled.Indices) {
		t.Fatalf("indices %v, want %v", idx, ref.Sampled.Indices)
	}
	var picked []image.Image
	for _, i := range idx {
		picked = append(picked, frames[i])
	}
	for _, c := range []struct {
		name   string
		frames []image.Image
		grid   [3]int
		file   string
	}{{"sampled", picked, ref.Sampled.Grid, "pixels.npy"}, {"5 frames", frames[:5], ref.Unsampled.Grid, "pixels_pad.npy"}} {
		got, grid, err := MuseGlimmerVideoPatches(c.frames, cfg, 12)
		if err != nil {
			t.Fatal(err)
		}
		if grid != c.grid {
			t.Fatalf("%s: grid %v, want %v", c.name, grid, c.grid)
		}
		want, _ := aceReadF32(t, museVideoDir+c.file)
		rel, worst := aceRel(got, want)
		t.Logf("%s: grid %v, rel %.2e, max |diff| %.3g", c.name, grid, rel, worst)
		if worst > 2.5/127.5 {
			t.Errorf("%s: max |diff| %.3g (over two levels)", c.name, worst)
		}
	}
}

// The image path on a clip's patches followed by an image's, in one call,
// matches transformers' get_video_features on tiny random weights: frame
// groups take full attention each, windows per group, the position table
// repeated in time.
func TestMuseGlimmerVideoTowerTinyMatchesTransformers(t *testing.T) {
	var c struct {
		Config struct {
			MuseGlimmerVisionTop
			Text struct {
				HiddenSize int     `json:"hidden_size"`
				RMSNormEps float64 `json:"rms_norm_eps"`
			} `json:"text_config"`
		}
		Grid [][3]int
	}
	raw, err := os.ReadFile(museVideoDir + "case.json")
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &c); err != nil {
		t.Fatal(err)
	}
	if c.Grid[0][0] < 2 {
		t.Fatalf("the clip has %d temporal groups; the test wants several", c.Grid[0][0])
	}
	hf, _, err := safetensors.LoadFiles([]string{museVideoDir + "model.safetensors"}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	m, err := newMuseGlimmerVision(c.Config.MuseGlimmerVisionTop, c.Config.Text.HiddenSize, c.Config.Text.RMSNormEps, hf, "model.", device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	vid, _ := aceReadF32(t, museVideoDir+"pixels.npy")
	img, _ := aceReadF32(t, museVideoDir+"image_pixels.npy")
	pixels := append(vid, img...)
	want, shape := aceReadF32(t, museVideoDir+"features.npy")
	px, err := tensor.New(pixels, []int{len(pixels) / m.Cfg.PatchDim(), m.Cfg.PatchDim()}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	out, err := m.Forward(px, c.Grid)
	if err != nil {
		t.Fatal(err)
	}
	if d := out.Shape().Dims(); d[0] != shape[0] || d[1] != shape[1] {
		t.Fatalf("shape %v, want %v", d, shape)
	}
	rel, worst := aceRel(tensor.MustSlice[float32](out), want)
	t.Logf("grids %v: rel %.2e, max |diff| %.2e", c.Grid, rel, worst)
	if worst > 1e-4 {
		t.Errorf("max |diff| %.2e (limit 1e-4)", worst)
	}
}

// Timestamps take every temporal-th sampled frame, padded with the last.
func TestMuseGlimmerVideoTimestamps(t *testing.T) {
	got := MuseGlimmerVideoTimestamps([]int{0, 4, 9, 13, 18, 22}, 6, 2, 3)
	if want := []float64{0, 1.5, 3}; !slices.Equal(got, want) {
		t.Errorf("%v, want %v", got, want)
	}
	got = MuseGlimmerVideoTimestamps([]int{0, 1, 2, 3, 4}, 0, 2, 3)
	if want := []float64{0, 2.0 / 24, 4.0 / 24}; !slices.Equal(got, want) {
		t.Errorf("padded: %v, want %v", got, want)
	}
}
