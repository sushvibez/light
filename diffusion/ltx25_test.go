package diffusion

import (
	"encoding/json"
	"github.com/sushvibez/light/internal/testfix"
	"github.com/sushvibez/light/internal/testtmp"
	"io"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/tensor"
)

type ltx25Ref struct {
	IDs, Neg      []int64
	L, Steps      int
	Height, Width int
	FPS           float64
	MotionSpeed   float64 `json:"motion_speed"`
	MinSeconds    float64 `json:"min_seconds"`
	MaxSeconds    float64 `json:"max_seconds"`
	Frames        int
	AudioFrames   int       `json:"audio_frames"`
	Seconds       float64   `json:"seconds"`
	Noise         []float32 `json:"noise"`
	AudioNoise    []float32 `json:"audio_noise"`
	Hidden        ltx2Arr   `json:"hidden"`
	ConnVideo     ltx2Arr   `json:"conn_video"`
	ConnAudio     ltx2Arr   `json:"conn_audio"`
	Latents       ltx2Arr   `json:"latents"`
	AudioLatents  ltx2Arr   `json:"audio_latents"`
}

func loadLTX25Ref(t *testing.T) ltx25Ref {
	t.Helper()
	raw, err := os.ReadFile("testdata/ltx25-tiny.json")
	if err != nil {
		t.Fatal(err)
	}
	var ref ltx25Ref
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	return ref
}

// ltx25Pipe assembles the tiny LTX-2.5 pipeline folder: ltx25-tiny-pipe's
// own components (model_index.json, the Gemma 4 Unified text encoder, the
// duration head, the diffusion decoder), ltx2.5-tiny-transformer and
// ltx2.3-tiny-pipe's connectors, VAEs, vocoder and scheduler, which LTX-2.5
// shares with LTX-2.3 (scripts/verify/ref_ltx25.py builds it the same way).
func ltx25Pipe(t *testing.T) string {
	t.Helper()
	dir := testtmp.Dir(t)
	copyDir := func(src, dst string) {
		src = testfix.Real(src)
		err := filepath.Walk(src, func(p string, info os.FileInfo, err error) error {
			if err != nil {
				return err
			}
			rel, _ := filepath.Rel(src, p)
			out := filepath.Join(dst, rel)
			if info.IsDir() {
				return os.MkdirAll(out, 0o755)
			}
			in, err := os.Open(p)
			if err != nil {
				return err
			}
			defer in.Close()
			o, err := os.Create(out)
			if err != nil {
				return err
			}
			if _, err := io.Copy(o, in); err != nil {
				o.Close()
				return err
			}
			return o.Close()
		})
		if err != nil {
			t.Fatal(err)
		}
	}
	copyDir(testfix.Path("testdata/ltx25-tiny-pipe"), dir)
	copyDir("testdata/ltx2.5-tiny-transformer", filepath.Join(dir, "transformer"))
	for _, c := range []string{"connectors", "vae", "audio_vae", "vocoder", "scheduler"} {
		copyDir(filepath.Join(testfix.Path("testdata/ltx2.3-tiny-pipe"), c), filepath.Join(dir, c))
	}
	return dir
}

// The tiny LTX-2.5 text path (scripts/verify/ref_ltx25.py) against
// transformers / diffusers: the Gemma 4 Unified encoder's hidden states
// (embeddings, each layer after its layer scalar, the final norm; a
// sliding layer with its window and a full-attention layer whose keys are
// its values) and the connectors' outputs, on the CPU and WebGPU.
func TestLTX25TextEncoderTinyMatchesTransformers(t *testing.T) {
	testfix.Need(t)
	ref := loadLTX25Ref(t)
	dir := ltx25Pipe(t)
	for _, dev := range ltx2Devices(t) {
		t.Run(dev.String(), func(t *testing.T) {
			p, err := LoadLTX2(dir, dev, LTX2LoadOptions{})
			if err != nil {
				t.Fatal(err)
			}
			if _, ok := p.TextEncoder.(*models.Gemma4); !ok {
				t.Fatalf("text encoder %T, want *models.Gemma4", p.TextEncoder)
			}
			x, _ := tensor.New(ref.IDs, []int{1, len(ref.IDs)}, dev)
			hs, err := p.TextEncoder.HiddenStates(x)
			if err != nil {
				t.Fatal(err)
			}
			K, n, D := ref.Hidden.Shape[0], ref.Hidden.Shape[1], ref.Hidden.Shape[2]
			if len(hs) != K {
				t.Fatalf("%d hidden states, want %d", len(hs), K)
			}
			for k, h := range hs {
				want := ref.Hidden.Data[k*n*D : (k+1)*n*D]
				if md := ltx2MaxDiff(t, h, want); md > 1e-5 {
					t.Errorf("hidden state %d differs by %.3g", k, md)
				} else {
					t.Logf("hidden state %d: max diff %.3g", k, md)
				}
			}
			cv, ca, err := p.EncodeIDs(ref.IDs, ref.L)
			if err != nil {
				t.Fatal(err)
			}
			for _, c := range []struct {
				name string
				got  *tensor.Tensor
				want ltx2Arr
			}{{"connector video", cv, ref.ConnVideo}, {"connector audio", ca, ref.ConnAudio}} {
				if md := ltx2MaxDiff(t, c.got, c.want.Data); md > 1e-5 {
					t.Errorf("%s differs by %.3g", c.name, md)
				} else {
					t.Logf("%s: max diff %.3g", c.name, md)
				}
			}
		})
	}
}

// The tiny duration head (scripts/verify/ref_ltx25.py: two pooling
// queries, two heads) against diffusers' LTX2DurationHead on the prompt's
// connector outputs, the pipeline's auto-duration pick (Frames 0) on the
// CPU and WebGPU, and predict_num_frames' snapping (Python rounding, the
// grid, the bounds) on cases diffusers computed.
func TestLTX25DurationHeadTinyMatchesDiffusers(t *testing.T) {
	testfix.Need(t)
	for _, c := range []struct {
		s, fps float64
		ratio  int
		lo, hi float64
		want   int
	}{
		{5.0, 24.0, 8, 1.0, 20.0, 113},
		{0.3, 24.0, 8, 1.0, 20.0, 25},
		{30, 24.0, 8, 1.0, 20.0, 473},
		{1.01, 24.0, 8, 1.0, 1.02, 25},
		{2.5, 25.0, 8, 1.0, 20.0, 57},
		{0.5, 24.0, 4, 0.2, 2.0, 9},
		{1.0, 24.0, 8, 1.0, 1.3, 25},
		{7.77, 30.0, 8, 2.0, 10.0, 233},
	} {
		if got := models.LTX2DurationFrames(c.s, c.fps, c.ratio, c.lo, c.hi); got != c.want {
			t.Errorf("LTX2DurationFrames(%v s, %v fps, %d, [%v, %v]) = %d, want %d", c.s, c.fps, c.ratio, c.lo, c.hi, got, c.want)
		}
	}
	ref := loadLTX25Ref(t)
	dir := ltx25Pipe(t)
	for _, dev := range ltx2Devices(t) {
		t.Run(dev.String(), func(t *testing.T) {
			p, err := LoadLTX2(dir, dev, LTX2LoadOptions{})
			if err != nil {
				t.Fatal(err)
			}
			if p.DurationHead == nil {
				t.Fatal("no duration head loaded")
			}
			cv, ca, err := p.EncodeIDs(ref.IDs, ref.L)
			if err != nil {
				t.Fatal(err)
			}
			s, err := p.DurationHead.Seconds(cv, ca)
			if err != nil {
				t.Fatal(err)
			}
			if rel := math.Abs(s-ref.Seconds) / ref.Seconds; rel > 1e-4 {
				t.Errorf("predicted %.7f s, diffusers %.7f s", s, ref.Seconds)
			} else {
				t.Logf("predicted %.7f s (diffusers %.7f s)", s, ref.Seconds)
			}
			if f := models.LTX2DurationFrames(s, ref.FPS, p.VAE.TemporalScale(), ref.MinSeconds, ref.MaxSeconds); f != ref.Frames {
				t.Errorf("%d frames, want %d", f, ref.Frames)
			}
			res, err := p.Generate(LTX2Options{PromptIDs: ref.IDs, Width: ref.Width, Height: ref.Height, FPS: ref.FPS,
				MinSeconds: ref.MinSeconds, MaxSeconds: ref.MaxSeconds, Steps: 1, MaxSequenceLength: ref.L,
				Guidance: 1, SkipVideoDecode: true})
			if err != nil {
				t.Fatal(err)
			}
			if res.Frames != ref.Frames || res.Latents.Dim(2) != (ref.Frames-1)/4+1 {
				t.Errorf("auto duration: %d frames, latents %v; want %d frames", res.Frames, res.Latents.Shape(), ref.Frames)
			}
		})
	}
}

// The tiny LTX-2.5 pipeline (ref_ltx25.py) against diffusers' LTX2Pipeline
// with recorded noise: the duration head picks the length (num_frames
// None), motion_speed 0.5 conditions the DiT's positions on 48 fps while
// the audio stays at 24, two steps with CFG, STG, modality guidance and
// rescaling; the denoised latents on the CPU and WebGPU.
func TestLTX25PipelineTinyMatchesDiffusers(t *testing.T) {
	testfix.Need(t)
	ref := loadLTX25Ref(t)
	dir := ltx25Pipe(t)
	for _, dev := range ltx2Devices(t) {
		t.Run(dev.String(), func(t *testing.T) {
			p, err := LoadLTX2(dir, dev, LTX2LoadOptions{})
			if err != nil {
				t.Fatal(err)
			}
			F, h, w := (ref.Frames-1)/4+1, ref.Height/8, ref.Width/8
			lat, err := tensor.New(ref.Noise, []int{1, 8, F, h, w}, dev)
			if err != nil {
				t.Fatal(err)
			}
			alat, err := tensor.New(ref.AudioNoise, []int{1, 4, ref.AudioFrames, 4}, dev)
			if err != nil {
				t.Fatal(err)
			}
			res, err := p.Generate(LTX2Options{PromptIDs: ref.IDs, NegativeIDs: ref.Neg, Width: ref.Width,
				Height: ref.Height, FPS: ref.FPS, MotionSpeed: ref.MotionSpeed, MinSeconds: ref.MinSeconds,
				MaxSeconds: ref.MaxSeconds, Steps: ref.Steps, MaxSequenceLength: ref.L,
				Latents: lat, AudioLatents: alat, SkipVideoDecode: true,
				Guidance: 3, AudioGuidance: 7, STG: 1, AudioSTG: 1, STGBlocks: []int{1},
				Modality: 3, AudioModality: 3, Rescale: 0.7, AudioRescale: 0.7})
			if err != nil {
				t.Fatal(err)
			}
			if res.Frames != ref.Frames {
				t.Fatalf("%d frames, want %d", res.Frames, ref.Frames)
			}
			for _, c := range []struct {
				name string
				got  *tensor.Tensor
				want ltx2Arr
			}{{"latents", res.Latents, ref.Latents}, {"audio latents", res.AudioLatents, ref.AudioLatents}} {
				if c.got.Shape().NumElements() != len(c.want.Data) {
					t.Fatalf("%s: %v, want %v", c.name, c.got.Shape(), c.want.Shape)
				}
				if md := ltx2MaxDiff(t, c.got, c.want.Data); md > 1e-4 {
					t.Errorf("%s differ by %.3g", c.name, md)
				} else {
					t.Logf("%s: max diff %.3g", c.name, md)
				}
			}
		})
	}
}
