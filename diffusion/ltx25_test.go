package diffusion

import (
	"encoding/json"
	"io"
	"os"
	"path/filepath"
	"testing"

	"light/models"
	"light/tensor"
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
	dir := t.TempDir()
	copyDir := func(src, dst string) {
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
	copyDir("testdata/ltx25-tiny-pipe", dir)
	copyDir("testdata/ltx2.5-tiny-transformer", filepath.Join(dir, "transformer"))
	for _, c := range []string{"connectors", "vae", "audio_vae", "vocoder", "scheduler"} {
		copyDir(filepath.Join("testdata/ltx2.3-tiny-pipe", c), filepath.Join(dir, c))
	}
	return dir
}

// The tiny LTX-2.5 text path (scripts/verify/ref_ltx25.py) against
// transformers / diffusers: the Gemma 4 Unified encoder's hidden states
// (embeddings, each layer after its layer scalar, the final norm; a
// sliding layer with its window and a full-attention layer whose keys are
// its values) and the connectors' outputs, on the CPU and WebGPU.
func TestLTX25TextEncoderTinyMatchesTransformers(t *testing.T) {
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
