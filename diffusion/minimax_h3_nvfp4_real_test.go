package diffusion

import (
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/tensor"
)

// MiniMax-H3 transformer checkpoints against each other on one forward:
// LIGHT_H3_COMPARE lists name=folder pairs (comma separated; a pipeline or
// its transformer folder), the first the baseline (the BF16 release); each other's video and audio velocities are
// reported as relative L2 from it on the same seeded inputs (a 256x448,
// 17-frame clip with 64 text rows), for example the BF16 release against
// NVIDIA's ModelOpt NVFP4 release and Light's own NVFP4 conversion. CUDA.
func TestMiniMaxH3CheckpointsAgree(t *testing.T) {
	spec := os.Getenv("LIGHT_H3_COMPARE")
	if spec == "" {
		t.Skip("LIGHT_H3_COMPARE not set")
	}
	dev, err := device.CUDA(0)
	if err != nil {
		t.Skip("no CUDA device")
	}
	const H, W, frames, nt = 256, 448, 17, 64
	nlat, naud := (frames-1)/4+1, 17
	tags := make([]int, nt)
	for i := range tags {
		tags[i] = models.MiniMaxH3TagText
	}
	l, ncond, err := MiniMaxH3PackLayout(tags, nlat, H/16, W/16, naud, 2, 2, nil)
	if err != nil {
		t.Fatal(err)
	}
	MiniMaxH3RowTimesteps(l, ncond, 0.3, 0.55, 0.999)
	rng := rand.New(rand.NewPCG(7, 7))
	randn := func(n, c int) []float32 {
		v := make([]float32, n*c)
		for i := range v {
			v[i] = float32(rng.NormFloat64())
		}
		return v
	}
	xv, xa, xt := randn(len(l.VideoIdx), 96), randn(len(l.AudioIdx), 32), randn(len(l.TextIdx), 5120)
	up := func(v []float32, c int) *tensor.Tensor {
		x, err := tensor.New(append([]float32(nil), v...), []int{1, len(v) / c, c}, dev)
		if err != nil {
			t.Fatal(err)
		}
		return x
	}
	var base [2][]float32
	for i, pair := range strings.Split(spec, ",") {
		name, dir, ok := strings.Cut(pair, "=")
		if !ok {
			t.Fatalf("LIGHT_H3_COMPARE entry %q is not name=folder", pair)
		}
		var m *models.MiniMaxH3Transformer
		if err := nn.WithWeightStorage16Mixed(dtype.BF16, func() error {
			var err error
			if _, err := os.Stat(filepath.Join(dir, "config.json")); err != nil {
				dir = filepath.Join(dir, "transformer")
			}
			m, err = models.LoadMiniMaxH3TransformerOpts(dir, dev, models.MiniMaxH3TransformerLoadOptions{})
			return err
		}); err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		ov, oa, err := m.Forward(up(xv, 96), up(xa, 32), up(xt, 5120), l)
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		got := [2][]float32{minimaxF32(t, ov), minimaxF32(t, oa)}
		m = nil
		runtime.GC()
		if i == 0 {
			base = got
			t.Logf("%s: baseline (%d video, %d audio rows)", name, len(l.VideoIdx), len(l.AudioIdx))
			continue
		}
		for k, what := range []string{"video", "audio"} {
			var d, n float64
			for j, y := range base[k] {
				e := float64(got[k][j]) - float64(y)
				d, n = d+e*e, n+float64(y)*float64(y)
			}
			t.Logf("%s: %s velocity relative L2 from the baseline %.4f", name, what, math.Sqrt(d/n))
		}
	}
}
