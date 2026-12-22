package diffusion

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/cudart"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// The MiniMax-H3 transformer at its real width and sequence length with a
// few random blocks, against diffusers BF16 (scripts/verify/
// ref_minimax_h3_trunc.py writes <dir>): velocities (relative L2, also
// against diffusers in F32 when the reference has it) and seconds per
// forward. Runs on CUDA when LIGHT_MINIMAX_H3_TRUNC names <dir>;
// LIGHT_PROFILE_GPU=1 prints the per-kernel GPU times of one forward;
// LIGHT_MINIMAX_H3_TRUNC_OPTS (fp8, stream, adaln) sets the load options.
func TestMiniMaxH3TruncatedMatchesDiffusers(t *testing.T) {
	dir := os.Getenv("LIGHT_MINIMAX_H3_TRUNC")
	if dir == "" {
		t.Skip("LIGHT_MINIMAX_H3_TRUNC not set")
	}
	dev, err := device.CUDA(0)
	if err != nil {
		t.Skip("no CUDA device")
	}
	var m *models.MiniMaxH3Transformer
	if err := nn.WithWeightStorage16Mixed(dtype.BF16, func() error {
		var err error
		v := os.Getenv("LIGHT_MINIMAX_H3_TRUNC_OPTS")
		m, err = models.LoadMiniMaxH3TransformerOpts(filepath.Join(dir, "transformer"), dev, models.MiniMaxH3TransformerLoadOptions{
			KeepFP8: strings.Contains(v, "fp8"), Stream: strings.Contains(v, "stream"), HostAdaLN: strings.Contains(v, "adaln")})
		return err
	}); err != nil {
		t.Fatal(err)
	}
	refs, _ := filepath.Glob(filepath.Join(dir, "ref-*.json"))
	for _, rp := range refs {
		t.Run(strings.TrimSuffix(filepath.Base(rp), ".json"), func(t *testing.T) {
			var meta struct {
				Height, Width, Frames, Nlat, Naud, Nt, S, Layers int
				Secs                                             []float64
			}
			raw, err := os.ReadFile(rp)
			if err != nil {
				t.Fatal(err)
			}
			if err := json.Unmarshal(raw, &meta); err != nil {
				t.Fatal(err)
			}
			ref, _, err := safetensors.LoadFiles([]string{strings.TrimSuffix(rp, ".json") + ".safetensors"}, device.CPU())
			if err != nil {
				t.Fatal(err)
			}
			in := func(name string) *tensor.Tensor {
				x, err := ref[name].To(dev)
				if err != nil {
					t.Fatal(err)
				}
				return x
			}
			xv, xa, xt := in("xv"), in("xa"), in("xt")
			tags := make([]int, meta.Nt)
			for i := range tags {
				tags[i] = models.MiniMaxH3TagText
			}
			l, ncond, err := MiniMaxH3PackLayout(tags, meta.Nlat, meta.Height/16, meta.Width/16, meta.Naud, 2, 2, nil)
			if err != nil {
				t.Fatal(err)
			}
			if l.S() != meta.S {
				t.Fatalf("sequence of %d rows, want %d", l.S(), meta.S)
			}
			MiniMaxH3RowTimesteps(l, ncond, 0.3, 0.55, 0.999)
			if m.HostAdaLN() {
				if err := m.PrecomputeAdaLN([][]float32{l.Timesteps}); err != nil {
					t.Fatal(err)
				}
			}
			var ov, oa *tensor.Tensor
			var secs []float64
			for i := range 6 {
				stop := func() {}
				if i == 5 {
					stop = stepProfile(gpuProfileStep, dev)
				}
				_ = cudart.DeviceSynchronize()
				c0, t0 := readHostCounts(), time.Now()
				if ov, oa, err = m.Forward(xv, xa, xt, l); err != nil {
					t.Fatal(err)
				}
				_ = cudart.DeviceSynchronize()
				d := time.Since(t0).Seconds()
				stop()
				if i > 0 && i < 5 {
					secs = append(secs, d)
				}
				if i == 4 {
					h := readHostCounts()
					c, p, q := h.cu.Sub(c0.cu), h.pool, c0.pool
					t.Logf("one forward: %d launches, %d GEMMs, %d mallocs; %d GCs, %d forced (%v), %d out-of-memory retries, %d evictions (%v)",
						c.Launches, c.Gemms, c.Mallocs, h.gcs-c0.gcs, p.ForcedGCs-q.ForcedGCs, p.GCTime-q.GCTime,
						p.OOMRetries-q.OOMRetries, p.Evictions-q.Evictions, p.EvictTime-q.EvictTime)
				}
			}
			mean := func(v []float64) (s float64) {
				for _, x := range v {
					s += x / float64(len(v))
				}
				return
			}
			a, b := mean(secs), mean(meta.Secs)
			t.Logf("S %d, %d blocks: Light %.4f s / forward %.3f, diffusers %.4f s (x%.2f)", meta.S, meta.Layers, a, secs, b, a/b)
			rel := func(x, y []float32) float64 {
				var d, n float64
				for i := range y {
					e := float64(x[i]) - float64(y[i])
					d += e * e
					n += float64(y[i]) * float64(y[i])
				}
				return math.Sqrt(d / n)
			}
			for _, c := range []struct {
				name string
				got  *tensor.Tensor
				ref  string
			}{{"video", ov, "v"}, {"audio", oa, "a"}} {
				g, w := minimaxF32(t, c.got), minimaxF32(t, ref["o"+c.ref])
				r := rel(g, w)
				t.Logf("%s velocity: relative L2 vs diffusers BF16 %.4g", c.name, r)
				if f, ok := ref["f32_"+c.ref]; ok {
					y := minimaxF32(t, f)
					t.Logf("%s velocity vs diffusers F32: Light %.4g, diffusers BF16 %.4g", c.name, rel(g, y), rel(w, y))
				}
				if r > 0.03 {
					t.Errorf("%s velocity: %.4g", c.name, r)
				}
			}
		})
	}
}
