package diffusion

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// bitdanceDir is scripts/verify/ref_bitdance_tiny.py's output: a tiny
// release folder and the release's own outputs on it (F32, CPU).
const bitdanceDir = "testdata/bitdance-tiny"

type bitdanceRun struct {
	Prompt   string  `json:"prompt"`
	Guidance float64 `json:"guidance"`
	Steps    int     `json:"steps"`
	Seed     uint64  `json:"seed"`
}

type bitdanceRef struct {
	Height int                    `json:"height"`
	Width  int                    `json:"width"`
	Runs   map[string]bitdanceRun `json:"runs"`
	t      map[string]*tensor.Tensor
}

func loadBitDanceRef(t *testing.T) *bitdanceRef {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join(bitdanceDir, "ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	r := &bitdanceRef{}
	if err := json.Unmarshal(raw, r); err != nil {
		t.Fatal(err)
	}
	if r.t, _, err = safetensors.LoadFiles([]string{filepath.Join(bitdanceDir, "ref.safetensors")}, device.CPU()); err != nil {
		t.Fatal(err)
	}
	return r
}

func (r *bitdanceRef) f32(t *testing.T, name string) []float32 {
	t.Helper()
	x := r.t[name]
	if x == nil {
		t.Fatalf("no reference %q", name)
	}
	return tensor.MustSlice[float32](x)
}

func bitdanceClose(t *testing.T, what string, got, want []float32, tol float64) {
	t.Helper()
	if len(got) < len(want) {
		t.Fatalf("%s: %d values, want %d", what, len(got), len(want))
	}
	worst, scale := maxDiff(got[:len(want)], want)
	t.Logf("%s: max |diff| %.3g (scale %.3g)", what, worst, scale)
	if worst > tol*max(1, scale) {
		t.Errorf("%s: max |diff| %.3g > %.3g", what, worst, tol*max(1, scale))
	}
}

// TestBitDanceDecoderTiny decodes a random bit map with the binary
// autoencoder's decoder (AdaptiveGroupNorm, depth-to-space upsampling).
func TestBitDanceDecoderTiny(t *testing.T) {
	r := loadBitDanceRef(t)
	d, err := models.LoadBitDanceDecoder(bitdanceDir, device.CPU(), dtype.F32)
	if err != nil {
		t.Fatal(err)
	}
	img, err := d.Decode(r.t["ae.z"])
	if err != nil {
		t.Fatal(err)
	}
	bitdanceClose(t, "decoder", tensor.MustSlice[float32](img), r.f32(t, "ae.image"), 1e-5)
}

// TestBitDanceHeadTiny runs the diffusion head's network once and its
// Euler-Maruyama sampler with guidance from torch's CPU seed 7.
func TestBitDanceHeadTiny(t *testing.T) {
	r := loadBitDanceRef(t)
	h, err := models.LoadBitDanceHead(bitdanceDir, device.CPU(), dtype.F32)
	if err != nil {
		t.Fatal(err)
	}
	out, err := h.Forward(r.t["head.x"], r.f32(t, "head.t"), r.t["head.c"])
	if err != nil {
		t.Fatal(err)
	}
	bitdanceClose(t, "head forward", tensor.MustSlice[float32](out), r.f32(t, "head.out"), 1e-5)
	x, err := h.Sample(r.t["head.c"], 4, 3, models.BitDanceNoise(7))
	if err != nil {
		t.Fatal(err)
	}
	bitdanceClose(t, "head sample", x, r.f32(t, "head.sample")[:len(x)], 1e-5) // the release returns it once per guidance half
}

// TestBitDancePipelineTiny runs gen_image end to end with and without
// guidance: the prompt's tokens, every step's head condition (decoder state
// plus 2-D position) and sampled vectors, the bits and the image, all from
// the same seeded torch CPU draws as the reference.
func TestBitDancePipelineTiny(t *testing.T) {
	r := loadBitDanceRef(t)
	p, err := LoadBitDance(bitdanceDir, device.CPU(), dtype.F32)
	if err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"cfg", "nocfg"} {
		t.Run(name, func(t *testing.T) {
			run := r.Runs[name]
			ids := tensor.MustSlice[int64](r.t[name+".ids"])
			var got []int64
			for _, id := range p.Tok.Encode("<|im_start|>user\n" + run.Prompt + "<|im_end|>\n<|im_start|>assistant\n") {
				got = append(got, int64(id))
			}
			if !slices.Equal(got, ids) {
				t.Fatalf("prompt tokens %v, want %v", got, ids)
			}
			o := BitDanceOptions{Prompt: run.Prompt, Width: r.Width, Height: r.Height, Steps: run.Steps, Guidance: run.Guidance, Seed: run.Seed}
			steps := 0
			o.OnHead = func(i int, cond, pred []float32) {
				steps++
				bitdanceClose(t, fmt.Sprintf("step %d condition", i), cond, r.f32(t, fmt.Sprintf("%s.cond%d", name, i)), 1e-5)
				bitdanceClose(t, fmt.Sprintf("step %d head", i), pred, r.f32(t, fmt.Sprintf("%s.pred%d", name, i))[:len(pred)], 1e-5)
			}
			res, err := p.GenerateBits(o)
			if err != nil {
				t.Fatal(err)
			}
			if steps != 6 {
				t.Errorf("%d steps, want 6", steps)
			}
			want := r.f32(t, name+".tokens")
			diff := 0
			for i := range want {
				if res.Bits[i] != want[i] {
					diff++
				}
			}
			if diff > 0 {
				t.Errorf("%d of %d bits differ", diff, len(want))
			}
			bitdanceClose(t, "image", tensor.MustSlice[float32](res.Pixels), r.f32(t, name+".image"), 1e-5)
		})
	}
}

// TestBitDanceHeadBF16Tiny runs the head with 16-bit weight storage (as on
// GPUs) and F32 activations: the fixture's weights are BF16, so the result
// is the F32 run's. Its biases are added to F32 matmul outputs (they were
// kept at BF16 and the first add failed).
func TestBitDanceHeadBF16Tiny(t *testing.T) {
	r := loadBitDanceRef(t)
	h, err := models.LoadBitDanceHead(bitdanceDir, device.CPU(), dtype.BF16)
	if err != nil {
		t.Fatal(err)
	}
	out, err := h.Forward(r.t["head.x"], r.f32(t, "head.t"), r.t["head.c"])
	if err != nil {
		t.Fatal(err)
	}
	bitdanceClose(t, "head forward (BF16 weights)", tensor.MustSlice[float32](out), r.f32(t, "head.out"), 1e-5)
	x, err := h.Sample(r.t["head.c"], 4, 3, models.BitDanceNoise(7))
	if err != nil {
		t.Fatal(err)
	}
	bitdanceClose(t, "head sample (BF16 weights)", x, r.f32(t, "head.sample")[:len(x)], 1e-5)
}
