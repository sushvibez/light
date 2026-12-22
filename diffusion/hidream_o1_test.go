package diffusion

import (
	"encoding/json"
	"fmt"
	"github.com/sushvibez/light/internal/testfix"
	"image"
	_ "image/png"
	"math"
	"os"
	"slices"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

type hidreamRefSample struct {
	InputIDs    []int64   `json:"input_ids"`
	PositionIDs [][]int64 `json:"position_ids"`
	TokenTypes  []int     `json:"token_types"`
	Grid        [][3]int  `json:"image_grid_thw"`
}

type hidreamRefCase struct {
	Prompt     string             `json:"prompt"`
	Steps      int                `json:"num_inference_steps"`
	Guidance   float64            `json:"guidance_scale"`
	Shift      float64            `json:"shift"`
	Timesteps  []int              `json:"timesteps_list"`
	Scheduler  string             `json:"scheduler_name"`
	NoiseScale float64            `json:"noise_scale"`
	NoiseClip  float64            `json:"noise_clip_std"`
	Refs       int                `json:"refs"`
	ModelTs    []float64          `json:"timesteps"`
	Samples    []hidreamRefSample `json:"samples"`
}

// TestHiDreamO1TinyMatchesReference runs a tiny HiDream-O1-Image (seeded
// Qwen3-VL, BF16-exact weights) against the repo's own pipeline (run in
// F32 by scripts/verify/ref_hidream_o1.py): the prompt ids and MRoPE
// positions, the first conditional x prediction and the final pixels for
// text to image and editing, each with the full model's UniPC sampler and
// the Dev model's Flash / flow-match Euler ones.
func TestHiDreamO1TinyMatchesReference(t *testing.T) {
	testfix.Need(t)
	var dir = testfix.Path("testdata/hidream-o1-tiny")
	raw, err := os.ReadFile(dir + "/ref.json")
	if err != nil {
		t.Fatal(err)
	}
	var cases map[string]hidreamRefCase
	if err := json.Unmarshal(raw, &cases); err != nil {
		t.Fatal(err)
	}
	f, err := os.Open(dir + "/ref.safetensors")
	if err != nil {
		t.Fatal(err)
	}
	ref, _, err := safetensors.Load(f, device.CPU())
	f.Close()
	if err != nil {
		t.Fatal(err)
	}
	g, err := os.Open(dir + "/ref.png")
	if err != nil {
		t.Fatal(err)
	}
	refImg, _, err := image.Decode(g)
	g.Close()
	if err != nil {
		t.Fatal(err)
	}
	vals := func(name string) []float32 {
		t.Helper()
		x, ok := ref[name]
		if !ok {
			t.Fatalf("no %s in the reference", name)
		}
		if x.DType() != dtype.F32 {
			if x, err = ops.Cast(x, dtype.F32); err != nil {
				t.Fatal(err)
			}
		}
		return tensor.MustSlice[float32](x)
	}
	for _, dev := range testDevices() {
		t.Run(dev.String(), func(t *testing.T) {
			p, err := LoadHiDreamO1(dir+"/model", "HiDream-ai/HiDream-O1-Image-Dev", dev, dtype.F32)
			if err != nil {
				t.Skipf("load (the tokenizer comes from the Hub): %v", err)
			}
			for _, name := range []string{"t2i", "t2i_dev", "edit", "edit_dev"} {
				c := cases[name]
				t.Run(name, func(t *testing.T) {
					// The prompt ids and positions of the conditional sample.
					s0 := c.Samples[0]
					var cond []int
					for _, gr := range s0.Grid {
						cond = append(cond, gr[0]*gr[1]*gr[2]/4)
					}
					ids, err := p.hidreamIDs(c.Prompt, cond)
					if err != nil {
						t.Fatal(err)
					}
					if !slices.Equal(ids, s0.InputIDs) {
						t.Fatalf("ids:\n got %v\nwant %v", ids, s0.InputIDs)
					}
					var grids [][3]int
					for _, gr := range s0.Grid {
						grids = append(grids, [3]int{gr[0], gr[1] / 2, gr[2] / 2})
					}
					grids = append(grids, [3]int{1, 2, 3})
					for range c.Refs {
						grids = append(grids, [3]int{1, 2, 3})
					}
					skip := make([]int, len(grids))
					for i := len(s0.Grid); i < len(skip); i++ {
						skip[i] = 1
					}
					pos, err := models.HiDreamO1Positions(ids, p.M.LM.Cfg.ImageTokenID, p.special("<|vision_start|>"), grids, skip)
					if err != nil {
						t.Fatal(err)
					}
					for a := range 3 {
						if !slices.Equal(pos[a], s0.PositionIDs[a]) {
							t.Fatalf("positions axis %d:\n got %v\nwant %v", a, pos[a], s0.PositionIDs[a])
						}
					}

					n, ok := ref[name+".noise"]
					if !ok {
						t.Fatalf("no %s.noise", name)
					}
					noise, err := hidreamPatchify(n, 1, 3, 2)
					if err != nil {
						t.Fatal(err)
					}
					o := HiDreamO1Options{Prompt: c.Prompt, Width: 96, Height: 64, Exact: true, Steps: c.Steps,
						Guidance: c.Guidance, Shift: c.Shift, Noise: noise}
					switch c.Scheduler {
					case "default":
						o.Sampler = "unipc"
					case "flash":
						o.Sampler, o.Timesteps = "flash", c.Timesteps
						o.NoiseScale, o.NoiseClip = c.NoiseScale, c.NoiseClip
						o.Draws = func(i int) (*tensor.Tensor, error) {
							d, ok := ref[fmt.Sprintf("%s.draw%d", name, i)]
							if !ok {
								return nil, fmt.Errorf("no draw %d", i)
							}
							return d, nil
						}
					case "flow_match":
						o.Sampler, o.Timesteps = "euler", c.Timesteps
					}
					if c.Refs > 0 {
						o.Refs = []image.Image{refImg}
					}
					var x0 []float32
					o.OnPredict = func(step, sample int, x *tensor.Tensor) {
						if step == 0 && sample == 0 {
							cpu, _ := x.To(device.CPU())
							x0 = tensor.MustSlice[float32](cpu)
						}
					}
					z, _, _, err := p.GeneratePatches(o)
					if err != nil {
						t.Fatal(err)
					}
					cpu, err := z.To(device.CPU())
					if err != nil {
						t.Fatal(err)
					}
					check := func(what string, got, want []float32, tol float64) {
						t.Helper()
						if len(got) != len(want) {
							t.Fatalf("%s: %d values, want %d", what, len(got), len(want))
						}
						w, s := maxDiff(got, want)
						t.Logf("%s: max |diff| %.2g of values up to %.3g", what, w, s)
						if w > tol*math.Max(s, 1) {
							t.Errorf("%s: max |diff| %g", what, w)
						}
					}
					check("first x prediction", x0, vals(name+".x_pred0"), 1e-4)
					check("final pixels", tensor.MustSlice[float32](cpu), vals(name+".z"), 2e-4)
				})
			}
		})
	}
}
