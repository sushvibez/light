package diffusion

import (
	"encoding/json"
	"fmt"
	"image"
	_ "image/jpeg"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// TestHiDreamO1RealMatchesReference replays scripts/colab/hidream_o1_check.py
// (HiDream-O1-Image-Dev's own pipeline, F32 on a GPU) with Light in F32 on
// CUDA: LIGHT_HIDREAM_MODEL is the checkpoint folder, LIGHT_HIDREAM_REF the
// script's output folder and LIGHT_HIDREAM_IMAGE the reference image of its
// edit case. It compares the prompt ids, the first x prediction and the
// final pixels after 3 steps from the same noise. The cases are the Dev
// model's (t2i_dev, edit_dev) or, with the script's HIDREAM_FULL=1, the
// full model's (t2i, edit: UniPC, shift 3, CFG).
func TestHiDreamO1RealMatchesReference(t *testing.T) {
	modelDir, refDir := os.Getenv("LIGHT_HIDREAM_MODEL"), os.Getenv("LIGHT_HIDREAM_REF")
	if modelDir == "" || refDir == "" {
		t.Skip("set LIGHT_HIDREAM_MODEL and LIGHT_HIDREAM_REF")
	}
	if !device.CUDAAvailable() {
		t.Skip("needs CUDA")
	}
	dev, err := device.CUDA(0)
	if err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile(filepath.Join(refDir, "ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	var cases map[string]struct {
		Prompt     string    `json:"prompt"`
		Scheduler  string    `json:"scheduler_name"`
		Steps      int       `json:"num_inference_steps"`
		Guidance   float64   `json:"guidance_scale"`
		Shift      float64   `json:"shift"`
		NoiseScale float64   `json:"noise_scale"`
		NoiseClip  float64   `json:"noise_clip_std"`
		Refs       int       `json:"refs"`
		Size       int       `json:"width"`
		Timesteps  []int     `json:"timesteps_list"`
		InputIDs   []int64   `json:"input_ids"`
		Positions  [][]int64 `json:"position_ids"`
	}
	if err := json.Unmarshal(raw, &cases); err != nil {
		t.Fatal(err)
	}
	f, err := os.Open(filepath.Join(refDir, "ref.safetensors"))
	if err != nil {
		t.Fatal(err)
	}
	ref, _, err := safetensors.Load(f, device.CPU())
	f.Close()
	if err != nil {
		t.Fatal(err)
	}
	p, err := LoadHiDreamO1(modelDir, "", dev, dtype.F32)
	if err != nil {
		t.Fatal(err)
	}
	for name, c := range cases {
		t.Run(name, func(t *testing.T) {
			if c.Steps == 0 { // a reference from before the full-model cases
				c.Steps, c.Shift = 3, 1
			}
			o := HiDreamO1Options{Prompt: c.Prompt, Width: c.Size, Height: c.Size, Exact: true, Steps: c.Steps,
				Guidance: c.Guidance, Shift: c.Shift, Timesteps: c.Timesteps}
			switch c.Scheduler {
			case "default":
				o.Sampler, o.Timesteps = "unipc", nil
			case "flash":
				o.Sampler, o.NoiseScale, o.NoiseClip = "flash", c.NoiseScale, c.NoiseClip
				o.Draws = func(i int) (*tensor.Tensor, error) {
					d, ok := ref[fmt.Sprintf("%s.draw%d", name, i)]
					if !ok {
						return nil, fmt.Errorf("no draw %d", i)
					}
					return d, nil
				}
			case "flow_match":
				o.Sampler = "euler"
			}
			if c.Refs > 0 {
				path := os.Getenv("LIGHT_HIDREAM_IMAGE")
				if path == "" {
					t.Skip("set LIGHT_HIDREAM_IMAGE for the edit case")
				}
				fi, err := os.Open(path)
				if err != nil {
					t.Fatal(err)
				}
				im, _, err := image.Decode(fi)
				fi.Close()
				if err != nil {
					t.Fatal(err)
				}
				o.Refs = []image.Image{im}
			}
			g := c.Size / 32
			n, ok := ref[name+".noise"]
			if !ok {
				t.Fatalf("no %s.noise", name)
			}
			if o.Noise, err = hidreamPatchify(n, 1, g, g); err != nil {
				t.Fatal(err)
			}
			var x0 []float32
			o.OnPredict = func(step, sample int, x *tensor.Tensor) {
				if step == 0 && sample == 0 {
					cpu, _ := x.To(device.CPU())
					x0 = tensor.MustSlice[float32](cpu)
				}
			}
			var cond []int
			if c.Refs > 0 {
				// The ids are checked through the run; the text-to-image ones here.
			} else {
				ids, err := p.hidreamIDs(c.Prompt, cond)
				if err != nil {
					t.Fatal(err)
				}
				if !slices.Equal(ids, c.InputIDs) {
					t.Fatalf("ids:\n got %v\nwant %v", ids, c.InputIDs)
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
			want := func(k string) []float32 {
				x := ref[k]
				if x.DType() != dtype.F32 {
					x, _ = ops.Cast(x, dtype.F32)
				}
				return tensor.MustSlice[float32](x)
			}
			for _, cmp := range []struct {
				what      string
				got, want []float32
			}{
				{"first x prediction", x0, want(name + ".x_pred0")},
				{"final pixels", tensor.MustSlice[float32](cpu), want(name + ".z")},
			} {
				if len(cmp.got) != len(cmp.want) {
					t.Fatalf("%s: %d values, want %d", cmp.what, len(cmp.got), len(cmp.want))
				}
				var d2, w2, worst float64
				for i := range cmp.want {
					d := float64(cmp.got[i] - cmp.want[i])
					d2 += d * d
					w2 += float64(cmp.want[i]) * float64(cmp.want[i])
					worst = math.Max(worst, math.Abs(d))
				}
				rel := math.Sqrt(d2 / w2)
				t.Logf("%s: relative RMS error %.2g, max |diff| %.2g", cmp.what, rel, worst)
				if rel > 2e-3 {
					t.Errorf("%s: relative RMS error %g", cmp.what, rel)
				}
			}
		})
	}
}
