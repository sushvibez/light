package diffusion

import (
	"encoding/json"
	"fmt"
	"image"
	"image/png"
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

// nextstepDir is scripts/verify/ref_nextstep_tiny.py's output: a tiny
// release folder (NextStep-1.1's layout) and both releases' own outputs on
// it (F32, CPU).
const nextstepDir = "testdata/nextstep-tiny"

type nextstepRun struct {
	Release  string  `json:"release"`
	Prompt   string  `json:"prompt"`
	Negative string  `json:"negative"`
	CFG      float64 `json:"cfg"`
	CFGImg   float64 `json:"cfg_img"`
	Schedule string  `json:"schedule"`
	Norm     bool    `json:"norm"`
	Steps    int     `json:"steps"`
	Shift    float64 `json:"shift"`
	Seed     uint64  `json:"seed"`
	HW       [2]int  `json:"hw"`
}

type nextstepRef struct {
	Runs map[string]nextstepRun `json:"runs"`
	t    map[string]*tensor.Tensor
}

func loadNextStepRef(t *testing.T) *nextstepRef {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join(nextstepDir, "ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	r := &nextstepRef{}
	if err := json.Unmarshal(raw, r); err != nil {
		t.Fatal(err)
	}
	if r.t, _, err = safetensors.LoadFiles([]string{filepath.Join(nextstepDir, "ref.safetensors")}, device.CPU()); err != nil {
		t.Fatal(err)
	}
	return r
}

func (r *nextstepRef) f32(t *testing.T, name string) []float32 {
	t.Helper()
	x := r.t[name]
	if x == nil {
		t.Fatalf("no reference %q", name)
	}
	return tensor.MustSlice[float32](x)
}

// TestNextStepVAETiny decodes a latent and encodes an image (the mean,
// layer-normed over the channels) with the release's VAE.
func TestNextStepVAETiny(t *testing.T) {
	r := loadNextStepRef(t)
	v, err := models.LoadNextStepVAE(nextstepDir, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	img, err := v.Decode(r.t["ae.z"])
	if err != nil {
		t.Fatal(err)
	}
	bitdanceClose(t, "decode", tensor.MustSlice[float32](img), r.f32(t, "ae.image"), 1e-5)
	z, err := v.Encode(r.t["ae.px"])
	if err != nil {
		t.Fatal(err)
	}
	bitdanceClose(t, "encode", tensor.MustSlice[float32](z), r.f32(t, "ae.mean"), 1e-5)
}

// TestNextStepHeadTiny runs the flow-matching head's network once and its
// sampler with text guidance (2 rows) and text + image guidance (3 rows)
// from torch's CPU seed 7.
func TestNextStepHeadTiny(t *testing.T) {
	r := loadNextStepRef(t)
	ar, err := models.LoadNextStepAR(nextstepDir, device.CPU(), dtype.F32)
	if err != nil {
		t.Fatal(err)
	}
	h := ar.Head
	out, err := h.Forward(r.t["head.x"], r.f32(t, "head.t"), r.t["head.c"])
	if err != nil {
		t.Fatal(err)
	}
	bitdanceClose(t, "head forward", tensor.MustSlice[float32](out), r.f32(t, "head.out"), 1e-5)
	c := r.t["head.c"]
	c2, err := c.Narrow(0, 0, 2)
	if err != nil {
		t.Fatal(err)
	}
	if c2, err = c2.Contiguous(); err != nil {
		t.Fatal(err)
	}
	x, err := h.Sample(c2, models.NextStepGuidance{Text: 3}, 3, 2, models.BitDanceNoise(7))
	if err != nil {
		t.Fatal(err)
	}
	bitdanceClose(t, "head sample cfg", x, r.f32(t, "head.sample2"), 1e-5)
	x, err = h.Sample(c, models.NextStepGuidance{Text: 3, Image: 2}, 3, 2, models.BitDanceNoise(7))
	if err != nil {
		t.Fatal(err)
	}
	bitdanceClose(t, "head sample cfg+img", x, r.f32(t, "head.sample3"), 1e-5)
}

// TestNextStepPipelineTiny runs generate_image end to end: NextStep-1.1's
// text to image with and without guidance (and use_norm), the Edit
// release's editing with text + image guidance and with text guidance on
// a linear schedule. Each row's ids, every token's head conditions and
// sampled token, the reference's latent, the decoded latent, the image and
// its bytes, from the same seeded torch CPU draws as the reference.
func TestNextStepPipelineTiny(t *testing.T) {
	r := loadNextStepRef(t)
	p, err := LoadNextStep(nextstepDir, device.CPU(), dtype.F32)
	if err != nil {
		t.Fatal(err)
	}
	f, err := os.Open(filepath.Join(nextstepDir, "ref.png"))
	if err != nil {
		t.Fatal(err)
	}
	ref, err := png.Decode(f)
	f.Close()
	if err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"t2i", "t2i_norm", "edit", "edit_txt"} {
		t.Run(name, func(t *testing.T) {
			run := r.Runs[name]
			p.Edit = run.Release == "edit"
			neg, norm := run.Negative, run.Norm
			o := NextStepOptions{Prompt: run.Prompt, Negative: &neg, Norm: &norm, Width: run.HW[1], Height: run.HW[0],
				Steps: run.Steps, Guidance: run.CFG, ImageGuidance: run.CFGImg, Linear: run.Schedule == "linear",
				Shift: run.Shift, Seed: run.Seed}
			if p.Edit {
				o.Ref = ref
			}
			o.OnPrompt = func(rows [][]int64) {
				for g, ids := range rows {
					want := tensor.MustSlice[int64](r.t[fmt.Sprintf("%s.ids%d", name, g)])
					if !slices.Equal(ids, want) {
						t.Errorf("row %d ids %v, want %v", g, ids, want)
					}
				}
				if _, ok := r.t[fmt.Sprintf("%s.ids%d", name, len(rows))]; ok {
					t.Errorf("%d rows, the reference has more", len(rows))
				}
			}
			steps := 0
			o.OnHead = func(i int, cond, tok []float32) {
				steps++
				bitdanceClose(t, fmt.Sprintf("token %d condition", i), cond, r.f32(t, fmt.Sprintf("%s.cond%d", name, i)), 1e-5)
				bitdanceClose(t, fmt.Sprintf("token %d", i), tok, r.f32(t, fmt.Sprintf("%s.tok%d", name, i)), 1e-5)
			}
			res, err := p.GenerateLatent(o)
			if err != nil {
				t.Fatal(err)
			}
			if want := (run.HW[0] / 4) * (run.HW[1] / 4); steps != want {
				t.Errorf("%d tokens, want %d", steps, want)
			}
			if p.Edit {
				// The release encodes the reference once per image row (a
				// batch of two with image guidance, other rounding), and the
				// layer norm over 4 channels scales rounding up by 1/std.
				bitdanceClose(t, "reference latent", res.RefLat, r.f32(t, name+".ref")[:len(res.RefLat)], 2e-5)
			}
			bitdanceClose(t, "latent", tensor.MustSlice[float32](res.Latent), r.f32(t, name+".latent"), 1e-5)
			bitdanceClose(t, "image", tensor.MustSlice[float32](res.Pixels), r.f32(t, name+".image"), 1e-5)
			want := tensor.MustSlice[int64](r.t[name+".png"])
			b := res.Image.Bounds()
			diff := 0
			for y := range b.Dy() {
				for x := range b.Dx() {
					cr, cg, cb, _ := res.Image.At(x, y).RGBA()
					for c, v := range []uint32{cr >> 8, cg >> 8, cb >> 8} {
						if int64(v) != want[(y*b.Dx()+x)*3+c] {
							diff++
						}
					}
				}
			}
			if diff > 0 {
				t.Errorf("%d image bytes differ", diff)
			}
		})
	}
}

// TestNextStepCropTiny prepares a reference as the Edit release's card
// does (center_crop_arr_with_buckets: the closest aspect ratio, Pillow
// LANCZOS, a center crop), byte for byte.
func TestNextStepCropTiny(t *testing.T) {
	r := loadNextStepRef(t)
	in := tensor.MustSlice[int64](r.t["crop.in"])
	img := image.NewRGBA(image.Rect(0, 0, 50, 30))
	for i := range 50 * 30 {
		img.Pix[4*i], img.Pix[4*i+1], img.Pix[4*i+2], img.Pix[4*i+3] = uint8(in[3*i]), uint8(in[3*i+1]), uint8(in[3*i+2]), 255
	}
	got, w, h, err := models.NextStepCrop(img, 32)
	if err != nil {
		t.Fatal(err)
	}
	want := r.t["crop.out"]
	if h != want.Dim(0) || w != want.Dim(1) {
		t.Fatalf("%d x %d, want %d x %d", w, h, want.Dim(1), want.Dim(0))
	}
	diff := 0
	for i, v := range tensor.MustSlice[int64](want) {
		if int64(got[i]) != v {
			diff++
		}
	}
	if diff > 0 {
		t.Errorf("%d of %d bytes differ", diff, len(got))
	}
}
