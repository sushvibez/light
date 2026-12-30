package diffusion

import (
	"encoding/json"
	"fmt"
	"math"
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

// mossTinyDir is scripts/verify/ref_moss_image_tiny.py's output: the
// release's pipeline_moss_image.py on tiny components.
const mossTinyDir = "testdata/moss-image-tiny"

type mossRun struct {
	Height   int     `json:"height"`
	Width    int     `json:"width"`
	Steps    int     `json:"steps"`
	Guidance float32 `json:"guidance"`
	Skip     []int   `json:"skip"`
	Negative string  `json:"negative"`
}

type mossRef struct {
	Prompt string  `json:"prompt"`
	A      mossRun `json:"a"`
	B      mossRun `json:"b"`
	t      map[string]*tensor.Tensor
}

func loadMOSSRef(t *testing.T) *mossRef {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join(mossTinyDir, "ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	r := &mossRef{}
	if err := json.Unmarshal(raw, r); err != nil {
		t.Fatal(err)
	}
	if r.t, _, err = safetensors.LoadFiles([]string{filepath.Join(mossTinyDir, "ref.safetensors")}, device.CPU()); err != nil {
		t.Fatal(err)
	}
	return r
}

func (r *mossRef) get(t *testing.T, name string) *tensor.Tensor {
	t.Helper()
	x := r.t[name]
	if x == nil {
		t.Fatalf("no reference %q", name)
	}
	return x
}

func (r *mossRef) f32(t *testing.T, name string) []float32 {
	t.Helper()
	return tensor.MustSlice[float32](r.get(t, name))
}

func (r *mossRef) ids(t *testing.T, name string) []int64 {
	t.Helper()
	return tensor.MustSlice[int64](r.get(t, name))
}

// rel is max |got − want| over max |want|.
func (r *mossRef) rel(t *testing.T, got *tensor.Tensor, name string) float64 {
	t.Helper()
	if got.DType() != dtype.F32 {
		t.Fatalf("%s: Light gives %v", name, got.DType())
	}
	want := r.f32(t, name)
	m := 0.0
	for _, v := range want {
		m = math.Max(m, math.Abs(float64(v)))
	}
	return imageMaxDiff(t, got, want) / math.Max(m, 1e-30)
}

// The release's scheduler: 50 steps at its shift 5, snapped to the
// training grid (and the two short runs' schedules).
func TestMOSSImageSigmasMatchRelease(t *testing.T) {
	r := loadMOSSRef(t)
	for _, c := range []struct {
		key   string
		steps int
	}{{"sigmas50", 50}, {"a.sigmas", r.A.Steps}, {"b.sigmas", r.B.Steps}} {
		got, want := MOSSImageSigmas(c.steps, 5, 1, 1000), r.f32(t, c.key)
		if len(got) != len(want) {
			t.Fatalf("%s: %d sigmas, want %d (%v vs %v)", c.key, len(got), len(want), got, want)
		}
		for i := range got {
			if got[i] != want[i] {
				t.Errorf("%s: sigma %d = %.9g, want %.9g", c.key, i, got[i], want[i])
			}
		}
	}
}

// One forward of the tiny MOSSImageTransformer at F32 against the release's
// module, with and without a skipped block.
func TestMOSSImageTransformerMatchesRelease(t *testing.T) {
	r := loadMOSSRef(t)
	m, err := models.LoadMOSSImageTransformer(filepath.Join(mossTinyDir, "pipe", "transformer"), device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	x, ctx := r.get(t, "dit.x"), r.get(t, "dit.ctx")
	text, err := m.TextTokens(ctx, x.Dim(2), x.Dim(3))
	if err != nil {
		t.Fatal(err)
	}
	tt := r.f32(t, "dit.t")[0]
	for _, c := range []struct {
		key  string
		skip map[int]bool
	}{{"dit.out", nil}, {"dit.skip_out", map[int]bool{1: true}}} {
		out, err := m.Forward(x, text, tt, c.skip)
		if err != nil {
			t.Fatal(err)
		}
		d := r.rel(t, out, c.key)
		t.Logf("%s: relative max diff %.3g", c.key, d)
		if d > 1e-4 { // F32 on both sides; the pipeline's bar
			t.Errorf("%s differs by %.3g (relative)", c.key, d)
		}
	}
}

// The whole pipeline (Qwen3_5Model text encoder, transformer, schedule,
// guidance with a skipped block or a negative prompt, FLUX.2 VAE with a
// narrower decoder) at F32 on the CPU against the release's run: template
// tokens, text states, the latents and velocity of every step, the image.
func TestMOSSImagePipelineTinyMatchesRelease(t *testing.T) {
	r := loadMOSSRef(t)
	for _, seq := range []bool{false, true} {
		p, err := LoadMOSSImage(filepath.Join(mossTinyDir, "pipe"), device.CPU(), MOSSImageLoadOptions{Sequential: seq})
		if err != nil {
			t.Fatal(err)
		}
		for name, c := range map[string]mossRun{"a": r.A, "b": r.B} {
			t.Run(fmt.Sprintf("%s/sequential=%v", name, seq), func(t *testing.T) {
				var xs, vs []*tensor.Tensor
				o := MOSSImageOptions{Prompt: r.Prompt, Negative: c.Negative, Width: c.Width, Height: c.Height, Steps: c.Steps,
					Guidance: c.Guidance, SkipLayers: c.Skip, NoSkip: len(c.Skip) == 0, Latents: r.get(t, name+".noise"),
					OnStep: func(i int, x, v *tensor.Tensor) { xs, vs = append(xs, x), append(vs, v) }}
				res, err := p.Generate(o)
				if err != nil {
					t.Fatal(err)
				}
				if !slices.Equal(res.IDs, r.ids(t, name+".ids")) {
					t.Errorf("ids %v, want %v", res.IDs, r.ids(t, name+".ids"))
				}
				if neg := MOSSImageIDs(p.Tok, c.Negative); !slices.Equal(neg, r.ids(t, name+".neg_ids")) {
					t.Errorf("negative ids %v, want %v", neg, r.ids(t, name+".neg_ids"))
				}
				for _, s := range []struct {
					got *tensor.Tensor
					key string
				}{{res.States, name + ".states"}, {res.Negative, name + ".neg_states"}} {
					if d := r.rel(t, s.got, s.key); d > 1e-5 {
						t.Errorf("%s differ by %.3g (relative)", s.key, d)
					}
				}
				if len(xs) != len(res.Sigmas)-1 {
					t.Fatalf("%d steps for %d sigmas", len(xs), len(res.Sigmas))
				}
				worst := 0.0
				for i := range xs {
					for _, k := range []struct {
						got *tensor.Tensor
						key string
					}{{xs[i], fmt.Sprintf("%s.step%d", name, i)}, {vs[i], fmt.Sprintf("%s.v%d", name, i)}} {
						d := r.rel(t, k.got, k.key)
						worst = max(worst, d)
						if d > 1e-4 {
							t.Errorf("%s differs by %.3g (relative)", k.key, d)
						}
					}
				}
				di := r.rel(t, res.Image, name+".image")
				t.Logf("worst step %.3g, image %.3g", worst, di)
				if di > 1e-4 {
					t.Errorf("image differs by %.3g (relative)", di)
				}
			})
		}
	}
}

// The noise for a seed is torch.randn's on a CPU generator, as the release
// samples it (TorchRandn: the same values, to the last bit or so).
func TestMOSSImageSeedNoiseIsTorchs(t *testing.T) {
	// torch.randn(16, generator=torch.Generator().manual_seed(42))
	want := []float32{1.9269153, 1.4872841, 0.9007172, -2.1055210, 0.6784184, -1.2345449, -0.0430675, -1.6046669,
		-0.7521353, 1.6487230, -0.3924786, -1.4036071, -0.7278813, -0.5594302, -0.7688389, 0.7624454}
	got := models.TorchRandn(42, 16)
	for i := range want {
		if math.Abs(float64(got[i]-want[i])) > 1e-6 {
			t.Fatalf("value %d: %.7f, want %.7f", i, got[i], want[i])
		}
	}
}
