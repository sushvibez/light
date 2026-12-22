package models

import (
	"fmt"
	"github.com/sushvibez/light/internal/testfix"
	"path/filepath"
	"slices"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

var glmImageFixture = testfix.Path("../diffusion/testdata/glm-image-tiny")

func glmImageRef(t *testing.T) map[string]*tensor.Tensor {
	t.Helper()
	ts, _, err := safetensors.LoadFiles([]string{filepath.Join(glmImageFixture, "ref.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	return ts
}

func glmImageDevices() []device.Device {
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	if g, err := device.CUDA(0); err == nil {
		devs = append(devs, g)
	}
	return devs
}

// glmImageDiff fails when a is further than tol from the reference want.
func glmImageDiff(t *testing.T, what string, a *tensor.Tensor, want []float32, tol float32) {
	t.Helper()
	a, err := a.To(device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	got := tensor.MustSlice[float32](a)
	if len(got) != len(want) {
		t.Fatalf("%s: %d values, want %d", what, len(got), len(want))
	}
	var d, top float32
	for i := range got {
		d, top = max(d, got[i]-want[i], want[i]-got[i]), max(top, want[i], -want[i])
	}
	t.Logf("%s: max diff %.3g (largest value %.3g)", what, d, top)
	if !(d <= tol) {
		t.Errorf("%s: differs by %.3g", what, d)
	}
}

func glmImageGrids(t *testing.T, ref map[string]*tensor.Tensor) [][2]int {
	t.Helper()
	g := tensor.MustSlice[int64](ref["edit.grids"])
	var out [][2]int
	for i := 0; i < len(g); i += 3 {
		out = append(out, [2]int{int(g[i+1]), int(g[i+2])})
	}
	return out
}

// The decoder against transformers: the three position streams, the logits
// every image token is drawn from and the greedy tokens, for a prompt (the
// preview's tokens, then the image's) and for one with two source images.
func TestGLMImageARMatchesTransformers(t *testing.T) {
	testfix.Need(t)
	ref := glmImageRef(t)
	dir := filepath.Join(glmImageFixture, "pipe", "vision_language_encoder")
	for _, dev := range glmImageDevices() {
		for _, dt := range []dtype.DType{dtype.F32, dtype.F16, dtype.BF16} { // F16: F32 activations, 16-bit storage
			if dt == dtype.BF16 && device.IsWebGPU(dev) {
				continue // no 16-bit activations there
			}
			var m *GLMImageAR
			load := func() (err error) { m, err = LoadGLMImageAR(dir, dev, dt); return }
			err := error(nil)
			if dt == dtype.F16 {
				dt = dtype.F32
				err = nn.WithWeightStorage16(dtype.BF16, load)
				if w := m.LM.Blocks[0].QProj.W.DType(); err == nil && w != dtype.BF16 {
					t.Errorf("storage %v", w)
				}
			} else {
				err = load()
			}
			if err != nil {
				t.Fatal(err)
			}
			for _, c := range []struct {
				name  string
				grids [][2]int
			}{{"t2i", [][2]int{{2, 3}, {13, 19}}}, {"edit", glmImageGrids(t, ref)}} {
				t.Run(fmt.Sprintf("%v/%v/%s", dev, dt, c.name), func(t *testing.T) {
					ids := slices.Clone(tensor.MustSlice[int64](ref[c.name+".ids"]))
					codes, n := tensor.MustSlice[int64](ref["edit.codes"]), 0
					for i, id := range ids {
						if id == m.Cfg.ImageToken {
							ids[i] = codes[n]
							n++
						}
					}
					prompt, decode, err := m.Cfg.GLMImagePositions(ids, c.grids)
					if err != nil {
						t.Fatal(err)
					}
					var pos []int64
					for s := range 3 {
						pos = append(append(pos, prompt[s]...), decode[s]...)
					}
					if want := tensor.MustSlice[int64](ref[c.name+".pos"]); !slices.Equal(pos, want) {
						t.Fatalf("positions %v, want %v", pos, want)
					}
					var logits []float32
					got, err := m.Generate(ids, c.grids, GLMImageGenerate{OnLogits: func(_ int, l []float32) { logits = append(logits, l...) }})
					if err != nil {
						t.Fatal(err)
					}
					if dt == dtype.BF16 { // rounded activations: the greedy path may part from the reference's
						glmImageDiff(t, "first logits", must1(t)(tensor.New(logits[:72], []int{72}, device.CPU())), tensor.MustSlice[float32](ref[c.name+".logits"])[:72], 0.1)
						return
					}
					if want := tensor.MustSlice[int64](ref[c.name+".tokens"]); !slices.Equal(got, want) {
						t.Fatalf("tokens %v, want %v", got, want)
					}
					glmImageDiff(t, fmt.Sprintf("logits of %d tokens", len(got)), must1(t)(tensor.New(logits, []int{len(logits)}, device.CPU())), tensor.MustSlice[float32](ref[c.name+".logits"]), 5e-5)
				})
			}
		}
	}
}

func must1(t *testing.T) func(*tensor.Tensor, error) *tensor.Tensor {
	return func(x *tensor.Tensor, err error) *tensor.Tensor {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
		return x
	}
}

// Source images: the halved pictures' patches, the vision tower and the
// codes, for two sizes.
func TestGLMImageVisionMatchesTransformers(t *testing.T) {
	testfix.Need(t)
	ref := glmImageRef(t)
	grids := glmImageGrids(t, ref)
	p := GLMImageProcessor{MinPixels: 64 * 64, MaxPixels: 512 * 512, PatchSize: 16}
	for _, dev := range glmImageDevices() {
		v, err := LoadGLMImageVision(filepath.Join(glmImageFixture, "pipe", "vision_language_encoder"), dev)
		if err != nil {
			t.Fatal(err)
		}
		var codes []int64
		at := 0
		for i := range 2 {
			img := ref[fmt.Sprintf("img%d", i)]
			h, w := img.Dim(0), img.Dim(1)
			if sw, sh, err := p.SourceSize(w, h, 32); err != nil || sw != w || sh != h {
				t.Errorf("a %d x %d image is resized to %d x %d (%v)", w, h, sw, sh, err)
			}
			patches, g, err := p.Patches(tensor.MustSlice[uint8](img), w, h)
			if err != nil {
				t.Fatal(err)
			}
			if g != grids[i] {
				t.Fatalf("grid %v, want %v", g, grids[i])
			}
			n := g[0] * g[1]
			glmImageDiff(t, "patches", must1(t)(tensor.New(patches, []int{len(patches)}, device.CPU())), tensor.MustSlice[float32](ref["edit.pixels"])[at*768:(at+n)*768], 1e-6)
			f, err := v.Features(patches, g)
			if err != nil {
				t.Fatal(err)
			}
			D := f.Dim(1)
			glmImageDiff(t, fmt.Sprintf("%v: features", dev), f, tensor.MustSlice[float32](ref["edit.features"])[at*D:(at+n)*D], 2e-5)
			c, err := v.Tokens(patches, g)
			if err != nil {
				t.Fatal(err)
			}
			codes, at = append(codes, c...), at+n
		}
		if want := tensor.MustSlice[int64](ref["edit.codes"]); !slices.Equal(codes, want) {
			t.Errorf("%v: codes %v, want %v", dev, codes, want)
		}
	}
}

// Sizes a source image is brought to.
func TestGLMImageSourceSize(t *testing.T) {
	p := GLMImageProcessor{MinPixels: 262144, MaxPixels: 4194304, PatchSize: 16}
	for _, c := range [][4]int{{1024, 1024, 1024, 1024}, {1152, 768, 1152, 768}, {1000, 700, 992, 704}, {300, 400, 512, 672}, {4000, 3000, 2048, 1536}, {512, 2048, 512, 2048}, {100, 400, 512, 2048}} {
		w, h, err := p.SourceSize(c[0], c[1], 32)
		if err != nil || w != c[2] || h != c[3] {
			t.Errorf("%d x %d: %d x %d (%v), want %d x %d", c[0], c[1], w, h, err, c[2], c[3])
		}
	}
	if _, _, err := p.SourceSize(100, 500, 32); err == nil {
		t.Error("a 1:5 image is accepted")
	}
}

// Transformer calls against diffusers: with the prompt and the image
// tokens, with neither, and with two source images' keys and values in
// front; resident, streamed and in 16-bit storage.
func TestGLMImageTransformerMatchesDiffusers(t *testing.T) {
	testfix.Need(t)
	ref := glmImageRef(t)
	dir := filepath.Join(glmImageFixture, "pipe", "transformer")
	for _, dev := range glmImageDevices() {
		for _, c := range []struct {
			name string
			o    GLMImageTransformerLoadOptions
			b16  bool
		}{{"f32", GLMImageTransformerLoadOptions{}, false}, {"streamed", GLMImageTransformerLoadOptions{Stream: true}, false}, {"bf16 storage", GLMImageTransformerLoadOptions{}, true}} {
			t.Run(fmt.Sprintf("%v/%s", dev, c.name), func(t *testing.T) {
				tol := float32(5e-5)
				if device.IsCUDA(dev) && c.b16 {
					tol = 0.3
				}
				var m *GLMImageTransformer
				load := func() (err error) { m, err = LoadGLMImageTransformer(dir, dev, c.o); return }
				var err error
				if c.b16 {
					err = nn.WithWeightStorage16Mixed(dtype.BF16, load)
				} else {
					err = load()
				}
				if err != nil {
					t.Fatal(err)
				}
				on := func(n string) *tensor.Tensor { return must1(t)(ref[n].To(dev)) }
				ids := func(n string) []int64 { return tensor.MustSlice[int64](ref[n]) }
				cond, err := m.Condition(on("glyph1"), ids("dit.prior"), 64, 96)
				if err != nil {
					t.Fatal(err)
				}
				drop, err := m.Condition(on("glyph_none"), nil, 64, 96)
				if err != nil {
					t.Fatal(err)
				}
				kv := m.NewKV()
				for i := range 2 {
					x := on(fmt.Sprintf("dit.src%d", i))
					sc, err := m.Condition(nil, ids(fmt.Sprintf("dit.src%d.prior", i)), 8*x.Dim(2), 8*x.Dim(3))
					if err != nil {
						t.Fatal(err)
					}
					if err := m.Encode(x, sc, kv); err != nil {
						t.Fatal(err)
					}
				}
				for _, r := range []struct {
					name string
					c    *GLMImageCondition
					t    float32
					kv   *GLMImageKV
				}{{"dit.cond", cond, 749, nil}, {"dit.cond0", cond, 0, nil}, {"dit.uncond", drop, 749, nil}, {"dit.read", cond, 749, kv}} {
					out, err := m.Forward(on("dit.x"), r.c, r.t, r.kv)
					if err != nil {
						t.Fatal(err)
					}
					glmImageDiff(t, r.name, out, tensor.MustSlice[float32](ref[r.name]), tol)
				}
			})
		}
	}
}
