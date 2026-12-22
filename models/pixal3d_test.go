package models

import (
	"fmt"
	"github.com/sushvibez/light/internal/testfix"
	"path/filepath"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// pixal3dTiny is the tiny Pixal3D written by scripts/verify/ref_pixal3d.py
// (Pixal3D's own classes and NAF's, CPU, F32 from BF16 / F16-rounded flow
// and decoder weights).
var pixal3dTiny = testfix.Path("testdata/pixal3d-tiny")

func pixal3dRef(t *testing.T) map[string]*tensor.Tensor {
	t.Helper()
	ref, _, err := safetensors.LoadFiles([]string{pixal3dTiny + "/ref.safetensors"}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	return ref
}

func pixal3dF32(t *testing.T, ref map[string]*tensor.Tensor, name string) []float32 {
	t.Helper()
	x, ok := ref[name]
	if !ok {
		t.Fatalf("reference has no %s", name)
	}
	return tensor.MustSlice[float32](x)
}

func pixal3dCoords(t *testing.T, ref map[string]*tensor.Tensor, name string) [][4]int32 {
	t.Helper()
	x := ref[name]
	if x == nil || x.Rank() != 2 || x.Dim(1) != 4 {
		t.Fatalf("reference %s missing or not (N, 4)", name)
	}
	v := tensor.MustSlice[int32](x)
	out := make([][4]int32, x.Dim(0))
	for i := range out {
		copy(out[i][:], v[4*i:4*i+4])
	}
	return out
}

func pixal3dCamera(t *testing.T, ref map[string]*tensor.Tensor) Pixal3DCamera {
	c := pixal3dF32(t, ref, "meta.camera")
	return Pixal3DCamera{FOV: float64(c[0]), Distance: float64(c[1]), MeshScale: float64(c[2])}
}

// The flows in proj mode (one forward each, against
// SparseStructureFlowModel / ElasticSLatFlowModel with image_attn_mode
// "proj"): the dense one with features on its 4³ tokens, the LR shape one
// on the sparse structure's voxels and the texture one with concat_cond.
func TestPixal3DFlowsTiny(t *testing.T) {
	testfix.Need(t)
	ref := pixal3dRef(t)
	for _, dev := range trellis2Devices() {
		t.Run(fmt.Sprint(dev), func(t *testing.T) {
			load := func(name string) *Trellis2Flow {
				m, err := LoadTrellis2Flow(filepath.Join(pixal3dTiny, "ckpts", name), dev)
				if err != nil {
					t.Fatal(err)
				}
				if !m.Proj() {
					t.Fatalf("%s: not proj mode", name)
				}
				return m
			}
			ss := load("ss_flow")
			out, err := ss.ForwardProj(trellis2Upload(t, ref, "ssflow.x", dev), []float32{600},
				trellis2Upload(t, ref, "cond.ss.global", dev), trellis2Upload(t, ref, "ssflow.proj", dev))
			if err != nil {
				t.Fatal(err)
			}
			trellis2Close(t, "sparse-structure flow", trellis2Values(t, out), pixal3dF32(t, ref, "ssflow.out"))
			if _, err := ss.Forward(trellis2Upload(t, ref, "ssflow.x", dev), []float32{600}, trellis2Upload(t, ref, "cond.ss.global", dev)); err == nil {
				t.Error("proj-mode flow ran without projected features")
			}

			g, err := NewTrellisGrid(pixal3dCoords(t, ref, "ss.coords"), dev)
			if err != nil {
				t.Fatal(err)
			}
			out, err = load("shape_flow_lr").ForwardSparseProj(g, trellis2Upload(t, ref, "slatflow.x", dev), []float32{637.5},
				trellis2Upload(t, ref, "cond.lr.global", dev), trellis2Upload(t, ref, "slatflow.proj", dev), nil)
			if err != nil {
				t.Fatal(err)
			}
			trellis2Close(t, "shape flow", trellis2Values(t, out), pixal3dF32(t, ref, "slatflow.out"))

			hg, err := NewTrellisGrid(pixal3dCoords(t, ref, "cas.coords_hr"), dev)
			if err != nil {
				t.Fatal(err)
			}
			out, err = load("tex_flow").ForwardSparseProj(hg, trellis2Upload(t, ref, "texflow.x", dev), []float32{250},
				trellis2Upload(t, ref, "cond.tex.global", dev), trellis2Upload(t, ref, "cond.tex.proj", dev),
				trellis2Upload(t, ref, "texflow.cond", dev))
			if err != nil {
				t.Fatal(err)
			}
			trellis2Close(t, "texture flow", trellis2Values(t, out), pixal3dF32(t, ref, "texflow.out"))
		})
	}
}

// DinoV3ProjFeatureExtractor's outputs for the four tiny stages: DINOv3's
// CLS + register tokens, the patch map sampled at each voxel's projection,
// and NAF's upsampled map (at a few pixels, then sampled at the voxels)
// concatenated for the shape and texture stages.
func TestPixal3DConditionTiny(t *testing.T) {
	testfix.Need(t)
	ref := pixal3dRef(t)
	cam := pixal3dCamera(t, ref)
	if d := Pixal3DDistance(0.6, 1, 512, 0); d < float64(float32(cam.Distance))-1e-6 || d > float64(float32(cam.Distance))+1e-6 {
		t.Errorf("distance from the field of view %.7f, reference %.7f", d, cam.Distance)
	}
	mean, std := [3]float32{0.485, 0.456, 0.406}, [3]float32{0.229, 0.224, 0.225}
	for _, dev := range trellis2Devices() {
		t.Run(fmt.Sprint(dev), func(t *testing.T) {
			dino, err := LoadDINOv3(filepath.Join(pixal3dTiny, "dinov3"), dev)
			if err != nil {
				t.Fatal(err)
			}
			naf, err := LoadNAF(filepath.Join(pixal3dTiny, "naf.safetensors"), dev)
			if err != nil {
				t.Fatal(err)
			}
			if naf.Cfg.Dim != 32 || len(naf.Periods) != 2 {
				t.Fatalf("naf config %+v, %d periods", naf.Cfg, len(naf.Periods))
			}
			encode := func(name string, S int) (*Pixal3DImage, *tensor.Tensor) {
				px := pixal3dF32(t, ref, name)
				norm := make([]float32, len(px))
				for c := range 3 {
					for i := range S * S {
						norm[c*S*S+i] = (px[c*S*S+i] - mean[c]) / std[c]
					}
				}
				x, err := tensor.New(norm, []int{1, 3, S, S}, dev)
				if err != nil {
					t.Fatal(err)
				}
				h, err := dino.Hidden(x)
				if err != nil {
					t.Fatal(err)
				}
				tok, err := IdolImageTokens(h)
				if err != nil {
					t.Fatal(err)
				}
				im, err := Pixal3DEncode(tok, dino.Cfg.NumRegisterTokens, S, dino.Cfg.PatchSize)
				if err != nil {
					t.Fatal(err)
				}
				raw, err := tensor.New(px, []int{1, 3, S, S}, dev)
				if err != nil {
					t.Fatal(err)
				}
				return im, raw
			}
			im1, raw1 := encode("img.s1", 160)
			im2, raw2 := encode("img.s2", 320)
			for _, k := range []string{"ss", "lr"} {
				trellis2Close(t, "global tokens "+k, trellis2Values(t, im1.Global), pixal3dF32(t, ref, "cond."+k+".global"))
			}
			for _, k := range []string{"hr", "tex"} {
				trellis2Close(t, "global tokens "+k, trellis2Values(t, im2.Global), pixal3dF32(t, ref, "cond."+k+".global"))
			}
			withNAF := func(im *Pixal3DImage, raw *tensor.Tensor, target int, key string) *Pixal3DImage {
				m, err := naf.Upsample(raw, im.Patch, im.H, im.W, im.D, target, target)
				if err != nil {
					t.Fatal(err)
				}
				idx := tensor.MustSlice[int32](ref["naf."+key+".idx"])
				var got []float32
				for _, p := range idx {
					got = append(got, m.Pixel(int(p)/target, int(p)%target)...)
				}
				trellis2Close(t, "NAF pixels "+key, got, pixal3dF32(t, ref, "naf."+key+".val"))
				out := *im
				out.NAF = m
				return &out
			}

			var dense [][3]int32
			for x := range 4 {
				for y := range 4 {
					for z := range 4 {
						dense = append(dense, [3]int32{int32(x), int32(y), int32(z)})
					}
				}
			}
			trellis2Close(t, "projected ss", im1.Project(cam, 4, dense), pixal3dF32(t, ref, "cond.ss.proj"))
			c3 := func(name string) [][3]int32 {
				var out [][3]int32
				for _, c := range pixal3dCoords(t, ref, name) {
					out = append(out, [3]int32{c[1], c[2], c[3]})
				}
				return out
			}
			lr := withNAF(im1, raw1, 160, "lr")
			trellis2Close(t, "projected lr", lr.Project(cam, 8, c3("ss.coords")), pixal3dF32(t, ref, "cond.lr.proj"))
			hr := withNAF(im2, raw2, 160, "hr")
			trellis2Close(t, "projected hr", hr.Project(cam, 16, c3("cas.coords_hr")), pixal3dF32(t, ref, "cond.hr.proj"))
			tx := withNAF(im2, raw2, 320, "tex")
			trellis2Close(t, "projected tex", tx.Project(cam, 16, c3("cas.coords_hr")), pixal3dF32(t, ref, "cond.tex.proj"))
		})
	}
}

// NATTEN's windows: clamped inside the image, k positions of the query's
// dilation group, mapped through nearest-exact to the low-resolution grid.
func TestNAFWindows(t *testing.T) {
	w := nafWindows(160, 10, 9)
	for i, want := range map[int][]int{
		0:   {0, 1, 2, 3, 4, 5, 6, 7, 8},
		15:  {0, 1, 2, 3, 4, 5, 6, 7, 8},
		80:  {1, 2, 3, 4, 5, 6, 7, 8, 9},
		159: {1, 2, 3, 4, 5, 6, 7, 8, 9},
	} {
		if fmt.Sprint(w[i]) != fmt.Sprint(want) {
			t.Errorf("window of %d: %v, want %v", i, w[i], want)
		}
	}
}
