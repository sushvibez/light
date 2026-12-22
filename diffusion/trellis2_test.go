package diffusion

import (
	"fmt"
	"github.com/sushvibez/light/internal/testfix"
	"image"
	"math"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// trellis2Tiny is written by scripts/verify/ref_trellis2.py: tiny seeded
// TRELLIS.2 checkpoints (BF16 flows, F16 decoders), a tiny DINOv3, the
// released pipeline.json sampler settings and ref.safetensors, recorded
// from TRELLIS.2's own pipeline methods with torch.manual_seed(42).
var trellis2Tiny = testfix.Path("testdata/trellis2-tiny")

func trellis2F32(t *testing.T, ref map[string]*tensor.Tensor, name string) []float32 {
	t.Helper()
	x, ok := ref[name]
	if !ok || x.DType() != dtype.F32 {
		t.Fatalf("reference %s missing or not F32", name)
	}
	return tensor.MustSlice[float32](x)
}

func trellis2Coords(t *testing.T, ref map[string]*tensor.Tensor, name string) [][4]int32 {
	t.Helper()
	x := ref[name]
	if x == nil || x.DType() != dtype.I32 || x.Rank() != 2 || x.Dim(1) != 4 {
		t.Fatalf("reference %s missing or not I32 (N, 4)", name)
	}
	v := tensor.MustSlice[int32](x)
	out := make([][4]int32, x.Dim(0))
	for i := range out {
		copy(out[i][:], v[4*i:4*i+4])
	}
	return out
}

func trellis2Cmp(t *testing.T, name string, got, want []float32) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: %d values, want %d", name, len(got), len(want))
	}
	md, mr := 0.0, 0.0
	for i := range got {
		md = math.Max(md, math.Abs(float64(got[i]-want[i])))
		mr = math.Max(mr, math.Abs(float64(want[i])))
	}
	t.Logf("%s: max diff %.3g (max |ref| %.3g)", name, md, mr)
	if md > 1e-4*math.Max(1, mr) || math.IsNaN(md) {
		t.Errorf("%s differs by %.3g", name, md)
	}
}

func trellis2Host(t *testing.T, x *tensor.Tensor) []float32 {
	t.Helper()
	h, err := x.To(device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	if h, err = h.Contiguous(); err != nil {
		t.Fatal(err)
	}
	return append([]float32(nil), tensor.MustSlice[float32](h)...)
}

func trellis2SameVoxels(t *testing.T, name string, got [][3]int32, want [][4]int32) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: %d voxels, want %d", name, len(got), len(want))
	}
	for i := range got {
		if got[i] != [3]int32{want[i][1], want[i][2], want[i][3]} {
			t.Fatalf("%s: voxel %d is %v, want %v", name, i, got[i], want[i])
		}
	}
}

// The tiny pipeline loaded from its folder (pipeline.json, ckpts/, a DINOv3
// folder) for 1024_cascade, run step by step at tiny sizes (sparse
// structure at 8³, the cascade from 128 to 256) from the recorded noise,
// each step feeding the next as run() does: get_cond's tokens at 32 and 48
// pixels, sample_sparse_structure (12 steps, CFG 7.5 with rescale 0.7 in
// [0.6, 1]), the cascade's LR latent, upsampled voxels, HR voxels and HR
// latent, sample_tex_slat, both decoders and the mesh.
func TestTrellis2PipelineTiny(t *testing.T) {
	testfix.Need(t)
	ref, _, err := safetensors.LoadFiles([]string{trellis2Tiny + "/ref.safetensors"}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	for _, dev := range devs {
		t.Run(fmt.Sprint(dev), func(t *testing.T) {
			p, err := LoadTrellis2Pipeline(trellis2Tiny, dev, Trellis2LoadOptions{})
			if err != nil {
				t.Fatal(err)
			}
			if s := p.SSSampler; s.Steps != 12 || s.Guidance != 7.5 || s.Rescale != 0.7 || s.Interval != [2]float64{0.6, 1} || s.RescaleT != 5 || s.SigmaMin != 1e-5 {
				t.Fatalf("sparse-structure sampler %+v", s)
			}
			if p.Type != "1024_cascade" || p.TexSample.Guidance != 1 {
				t.Fatalf("type %s, tex sampler %+v", p.Type, p.TexSample)
			}
			condLR, err := p.Condition(trellis2F32(t, ref, "dino.pixels_lr"), 32)
			if err != nil {
				t.Fatal(err)
			}
			trellis2Cmp(t, "tokens 32", trellis2Host(t, condLR), trellis2F32(t, ref, "dino.tokens_lr"))
			condHR, err := p.Condition(trellis2F32(t, ref, "dino.pixels_hr"), 48)
			if err != nil {
				t.Fatal(err)
			}
			trellis2Cmp(t, "tokens 48", trellis2Host(t, condHR), trellis2F32(t, ref, "dino.tokens_hr"))

			_, logits, coords, err := p.SampleSparseStructure(condLR, trellis2F32(t, ref, "ss.noise"), 8, p.SSSampler)
			if err != nil {
				t.Fatal(err)
			}
			trellis2Cmp(t, "occupancy logits", trellis2Host(t, logits), trellis2F32(t, ref, "ss.logits"))
			want := trellis2Coords(t, ref, "ss.coords")
			if len(coords) != len(want) {
				t.Fatalf("sparse structure: %d voxels, want %d", len(coords), len(want))
			}
			for i := range want {
				if coords[i] != want[i] {
					t.Fatalf("sparse structure voxel %d: %v, want %v", i, coords[i], want[i])
				}
			}

			noises := [][]float32{trellis2F32(t, ref, "cas.noise_lr"), trellis2F32(t, ref, "cas.noise_hr")}
			draw := func(n int) []float32 {
				v := noises[0]
				noises = noises[1:]
				if len(v) != n {
					t.Fatalf("noise: %d values asked, %d recorded", n, len(v))
				}
				return v
			}
			c, err := p.SampleShapeCascade(p.ShapeFlows["shape_slat_flow_model_512"], p.ShapeFlows["shape_slat_flow_model_1024"],
				condLR, condHR, coords, draw, 128, 256, 49152, p.ShapeSample)
			if err != nil {
				t.Fatal(err)
			}
			trellis2Cmp(t, "LR shape latent", trellis2Host(t, c.LRSlat), trellis2F32(t, ref, "cas.slat_lr"))
			trellis2SameVoxels(t, "upsampled", c.Up.Coords, trellis2Coords(t, ref, "cas.up_coords"))
			trellis2SameVoxels(t, "HR voxels", c.Grid.Coords, trellis2Coords(t, ref, "cas.coords_hr"))
			trellis2Cmp(t, "HR shape latent", trellis2Host(t, c.Slat), trellis2F32(t, ref, "cas.slat"))
			if res := int(tensor.MustSlice[int32](ref["meta.res"])[0]); c.Res != res {
				t.Fatalf("resolution %d, want %d", c.Res, res)
			}

			tex, err := p.SampleTexSLat(p.TexFlows["tex_slat_flow_model_1024"], c.Grid, condHR, c.Slat, trellis2F32(t, ref, "tex.noise"), p.TexSample)
			if err != nil {
				t.Fatal(err)
			}
			trellis2Cmp(t, "texture latent", trellis2Host(t, tex), trellis2F32(t, ref, "tex.slat"))

			_, sg, subs, m, err := p.DecodeShape(c.Grid, c.Slat, c.Res)
			if err != nil {
				t.Fatal(err)
			}
			trellis2SameVoxels(t, "shape decoder", sg.Coords, trellis2Coords(t, ref, "sdec.coords"))
			trellis2Cmp(t, "mesh vertices", m.Vertices, trellis2F32(t, ref, "mesh.vertices"))
			wf := tensor.MustSlice[int32](ref["mesh.faces"])
			if len(wf) != len(m.Faces) {
				t.Fatalf("mesh: %d faces, want %d", len(m.Faces)/3, len(wf)/3)
			}
			for i := range wf {
				if wf[i] != m.Faces[i] {
					t.Fatalf("mesh face index %d: %d, want %d", i, m.Faces[i], wf[i])
				}
			}
			attrs, tg, err := p.DecodeTex(c.Grid, tex, subs)
			if err != nil {
				t.Fatal(err)
			}
			trellis2SameVoxels(t, "texture voxels", tg.Coords, trellis2Coords(t, ref, "tdec.coords"))
			trellis2Cmp(t, "PBR voxels", attrs, trellis2F32(t, ref, "tex.attrs"))
			va := models.Trellis2SampleVoxels(tg.Coords, attrs, 6, c.Res, m.Vertices)
			trellis2Cmp(t, "vertex attributes", va, trellis2F32(t, ref, "mesh.attrs"))
		})
	}
}

// Generate end to end on the tiny pipeline with a tiny plan (sparse
// structure at 8³, cascade 128 -> 256, encoder at 32 and 48 pixels) and
// Light's seeded noise: the whole chain runs, then hole filling,
// compaction and per-vertex PBR attributes. Only shapes are checked (the
// step-by-step test covers the values).
func TestTrellis2GenerateTiny(t *testing.T) {
	testfix.Need(t)
	p, err := LoadTrellis2Pipeline(trellis2Tiny, device.CPU(), Trellis2LoadOptions{})
	if err != nil {
		t.Fatal(err)
	}
	plan := Trellis2Plans["1024_cascade"]
	plan.SSRes, plan.CondLR, plan.CondHR, plan.LRRes, plan.Res = 8, 32, 48, 128, 256
	img := image.NewNRGBA(image.Rect(0, 0, 48, 48))
	for i := range 48 * 48 {
		x, y := i%48, i/48
		img.Pix[4*i], img.Pix[4*i+1], img.Pix[4*i+2], img.Pix[4*i+3] = uint8(5*x), uint8(5*y), uint8(3*(x+y)), 255
	}
	// The random tiny weights can leave a seed's sparse structure (or a
	// subdivision) empty; the first seed that yields a mesh is checked.
	var r *Trellis2Result
	for seed := uint64(1); seed <= 8 && r == nil; seed++ {
		if r, err = p.Generate(Trellis2Options{Image: img, Preprocessed: true, Seed: seed, Plan: &plan}); err != nil {
			t.Logf("seed %d: %v", seed, err)
			r = nil
		}
	}
	if r == nil {
		t.Fatal("no seed gave a result")
	}
	if r.Mesh.ColorChannels != 6 || len(r.Mesh.Colors) != 6*r.Mesh.NumVertices() || len(r.Attrs) != 6*len(r.Voxels) {
		t.Fatalf("result: %d colour channels, %d colours for %d vertices, %d attrs for %d voxels",
			r.Mesh.ColorChannels, len(r.Mesh.Colors), r.Mesh.NumVertices(), len(r.Attrs), len(r.Voxels))
	}
	t.Logf("%d sparse-structure voxels, %d PBR voxels at %d³, mesh %d vertices / %d faces",
		len(r.Coords), len(r.Voxels), r.Res, r.Mesh.NumVertices(), r.Mesh.NumFaces())
}
