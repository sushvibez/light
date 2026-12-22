package diffusion

import (
	"fmt"
	"github.com/sushvibez/light/internal/testfix"
	"image"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// pixal3dTiny is written by scripts/verify/ref_pixal3d.py: tiny seeded
// Pixal3D checkpoints (proj-mode BF16 flows, F16 decoders), a tiny DINOv3
// and NAF, the released sampler settings and ref.safetensors, recorded
// from Pixal3D's own pipeline methods with torch.manual_seed(42).
var pixal3dTiny = testfix.Path("../models/testdata/pixal3d-tiny")

// The tiny stages: the released ones scaled down (160 and 320 px).
var pixal3dTinyStages = Pixal3DStages{SS: Pixal3DStage{160, 0}, ShapeLR: Pixal3DStage{160, 160},
	ShapeHR: Pixal3DStage{320, 160}, Tex: Pixal3DStage{320, 320}}

// The tiny pipeline step by step from the recorded pixels and noise, each
// step feeding the next as run() does: the four stages' conditioning,
// sample_sparse_structure (CFG 7.5, rescale 0.7), the LR shape latent, the
// shape decoder's upsampling and run()'s rounding to the HR grid, the HR
// shape latent, the texture latent, both decoders and the mesh.
func TestPixal3DPipelineTiny(t *testing.T) {
	testfix.Need(t)
	ref, _, err := safetensors.LoadFiles([]string{pixal3dTiny + "/ref.safetensors"}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	c := trellis2F32(t, ref, "meta.camera")
	cam := models.Pixal3DCamera{FOV: float64(c[0]), Distance: float64(c[1]), MeshScale: float64(c[2])}
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	for _, dev := range devs {
		t.Run(fmt.Sprint(dev), func(t *testing.T) {
			p, err := LoadPixal3DPipeline(pixal3dTiny, dev, Pixal3DLoadOptions{})
			if err != nil {
				t.Fatal(err)
			}
			if p.Type != "1536_cascade" || p.SSSampler.Guidance != 7.5 || p.TexSample.Guidance != 1 {
				t.Fatalf("type %s, samplers %+v %+v", p.Type, p.SSSampler, p.TexSample)
			}
			p.Stages = pixal3dTinyStages
			px1, px2 := trellis2F32(t, ref, "img.s1"), trellis2F32(t, ref, "img.s2")
			im1, err := p.Image(px1, 160, 0)
			if err != nil {
				t.Fatal(err)
			}
			cond, err := p.CondDense(im1, cam, p.SSFlow.Args.Resolution)
			if err != nil {
				t.Fatal(err)
			}
			trellis2Cmp(t, "ss global", trellis2Host(t, cond.Global), trellis2F32(t, ref, "cond.ss.global"))
			trellis2Cmp(t, "ss proj", trellis2Host(t, cond.Proj), trellis2F32(t, ref, "cond.ss.proj"))
			_, logits, coords, err := p.SampleSparseStructure(cond, trellis2F32(t, ref, "ss.noise"), 8, p.SSSampler)
			if err != nil {
				t.Fatal(err)
			}
			trellis2Cmp(t, "occupancy logits", trellis2Host(t, logits), trellis2F32(t, ref, "ss.logits"))
			want := trellis2Coords(t, ref, "ss.coords")
			if fmt.Sprint(coords) != fmt.Sprint(want) {
				t.Fatalf("sparse structure: %v, want %v", coords, want)
			}

			g, err := models.NewTrellisGrid(coords, dev)
			if err != nil {
				t.Fatal(err)
			}
			lrIm, err := p.WithNAF(im1, px1, 160)
			if err != nil {
				t.Fatal(err)
			}
			if cond, err = p.CondSparse(lrIm, cam, 8, coords); err != nil {
				t.Fatal(err)
			}
			trellis2Cmp(t, "lr proj", trellis2Host(t, cond.Proj), trellis2F32(t, ref, "cond.lr.proj"))
			lrSlat, err := p.SampleSLat(p.ShapeFlows["shape_slat_flow_model_512"], g, cond, trellis2F32(t, ref, "cas.noise_lr"), p.ShapeSample)
			if err != nil {
				t.Fatal(err)
			}
			trellis2Cmp(t, "LR shape latent", trellis2Host(t, lrSlat), trellis2F32(t, ref, "cas.slat_lr"))
			up, hc, res, err := p.UpsampleQuantize(g, lrSlat, 128, 256, 49152)
			if err != nil {
				t.Fatal(err)
			}
			trellis2SameVoxels(t, "upsampled", up.Coords, trellis2Coords(t, ref, "cas.up_coords"))
			if want := trellis2Coords(t, ref, "cas.coords_hr"); fmt.Sprint(hc) != fmt.Sprint(want) {
				t.Fatalf("HR voxels: %d, want %d (%v / %v)", len(hc), len(want), hc, want)
			}
			if r := int(tensor.MustSlice[int32](ref["meta.res"])[0]); res != r {
				t.Fatalf("resolution %d, want %d", res, r)
			}

			hg, err := models.NewTrellisGrid(hc, dev)
			if err != nil {
				t.Fatal(err)
			}
			im2, err := p.Image(px2, 320, 0)
			if err != nil {
				t.Fatal(err)
			}
			hrIm, err := p.WithNAF(im2, px2, 160)
			if err != nil {
				t.Fatal(err)
			}
			if cond, err = p.CondSparse(hrIm, cam, res/16, hc); err != nil {
				t.Fatal(err)
			}
			trellis2Cmp(t, "hr global", trellis2Host(t, cond.Global), trellis2F32(t, ref, "cond.hr.global"))
			trellis2Cmp(t, "hr proj", trellis2Host(t, cond.Proj), trellis2F32(t, ref, "cond.hr.proj"))
			shape, err := p.SampleSLat(p.ShapeFlows["shape_slat_flow_model_1024"], hg, cond, trellis2F32(t, ref, "cas.noise_hr"), p.ShapeSample)
			if err != nil {
				t.Fatal(err)
			}
			trellis2Cmp(t, "HR shape latent", trellis2Host(t, shape), trellis2F32(t, ref, "cas.slat"))

			texIm, err := p.WithNAF(im2, px2, 320)
			if err != nil {
				t.Fatal(err)
			}
			if cond, err = p.CondSparse(texIm, cam, res/16, hc); err != nil {
				t.Fatal(err)
			}
			trellis2Cmp(t, "tex proj", trellis2Host(t, cond.Proj), trellis2F32(t, ref, "cond.tex.proj"))
			tex, err := p.SampleTexSLat(p.TexFlows["tex_slat_flow_model_1024"], hg, cond, shape, trellis2F32(t, ref, "tex.noise"), p.TexSample)
			if err != nil {
				t.Fatal(err)
			}
			trellis2Cmp(t, "texture latent", trellis2Host(t, tex), trellis2F32(t, ref, "tex.slat"))

			_, sg, subs, m, err := p.DecodeShape(hg, shape, res)
			if err != nil {
				t.Fatal(err)
			}
			trellis2SameVoxels(t, "shape decoder", sg.Coords, trellis2Coords(t, ref, "sdec.coords"))
			trellis2Cmp(t, "mesh vertices", m.Vertices, trellis2F32(t, ref, "mesh.vertices"))
			wf := tensor.MustSlice[int32](ref["mesh.faces"])
			if fmt.Sprint(wf) != fmt.Sprint(m.Faces) {
				t.Fatalf("mesh faces differ: %d, want %d", len(m.Faces)/3, len(wf)/3)
			}
			attrs, tg, err := p.DecodeTex(hg, tex, subs)
			if err != nil {
				t.Fatal(err)
			}
			trellis2SameVoxels(t, "texture voxels", tg.Coords, trellis2Coords(t, ref, "tdec.coords"))
			trellis2Cmp(t, "PBR voxels", attrs, trellis2F32(t, ref, "tex.attrs"))
			va := models.Trellis2SampleVoxels(tg.Coords, attrs, 6, res, m.Vertices)
			trellis2Cmp(t, "vertex attributes", va, trellis2F32(t, ref, "mesh.attrs"))
		})
	}
}

// Generate end to end on the tiny pipeline (tiny stages and a 1024_cascade
// plan scaled to the tiny grids) with Light's seeded noise: only shapes
// are checked (the step-by-step test covers the values).
func TestPixal3DGenerateTiny(t *testing.T) {
	testfix.Need(t)
	p, err := LoadPixal3DPipeline(pixal3dTiny, device.CPU(), Pixal3DLoadOptions{})
	if err != nil {
		t.Fatal(err)
	}
	p.Stages = pixal3dTinyStages
	plan := Trellis2Plans[p.Type]
	plan.SSRes, plan.LRRes, plan.Res = 8, 128, 256
	img := image.NewNRGBA(image.Rect(0, 0, 64, 64))
	for i := range 64 * 64 {
		x, y := i%64, i/64
		img.Pix[4*i], img.Pix[4*i+1], img.Pix[4*i+2], img.Pix[4*i+3] = uint8(4*x), uint8(4*y), uint8(2*(x+y)), 255
		if (x-32)*(x-32)+(y-32)*(y-32) > 24*24 {
			img.Pix[4*i+3] = 0 // a disc cut out
		}
	}
	cam := models.Pixal3DCamera{FOV: 0.6, Distance: models.Pixal3DDistance(0.6, 1, 512, 0), MeshScale: 1}
	var r *Trellis2Result
	for seed := uint64(1); seed <= 8 && r == nil; seed++ {
		if r, err = p.Generate(Pixal3DOptions{Image: img, Camera: cam, Seed: seed, Plan: &plan}); err != nil {
			t.Logf("seed %d: %v", seed, err)
			r = nil
		}
	}
	if r == nil {
		t.Fatal("no seed gave a result")
	}
	if b := r.Input.Bounds(); b.Dx() != 52 || b.Dy() != 52 {
		t.Errorf("crop %v, want 52 x 52 (the 48-pixel object side x 1.1)", b)
	}
	if r.Mesh.ColorChannels != 6 || len(r.Mesh.Colors) != 6*r.Mesh.NumVertices() || len(r.Attrs) != 6*len(r.Voxels) {
		t.Fatalf("result: %d colour channels, %d colours for %d vertices", r.Mesh.ColorChannels, len(r.Mesh.Colors), r.Mesh.NumVertices())
	}
	t.Logf("%d sparse-structure voxels, %d PBR voxels at %d³, mesh %d vertices / %d faces",
		len(r.Coords), len(r.Voxels), r.Res, r.Mesh.NumVertices(), r.Mesh.NumFaces())
}
