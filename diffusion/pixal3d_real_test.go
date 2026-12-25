package diffusion

import (
	"fmt"
	"image/png"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/mesh"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/tensor"
)

// TestPixal3DRealMatchesReference replays scripts/verify/ref_pixal3d_real.py
// (Pixal3D's own inference.py --fov pipeline on TencentARC/Pixal3D, BF16
// flows and F16 decoders on CUDA) with Light on CUDA (Storage16: BF16
// flows, F16 decoders and DINOv3, F32 compute), stage by stage:
//
//   - the encoders' pixels from the preprocessed crop (input.png),
//     reported; DINOv3's global tokens at 512 and 1024 pixels and NAF's
//     upsampled features at a few pixels, relative RMS <= 2e-2
//     (realTolEmbeds); the four stages' projected features (the sparse
//     structure's dense 16³ grid, the LR, HR and texture voxels) <= 2e-2
//   - teacher-forced flows: each of the four flows on the reference's
//     input, timestep and conditioning at the recorded sampler steps
//     (TEACH_STEPS, default 0 and 6), with the conditioning and, inside
//     the guidance interval, with zeros: <= 3e-2 (realTolStep1)
//   - each sampler from the reference's noise and conditioning: the
//     latents reported against 8e-2 (realTolLatents, information: twelve
//     CFG 7.5 steps amplify 16-bit rounding), the occupied voxels' IoU >=
//     0.97, the shape decoder's upsampling of the reference's LR latent
//     and run()'s rounding to the HR grid IoU >= 0.95
//   - the decoders on the reference's latents: voxels IoU >= 0.95, mesh
//     vertex and face counts within 5%, PBR values on the common voxels
//     <= 8e-2
//   - Light's free run (Generate on the crop with the reference's camera,
//     each sampler drawing the reference's noise while its size matches,
//     Light's generator after that): voxel and mesh counts against the
//     reference's (information); the mesh is written as light.ply
//
// LIGHT_PORT_TOL_SCALE multiplies the relative-RMS bars. Writes light.json
// beside the reference.
//
//	LIGHT_PIXAL3D_REF=<out> [LIGHT_PIXAL3D_PIPE=<weights folder>] \
//	  [LIGHT_PIXAL3D_DINOV3=<folder>] [LIGHT_PIXAL3D_NAF=<naf_release.pth>] \
//	  go test ./diffusion -run TestPixal3DRealMatchesReference -v -timeout 90m
func TestPixal3DRealMatchesReference(t *testing.T) {
	r := newImageReal(t, "pixal3d", "LIGHT_PIXAL3D_REF", "LIGHT_PIXAL3D_PIPE")
	dino := os.Getenv("LIGHT_PIXAL3D_DINOV3")
	if dino == "" {
		dino = "camenduru/dinov3-vitl16-pretrain-lvd1689m"
	}
	nafPath := os.Getenv("LIGHT_PIXAL3D_NAF")
	if nafPath == "" {
		nafPath = filepath.Join(r.dir, "_naf", "naf_release.pth")
	}
	p, err := LoadPixal3DPipeline(r.repo, r.dev, Pixal3DLoadOptions{NAF: nafPath,
		Trellis2LoadOptions: Trellis2LoadOptions{Type: r.RawString("type"), DINOv3: dino, Storage16: true}})
	if err != nil {
		t.Fatal(err)
	}
	r.Loaded()
	plan := Trellis2Plans[p.Type]
	ssO, shO, txO := p.SSSampler, p.ShapeSample, p.TexSample
	ssO.Steps, shO.Steps, txO.Steps = r.RawInt("ss_steps", ssO.Steps), r.RawInt("shape_steps", shO.Steps), r.RawInt("tex_steps", txO.Steps)
	cam := models.Pixal3DCamera{FOV: r.RawFloat("camera_angle_x", 0), Distance: r.RawFloat("distance", 0), MeshScale: r.RawFloat("mesh_scale", 1)}
	if d := models.Pixal3DDistance(cam.FOV, cam.MeshScale, 512, 0); math.Abs(d-cam.Distance) > 1e-5*cam.Distance {
		t.Errorf("camera distance %.7f, inference.py's %.7f", d, cam.Distance)
	}
	res := r.RawInt("res", plan.Res)
	tol, tolE := portTol(realTolLatents), portTol(realTolEmbeds)
	stageS := map[string]float64{}
	timed := func(name string, f func()) {
		t0 := time.Now()
		f()
		r.Step(len(r.marks), nil)
		stageS[name] = time.Since(t0).Seconds()
		t.Logf("%s: %.1f s", name, stageS[name])
	}

	// The encoders on the crop Pixal3D preprocessed.
	f, err := os.Open(filepath.Join(r.dir, "input.png"))
	if err != nil {
		t.Fatal(err)
	}
	crop, err := png.Decode(f)
	f.Close()
	if err != nil {
		t.Fatal(err)
	}
	px := map[int][]float32{}
	ims := map[int]*models.Pixal3DImage{}
	var lrIm, hrIm, texIm *models.Pixal3DImage
	timed("encoders", func() {
		for _, S := range []int{512, 1024} {
			v, _, err := trellisPixels(crop, S)
			if err != nil {
				t.Fatal(err)
			}
			px[S] = v
			r.CompareF32(fmt.Sprintf("pixels at %d", S), v, []int{1, 3, S, S}, fmt.Sprintf("px.%d", S), 0)
			if ims[S], err = p.Image(v, S, 0); err != nil {
				t.Fatal(err)
			}
		}
		r.Compare("DINOv3 global tokens at 512", ims[512].Global, "cond.ss.global", tolE)
		r.Compare("DINOv3 global tokens at 1024", ims[1024].Global, "cond.hr.global", tolE)
		for _, c := range []struct {
			key       string
			S, target int
			im        **models.Pixal3DImage
		}{{"lr", 512, p.Stages.ShapeLR.NAFTarget, &lrIm}, {"hr", 1024, p.Stages.ShapeHR.NAFTarget, &hrIm}, {"tex", 1024, p.Stages.Tex.NAFTarget, &texIm}} {
			im, err := p.WithNAF(ims[c.S], px[c.S], c.target)
			if err != nil {
				t.Fatal(err)
			}
			*c.im = im
			idx := pixal3dRealInts(t, r, "naf."+c.key+".idx")
			var got []float32
			for _, i := range idx {
				got = append(got, im.NAF.Pixel(int(i)/c.target, int(i)%c.target)...)
			}
			r.CompareF32(fmt.Sprintf("NAF features (%d px from %d) at %d pixels", c.target, c.S, len(idx)), got, []int{len(idx), im.D}, "naf."+c.key+".val", tolE)
		}
	})

	// The projected features of the four stages.
	ssCoords := trellis2RealCoords(t, r, "ss.coords")
	hrCoords := trellis2RealCoords(t, r, "cas.coords_hr")
	timed("projection", func() {
		c, err := p.CondDense(ims[512], cam, p.SSFlow.Args.Resolution)
		if err != nil {
			t.Fatal(err)
		}
		r.Compare("sparse-structure projected features", c.Proj, "cond.ss.proj", tolE)
		for _, s := range []struct {
			key   string
			im    *models.Pixal3DImage
			R     int
			coord [][4]int32
		}{{"lr", lrIm, plan.SSRes, ssCoords}, {"hr", hrIm, res / 16, hrCoords}, {"tex", texIm, res / 16, hrCoords}} {
			c, err := p.CondSparse(s.im, cam, s.R, s.coord)
			if err != nil {
				t.Fatal(err)
			}
			r.Compare(s.key+" projected features", c.Proj, "cond."+s.key+".proj", tolE)
		}
	})
	refCond := func(key string) Pixal3DCond {
		return Pixal3DCond{Global: r.Noise("cond." + key + ".global"), Proj: r.Noise("cond." + key + ".proj")}
	}

	// Teacher-forced flows: one call each on the reference's inputs.
	ssGrid := trellis2RealGrid(t, r, "ss.coords")
	hrGrid := trellis2RealGrid(t, r, "cas.coords_hr")
	flows := []struct {
		key  string
		flow *models.Trellis2Flow
		g    *models.TrellisGrid
	}{{"ss", p.SSFlow, nil}, {"lr", p.ShapeFlows[plan.ShapeLR], ssGrid}, {"hr", p.ShapeFlows[plan.Shape], hrGrid}, {"tex", p.TexFlows[plan.Tex], hrGrid}}
	teach := r.raw["teach_steps"]
	timed("teacher", func() {
		steps, _ := teach.([]any)
		for _, fl := range flows {
			cond := refCond(fl.key)
			neg, err := cond.zeros()
			if err != nil {
				t.Fatal(err)
			}
			for _, sv := range steps {
				k := int(sv.(float64))
				pre := fmt.Sprintf("teach.%s.%d", fl.key, k)
				if r.Ref(pre+".x") == nil {
					t.Errorf("no %s in the reference", pre+".x")
					continue
				}
				x := r.Noise(pre + ".x")
				ts := trellis2RealF32(t, r, pre+".t")
				var concat *tensor.Tensor
				if r.Ref(pre+".concat") != nil {
					concat = r.Noise(pre + ".concat")
				}
				run := func(c Pixal3DCond) *tensor.Tensor {
					var v *tensor.Tensor
					var err error
					if fl.g == nil {
						v, err = fl.flow.ForwardProj(x, ts, c.Global, c.Proj)
					} else {
						v, err = fl.flow.ForwardSparseProj(fl.g, x, ts, c.Global, c.Proj, concat)
					}
					if err != nil {
						t.Fatal(err)
					}
					return v
				}
				r.Compare(fmt.Sprintf("%s flow at step %d (t %.1f), conditioned", fl.key, k, ts[0]), run(cond), pre+".v", portTol(realTolStep1))
				if r.Ref(pre+".v_neg") != nil {
					r.Compare(fmt.Sprintf("%s flow at step %d, zero conditioning", fl.key, k), run(neg), pre+".v_neg", portTol(realTolStep1))
				}
			}
		}
	})

	// Each sampler from the reference's noise and conditioning.
	timed("sparse structure", func() {
		lat, logits, coords, err := p.SampleSparseStructure(refCond("ss"), trellis2RealF32(t, r, "ss.noise"), plan.SSRes, ssO)
		if err != nil {
			t.Fatal(err)
		}
		r.CompareInfo("sparse-structure latent", lat, "ss.latent", tol)
		r.Compare("occupancy logits", logits, "ss.logits", 0)
		trellis2RealIoU(t, r, "sparse structure", trellis2Drop(coords), "ss.coords", 0.97)
	})
	timed("shape LR", func() {
		lr, err := p.SampleSLat(p.ShapeFlows[plan.ShapeLR], ssGrid, refCond("lr"), trellis2RealF32(t, r, "cas.noise_lr"), shO)
		if err != nil {
			t.Fatal(err)
		}
		r.CompareInfo("LR shape latent", lr, "cas.slat_lr", tol)
		up, hc, gotRes, err := p.UpsampleQuantize(ssGrid, r.Noise("cas.slat_lr"), plan.LRRes, plan.Res, plan.MaxTokens)
		if err != nil {
			t.Fatal(err)
		}
		trellis2RealIoU(t, r, "upsampled voxels", up.Coords, "cas.up_coords", 0.95)
		trellis2RealIoU(t, r, "HR voxels (run()'s rounding)", trellis2Drop(hc), "cas.coords_hr", 0.95)
		if gotRes != res {
			t.Errorf("cascade resolution %d, reference %d", gotRes, res)
		}
	})
	timed("shape HR", func() {
		s, err := p.SampleSLat(p.ShapeFlows[plan.Shape], hrGrid, refCond("hr"), trellis2RealF32(t, r, "cas.noise_hr"), shO)
		if err != nil {
			t.Fatal(err)
		}
		r.CompareInfo("HR shape latent", s, "cas.slat", tol)
	})
	shape := r.Noise("cas.slat")
	timed("texture", func() {
		tx, err := p.SampleTexSLat(p.TexFlows[plan.Tex], hrGrid, refCond("tex"), shape, trellis2RealF32(t, r, "tex.noise"), txO)
		if err != nil {
			t.Fatal(err)
		}
		r.CompareInfo("texture latent", tx, "tex.slat", tol)
	})

	// The decoders on the reference's latents.
	var subs []models.Trellis2Subdivision
	timed("decode shape", func() {
		_, out, s, m, err := p.DecodeShape(hrGrid, shape, res)
		if err != nil {
			t.Fatal(err)
		}
		subs = s
		trellis2RealIoU(t, r, "shape decoder voxels", out.Coords, "sdec.coords", 0.95)
		pixal3dRealCounts(t, r, m, 0.05, true)
	})
	timed("decode texture", func() {
		attrs, g, err := p.DecodeTex(hrGrid, r.Noise("tex.slat"), subs)
		if err != nil {
			t.Fatal(err)
		}
		trellis2RealIoU(t, r, "texture voxels", g.Coords, "tdec.coords", 0.95)
		ref := trellis2RealCoords(t, r, "tdec.coords")
		want := trellis2RealF32(t, r, "tex.attrs")
		at := map[[3]int32]int{}
		for i, c := range ref {
			at[[3]int32{c[1], c[2], c[3]}] = i
		}
		var got, exp []float32
		for i, c := range g.Coords {
			if j, ok := at[c]; ok {
				got = append(got, attrs[6*i:6*i+6]...)
				exp = append(exp, want[6*j:6*j+6]...)
			}
		}
		trellis2RealRel(t, "PBR voxels (common)", got, exp, tol)
	})
	subs = nil

	// Light's free run on the reference's noise.
	noises := []string{"ss.noise", "cas.noise_lr", "cas.noise_hr", "tex.noise"}
	drawn := 0
	var own []string
	rng := rand.New(rand.NewPCG(42, 42^0x9e3779b97f4a7c15)) // Generate's generator at seed 42
	var free *Trellis2Result
	timed("free run", func() {
		free, err = p.Generate(Pixal3DOptions{Image: crop, Preprocessed: true, Camera: cam, FillHoles: -1,
			Draw: func(n int) []float32 {
				key := noises[min(drawn, len(noises)-1)]
				drawn++
				if w := r.refF32(key); len(w) == n {
					return w
				}
				own = append(own, key)
				v := make([]float32, n)
				for i := range v {
					v[i] = float32(rng.NormFloat64())
				}
				return v
			}})
		if err != nil {
			t.Fatal(err)
		}
	})
	r.Generated()
	t.Logf("free run: %d sparse-structure voxels (reference %d), %d PBR voxels at %d³ (reference %d at %d³), mesh %d vertices / %d faces (reference %d / %d); Light's own noise for %v",
		len(free.Coords), r.RawInt("ss_voxels", 0), len(free.Voxels), free.Res, r.RawInt("pbr_voxels", 0), res,
		free.Mesh.NumVertices(), free.Mesh.NumFaces(), r.RawInt("mesh_vertices", 0), r.RawInt("mesh_faces", 0), own)
	trellis2RealIoU(t, r, "free run: sparse structure", trellis2Drop(free.Coords), "ss.coords", 0)
	trellis2RealIoU(t, r, "free run: PBR voxels", free.Voxels, "tdec.coords", 0)
	r.results["free_run"] = map[string]any{"ss_voxels": len(free.Coords), "pbr_voxels": len(free.Voxels), "res": free.Res,
		"mesh_vertices": free.Mesh.NumVertices(), "mesh_faces": free.Mesh.NumFaces(), "own_noise": own}
	m := *free.Mesh // inference.py's GLB orientation, as light pixal3d writes it
	m.Vertices = make([]float32, len(free.Mesh.Vertices))
	for i := 0; i+2 < len(m.Vertices); i += 3 {
		m.Vertices[i], m.Vertices[i+1], m.Vertices[i+2] = -free.Mesh.Vertices[i], free.Mesh.Vertices[i+1], -free.Mesh.Vertices[i+2]
	}
	if err := mesh.Write(filepath.Join(r.dir, "light.ply"), &m); err != nil {
		t.Log(err)
	}
	r.results["stage_s"] = stageS
	r.Finish(nil)
}

// pixal3dRealInts reads an integer index tensor (I64 or I32).
func pixal3dRealInts(t *testing.T, r *imageReal, key string) []int64 {
	t.Helper()
	x := r.Ref(key)
	if x == nil {
		t.Fatalf("no %s in the reference", key)
	}
	if x.DType() == dtype.I64 {
		return tensor.MustSlice[int64](x)
	}
	v32 := tensor.MustSlice[int32](x)
	out := make([]int64, len(v32))
	for i, v := range v32 {
		out[i] = int64(v)
	}
	return out
}

// pixal3dRealCounts compares the mesh's vertex and face counts with the
// reference's (before CuMesh's hole filling), failing beyond frac when
// enforce.
func pixal3dRealCounts(t *testing.T, r *imageReal, m *mesh.Mesh, frac float64, enforce bool) {
	t.Helper()
	for _, c := range []struct {
		what      string
		got, want int
	}{{"mesh vertices", m.NumVertices(), r.RawInt("mesh_vertices", 0)}, {"mesh faces", m.NumFaces(), r.RawInt("mesh_faces", 0)}} {
		d := math.Abs(float64(c.got-c.want)) / math.Max(1, float64(c.want))
		t.Logf("%s: %d, reference %d (%.2f%%)", c.what, c.got, c.want, 100*d)
		r.results[c.what] = map[string]any{"light": c.got, "reference": c.want}
		if enforce && d > frac {
			t.Errorf("%s: %d, reference %d", c.what, c.got, c.want)
		}
	}
}
