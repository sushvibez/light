package diffusion

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// flitoRealEnv is what the real-weight checks share: the device, the
// weights (LIGHT_FLITO_REPO a folder with the apple/FLiTo checkpoints,
// LIGHT_FLITO_DINOV2 and LIGHT_FLITO_TRELLIS as in TestFLiToRealMatchesRelease)
// and ref_flito_real.py's stages (LIGHT_FLITO_REF).
type flitoRealEnv struct {
	t        *testing.T
	cpu, dev device.Device
	repo     string
	stages   map[string]*tensor.Tensor
}

func newFLiToRealEnv(t *testing.T, refVar string) (*flitoRealEnv, string) {
	more := os.Getenv(refVar)
	main := os.Getenv("LIGHT_FLITO_REF")
	if more == "" || main == "" {
		t.Skipf("LIGHT_FLITO_REF and %s not set", refVar)
	}
	e := &flitoRealEnv{t: t, cpu: device.CPU(), repo: os.Getenv("LIGHT_FLITO_REPO")}
	if e.repo == "" {
		e.repo = "apple/FLiTo"
	}
	e.dev = e.cpu
	if os.Getenv("LIGHT_FLITO_CPU") != "1" {
		if g, err := device.CUDA(0); err == nil {
			e.dev = g
		}
	}
	e.stages = e.load(filepath.Join(main, "stages.safetensors"))
	return e, more
}

func (e *flitoRealEnv) load(path string) map[string]*tensor.Tensor {
	e.t.Helper()
	m, _, err := safetensors.LoadFiles([]string{path}, e.cpu)
	if err != nil {
		e.t.Fatal(err)
	}
	return m
}

func (e *flitoRealEnv) host(x *tensor.Tensor) []float32 {
	e.t.Helper()
	x, err := x.To(e.cpu)
	if err == nil {
		x, err = x.Contiguous()
	}
	if err != nil {
		e.t.Fatal(err)
	}
	return tensor.MustSlice[float32](x)
}

func (e *flitoRealEnv) toDev(x *tensor.Tensor) *tensor.Tensor {
	e.t.Helper()
	y, err := x.To(e.dev)
	if err != nil {
		e.t.Fatal(err)
	}
	return y
}

// flitoDist is the relative RMS error ‖got − want‖ / ‖want − base‖ (base
// nil: ‖want‖) and the largest absolute difference.
func flitoDist(got, want, base []float32) (rel, maxAbs float64) {
	var d2, w2 float64
	for i := range want {
		d := float64(got[i]) - float64(want[i])
		w := float64(want[i])
		if base != nil {
			w -= float64(base[i])
		}
		d2 += d * d
		w2 += w * w
		maxAbs = math.Max(maxAbs, math.Abs(d))
	}
	return math.Sqrt(d2 / math.Max(w2, 1e-30)), maxAbs
}

// rel logs and returns flitoDist's relative error, failing above bar.
func (e *flitoRealEnv) rel(name string, got, want, base []float32, bar float64) float64 {
	e.t.Helper()
	if len(got) != len(want) {
		e.t.Fatalf("%s: %d values, want %d", name, len(got), len(want))
	}
	r, mx := flitoDist(got, want, base)
	e.t.Logf("%s: rel RMS %.2e, max |diff| %.2e", name, r, mx)
	if r > bar {
		e.t.Errorf("%s: rel RMS %.3g > %g", name, r, bar)
	}
	return r
}

// flitoCellsOf lists (n, 3) int32 cells.
func flitoCellsOf(v []int32) [][3]int32 {
	c := make([][3]int32, len(v)/3)
	for i := range c {
		c[i] = [3]int32{v[3*i], v[3*i+1], v[3*i+2]}
	}
	return c
}

// flitoCompareCells logs how many cells two lists share and fails when fewer
// than frac of the larger list do.
func flitoCompareCells(t *testing.T, name string, got, want [][3]int32, frac float64) {
	t.Helper()
	set := map[[3]int32]bool{}
	for _, c := range want {
		set[c] = true
	}
	common := 0
	for _, c := range got {
		if set[c] {
			common++
		}
	}
	t.Logf("%s: %d cells, the reference %d, %d in common", name, len(got), len(want), common)
	if f := float64(common) / float64(max(len(got), len(want), 1)); f < frac {
		t.Errorf("%s: only %.4f in common", name, f)
	}
}

// flitoCompareMeshes matches two triangle meshes face by face through their
// centroids (within tol): FlexiCubes' discrete choices (a quad's diagonal,
// a vertex split) can flip on near-ties, so the faces that differ are
// reported as flips. It fails when the face counts differ by more than
// maxFlip of the reference's or more than that fraction of faces is
// unmatched.
func flitoCompareMeshes(t *testing.T, name string, gv []float32, gf []int32, wv []float32, wf []int32, tol, maxFlip float64) {
	t.Helper()
	identical := len(gv) == len(wv) && len(gf) == len(wf)
	if identical {
		for i := range gf {
			if gf[i] != wf[i] {
				identical = false
				break
			}
		}
	}
	if identical {
		var mx, d2, w2 float64
		for i := range gv {
			d := float64(gv[i] - wv[i])
			mx = math.Max(mx, math.Abs(d))
			d2 += d * d
			w2 += float64(wv[i]) * float64(wv[i])
		}
		t.Logf("%s: %d vertices, %d faces, the faces identical; vertices max |diff| %.2e, rel RMS %.2e",
			name, len(gv)/3, len(gf)/3, mx, math.Sqrt(d2/w2))
		if mx > tol {
			t.Errorf("%s: vertices max |diff| %.3g > %g", name, mx, tol)
		}
		return
	}
	centroids := func(v []float32, f []int32) [][3]float64 {
		c := make([][3]float64, len(f)/3)
		for i := range c {
			for k := range 3 {
				for d := range 3 {
					c[i][d] += float64(v[3*int(f[3*i+k])+d]) / 3
				}
			}
		}
		return c
	}
	gc, wc := centroids(gv, gf), centroids(wv, wf)
	cell := 4 * tol
	key := func(p [3]float64) [3]int64 {
		return [3]int64{int64(math.Floor(p[0] / cell)), int64(math.Floor(p[1] / cell)), int64(math.Floor(p[2] / cell))}
	}
	grid := map[[3]int64][]int32{}
	for i, p := range wc {
		k := key(p)
		grid[k] = append(grid[k], int32(i))
	}
	used := make([]bool, len(wc))
	matched := 0
	var mx float64
	for _, p := range gc {
		k := key(p)
		best, bd := int32(-1), tol*tol
		for dx := int64(-1); dx <= 1; dx++ {
			for dy := int64(-1); dy <= 1; dy++ {
				for dz := int64(-1); dz <= 1; dz++ {
					for _, j := range grid[[3]int64{k[0] + dx, k[1] + dy, k[2] + dz}] {
						if used[j] {
							continue
						}
						q := wc[j]
						d := (p[0]-q[0])*(p[0]-q[0]) + (p[1]-q[1])*(p[1]-q[1]) + (p[2]-q[2])*(p[2]-q[2])
						if d <= bd {
							best, bd = j, d
						}
					}
				}
			}
		}
		if best >= 0 {
			used[best] = true
			matched++
			mx = math.Max(mx, math.Sqrt(bd))
		}
	}
	nf, wn := len(gf)/3, len(wf)/3
	t.Logf("%s: %d vertices, %d faces (reference %d, %d); %d faces matched within %.0e (centroids max %.2e), %d unmatched here, %d in the reference",
		name, len(gv)/3, nf, len(wv)/3, wn, matched, tol, mx, nf-matched, wn-matched)
	if math.Abs(float64(nf-wn)) > maxFlip*float64(wn) {
		t.Errorf("%s: %d faces, reference %d", name, nf, wn)
	}
	if float64(wn-matched) > maxFlip*float64(wn) || float64(nf-matched) > maxFlip*float64(wn) {
		t.Errorf("%s: %d / %d faces unmatched (bar %.2g of %d)", name, nf-matched, wn-matched, maxFlip, wn)
	}
}

// TestFLiToRealMeshMatchesRelease compares Light's SDF mesh with
// scripts/verify/ref_flito_real_more.py's (LIGHT_FLITO_MESH_REF, its out
// dir, run with part "mesh"): from flito_1step's latents of
// ref_flito_real.py, for both cell sources: the fine-tuned voxel decoder
// (lito_new_ft_voxel.ckpt) and its cells, the mesh decoder's perceiver and
// FlexiCubes features at the reference's cells (teacher-forced), FlexiCubes
// on the reference's features, and Light's whole chain from the latents
// and cells.
func TestFLiToRealMeshMatchesRelease(t *testing.T) {
	e, dir := newFLiToRealEnv(t, "LIGHT_FLITO_MESH_REF")
	var meta map[string]any
	if raw, err := os.ReadFile(filepath.Join(dir, "ref_more.json")); err == nil {
		_ = json.Unmarshal(raw, &meta)
	}
	repo, err := fetchFiles(e.repo, "flito_1step.ckpt", "lito_new_ft_voxel.ckpt")
	if err != nil {
		t.Fatal(err)
	}
	tdir := os.Getenv("LIGHT_FLITO_TRELLIS")
	if tdir == "" {
		tdir = "microsoft/TRELLIS-image-large"
	}
	const ss = "ckpts/ss_dec_conv3d_16l8_fp16"
	if tdir, err = fetchFiles(tdir, ss+".json", ss+".safetensors"); err != nil {
		t.Fatal(err)
	}
	dec, err := models.LoadFLiToMesh(filepath.Join(repo, "flito_1step.ckpt"), models.FLiToMeshDefault, e.dev)
	if err != nil {
		t.Fatal(err)
	}
	vox, err := models.LoadFLiToVoxelDecoder(filepath.Join(repo, "lito_new_ft_voxel.ckpt"), e.dev)
	if err != nil {
		t.Fatal(err)
	}
	ssd, err := models.LoadTrellisSSDecoder(filepath.Join(tdir, ss), e.dev)
	if err != nil {
		t.Fatal(err)
	}
	lat := e.toDev(e.stages["latents"])
	for _, src := range []string{"original", "finetuned"} {
		t.Run(src, func(t *testing.T) {
			e.t = t
			ref := e.load(filepath.Join(dir, "mesh_"+src+".safetensors"))
			t.Logf("reference: %v", meta["mesh_"+src])
			cells := flitoCellsOf(tensor.MustSlice[int32](ref["ijk"]))
			if src == "original" {
				flitoCompareCells(t, "cells from the Gaussians' centres", models.FLiToCells(mustOccupied(t, e.stages["logits"]), 64), cells, 1)
			} else {
				ssl, err := vox.Forward(lat)
				if err != nil {
					t.Fatal(err)
				}
				e.rel("fine-tuned structure latent", e.host(ssl), e.host(ref["ss_latent"]), nil, 1e-3)
				logits, err := ssd.Forward(e.toDev(ref["ss_latent"]))
				if err != nil {
					t.Fatal(err)
				}
				e.rel("fine-tuned occupancy logits", e.host(logits), e.host(ref["logits"]), nil, 1e-3)
				flitoCompareCells(t, "cells from the reference's logits", models.FLiToCells(mustOccupied(t, ref["logits"]), 64), cells, 1)
				own, err := ssd.Forward(ssl)
				if err != nil {
					t.Fatal(err)
				}
				flitoCompareCells(t, "cells from Light's fine-tuned voxel decoder", models.FLiToCells(mustOccupied(t, own), 64), cells, 0.995)
			}

			// the network at the reference's cells
			f, err := dec.Features(lat, cells)
			if err != nil {
				t.Fatal(err)
			}
			e.rel("perceiver", f.Perceived, e.host(ref["perceived"]), nil, 1e-3)
			rc := flitoCellsOf(tensor.MustSlice[int32](ref["coords"]))
			rf := e.host(ref["feats"])
			if len(rc) != len(f.Coords) {
				t.Fatalf("%d cubes, reference %d", len(f.Coords), len(rc))
			}
			idx := make(map[[3]int32]int, len(rc))
			for i, c := range rc {
				idx[c] = i
			}
			const C = 101
			got := make([]float32, len(rf))
			inOrder := true
			for i, c := range f.Coords {
				j, ok := idx[c]
				if !ok {
					t.Fatalf("cube %v not in the reference", c)
				}
				inOrder = inOrder && i == j
				copy(got[j*C:(j+1)*C], f.Feats[i*C:(i+1)*C])
			}
			t.Logf("%d cubes, in the reference's order: %v", len(rc), inOrder)
			e.rel("FlexiCubes features", got, rf, nil, 1e-3)

			wv, wf := e.host(ref["vertices"]), tensor.MustSlice[int32](ref["faces"])
			m, err := models.FLiToFeaturesToMesh(rc, rf, 4*models.FLiToMeshDefault.Grid)
			if err != nil {
				t.Fatal(err)
			}
			flitoCompareMeshes(t, "mesh from the reference's features", m.Vertices, m.Faces, wv, wf, 1e-4, 1e-3)
			m, err = models.FLiToFeaturesToMesh(f.Coords, f.Feats, 4*models.FLiToMeshDefault.Grid)
			if err != nil {
				t.Fatal(err)
			}
			flitoCompareMeshes(t, "Light's mesh from the latents and cells", m.Vertices, m.Faces, wv, wf, 1e-3, 5e-3)
		})
	}
}

func mustOccupied(t *testing.T, logits *tensor.Tensor) [][3]float32 {
	t.Helper()
	c, err := models.FLiToOccupied(logits)
	if err != nil {
		t.Fatal(err)
	}
	return c
}

// TestFLiToRealSamplerMatchesRelease compares one of the other checkpoints
// (LIGHT_FLITO_CKPT: flito_4step_mfinit, flito_4step_dmdinit or
// flito_teacher_fm) with ref_flito_real_more.py's run of its release
// sampler (LIGHT_FLITO_SAMPLER_REF, its out dir): the image tokens from
// ref_flito_real.py's conditioning image, each sampler step from the
// reference's previous state (teacher-forced), Light's whole run from the
// same noise, and the cells of its latents.
func TestFLiToRealSamplerMatchesRelease(t *testing.T) {
	e, dir := newFLiToRealEnv(t, "LIGHT_FLITO_SAMPLER_REF")
	name := os.Getenv("LIGHT_FLITO_CKPT")
	if name == "" {
		t.Skip("LIGHT_FLITO_CKPT not set")
	}
	var all map[string]json.RawMessage
	var meta struct {
		Method   string  `json:"method"`
		Steps    int     `json:"steps"`
		CFGScale float32 `json:"cfg_scale"`
		Cells    int     `json:"cells"`
	}
	raw, err := os.ReadFile(filepath.Join(dir, "ref_more.json"))
	if err == nil {
		err = json.Unmarshal(raw, &all)
	}
	if err == nil {
		err = json.Unmarshal(all[name], &meta)
	}
	if err != nil {
		t.Fatalf("ref_more.json, %s: %v", name, err)
	}
	ref := e.load(filepath.Join(dir, "sampler_"+name+".safetensors"))
	p, err := LoadFLiToPipeline(e.repo, e.dev, FLiToLoadOptions{Checkpoint: name + ".ckpt", DINOv2: os.Getenv("LIGHT_FLITO_DINOV2"),
		Trellis: os.Getenv("LIGHT_FLITO_TRELLIS"), NoMatte: true})
	if err != nil {
		t.Fatal(err)
	}
	smp := p.DefaultSampler()
	t.Logf("%s on %v: Light's sampler %+v, the reference's %+v", name, e.dev, smp, meta)
	if smp.Method != meta.Method || smp.Steps != meta.Steps || (smp.CFGScale > 1) != (meta.CFGScale > 1) || smp.CFGScale > 1 && smp.CFGScale != meta.CFGScale {
		t.Fatalf("sampler %+v, the release's %+v", smp, meta)
	}

	// image tokens from the conditioning image
	cr := e.host(e.stages["cond_rgba"])
	S := p.Size
	rgbP, aP := make([]float32, 3*S*S), make([]float32, S*S)
	for i := range S * S {
		for c := range 3 {
			rgbP[c*S*S+i] = cr[i*4+c]
		}
		aP[i] = cr[i*4+3]
	}
	rt, _ := tensor.New(rgbP, []int{1, 3, S, S}, e.dev)
	at, _ := tensor.New(aP, []int{1, 1, S, S}, e.dev)
	cond, err := p.Model.Encoder.Encode(rt, at)
	if err != nil {
		t.Fatal(err)
	}
	e.rel("image tokens", e.host(cond), e.host(ref["cond"]), nil, 2e-3)

	steps := func(x *tensor.Tensor, from, to int) *tensor.Tensor {
		t.Helper()
		var y *tensor.Tensor
		var err error
		if p.Model.FM != nil {
			y, err = p.Model.FM.SampleSteps(x, e.toDev(ref["cond"]), smp, from, to)
		} else {
			y, err = p.Model.Generator.SampleSteps(x, e.toDev(ref["cond"]), smp.Steps, from, to)
		}
		if err != nil {
			t.Fatal(err)
		}
		return y
	}
	st := ref["states"]
	n, L, D := st.Dim(0), st.Dim(1), st.Dim(2)
	if n != smp.Steps+1 {
		t.Fatalf("%d reference states for %d steps", n, smp.Steps)
	}
	sv := e.host(st)
	state := func(i int) []float32 { return sv[i*L*D : (i+1)*L*D] }
	worst := 0.0
	for i := range smp.Steps {
		x, err := tensor.New(append([]float32(nil), state(i)...), []int{1, L, D}, e.dev)
		if err != nil {
			t.Fatal(err)
		}
		got := e.host(steps(x, i, i+1))
		e.rel("step "+strconv.Itoa(i+1)+" state", got, state(i+1), nil, 1e-3)
		worst = math.Max(worst, e.rel("step "+strconv.Itoa(i+1)+" update", got, state(i+1), state(i), 2e-3))
	}
	t.Logf("teacher-forced steps: worst update rel RMS %.2e", worst)

	// Light's whole run from the reference's noise. The samplers amplify
	// small changes (the teacher's 25 guided steps most), so the bar is
	// twice the distance the release's own run moves when its noise moves by
	// 3e-7 relative RMS (LIGHT_FLITO_PERTURB_REF: ref_flito_real_more.py's
	// out dir with FLITO_PERTURB=3e-7), at least 2e-3.
	bar := 2e-3
	if pd := os.Getenv("LIGHT_FLITO_PERTURB_REF"); pd != "" {
		pr := e.load(filepath.Join(pd, "sampler_"+name+".safetensors"))
		pv := e.host(pr["states"])
		nv := e.host(pr["noise"])
		if len(pv) != len(sv) {
			t.Fatalf("perturbed run: %d state values, want %d", len(pv), len(sv))
		}
		dn, _ := flitoDist(nv, state(0), nil)
		dp, mx := flitoDist(pv[smp.Steps*L*D:], state(smp.Steps), nil)
		t.Logf("the release's own run moves %.2e (max |diff| %.2e) when its noise moves %.2e", dp, mx, dn)
		bar = math.Max(bar, 2*dp)
	}
	x := steps(e.toDev(ref["noise"]), 0, smp.Steps)
	e.rel("free run: final state", e.host(x), state(smp.Steps), nil, bar)
	var std, mean float32
	if p.Model.FM != nil {
		std, mean = p.Model.FM.Cfg.LatentStd, p.Model.FM.Cfg.LatentMean
	} else {
		std, mean = p.Model.Generator.Cfg.LatentStd, p.Model.Generator.Cfg.LatentMean
	}
	lv := e.host(x)
	for i := range lv {
		lv[i] = lv[i]*std + mean
	}
	e.rel("free run: latents", lv, e.host(ref["latents"]), nil, bar)
	lat, err := tensor.New(lv, []int{1, L, D}, e.dev)
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range []struct {
		name string
		lat  *tensor.Tensor
	}{{"the reference's latents", e.toDev(ref["latents"])}, {"Light's latents", lat}} {
		ssl, err := p.Model.Voxel.Forward(c.lat)
		if err != nil {
			t.Fatal(err)
		}
		logits, err := p.SSDec.Forward(ssl)
		if err != nil {
			t.Fatal(err)
		}
		cells := mustOccupied(t, logits)
		t.Logf("cells from %s: %d, the reference %d", c.name, len(cells), meta.Cells)
		if d := math.Abs(float64(len(cells) - meta.Cells)); d > 0.005*float64(meta.Cells) {
			t.Errorf("cells from %s: %d, the reference %d", c.name, len(cells), meta.Cells)
		}
	}
}
