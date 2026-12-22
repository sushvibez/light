package diffusion

import (
	"image/png"
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/tensor"
)

// TestTrellis2RealMatchesReference replays scripts/verify/ref_trellis2_real.py
// (TRELLIS.2's own pipeline on microsoft/TRELLIS.2-4B, BF16 flows and F16
// decoders on CUDA, the official compiled backends) with Light on CUDA
// (Storage16: BF16 flows, F16 decoders and DINOv3, F32 compute), stage by
// stage. Each stage starts from the reference's inputs (its noise, its
// voxels, its upstream latents), because hard decisions (occupancy,
// subdivision) at BF16 can flip a few voxels and a stage fed Light's own
// voxels would not line up with the reference's noise:
//
//   - get_cond at 512 and 1024 pixels from the preprocessed crop
//     (input.png): DINOv3 tokens, relative RMS <= 2e-2 (realTolEmbeds)
//   - the sparse structure from the recorded noise: the sampled latent
//     <= 8e-2 (realTolLatents, 12 steps of CFG 7.5), the occupancy logits
//     reported, the occupied voxels' IoU >= 0.97
//   - the cascade's LR latent on the reference's voxels <= 8e-2, the shape
//     decoder's upsampling of the reference's LR latent: IoU >= 0.95
//   - the HR shape latent and the texture latent on the reference's
//     voxels <= 8e-2
//   - the shape decoder on the reference's latent: final voxels IoU >=
//     0.95, mesh vertex and face counts within 5%
//   - the texture decoder: voxels IoU >= 0.95, PBR values on the common
//     voxels <= 8e-2
//
// LIGHT_PORT_TOL_SCALE multiplies the relative-RMS bars. Writes
// light.json beside the reference.
//
//	LIGHT_TRELLIS2_REF=<out>/trellis2 [LIGHT_TRELLIS2_PIPE=<folder or repo>] \
//	  go test ./diffusion -run TestTrellis2RealMatchesReference -v -timeout 60m
func TestTrellis2RealMatchesReference(t *testing.T) {
	r := newImageReal(t, "trellis2", "LIGHT_TRELLIS2_REF", "LIGHT_TRELLIS2_PIPE")
	typ := r.RawString("type")
	p, err := LoadTrellis2Pipeline(r.repo, r.dev, Trellis2LoadOptions{Type: typ, Storage16: true})
	if err != nil {
		t.Fatal(err)
	}
	r.Loaded()
	plan := Trellis2Plans[p.Type]
	ssO, shO, txO := p.SSSampler, p.ShapeSample, p.TexSample
	ssO.Steps, shO.Steps, txO.Steps = r.RawInt("ss_steps", ssO.Steps), r.RawInt("shape_steps", shO.Steps), r.RawInt("tex_steps", txO.Steps)
	tol := portTol(realTolLatents)
	stageS := map[string]float64{}
	timed := func(name string, f func()) {
		t0 := time.Now()
		f()
		r.Step(len(r.marks), nil)
		stageS[name] = time.Since(t0).Seconds()
		t.Logf("%s: %.1f s", name, stageS[name])
	}

	// Conditioning from the crop TRELLIS.2 preprocessed.
	f, err := os.Open(filepath.Join(r.dir, "input.png"))
	if err != nil {
		t.Fatal(err)
	}
	crop, err := png.Decode(f)
	f.Close()
	if err != nil {
		t.Fatal(err)
	}
	cond := func(S int, key string) {
		px, _, err := trellisPixels(crop, S)
		if err != nil {
			t.Fatal(err)
		}
		c, err := p.Condition(px, S)
		if err != nil {
			t.Fatal(err)
		}
		r.Compare("DINOv3 tokens at "+key, c, key, portTol(realTolEmbeds))
	}
	timed("cond", func() {
		cond(plan.CondLR, "cond_lr")
		if plan.CondHR != plan.CondLR {
			cond(plan.CondHR, "cond_hr")
		}
	})
	condLR, condHR := r.Noise("cond_lr"), r.Noise("cond_hr")

	// The sparse structure.
	timed("sparse structure", func() {
		lat, logits, coords, err := p.SampleSparseStructure(condLR, trellis2RealF32(t, r, "ss.noise"), plan.SSRes, ssO)
		if err != nil {
			t.Fatal(err)
		}
		r.Compare("sparse-structure latent", lat, "ss.latent", tol)
		r.Compare("occupancy logits", logits, "ss.logits", 0)
		trellis2RealIoU(t, r, "sparse structure", trellis2Drop(coords), "ss.coords", 0.97)
	})

	// The shape latents on the reference's voxels.
	hrGrid := trellis2RealGrid(t, r, "cas.coords_hr")
	shapeFlow := p.ShapeFlows[plan.Shape]
	if plan.LRRes > 0 {
		timed("shape LR", func() {
			g := trellis2RealGrid(t, r, "ss.coords")
			lr, err := p.SampleSLat(p.ShapeFlows[plan.ShapeLR], g, condLR, trellis2RealF32(t, r, "cas.noise_lr"), shO)
			if err != nil {
				t.Fatal(err)
			}
			r.Compare("LR shape latent", lr, "cas.slat_lr", tol)
			up, err := p.ShapeDec.Upsample(g, r.Noise("cas.slat_lr"), 4)
			if err != nil {
				t.Fatal(err)
			}
			trellis2RealIoU(t, r, "upsampled voxels", up.Coords, "cas.up_coords", 0.95)
		})
	}
	condShape := condHR
	if plan.CondHR == plan.CondLR {
		condShape = condLR
	}
	timed("shape", func() {
		s, err := p.SampleSLat(shapeFlow, hrGrid, condShape, trellis2RealF32(t, r, "cas.noise_hr"), shO)
		if err != nil {
			t.Fatal(err)
		}
		r.Compare("shape latent", s, "cas.slat", tol)
	})
	shape := r.Noise("cas.slat")
	timed("texture", func() {
		tx, err := p.SampleTexSLat(p.TexFlows[plan.Tex], hrGrid, condShape, shape, trellis2RealF32(t, r, "tex.noise"), txO)
		if err != nil {
			t.Fatal(err)
		}
		r.Compare("texture latent", tx, "tex.slat", tol)
	})

	// The decoders on the reference's latents.
	res := r.RawInt("res", plan.Res)
	var subs []models.Trellis2Subdivision
	timed("decode shape", func() {
		_, out, s, m, err := p.DecodeShape(hrGrid, shape, res)
		if err != nil {
			t.Fatal(err)
		}
		subs = s
		trellis2RealIoU(t, r, "shape decoder voxels", out.Coords, "sdec.coords", 0.95)
		for _, c := range []struct {
			what      string
			got, want int
		}{{"mesh vertices", m.NumVertices(), r.RawInt("mesh_vertices", 0)}, {"mesh faces", m.NumFaces(), r.RawInt("mesh_faces", 0)}} {
			d := math.Abs(float64(c.got-c.want)) / math.Max(1, float64(c.want))
			t.Logf("%s: %d, reference %d (%.2f%%)", c.what, c.got, c.want, 100*d)
			if d > 0.05 {
				t.Errorf("%s: %d, reference %d", c.what, c.got, c.want)
			}
		}
	})
	timed("decode texture", func() {
		attrs, g, err := p.DecodeTex(hrGrid, r.Noise("tex.slat"), subs)
		if err != nil {
			t.Fatal(err)
		}
		trellis2RealIoU(t, r, "texture voxels", g.Coords, "tdec.coords", 0.95)
		// PBR values on the voxels both have.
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
	r.Generated()
	r.results["stage_s"] = stageS
	r.Finish(nil)
}

// trellis2RealF32 is a reference tensor as host F32 values.
func trellis2RealF32(t *testing.T, r *imageReal, key string) []float32 {
	t.Helper()
	x := r.Ref(key)
	if x == nil {
		t.Fatalf("no %s in the reference", key)
	}
	v, err := hostF32(x)
	if err != nil {
		t.Fatal(err)
	}
	return v
}

// trellis2RealCoords reads (N, 4) voxels (saved as I64 by save()).
func trellis2RealCoords(t *testing.T, r *imageReal, key string) [][4]int32 {
	t.Helper()
	x := r.Ref(key)
	if x == nil || x.Rank() != 2 || x.Dim(1) != 4 {
		t.Fatalf("reference %s missing or not (N, 4)", key)
	}
	out := make([][4]int32, x.Dim(0))
	switch x.DType() {
	case dtype.I64:
		v := tensor.MustSlice[int64](x)
		for i := range out {
			for k := range 4 {
				out[i][k] = int32(v[4*i+k])
			}
		}
	case dtype.I32:
		v := tensor.MustSlice[int32](x)
		for i := range out {
			copy(out[i][:], v[4*i:4*i+4])
		}
	default:
		t.Fatalf("reference %s is %v", key, x.DType())
	}
	return out
}

func trellis2RealGrid(t *testing.T, r *imageReal, key string) *models.TrellisGrid {
	t.Helper()
	g, err := models.NewTrellisGrid(trellis2RealCoords(t, r, key), r.dev)
	if err != nil {
		t.Fatal(err)
	}
	return g
}

func trellis2Drop(c [][4]int32) [][3]int32 {
	out := make([][3]int32, len(c))
	for i, v := range c {
		out[i] = [3]int32{v[1], v[2], v[3]}
	}
	return out
}

// trellis2RealIoU compares voxel sets: intersection over union, failing
// below min.
func trellis2RealIoU(t *testing.T, r *imageReal, what string, got [][3]int32, key string, min float64) {
	t.Helper()
	want := map[[3]int32]bool{}
	for _, c := range trellis2RealCoords(t, r, key) {
		want[[3]int32{c[1], c[2], c[3]}] = true
	}
	inter := 0
	seen := map[[3]int32]bool{}
	for _, c := range got {
		if !seen[c] && want[c] {
			inter++
		}
		seen[c] = true
	}
	union := len(seen) + len(want) - inter
	iou := float64(inter) / math.Max(1, float64(union))
	t.Logf("%s: %d voxels, reference %d, IoU %.4f", what, len(seen), len(want), iou)
	r.results[key+".iou"] = iou
	if iou < min {
		t.Errorf("%s: IoU %.4f < %.2f", what, iou, min)
	}
}

func trellis2RealRel(t *testing.T, what string, got, want []float32, tol float64) {
	t.Helper()
	var d2, w2 float64
	for i := range got {
		d := float64(got[i]) - float64(want[i])
		d2, w2 = d2+d*d, w2+float64(want[i])*float64(want[i])
	}
	rel := math.Sqrt(d2 / math.Max(w2, 1e-30))
	t.Logf("%s: %d values, relative RMS %.3g", what, len(got), rel)
	if len(got) == 0 || !(rel <= tol) {
		t.Errorf("%s: relative RMS %.3g > %.3g (%d values)", what, rel, tol, len(got))
	}
}
