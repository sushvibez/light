package models

import (
	"github.com/sushvibez/light/internal/testfix"
	"math"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/tensor"
)

func anigenSlice(t *tensor.Tensor) []float32 { return tensor.MustSlice[float32](t) }

func anigenCoords3(v []float32) [][3]int32 {
	c := make([][3]int32, len(v)/3)
	for i := range c {
		c[i] = [3]int32{int32(v[3*i]), int32(v[3*i+1]), int32(v[3*i+2])}
	}
	return c
}

// AniGen's SLat decoder on a tiny AniGenElasticSLatMeshDecoder in the
// release layout (scripts/verify/ref_anigen_dec.py: AniGen's own modules,
// plain-PyTorch pytorch3d knn / ball_query): the network outputs (mesh and
// skin cube features, skeleton features), then — from the reference's own
// features, so FlexiCubes' and the grouping's discrete choices see the same
// inputs — the mesh (vertices, faces, colours, skin features), the skeleton
// votes, the mean-shift grouping and per-joint skin features, the skin
// weights; and mean_shift_grouping on a synthetic set with real clusters.
// CPU and WebGPU.
func TestAniGenSLatDecoderTinyMatchesReference(t *testing.T) {
	testfix.Need(t)
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	for _, dev := range devs {
		t.Run(dev.String(), func(t *testing.T) {
			ref, up, cmp := anigenRefCmp(t, "testdata/anigen-dec.safetensors", dev)
			host := func(name string, got []float32, tol float64) {
				t.Helper()
				x, err := tensor.New(got, []int{len(got)}, device.CPU())
				if err != nil {
					t.Fatal(err)
				}
				cmp(name, x, tol)
			}
			m, err := LoadAniGenSLatDecoder(testfix.Path("testdata/anigen-tiny/slat_dae"), dev)
			if err != nil {
				t.Fatal(err)
			}
			g, err := NewTrellisGrid(anigenCoords(t, ref["coords"]), dev)
			if err != nil {
				t.Fatal(err)
			}
			gs, err := NewTrellisGrid(anigenCoords(t, ref["coords_skl"]), dev)
			if err != nil {
				t.Fatal(err)
			}
			d, err := m.Forward(g, gs, up("x"), up("x_skl"))
			if err != nil {
				t.Fatal(err)
			}
			fine := anigenSlice(ref["fine"])
			for i, c := range d.Fine.Coords {
				if [3]float32{float32(c[0]), float32(c[1]), float32(c[2])} != [3]float32(fine[3*i:3*i+3]) {
					t.Fatalf("fine cube %d at %v, want %v", i, c, fine[3*i:3*i+3])
				}
			}
			cmp("feats", d.Feats, 1e-4)
			cmp("skl", d.Skl, 1e-4)

			// The host stages from the reference features.
			msh, err := AniGenFeaturesToMesh(anigenCoords3(fine), anigenSlice(ref["feats"]), m.MeshResolution(), 4, true)
			if err != nil {
				t.Fatal(err)
			}
			if msh.NumVertices() != ref["mesh.vertices"].Dim(0) || len(msh.Faces) != 3*ref["mesh.faces"].Dim(0) {
				t.Fatalf("mesh: %d vertices, %d faces, want %d, %d", msh.NumVertices(), len(msh.Faces)/3,
					ref["mesh.vertices"].Dim(0), ref["mesh.faces"].Dim(0))
			}
			host("mesh.vertices", msh.Vertices, 1e-5)
			faces := make([]float32, len(msh.Faces))
			for i, f := range msh.Faces {
				faces[i] = float32(f)
			}
			host("mesh.faces", faces, 0)
			host("mesh.colors", msh.Colors, 1e-5)
			host("mesh.skin", msh.SkinFeats, 1e-5)

			skl, err := AniGenFeaturesToSkeleton(anigenCoords3(anigenSlice(ref["coords_skl"])), anigenSlice(ref["skl"]), m.Args.Resolution, 4, true, true)
			if err != nil {
				t.Fatal(err)
			}
			skl.Group()
			host("skl.positions", skl.Positions, 1e-6)
			host("skl.joints", skl.Joints, 1e-6)
			host("skl.parents", skl.Parents, 1e-6)
			host("skl.conf_j", skl.ConfJ, 1e-6)
			host("skl.conf_p", skl.ConfP, 1e-6)
			host("skl.skin", skl.SkinFeats, 1e-6)
			host("skl.joints_grouped", skl.JointsGrouped, 1e-6)
			pg := make([]float32, len(skl.ParentsGrouped))
			for i, p := range skl.ParentsGrouped {
				pg[i] = float32(p)
			}
			host("skl.parents_grouped", pg, 0)
			host("skl.skin_joints", skl.JointSkin, 1e-5)
			w, err := m.SkinDec.Weights(anigenSlice(ref["mesh.skin"]), anigenSlice(ref["skl.skin_joints"]), skl.ParentsGrouped)
			if err != nil {
				t.Fatal(err)
			}
			host("skin_pred", w, 1e-5)
			M := skl.NumJoints()
			for v := 0; v < len(w)/M; v++ {
				s := 0.0
				for j := range M {
					s += float64(w[v*M+j])
				}
				if math.Abs(s-1) > 1e-5 {
					t.Fatalf("vertex %d weights sum to %g", v, s)
				}
			}

			gj, gp := AniGenMeanShiftGroup(anigenSlice(ref["group.joints"]), anigenSlice(ref["group.parents"]),
				anigenSlice(ref["group.conf_j"]), anigenSlice(ref["group.conf_p"]))
			host("group.out_joints", gj, 1e-6)
			gpf := make([]float32, len(gp))
			for i, p := range gp {
				gpf[i] = float32(p)
			}
			host("group.out_parents", gpf, 0)
		})
	}
}
