package models

import (
	"encoding/json"
	"math"
	"math/rand/v2"
	"os"
	"slices"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// TestFLiToMeshTinyMatchesRelease checks the mesh decoder against
// scripts/verify/ref_flito_mesh.py: the release's MeshDecoder_v2
// (sparse_impl "lito") and sdf_mesh's chain on seeded tiny weights, 30
// cells of a 16³ grid: the perceiver, both subdivide blocks, the FlexiCubes
// features, the box-extracted mesh (from Light's features and from the
// reference's) and the vertex colours baked from 200 Gaussians.
func TestFLiToMeshTinyMatchesRelease(t *testing.T) {
	const dir = "testdata/flito-tiny"
	var c struct {
		Grid   int `json:"grid"`
		Blocks int `json:"blocks"`
		Self   int `json:"self"`
		Heads  int `json:"heads"`
		Groups int `json:"groups"`
	}
	raw, err := os.ReadFile(dir + "/mesh_case.json")
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &c); err != nil {
		t.Fatal(err)
	}
	cpu := device.CPU()
	w, _, err := safetensors.LoadFiles([]string{dir + "/mesh.safetensors"}, cpu)
	if err != nil {
		t.Fatal(err)
	}
	ref, _, err := safetensors.LoadFiles([]string{dir + "/mesh_case.safetensors"}, cpu)
	if err != nil {
		t.Fatal(err)
	}
	dec, err := loadFLiToMeshDecoder(FLiToMeshConfig{Grid: c.Grid, Heads: c.Heads, Groups: c.Groups}, func(n string) (*tensor.Tensor, error) {
		t, ok := w[n]
		if !ok {
			return nil, os.ErrNotExist
		}
		return t, nil
	}, "pretrained_tokenizer.mesh_decoder.", c.Blocks, c.Self, cpu)
	if err != nil {
		t.Fatal(err)
	}
	cv := tensor.MustSlice[int32](ref["cells"])
	cells := make([][3]int32, len(cv)/3)
	for i := range cells {
		cells[i] = [3]int32{cv[3*i], cv[3*i+1], cv[3*i+2]}
	}
	s, err := dec.stages(ref["tokens"], cells)
	if err != nil {
		t.Fatal(err)
	}
	check := func(name string, got []float32, bar float64) {
		t.Helper()
		want := tensor.MustSlice[float32](ref[name])
		if len(got) != len(want) {
			t.Fatalf("%s: %d values, want %d", name, len(got), len(want))
		}
		rel, mx := relErr(got, want)
		t.Logf("%s: rel %.2e, max %.2e", name, rel, mx)
		if rel > bar {
			t.Errorf("%s: rel %.3g > %.3g", name, rel, bar)
		}
	}
	for _, x := range []struct {
		name string
		v    *tensor.Tensor
	}{{"query", s.Query}, {"perceived", s.Perceived}, {"up1", s.Up1}, {"up2", s.Up2}, {"feats", s.Feats}} {
		h, err := flitoHost(x.v)
		if err != nil {
			t.Fatal(err)
		}
		check(x.name, h, 1e-5)
	}
	fc := tensor.MustSlice[int32](ref["fine_coords"])
	if len(fc) != 3*s.Fine.N() {
		t.Fatalf("%d cubes, reference %d", s.Fine.N(), len(fc)/3)
	}
	for i, v := range s.Fine.Coords {
		if v != [3]int32{fc[3*i], fc[3*i+1], fc[3*i+2]} {
			t.Fatalf("cube %d at %v, reference %v", i, v, fc[3*i:3*i+3])
		}
	}
	cmpMesh := func(name string, verts []float32, faces []int32, tol float64) {
		t.Helper()
		wf := tensor.MustSlice[int32](ref["faces"])
		wv := tensor.MustSlice[float32](ref["vertices"])
		t.Logf("%s: %d vertices, %d faces (reference %d, %d)", name, len(verts)/3, len(faces)/3, len(wv)/3, len(wf)/3)
		if len(verts) != len(wv) || len(faces) != len(wf) {
			t.Fatalf("%s: counts differ", name)
		}
		diff := 0
		for i := range faces {
			if faces[i] != wf[i] {
				diff++
			}
		}
		if diff > 0 {
			t.Errorf("%s: %d of %d face indices differ", name, diff, len(faces))
		}
		var mx float64
		for i := range verts {
			mx = math.Max(mx, math.Abs(float64(verts[i]-wv[i])))
		}
		t.Logf("%s: vertices max %.2e", name, mx)
		if mx > tol {
			t.Errorf("%s: vertices differ by %.3g > %.3g", name, mx, tol)
		}
	}
	m, err := dec.Mesh(ref["tokens"], cells)
	if err != nil {
		t.Fatal(err)
	}
	cmpMesh("mesh", m.Vertices, m.Faces, 1e-5)
	ref2, err := FLiToFeaturesToMesh(s.Fine.Coords, tensor.MustSlice[float32](ref["feats"]), 4*c.Grid)
	if err != nil {
		t.Fatal(err)
	}
	cmpMesh("mesh from the reference features", ref2.Vertices, ref2.Faces, 1e-6)

	g := &FLiToGaussians{XYZ: tensor.MustSlice[float32](ref["g_xyz"]), SH: tensor.MustSlice[float32](ref["g_sh"]),
		Opacity: tensor.MustSlice[float32](ref["g_opacity"]), SHDegree: 3}
	check("rgb", FLiToVertexColors(tensor.MustSlice[float32](ref["vertices"]), g), 1e-6)
}

// The k-d tree's 8 nearest neighbours equal a brute-force search's, and
// FLiToCells inverts FLiToOccupied's cell centres.
func TestFLiToKNNAndCells(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	pts := make([][3]float64, 5000)
	for i := range pts {
		for d := range 3 {
			pts[i][d] = math.Round(rng.NormFloat64()*100) / 100 // with ties
		}
	}
	tree := newKDTree(pts)
	for range 300 {
		q := [3]float64{rng.NormFloat64(), rng.NormFloat64(), rng.NormFloat64()}
		h := tree.knn(q, 8, nil)
		d := make([]float64, len(pts))
		for i, p := range pts {
			d[i] = (p[0]-q[0])*(p[0]-q[0]) + (p[1]-q[1])*(p[1]-q[1]) + (p[2]-q[2])*(p[2]-q[2])
		}
		slices.Sort(d)
		got := make([]float64, len(h))
		for i, e := range h {
			got[i] = e.d2
		}
		slices.Sort(got)
		if !slices.Equal(got, d[:8]) {
			t.Fatalf("query %v: distances %v, brute force %v", q, got, d[:8])
		}
	}
	for _, G := range []int{16, 64} {
		var pts [][3]float32
		cw := 2 / float32(G)
		for _, c := range [][3]int32{{0, 0, 0}, {int32(G) - 1, 3, 7}, {5, int32(G) / 2, 1}} {
			pts = append(pts, [3]float32{(float32(c[0])+0.5)*cw - 1, (float32(c[1])+0.5)*cw - 1, (float32(c[2])+0.5)*cw - 1})
			if got := FLiToCells(pts[len(pts)-1:], G)[0]; got != c {
				t.Errorf("grid %d: cell %v from its centre, want %v", G, got, c)
			}
		}
	}
}
