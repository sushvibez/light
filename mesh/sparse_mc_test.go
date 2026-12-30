package mesh

import (
	"math"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// A sparse sphere SDF through Direct3D-V3's own surface_cells + get_mesh
// (scripts/verify/ref_direct3d.py).
func TestSparseMarchingCubesMatchesDirect3D(t *testing.T) {
	ref, _, err := safetensors.LoadFiles([]string{"../models/testdata/direct3d-tiny/ref.safetensors"}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	pc := tensor.MustSlice[int32](ref["mc_patches"])
	patches := make([][3]int32, len(pc)/3)
	for i := range patches {
		patches[i] = [3]int32{pc[3*i], pc[3*i+1], pc[3*i+2]}
	}
	// The patches out of order: the cells must still come in key order.
	patches[0], patches[len(patches)-1] = patches[len(patches)-1], patches[0]
	sdf := append([]float32(nil), tensor.MustSlice[float32](ref["mc_sdf"])...)
	for i := range 8 {
		sdf[i], sdf[len(sdf)-8+i] = sdf[len(sdf)-8+i], sdf[i]
	}
	m, err := SparseMarchingCubes(sdf, patches, 16, 2, 0.1)
	if err != nil {
		t.Fatal(err)
	}
	wv, wf := tensor.MustSlice[float32](ref["mc_vertices"]), tensor.MustSlice[int32](ref["mc_faces"])
	if len(m.Vertices) != len(wv) || len(m.Faces) != len(wf) {
		t.Fatalf("%d vertices / %d faces, want %d / %d", m.NumVertices(), m.NumFaces(), len(wv)/3, len(wf)/3)
	}
	for i := range wf {
		if m.Faces[i] != wf[i] {
			t.Fatalf("face index %d: %d, want %d", i, m.Faces[i], wf[i])
		}
	}
	md := 0.0
	for i := range wv {
		md = math.Max(md, math.Abs(float64(m.Vertices[i]-wv[i])))
	}
	t.Logf("%d vertices, %d faces, vertex max diff %.3g", m.NumVertices(), m.NumFaces(), md)
	if md > 1e-6 {
		t.Errorf("vertices differ by %.3g", md)
	}
}

// FillHoleLoops closes a square hole of a cube's surface with two triangles
// and leaves a closed surface alone.
func TestFillHoleLoopsCube(t *testing.T) {
	v := []float32{0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1}
	f := []int32{0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 1, 2, 6, 1, 6, 5, 2, 3, 7, 2, 7, 6, 3, 0, 4, 3, 4, 7}
	closed := &Mesh{Vertices: v, Faces: f}
	if out, n := FillHoleLoops(closed, 0.3); n != 0 || out.NumFaces() != 12 {
		t.Fatalf("closed cube: %d loops filled, %d faces", n, out.NumFaces())
	}
	open := &Mesh{Vertices: v, Faces: f[6:]}
	out, n := FillHoleLoops(open, 0)
	if n != 1 || out.NumFaces() != 12 || !Watertight(out) {
		t.Fatalf("open cube: %d loops, %d faces, watertight %v", n, out.NumFaces(), Watertight(out))
	}
	if _, n := FillHoleLoops(open, 0.5); n != 0 {
		t.Fatalf("edge limit 0.5: %d loops filled", n)
	}
}
