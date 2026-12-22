package models

import (
	"github.com/sushvibez/light/internal/testfix"
	"math"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// TestMeshFMMatchesReference runs MeshFM with tiny random weights against
// MeshFM's own code (scripts/verify/ref_meshfm.py): mesh normalisation and
// surface sampling (from the saved draws), the voxel and plane cells, the
// PVConv point features, the scattered and UNet-refined triplanes, the
// transformer's output triplane and the features at query points. CPU and
// WebGPU.
func TestMeshFMMatchesReference(t *testing.T) {
	testfix.Need(t)
	var dir = testfix.Path("testdata/meshfm-tiny/")
	ref, _, err := safetensors.LoadFiles([]string{dir + "ref.safetensors"}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}

	// Host geometry.
	vn, _, _, err := MeshFMNormalize(tensor.MustSlice[float64](ref["vertices"]))
	if err != nil {
		t.Fatal(err)
	}
	for i, w := range tensor.MustSlice[float64](ref["vertices_norm"]) {
		if math.Abs(vn[i]-w) > 1e-12 {
			t.Fatalf("normalised vertex value %d: %v, want %v", i, vn[i], w)
		}
	}
	var faces []int32
	for _, f := range tensor.MustSlice[int64](ref["faces"]) {
		faces = append(faces, int32(f))
	}
	pts := MeshFMSurfacePoints(vn, faces, tensor.MustSlice[int64](ref["face_idx"]), tensor.MustSlice[float32](ref["uv"]))
	want := tensor.MustSlice[float32](ref["points"])
	md := 0.0
	for i := range want {
		md = math.Max(md, math.Abs(float64(pts[i]-want[i])))
	}
	t.Logf("surface points: max diff %.3g", md)
	if md > 1e-6 {
		t.Errorf("surface points differ by %.3g", md)
	}
	points := want // the network runs on the reference's exact points
	pcx := meshfmPCX(points)
	coords := make([]float32, len(pcx))
	for i, x := range pcx {
		coords[i] = 2 * x
	}
	vox, _ := meshfmVoxelize(coords, meshfmVoxelRes)
	badVox := 0
	for i, w := range tensor.MustSlice[int64](ref["vox_idx"]) {
		if vox[i] != w {
			badVox++
		}
	}
	if badVox > 0 {
		t.Errorf("%d of %d voxel cells differ", badVox, len(vox))
	}
	R := ref["scattered"].Dim(2)
	cells := meshfmPlaneIndex(pcx, R)
	n := len(points) / 3
	badCell := 0
	for i, w := range tensor.MustSlice[int64](ref["plane_idx"]) { // (3, N), per plane
		if cells[i]-int64(i/n*R*R) != w {
			badCell++
		}
	}
	if badCell > 0 {
		t.Errorf("%d of %d plane cells differ", badCell, len(cells))
	}

	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	cmp := func(t *testing.T, name string, got, want *tensor.Tensor, tol float64) {
		t.Helper()
		if got == nil {
			t.Fatalf("%s: nil", name)
		}
		if !got.Shape().Equal(want.Shape()) {
			t.Fatalf("%s: shape %v, want %v", name, got.Shape(), want.Shape())
		}
		g, err := got.To(device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		if g, err = g.Contiguous(); err != nil {
			t.Fatal(err)
		}
		gv, wv := tensor.MustSlice[float32](g), tensor.MustSlice[float32](want)
		md, ma := 0.0, 0.0
		for i := range gv {
			md = math.Max(md, math.Abs(float64(gv[i]-wv[i])))
			ma = math.Max(ma, math.Abs(float64(wv[i])))
		}
		t.Logf("%s: max diff %.3g (max |ref| %.3g)", name, md, ma)
		if md > tol {
			t.Errorf("%s differs by %.3g", name, md)
		}
	}
	// stacked turns a rolled (1, C, 3R, R) triplane into (3, C, R, R).
	stacked := func(o *iop, x *tensor.Tensor) *tensor.Tensor {
		if o.err != nil {
			return nil
		}
		C := x.Dim(1)
		return o.reshape(o.perm(o.reshape(x, C, 3, R, R), 1, 0, 2, 3), 3, C, R, R)
	}
	for _, dev := range devs {
		t.Run(dev.String(), func(t *testing.T) {
			m, err := LoadMeshFM(dir+"model.safetensors", dev)
			if err != nil {
				t.Fatal(err)
			}
			if m.Cfg.Resolution != R || m.Cfg.Heads != 4 || len(m.layers) != 2 || len(m.unetDown) != 3 {
				t.Fatalf("config %+v, %d layers, %d down blocks", m.Cfg, len(m.layers), len(m.unetDown))
			}
			o := &iop{}
			feat, pcx := m.pointFeatures(o, points)
			sc := m.scatterPlanes(o, feat, pcx)
			un := m.unet(o, sc)
			sc3, un3 := stacked(o, sc), stacked(o, un)
			if o.err != nil {
				t.Fatal(o.err)
			}
			cmp(t, "point features", feat, ref["point_feat"], 1e-4)
			cmp(t, "scattered planes", sc3, ref["scattered"], 1e-4)
			cmp(t, "unet planes", un3, ref["unet"], 1e-4)
			tri, err := m.Encode(points)
			if err != nil {
				t.Fatal(err)
			}
			cmp(t, "triplane", tri, ref["triplane"], 1e-4)
			f, err := m.Query(tri, tensor.MustSlice[float32](ref["queries"]))
			if err != nil {
				t.Fatal(err)
			}
			cmp(t, "features", f, ref["features"], 1e-4)
		})
	}
}

// TestMeshFMSampleSurface checks Light's own surface sampler: points on
// the mesh's triangles, reproducible from the seed, and a point cloud
// subsampled without repeats.
func TestMeshFMSampleSurface(t *testing.T) {
	// A unit square in z = 0 as three triangles of areas 1/2, 3/8, 1/8 (the
	// last one is x < y/4).
	vn := []float64{0, 0, 0, 1, 0, 0, 1, 1, 0, 0.25, 1, 0, 0, 1, 0}
	faces := []int32{0, 1, 2, 0, 2, 3, 0, 3, 4}
	a, err := MeshFMSampleSurface(vn, faces, 4000, 7)
	if err != nil {
		t.Fatal(err)
	}
	b, _ := MeshFMSampleSurface(vn, faces, 4000, 7)
	left := 0
	for i := range 4000 {
		x, y, z := a[3*i], a[3*i+1], a[3*i+2]
		if x < 0 || x > 1 || y < 0 || y > 1 || z != 0 {
			t.Fatalf("point %d (%v, %v, %v) off the square", i, x, y, z)
		}
		if a[3*i] != b[3*i] || a[3*i+1] != b[3*i+1] {
			t.Fatal("same seed, different points")
		}
		if x < 0.25*y { // inside triangle (0, 3, 4): area 1/8
			left++
		}
	}
	if frac := float64(left) / 4000; math.Abs(frac-0.125) > 0.03 {
		t.Errorf("%.3f of the points in a triangle of 1/8 of the area", frac)
	}
	pc, err := MeshFMSampleSurface(vn, nil, 3, 1)
	if err != nil || len(pc) != 9 {
		t.Fatalf("point cloud subsample: %v %d", err, len(pc))
	}
	seen := map[[3]float32]bool{}
	for i := range 3 {
		k := [3]float32{pc[3*i], pc[3*i+1], pc[3*i+2]}
		if seen[k] {
			t.Errorf("vertex %v drawn twice", k)
		}
		seen[k] = true
	}
}
