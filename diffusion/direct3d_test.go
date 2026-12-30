package diffusion

import (
	"math"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/mesh"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// The encoder's resize against torch's F.interpolate(bicubic, antialias)
// (scripts/verify/ref_direct3d.py).
func TestDirect3DResizeMatchesTorch(t *testing.T) {
	ref, _, err := safetensors.LoadFiles([]string{"../models/testdata/direct3d-tiny/ref.safetensors"}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	src := tensor.MustSlice[float32](ref["aa_src"])
	for _, n := range []int{32, 16} {
		got := direct3dResizeBicubicAA(src, 3, 48, n)
		want := tensor.MustSlice[float32](ref[map[int]string{32: "aa_32", 16: "aa_16"}[n]])
		md := 0.0
		for i := range want {
			md = math.Max(md, math.Abs(float64(got[i]-want[i])))
		}
		t.Logf("48 -> %d: max diff %.3g", n, md)
		if md > 1e-5 {
			t.Errorf("48 -> %d differs by %.3g", n, md)
		}
	}
}

// mesh_patches of a closed box: its surface shell of patches, the inside
// empty, and the budget shrinking the mesh.
func TestDirect3DMeshPatchesBox(t *testing.T) {
	v := []float32{0, 0, 0, 2, 0, 0, 2, 1, 0, 0, 1, 0, 0, 0, 1, 2, 0, 1, 2, 1, 1, 0, 1, 1}
	f := []int32{0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 1, 2, 6, 1, 6, 5, 2, 3, 7, 2, 7, 6, 3, 0, 4, 3, 4, 7}
	box := &mesh.Mesh{Vertices: v, Faces: f}
	c, err := Direct3DMeshPatches(box, 64, 4, 1<<20)
	if err != nil {
		t.Fatal(err)
	}
	set := map[[3]int32]bool{}
	for _, p := range c {
		set[p] = true
	}
	// x spans [-0.475, 0.475] · 63 + 31.5 voxels: patches 0 .. 15 on x.
	if !set[[3]int32{0, 8, 8}] || !set[[3]int32{15, 8, 8}] || set[[3]int32{8, 8, 8}] {
		t.Errorf("box shell: %d patches, faces %v %v, inside %v", len(c), set[[3]int32{0, 8, 8}], set[[3]int32{15, 8, 8}], set[[3]int32{8, 8, 8}])
	}
	for i := 1; i < len(c); i++ {
		a, b := c[i-1], c[i]
		if a[0] > b[0] || a[0] == b[0] && (a[1] > b[1] || a[1] == b[1] && a[2] >= b[2]) {
			t.Fatalf("patches not in x, y, z order at %d", i)
		}
	}
	small, err := Direct3DMeshPatches(box, 64, 4, len(c)-50)
	if err != nil {
		t.Fatal(err)
	}
	if len(small) > len(c)-50 {
		t.Errorf("budget %d: %d patches", len(c)-50, len(small))
	}
	t.Logf("box: %d patches, %d under the budget", len(c), len(small))
}
