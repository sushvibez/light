package models

import (
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// MeshFM on the released meshfm.pth against MeshFM's own code (scripts/
// verify/ref_meshfm_real.py). LIGHT_MESHFM_REF names its output folder and
// LIGHT_MESHFM_WEIGHTS the checkpoint; LIGHT_MESHFM_DEVICE picks cpu
// (default), cuda or webgpu. Each stage runs teacher-forced from the
// reference's own input (bar: max diff within 1e-3 of the stage's range),
// the voxel and plane cells must agree exactly, and the free run from the
// sampled points to the features within 2e-3 of their range.
func TestMeshFMRealMatchesRelease(t *testing.T) {
	dir := os.Getenv("LIGHT_MESHFM_REF")
	if dir == "" {
		t.Skip("LIGHT_MESHFM_REF not set")
	}
	ref, _, err := safetensors.LoadFiles([]string{filepath.Join(dir, "meshfm_real.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	dev := device.CPU()
	switch os.Getenv("LIGHT_MESHFM_DEVICE") {
	case "cuda":
		if dev, err = device.CUDA(0); err != nil {
			t.Fatal(err)
		}
	case "webgpu":
		if dev, err = device.WebGPU(0); err != nil {
			t.Fatal(err)
		}
	}
	vn, _, _, err := MeshFMNormalize(tensor.MustSlice[float64](ref["vertices"]))
	if err != nil {
		t.Fatal(err)
	}
	md := 0.0
	for i, w := range tensor.MustSlice[float64](ref["vertices_norm"]) {
		md = math.Max(md, math.Abs(vn[i]-w))
	}
	t.Logf("normalised vertices: max diff %.3g", md)
	if md > 1e-12 {
		t.Errorf("normalised vertices differ by %.3g", md)
	}
	var faces []int32
	for _, f := range tensor.MustSlice[int64](ref["faces"]) {
		faces = append(faces, int32(f))
	}
	points := tensor.MustSlice[float32](ref["points"])
	pts := MeshFMSurfacePoints(vn, faces, tensor.MustSlice[int64](ref["face_idx"]), tensor.MustSlice[float32](ref["uv"]))
	md = 0
	for i := range points {
		md = math.Max(md, math.Abs(float64(pts[i]-points[i])))
	}
	t.Logf("surface points from the sampler's draws: max diff %.3g", md)
	if md > 1e-6 {
		t.Errorf("surface points differ by %.3g", md)
	}
	pcx := meshfmPCX(points)
	coords := make([]float32, len(pcx))
	for i, x := range pcx {
		coords[i] = 2 * x
	}
	vox, _ := meshfmVoxelize(coords, meshfmVoxelRes)
	bad := 0
	for i, w := range tensor.MustSlice[int64](ref["vox_idx"]) {
		if vox[i] != w {
			bad++
		}
	}
	R := ref["scattered"].Dim(2)
	n := len(points) / 3
	cells := meshfmPlaneIndex(pcx, R)
	badCell := 0
	for i, w := range tensor.MustSlice[int64](ref["plane_idx"]) {
		if cells[i]-int64(i/n*R*R) != w {
			badCell++
		}
	}
	t.Logf("%d points: %d voxel cells and %d plane cells differ", n, bad, badCell)
	if bad > 0 || badCell > 0 {
		t.Errorf("%d voxel cells and %d plane cells differ", bad, badCell)
	}

	t0 := time.Now()
	m, err := LoadMeshFM(os.Getenv("LIGHT_MESHFM_WEIGHTS"), dev)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("loaded on %v in %.1f s: %+v", dev, time.Since(t0).Seconds(), m.Cfg)
	up := func(name string) *tensor.Tensor {
		x, err := ref[name].To(dev)
		if err != nil {
			t.Fatal(err)
		}
		return x
	}
	cmp := func(name string, got, want *tensor.Tensor, rel float64) {
		t.Helper()
		if got == nil {
			t.Fatalf("%s: nil", name)
		}
		if !got.Shape().Equal(want.Shape()) {
			t.Fatalf("%s: shape %v, want %v", name, got.Shape(), want.Shape())
		}
		g, err := got.To(device.CPU())
		if err == nil {
			g, err = g.Contiguous()
		}
		if err != nil {
			t.Fatal(err)
		}
		gv, wv := tensor.MustSlice[float32](g), tensor.MustSlice[float32](want)
		md, ma, ms, dot, gg, ww := 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
		for i := range gv {
			a, b := float64(gv[i]), float64(wv[i])
			md, ms = math.Max(md, math.Abs(a-b)), ms+math.Abs(a-b)
			ma = math.Max(ma, math.Abs(b))
			dot, gg, ww = dot+a*b, gg+a*a, ww+b*b
		}
		t.Logf("%s: max diff %.3g, mean %.3g (max |ref| %.3g), cosine %.7f", name, md, ms/float64(len(gv)), ma, dot/math.Sqrt(gg*ww))
		if md > rel*ma {
			t.Errorf("%s differs by %.3g, bar %.3g", name, md, rel*ma)
		}
	}
	C := ref["scattered"].Dim(1)
	rolled := func(o *iop, x *tensor.Tensor) *tensor.Tensor { // (3, C, R, R) -> (1, C, 3R, R)
		c := x.Dim(1)
		return o.reshape(meshfmCont(o, o.perm(x, 1, 0, 2, 3)), 1, c, 3*R, R)
	}
	stacked := func(o *iop, x *tensor.Tensor) *tensor.Tensor { // (1, C, 3R, R) -> (3, C, R, R)
		c := x.Dim(1)
		return o.reshape(meshfmCont(o, o.perm(o.reshape(x, c, 3, R, R), 1, 0, 2, 3)), 3, c, R, R)
	}
	o := &iop{}
	feat, _ := m.pointFeatures(o, points)
	if o.err != nil {
		t.Fatal(o.err)
	}
	cmp("point features (from the points)", feat, ref["point_feat"], 1e-3)
	sc := stacked(o, m.scatterPlanes(o, up("point_feat"), pcx))
	if o.err != nil {
		t.Fatal(o.err)
	}
	cmp("scattered planes (from its point features)", sc, ref["scattered"], 1e-3)
	un := stacked(o, m.unet(o, rolled(o, up("scattered"))))
	if o.err != nil {
		t.Fatal(o.err)
	}
	cmp("UNet planes (from its scattered planes)", un, ref["unet"], 1e-3)
	if un.Dim(1) != C {
		t.Fatalf("UNet width %d, want %d", un.Dim(1), C)
	}
	tri := m.transformer(o, up("unet"))
	if o.err != nil {
		t.Fatal(o.err)
	}
	cmp("triplane (transformer from its UNet planes)", tri, ref["triplane"], 1e-3)
	queries := tensor.MustSlice[float32](ref["queries"])
	f, err := m.Query(up("triplane"), queries)
	if err != nil {
		t.Fatal(err)
	}
	cmp("features (from its triplane)", f, ref["features"], 1e-3)

	// Free run: the sampled points to the features.
	feat, sc, un, tri, f, o = nil, nil, nil, nil, nil, nil
	t1 := time.Now()
	tri, err = m.Encode(points)
	if err == nil {
		_, err = tri.To(device.CPU()) // wait for the device
	}
	if err != nil {
		t.Fatal(err)
	}
	enc := time.Since(t1)
	t2 := time.Now()
	f, err = m.Query(tri, queries)
	if err == nil {
		_, err = f.To(device.CPU())
	}
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("free run on %v: encode %d points %.2f s, query %d points %.2f s", dev, n, enc.Seconds(), len(queries)/3, time.Since(t2).Seconds())
	cmp("free-run triplane", tri, ref["triplane"], 2e-3)
	cmp("free-run features", f, ref["features"], 2e-3)
	if b, err := os.ReadFile("/proc/self/status"); err == nil {
		for _, l := range strings.Split(string(b), "\n") {
			if strings.HasPrefix(l, "VmHWM") {
				t.Logf("peak host memory of the test process (reference tensors included): %s", strings.TrimSpace(strings.TrimPrefix(l, "VmHWM:")))
			}
		}
	}
}
