package mesh

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

type glbDoc struct {
	Nodes []struct {
		Name        string    `json:"name"`
		Mesh        *int      `json:"mesh"`
		Skin        *int      `json:"skin"`
		Translation []float64 `json:"translation"`
		Children    []int     `json:"children"`
	} `json:"nodes"`
	Scenes []struct {
		Nodes []int `json:"nodes"`
	} `json:"scenes"`
	Skins []struct {
		IBM      int   `json:"inverseBindMatrices"`
		Joints   []int `json:"joints"`
		Skeleton int   `json:"skeleton"`
	} `json:"skins"`
	Meshes []struct {
		Primitives []struct {
			Attributes map[string]int `json:"attributes"`
			Indices    int            `json:"indices"`
		} `json:"primitives"`
	} `json:"meshes"`
	Accessors []struct {
		BufferView    int    `json:"bufferView"`
		ComponentType int    `json:"componentType"`
		Count         int    `json:"count"`
		Type          string `json:"type"`
	} `json:"accessors"`
	BufferViews []struct {
		ByteOffset int `json:"byteOffset"`
		ByteLength int `json:"byteLength"`
	} `json:"bufferViews"`
}

// parseGLB splits a GLB into its JSON document and BIN chunk.
func parseGLB(t *testing.T, b []byte) (*glbDoc, []byte) {
	t.Helper()
	le := binary.LittleEndian
	if len(b) < 20 || le.Uint32(b) != glbMagic || le.Uint32(b[4:]) != 2 || int(le.Uint32(b[8:])) != len(b) {
		t.Fatalf("not a GLB 2.0 file of %d bytes", len(b))
	}
	jl := int(le.Uint32(b[12:]))
	if le.Uint32(b[16:]) != glbChunkJSON {
		t.Fatal("first chunk is not JSON")
	}
	var d glbDoc
	if err := json.Unmarshal(b[20:20+jl], &d); err != nil {
		t.Fatal(err)
	}
	r := b[20+jl:]
	if le.Uint32(r[4:]) != glbChunkBIN {
		t.Fatal("second chunk is not BIN")
	}
	return &d, r[8 : 8+le.Uint32(r)]
}

var glbWidth = map[string]int{"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}

// accessor reads accessor i as float64s.
func accessorValues(t *testing.T, d *glbDoc, bin []byte, i int) []float64 {
	t.Helper()
	a := d.Accessors[i]
	v := d.BufferViews[a.BufferView]
	n := a.Count * glbWidth[a.Type]
	out := make([]float64, n)
	b := bin[v.ByteOffset : v.ByteOffset+v.ByteLength]
	le := binary.LittleEndian
	for k := range n {
		switch a.ComponentType {
		case glFloat:
			out[k] = float64(math.Float32frombits(le.Uint32(b[4*k:])))
		case glUnsignedInt:
			out[k] = float64(le.Uint32(b[4*k:]))
		case 5123:
			out[k] = float64(le.Uint16(b[2*k:]))
		default:
			t.Fatalf("accessor %d: component type %d", i, a.ComponentType)
		}
	}
	return out
}

func refF32(t *testing.T, ref map[string]*tensor.Tensor, n string) []float32 {
	t.Helper()
	x, ok := ref[n]
	if !ok {
		t.Fatalf("missing %s", n)
	}
	return tensor.MustSlice[float32](x)
}

func i32(v []float32) []int32 {
	o := make([]int32, len(v))
	for i, x := range v {
		o[i] = int32(x)
	}
	return o
}

func maxDiff32(a, b []float32) float64 {
	if len(a) != len(b) {
		return math.Inf(1)
	}
	d := 0.0
	for i := range a {
		d = math.Max(d, math.Abs(float64(a[i]-b[i])))
	}
	return d
}

// AniGen's rig post-processing and skinned GLB (scripts/verify/
// ref_anigen_rig.py: AniGen's skin_utils / export_utils on the tiny
// decoder mesh with a 24-joint, two-root skeleton with a parent cycle):
// repair_skeleton_parents (and three hand-made cycle cases),
// filter_skinning_weights, smooth_skin_weights_on_mesh, trimesh's vertex
// normals, then the GLB parsed back and compared with AniGen's own
// (pygltflib) file: nodes, skin, accessors, buffers, dense weights.
func TestAniGenRigMatchesReference(t *testing.T) {
	ref, _, err := safetensors.LoadFiles([]string{"testdata/anigen-rig.safetensors"}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range []string{"a", "b", "c"} {
		got := RepairSkeletonParents(refF32(t, ref, "cycle_"+c+".joints"), i32(refF32(t, ref, "cycle_"+c+".in")))
		want := i32(refF32(t, ref, "cycle_"+c+".out"))
		for i := range want {
			if got[i] != want[i] {
				t.Errorf("cycle %s: repaired to %v, want %v", c, got, want)
				break
			}
		}
	}
	joints := refF32(t, ref, "joints")
	par := RepairSkeletonParents(joints, i32(refF32(t, ref, "parents_in")))
	wantPar := i32(refF32(t, ref, "parents"))
	for i := range wantPar {
		if par[i] != wantPar[i] {
			t.Fatalf("parents %v, want %v", par, wantPar)
		}
	}
	M := len(par)
	faces := i32(refF32(t, ref, "faces"))
	verts := refF32(t, ref, "vertices")
	wf := FilterSkinWeights(refF32(t, ref, "weights_in"), joints, par)
	if d := maxDiff32(wf, refF32(t, ref, "weights_filtered")); d > 1e-6 {
		t.Errorf("filtered weights differ by %.3g", d)
	}
	ws := SmoothSkinWeights(faces, wf, M, 100, 1)
	d := maxDiff32(ws, refF32(t, ref, "weights_smoothed"))
	t.Logf("smoothed weights: max diff %.3g", d)
	if d > 1e-5 {
		t.Errorf("smoothed weights differ by %.3g", d)
	}
	if d := maxDiff32(VertexNormals(verts, faces), refF32(t, ref, "normals")); d > 1e-5 {
		t.Errorf("vertex normals differ by %.3g", d)
	}

	// The GLB, in AniGen's y-up frame: v @ [[-1, 0, 0], [0, 0, 1], [0, 1, 0]].
	rot := func(v []float32) []float32 {
		o := make([]float32, len(v))
		for i := 0; i+2 < len(v); i += 3 {
			o[i], o[i+1], o[i+2] = -v[i], v[i+2], v[i+1]
		}
		return o
	}
	m := &Mesh{Vertices: rot(verts), Faces: faces, Colors: refF32(t, ref, "colors"), ColorChannels: 3}
	b, err := EncodeSkinnedGLB(m, &Skin{Joints: rot(joints), Parents: par, Weights: refF32(t, ref, "weights_smoothed")})
	if err != nil {
		t.Fatal(err)
	}
	want, err := os.ReadFile("testdata/anigen-rig.glb")
	if err != nil {
		t.Fatal(err)
	}
	gd, gb := parseGLB(t, b)
	wd, wb := parseGLB(t, want)
	if len(gd.Nodes) != len(wd.Nodes) || len(gd.Nodes) != M+2 {
		t.Fatalf("%d nodes, AniGen %d (want %d joints + mesh + virtual root)", len(gd.Nodes), len(wd.Nodes), M)
	}
	for i := range gd.Nodes {
		g, w := gd.Nodes[i], wd.Nodes[i]
		if g.Name != w.Name || len(g.Children) != len(w.Children) || len(g.Translation) != len(w.Translation) {
			t.Fatalf("node %d: %+v, AniGen %+v", i, g, w)
		}
		for k := range g.Children {
			if g.Children[k] != w.Children[k] {
				t.Fatalf("node %d children %v, AniGen %v", i, g.Children, w.Children)
			}
		}
		for k := range g.Translation {
			if math.Abs(g.Translation[k]-w.Translation[k]) > 1e-6 {
				t.Fatalf("node %d translation %v, AniGen %v", i, g.Translation, w.Translation)
			}
		}
	}
	if gd.Nodes[0].Mesh == nil || gd.Nodes[0].Skin == nil {
		t.Fatal("node 0 is not the skinned mesh")
	}
	gs, wsk := gd.Skins[0], wd.Skins[0]
	if gs.Skeleton != wsk.Skeleton || len(gs.Joints) != M || len(wsk.Joints) != M {
		t.Fatalf("skin %+v, AniGen %+v", gs, wsk)
	}
	if gd.Scenes[0].Nodes[1] != wd.Scenes[0].Nodes[1] {
		t.Fatalf("scene roots %v, AniGen %v", gd.Scenes[0].Nodes, wd.Scenes[0].Nodes)
	}
	gp, wp := gd.Meshes[0].Primitives[0], wd.Meshes[0].Primitives[0]
	V := len(verts) / 3
	counts := map[string]int{"POSITION": V, "NORMAL": V, "COLOR_0": V, "JOINTS_0": V, "WEIGHTS_0": V}
	for name, n := range counts {
		ga, ok := gp.Attributes[name]
		wa, ok2 := wp.Attributes[name]
		if !ok || !ok2 {
			t.Fatalf("attribute %s: ours %v, AniGen %v", name, ok, ok2)
		}
		if a := gd.Accessors[ga]; a.Count != n || a.Type != wd.Accessors[wa].Type || a.ComponentType != wd.Accessors[wa].ComponentType {
			t.Fatalf("%s accessor %+v, AniGen %+v", name, a, wd.Accessors[wa])
		}
		if name == "JOINTS_0" || name == "WEIGHTS_0" {
			continue
		}
		g, w := accessorValues(t, gd, gb, ga), accessorValues(t, wd, wb, wa)
		md := 0.0
		for i := range g {
			md = math.Max(md, math.Abs(g[i]-w[i]))
		}
		t.Logf("%s: max diff %.3g", name, md)
		if md > 1e-5 {
			t.Errorf("%s differs from AniGen's by %.3g", name, md)
		}
	}
	gi, wi := accessorValues(t, gd, gb, gp.Indices), accessorValues(t, wd, wb, wp.Indices)
	if gd.Accessors[gp.Indices].ComponentType != wd.Accessors[wp.Indices].ComponentType || len(gi) != len(wi) {
		t.Fatalf("indices: %d (type %d), AniGen %d (type %d)", len(gi), gd.Accessors[gp.Indices].ComponentType, len(wi), wd.Accessors[wp.Indices].ComponentType)
	}
	for i := range gi {
		if gi[i] != wi[i] {
			t.Fatalf("index %d: %g, AniGen %g", i, gi[i], wi[i])
		}
	}
	gm, wm := accessorValues(t, gd, gb, gs.IBM), accessorValues(t, wd, wb, wsk.IBM)
	if len(gm) != 16*M || len(wm) != 16*M {
		t.Fatalf("inverse bind matrices: %d, AniGen %d values", len(gm), len(wm))
	}
	for i := range gm {
		if math.Abs(gm[i]-wm[i]) > 1e-6 {
			t.Fatalf("inverse bind matrix value %d: %g, AniGen %g", i, gm[i], wm[i])
		}
	}
	// Dense weights from JOINTS_0 / WEIGHTS_0: equal, and every row sums to 1.
	dense := func(d *glbDoc, bin []byte, p struct {
		Attributes map[string]int `json:"attributes"`
		Indices    int            `json:"indices"`
	}) []float64 {
		j, w := accessorValues(t, d, bin, p.Attributes["JOINTS_0"]), accessorValues(t, d, bin, p.Attributes["WEIGHTS_0"])
		out := make([]float64, V*M)
		for v := range V {
			s := 0.0
			for k := range 4 {
				out[v*M+int(j[4*v+k])] += w[4*v+k]
				s += w[4*v+k]
			}
			if math.Abs(s-1) > 1e-5 {
				t.Fatalf("vertex %d: weights sum to %g", v, s)
			}
		}
		return out
	}
	gw, ww := dense(gd, gb, gp), dense(wd, wb, wp)
	md := 0.0
	for i := range gw {
		md = math.Max(md, math.Abs(gw[i]-ww[i]))
	}
	t.Logf("skin weights (top 4): max diff %.3g", md)
	if md > 1e-5 {
		t.Errorf("JOINTS_0 / WEIGHTS_0 differ from AniGen's by %.3g", md)
	}
}
