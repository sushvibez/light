package mesh

import (
	"math"
	"slices"
	"testing"
	"time"
)

// icosphere is a closed, outward-oriented unit sphere of 20·4^level faces,
// slightly bumped so the quadrics have something to keep.
func icosphere(level int) *Mesh {
	t := (1 + math.Sqrt(5)) / 2
	v := [][3]float64{{-1, t, 0}, {1, t, 0}, {-1, -t, 0}, {1, -t, 0}, {0, -1, t}, {0, 1, t}, {0, -1, -t}, {0, 1, -t},
		{t, 0, -1}, {t, 0, 1}, {-t, 0, -1}, {-t, 0, 1}}
	f := [][3]int32{{0, 11, 5}, {0, 5, 1}, {0, 1, 7}, {0, 7, 10}, {0, 10, 11}, {1, 5, 9}, {5, 11, 4}, {11, 10, 2}, {10, 7, 6},
		{7, 1, 8}, {3, 9, 4}, {3, 4, 2}, {3, 2, 6}, {3, 6, 8}, {3, 8, 9}, {4, 9, 5}, {2, 4, 11}, {6, 2, 10}, {8, 6, 7}, {9, 8, 1}}
	for range level {
		mid := map[[2]int32]int32{}
		get := func(a, b int32) int32 {
			k := [2]int32{min(a, b), max(a, b)}
			if i, ok := mid[k]; ok {
				return i
			}
			p := [3]float64{(v[a][0] + v[b][0]) / 2, (v[a][1] + v[b][1]) / 2, (v[a][2] + v[b][2]) / 2}
			v = append(v, p)
			mid[k] = int32(len(v) - 1)
			return mid[k]
		}
		var nf [][3]int32
		for _, x := range f {
			a, b, c := get(x[0], x[1]), get(x[1], x[2]), get(x[2], x[0])
			nf = append(nf, [3]int32{x[0], a, c}, [3]int32{x[1], b, a}, [3]int32{x[2], c, b}, [3]int32{a, b, c})
		}
		f = nf
	}
	m := &Mesh{ColorChannels: 3}
	for _, p := range v {
		l := math.Sqrt(p[0]*p[0] + p[1]*p[1] + p[2]*p[2])
		r := 1 + 0.1*math.Sin(3*p[0]/l)*math.Cos(2*p[1]/l)
		m.Vertices = append(m.Vertices, float32(p[0]/l*r), float32(p[1]/l*r), float32(p[2]/l*r))
		m.Colors = append(m.Colors, float32(p[0]/l/2+0.5), float32(p[1]/l/2+0.5), float32(p[2]/l/2+0.5))
	}
	for _, x := range f {
		m.Faces = append(m.Faces, x[0], x[1], x[2])
	}
	return m
}

func eulerChar(m *Mesh) int {
	e := map[[2]int32]bool{}
	used := map[int32]bool{}
	for i := range m.NumFaces() {
		for k := range 3 {
			a, b := m.Faces[3*i+k], m.Faces[3*i+(k+1)%3]
			e[[2]int32{min(a, b), max(a, b)}] = true
			used[a] = true
		}
	}
	return len(used) - len(e) + m.NumFaces() // referenced vertices only
}

// Decimating a closed sphere keeps it closed, consistently oriented and of
// genus 0, at the requested face counts, and close to the surface.
func TestDecimateClosedStaysWatertight(t *testing.T) {
	m := icosphere(4) // 5120 faces
	if !Watertight(m) || eulerChar(m) != 2 {
		t.Fatal("the test sphere is not closed")
	}
	for _, keep := range []float64{0.5, 0.1, 0.05, 0.02} {
		target := int(keep * float64(m.NumFaces()))
		d, vmap := Decimate(m, target)
		if d.NumFaces() > target || d.NumFaces() < target-2 {
			t.Errorf("keep %.2f: %d faces, target %d", keep, d.NumFaces(), target)
		}
		if !Watertight(d) || eulerChar(d) != 2 {
			t.Errorf("keep %.2f: not watertight (euler %d)", keep, eulerChar(d))
		}
		if len(vmap) != d.NumVertices() || len(d.Colors) != 3*d.NumVertices() {
			t.Errorf("keep %.2f: %d vertices, map %d, colours %d", keep, d.NumVertices(), len(vmap), len(d.Colors))
		}
		// Every vertex stays near the bumped sphere (radius 0.9 .. 1.1).
		worst := 0.0
		for i := range d.NumVertices() {
			x, y, z := float64(d.Vertices[3*i]), float64(d.Vertices[3*i+1]), float64(d.Vertices[3*i+2])
			r := math.Sqrt(x*x + y*y + z*z)
			worst = math.Max(worst, math.Max(0.9-r, r-1.1))
		}
		t.Logf("keep %.2f: %d faces, %d vertices, worst radius excess %.3g", keep, d.NumFaces(), d.NumVertices(), worst)
		if worst > 0.05 {
			t.Errorf("keep %.2f: vertices left the surface by %.3g", keep, worst)
		}
	}
}

// An open mesh (a sphere with a cap removed) keeps its border: boundary
// vertices stay on it and no edge gets more than two faces.
func TestDecimateOpenKeepsBoundary(t *testing.T) {
	m := icosphere(3)
	var keep []int32
	for f := range m.NumFaces() {
		c := m.Faces[3*f : 3*f+3]
		if m.Vertices[3*c[0]+2] > 0.7 && m.Vertices[3*c[1]+2] > 0.7 && m.Vertices[3*c[2]+2] > 0.7 {
			continue
		}
		keep = append(keep, c...)
	}
	m.Faces = keep
	b0 := BoundaryEdges(m)
	if b0 == 0 {
		t.Fatal("no hole cut")
	}
	d, _ := Decimate(m, m.NumFaces()/5)
	n := map[[2]int32]int{}
	for i := range d.NumFaces() {
		for k := range 3 {
			a, b := d.Faces[3*i+k], d.Faces[3*i+(k+1)%3]
			n[[2]int32{min(a, b), max(a, b)}]++
		}
	}
	for e, k := range n {
		if k > 2 {
			t.Fatalf("edge %v has %d faces", e, k)
		}
	}
	if eulerChar(d) != eulerChar(m) {
		t.Errorf("euler characteristic %d, was %d", eulerChar(d), eulerChar(m))
	}
	t.Logf("%d -> %d faces, boundary edges %d -> %d", m.NumFaces(), d.NumFaces(), b0, BoundaryEdges(d))
	if BoundaryEdges(d) == 0 {
		t.Error("the border closed")
	}
}

// FillHoles closes holes up to the edge limit and leaves bigger ones.
func TestFillHoles(t *testing.T) {
	m := icosphere(3)
	drop := map[int]bool{0: true, 100: true, 101: true, 102: true, 103: true} // a single face, a 4-face patch
	var keep []int32
	for f := range m.NumFaces() {
		if !drop[f] {
			keep = append(keep, m.Faces[3*f:3*f+3]...)
		}
	}
	m.Faces = keep
	if Watertight(m) {
		t.Fatal("no holes cut")
	}
	f, n := FillHoles(m, 32)
	if n != 2 || !Watertight(f) || eulerChar(f) != 2 {
		t.Errorf("filled %d holes, watertight %v, euler %d", n, Watertight(f), eulerChar(f))
	}
	if _, n := FillHoles(m, 3); n != 1 { // only the triangle
		t.Errorf("with a 3-edge limit filled %d holes, want 1", n)
	}
}

// Attributes transferred to the source's own vertices come back unchanged;
// rows that sum to 1 still sum to 1 after decimation; a skinned GLB of the
// decimated mesh is valid with normalised weights.
func TestTransferAndSkinnedGLB(t *testing.T) {
	m := icosphere(3)
	V, M := m.NumVertices(), 4
	w := make([]float32, V*M)
	for i := range V {
		z := float64(m.Vertices[3*i+2])
		s := 0.0
		for j := range M {
			x := math.Exp(-8 * (z - (float64(j)/1.5 - 1)) * (z - (float64(j)/1.5 - 1)))
			w[i*M+j] = float32(x)
			s += x
		}
		for j := range M {
			w[i*M+j] /= float32(s)
		}
	}
	same := TransferAttributes(m, w, M, m.Vertices)
	md := 0.0
	for i := range same {
		md = math.Max(md, math.Abs(float64(same[i]-w[i])))
	}
	if md > 1e-6 {
		t.Errorf("transfer onto the source's vertices differs by %.3g", md)
	}
	d, _ := Decimate(m, m.NumFaces()/4)
	dw := TransferAttributes(m, w, M, d.Vertices)
	for i := range d.NumVertices() {
		s := float32(0)
		for j := range M {
			s += dw[i*M+j]
		}
		if math.Abs(float64(s-1)) > 1e-5 {
			t.Fatalf("vertex %d weights sum to %v", i, s)
		}
	}
	joints := []float32{0, 0, -1, 0, 0, -0.33, 0, 0, 0.33, 0, 0, 1}
	b, err := EncodeSkinnedGLB(d, &Skin{Joints: joints, Parents: []int32{-1, 0, 1, 2}, Weights: dw})
	if err != nil {
		t.Fatal(err)
	}
	doc, bin := parseGLB(t, b)
	p := doc.Meshes[0].Primitives[0]
	wv := accessorValues(t, doc, bin, p.Attributes["WEIGHTS_0"])
	if len(wv) != 4*d.NumVertices() {
		t.Fatalf("%d weight values for %d vertices", len(wv), d.NumVertices())
	}
	for i := 0; i < len(wv); i += 4 {
		if s := wv[i] + wv[i+1] + wv[i+2] + wv[i+3]; math.Abs(s-1) > 1e-5 {
			t.Fatalf("GLB vertex %d weights sum to %v", i/4, s)
		}
	}
}

// An 81 920-face sphere decimated to 5 % (AniGen's default ratio is 0.95
// removed): timing, and the result is closed.
func TestDecimateLarge(t *testing.T) {
	if testing.Short() {
		t.Skip("short")
	}
	m := icosphere(6) // 81 920 faces
	start := time.Now()
	d, _ := Decimate(m, m.NumFaces()/20)
	t.Logf("%d -> %d faces in %v", m.NumFaces(), d.NumFaces(), time.Since(start))
	if !Watertight(d) {
		t.Error("not watertight")
	}
	a, _ := Decimate(m, m.NumFaces()/20)
	if !slices.Equal(a.Faces, d.Faces) || !slices.Equal(a.Vertices, d.Vertices) {
		t.Error("two runs differ")
	}
}
