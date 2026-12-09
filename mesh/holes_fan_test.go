package mesh

import "testing"

// unitCube is the unit cube, faces counter-clockwise from outside; vertex
// x + 2y + 4z.
func unitCube() *Mesh {
	m := &Mesh{Faces: []int32{
		0, 2, 3, 0, 3, 1, // z = 0
		4, 5, 7, 4, 7, 6, // z = 1
		0, 1, 5, 0, 5, 4, // y = 0
		2, 6, 7, 2, 7, 3, // y = 1
		0, 4, 6, 0, 6, 2, // x = 0
		1, 3, 7, 1, 7, 5, // x = 1
	}}
	for v := range 8 {
		m.Vertices = append(m.Vertices, float32(v&1), float32(v>>1&1), float32(v>>2&1))
	}
	return m
}

// CuMesh-style hole filling: the cube without its top (a square hole of
// perimeter 4) is closed by one centre vertex at (0.5, 0.5, 1) and four
// fan faces oriented with the rest, only when the perimeter is below the
// limit.
func TestFillHolesFan(t *testing.T) {
	c := unitCube()
	if !Watertight(c) {
		t.Fatal("the cube is not watertight")
	}
	open := &Mesh{Vertices: c.Vertices, Faces: append(append([]int32(nil), c.Faces[:6]...), c.Faces[12:]...),
		Colors: make([]float32, 3*8), ColorChannels: 3}
	for v := range 8 {
		open.Colors[3*v] = float32(v)
	}
	if got, n := FillHolesFan(open, 3.9); n != 0 || got.NumFaces() != 10 {
		t.Fatalf("perimeter 4 below 3.9: filled %d, %d faces", n, got.NumFaces())
	}
	got, n := FillHolesFan(open, 4.1)
	if n != 1 || got.NumVertices() != 9 || got.NumFaces() != 14 {
		t.Fatalf("filled %d holes: %d vertices, %d faces", n, got.NumVertices(), got.NumFaces())
	}
	if p := got.Vertices[24:27]; p[0] != 0.5 || p[1] != 0.5 || p[2] != 1 {
		t.Errorf("centre %v, want (0.5, 0.5, 1)", p)
	}
	if col := got.Colors[24]; col != (4+5+6+7)/4.0 {
		t.Errorf("centre colour %g, want the top vertices' mean 5.5", col)
	}
	if !Watertight(got) {
		t.Error("the filled cube is not watertight (or not consistently oriented)")
	}
}

// Compact drops unused vertices and renumbers the faces.
func TestCompact(t *testing.T) {
	m := &Mesh{Vertices: []float32{9, 9, 9, 0, 0, 0, 1, 0, 0, 0, 1, 0}, Faces: []int32{1, 2, 3},
		Colors: []float32{9, 0, 1, 2}, ColorChannels: 1}
	got := Compact(m)
	if got.NumVertices() != 3 || got.Faces[0] != 0 || got.Faces[1] != 1 || got.Faces[2] != 2 {
		t.Fatalf("compacted: %d vertices, faces %v", got.NumVertices(), got.Faces)
	}
	if got.Vertices[0] != 0 || got.Colors[0] != 0 || got.Colors[2] != 2 {
		t.Errorf("vertices %v colours %v", got.Vertices, got.Colors)
	}
}
