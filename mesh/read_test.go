package mesh

import (
	"os"
	"path/filepath"
	"slices"
	"testing"
)

func TestReadRoundTrip(t *testing.T) {
	dir := t.TempDir()
	m := &Mesh{
		Vertices: []float32{0, 0, 0, 1, 0, 0, 0, 1, 0, 0.25, -0.5, 1.5},
		Faces:    []int32{0, 1, 2, 0, 3, 1},
		Colors:   []float32{1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1}, ColorChannels: 3,
	}
	for _, ext := range []string{".obj", ".ply"} {
		p := filepath.Join(dir, "m"+ext)
		if err := Write(p, m); err != nil {
			t.Fatal(err)
		}
		got, err := Read(p)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(got.Vertices, m.Vertices) || !slices.Equal(got.Faces, m.Faces) {
			t.Errorf("%s: got %v %v", ext, got.Vertices, got.Faces)
		}
	}
}

func TestReadASCIIAndPolygons(t *testing.T) {
	dir := t.TempDir()
	ply := "ply\nformat ascii 1.0\nelement vertex 4\nproperty double x\nproperty double y\nproperty double z\nproperty uchar red\n" +
		"element face 1\nproperty list uchar int vertex_indices\nend_header\n" +
		"0 0 0 9\n1 0 0 9\n1 1 0 9\n0 1 0 9\n4 0 1 2 3\n"
	obj := "# quad\nv 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nvt 0 0\nf 1/1 2/1 3/1 -1/1\n"
	xyz := "# points\n0 0 0\n1,0,0\n1 1 0 0.5\n0 1 0\n"
	want := []float32{0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0}
	for name, src := range map[string]string{"q.ply": ply, "q.obj": obj, "q.xyz": xyz} {
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, []byte(src), 0o644); err != nil {
			t.Fatal(err)
		}
		got, err := Read(p)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(got.Vertices, want) {
			t.Errorf("%s: vertices %v", name, got.Vertices)
		}
		wantF := []int32{0, 1, 2, 0, 2, 3}
		if name == "q.xyz" {
			wantF = nil
		}
		if !slices.Equal(got.Faces, wantF) {
			t.Errorf("%s: faces %v", name, got.Faces)
		}
	}
}

func TestReadOBJRoundTrip(t *testing.T) {
	path := filepath.Join(t.TempDir(), "t.obj")
	m := tetra()
	if err := Write(path, m); err != nil {
		t.Fatal(err)
	}
	got, err := Read(path)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(got.Vertices, m.Vertices) || !slices.Equal(got.Faces, m.Faces) {
		t.Errorf("read %v %v, want %v %v", got.Vertices, got.Faces, m.Vertices, m.Faces)
	}
}

func TestReadOBJPolygons(t *testing.T) {
	path := filepath.Join(t.TempDir(), "q.obj")
	src := "# quad\nv 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nvt 0 0\nf 1/1 2/1 3/1 -1/1\n"
	if err := os.WriteFile(path, []byte(src), 0o644); err != nil {
		t.Fatal(err)
	}
	got, err := ReadOBJ(path)
	if err != nil {
		t.Fatal(err)
	}
	if want := []int32{0, 1, 2, 0, 2, 3}; !slices.Equal(got.Faces, want) {
		t.Errorf("faces %v, want %v", got.Faces, want)
	}
}

func TestReadOBJBadIndex(t *testing.T) {
	dir := t.TempDir()
	for name, src := range map[string]string{
		"zero.obj": "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 0 1 2\n",
		"far.obj":  "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 4\n",
	} {
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, []byte(src), 0o644); err != nil {
			t.Fatal(err)
		}
		if _, err := Read(p); err == nil {
			t.Errorf("%s: read without error", name)
		}
	}
}
