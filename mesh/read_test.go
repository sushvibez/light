package mesh

import (
	"os"
	"path/filepath"
	"slices"
	"testing"
)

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
