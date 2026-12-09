package mesh

import (
	"bufio"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

// Read reads a triangle mesh from a Wavefront OBJ file (the only format
// read so far).
func Read(path string) (*Mesh, error) {
	if ext := strings.ToLower(filepath.Ext(path)); ext != ".obj" {
		return nil, fmt.Errorf("mesh: %s: cannot read %s files (want .obj)", path, ext)
	}
	return ReadOBJ(path)
}

// ReadOBJ reads the vertices ("v x y z", optional colour ignored) and faces
// ("f a b c ...", 1-based or negative relative indices, "a/t/n" forms) of
// an OBJ file; polygons are split into a fan of triangles. Other
// statements are skipped.
func ReadOBJ(path string) (*Mesh, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	m := &Mesh{}
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1<<16), 1<<24)
	line := 0
	for sc.Scan() {
		line++
		fs := strings.Fields(sc.Text())
		if len(fs) == 0 {
			continue
		}
		switch fs[0] {
		case "v":
			if len(fs) < 4 {
				return nil, fmt.Errorf("mesh: %s:%d: vertex with %d coordinates", path, line, len(fs)-1)
			}
			for _, s := range fs[1:4] {
				x, err := strconv.ParseFloat(s, 32)
				if err != nil {
					return nil, fmt.Errorf("mesh: %s:%d: %w", path, line, err)
				}
				m.Vertices = append(m.Vertices, float32(x))
			}
		case "f":
			if len(fs) < 4 {
				return nil, fmt.Errorf("mesh: %s:%d: face with %d vertices", path, line, len(fs)-1)
			}
			V := len(m.Vertices) / 3
			idx := make([]int32, 0, len(fs)-1)
			for _, s := range fs[1:] {
				s, _, _ = strings.Cut(s, "/")
				i, err := strconv.Atoi(s)
				if err != nil {
					return nil, fmt.Errorf("mesh: %s:%d: %w", path, line, err)
				}
				switch {
				case i > 0:
					i--
				case i < 0:
					i += V
				default:
					return nil, fmt.Errorf("mesh: %s:%d: vertex index 0", path, line)
				}
				if i < 0 || i >= V {
					return nil, fmt.Errorf("mesh: %s:%d: vertex index outside %d vertices", path, line, V)
				}
				idx = append(idx, int32(i))
			}
			for k := 1; k+1 < len(idx); k++ {
				m.Faces = append(m.Faces, idx[0], idx[k], idx[k+1])
			}
		}
	}
	if err := sc.Err(); err != nil {
		return nil, err
	}
	if len(m.Faces) == 0 {
		return nil, fmt.Errorf("mesh: %s has no faces", path)
	}
	return m, nil
}
