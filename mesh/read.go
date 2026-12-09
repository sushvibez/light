package mesh

import (
	"bufio"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

// Read loads a triangle mesh or point cloud by the extension of path:
// Wavefront OBJ (polygons fan-triangulated), PLY (ASCII or binary, any
// scalar types; a file without faces is a point cloud) or a text point list
// (.xyz, .txt, .pts: the first three numbers of each non-comment line).
// Vertex order is the file's, as libigl reads it. Colours are not read.
func Read(path string) (*Mesh, error) {
	switch strings.ToLower(filepath.Ext(path)) {
	case ".obj":
		return ReadOBJ(path)
	case ".ply":
		return readFile(path, readPLY)
	case ".xyz", ".txt", ".pts":
		return ReadPoints(path)
	}
	return nil, fmt.Errorf("mesh: %s: unknown format (want .obj, .ply, .xyz or .txt)", path)
}

// ReadOBJ loads a Wavefront OBJ file whatever its extension: vertices
// ("v x y z", extra values ignored) and faces ("f a b c ...", 1-based or
// negative relative indices, "a/t/n" forms, polygons fan-triangulated).
// Other statements are skipped.
func ReadOBJ(path string) (*Mesh, error) { return readFile(path, readOBJ) }

// ReadPoints loads a text point list (x y z per line, any extension).
func ReadPoints(path string) (*Mesh, error) { return readFile(path, readPoints) }

func readFile(path string, read func(*bufio.Reader) (*Mesh, error)) (*Mesh, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	m, err := read(bufio.NewReaderSize(f, 1<<20))
	if err == nil {
		err = m.check()
	}
	if err != nil {
		return nil, fmt.Errorf("mesh: %s: %w", path, err)
	}
	return m, nil
}

func readOBJ(r *bufio.Reader) (*Mesh, error) {
	m := &Mesh{}
	sc := bufio.NewScanner(r)
	sc.Buffer(make([]byte, 1<<20), 1<<26)
	line := 0
	var poly []int32
	for sc.Scan() {
		line++
		fs := strings.Fields(sc.Text())
		if len(fs) == 0 {
			continue
		}
		switch fs[0] {
		case "v":
			if len(fs) < 4 {
				return nil, fmt.Errorf("line %d: vertex with %d values", line, len(fs)-1)
			}
			for _, s := range fs[1:4] {
				v, err := strconv.ParseFloat(s, 64)
				if err != nil {
					return nil, fmt.Errorf("line %d: %w", line, err)
				}
				m.Vertices = append(m.Vertices, float32(v))
			}
		case "f":
			if len(fs) < 4 {
				return nil, fmt.Errorf("line %d: face with %d vertices", line, len(fs)-1)
			}
			poly = poly[:0]
			nv := len(m.Vertices) / 3
			for _, s := range fs[1:] {
				if i := strings.IndexByte(s, '/'); i >= 0 {
					s = s[:i]
				}
				k, err := strconv.Atoi(s)
				if err != nil {
					return nil, fmt.Errorf("line %d: %w", line, err)
				}
				switch {
				case k > 0:
					k--
				case k < 0:
					k += nv
				default:
					return nil, fmt.Errorf("line %d: vertex index 0", line)
				}
				if k < 0 || k >= nv {
					return nil, fmt.Errorf("line %d: vertex index outside %d vertices", line, nv)
				}
				poly = append(poly, int32(k))
			}
			for i := 1; i+1 < len(poly); i++ {
				m.Faces = append(m.Faces, poly[0], poly[i], poly[i+1])
			}
		}
	}
	return m, sc.Err()
}

func readPoints(r *bufio.Reader) (*Mesh, error) {
	m := &Mesh{}
	sc := bufio.NewScanner(r)
	sc.Buffer(make([]byte, 1<<20), 1<<26)
	line := 0
	for sc.Scan() {
		line++
		s := strings.TrimSpace(sc.Text())
		if s == "" || s[0] == '#' || s[0] == '/' {
			continue
		}
		fs := strings.FieldsFunc(s, func(c rune) bool { return c == ' ' || c == '\t' || c == ',' || c == ';' })
		if len(fs) < 3 {
			return nil, fmt.Errorf("line %d: want x y z", line)
		}
		for _, f := range fs[:3] {
			v, err := strconv.ParseFloat(f, 64)
			if err != nil {
				return nil, fmt.Errorf("line %d: %w", line, err)
			}
			m.Vertices = append(m.Vertices, float32(v))
		}
	}
	return m, sc.Err()
}

type plyProp struct {
	name, typ, countTyp string // countTyp set for list properties
}

type plyElem struct {
	name  string
	n     int
	props []plyProp
}

func plySize(t string) int {
	switch t {
	case "char", "uchar", "int8", "uint8":
		return 1
	case "short", "ushort", "int16", "uint16":
		return 2
	case "int", "uint", "int32", "uint32", "float", "float32":
		return 4
	case "double", "float64":
		return 8
	}
	return 0
}

func readPLY(r *bufio.Reader) (*Mesh, error) {
	readLine := func() (string, error) {
		s, err := r.ReadString('\n')
		if err != nil && !(err == io.EOF && s != "") {
			return "", err
		}
		return strings.TrimSpace(s), nil
	}
	if s, err := readLine(); err != nil || s != "ply" {
		return nil, fmt.Errorf("not a PLY file")
	}
	var format string
	var elems []plyElem
	for {
		s, err := readLine()
		if err != nil {
			return nil, fmt.Errorf("header: %w", err)
		}
		fs := strings.Fields(s)
		if len(fs) == 0 {
			continue
		}
		switch fs[0] {
		case "format":
			if len(fs) < 2 {
				return nil, fmt.Errorf("bad format line")
			}
			format = fs[1]
		case "element":
			if len(fs) < 3 {
				return nil, fmt.Errorf("bad element line %q", s)
			}
			n, err := strconv.Atoi(fs[2])
			if err != nil || n < 0 {
				return nil, fmt.Errorf("bad element count %q", s)
			}
			elems = append(elems, plyElem{name: fs[1], n: n})
		case "property":
			if len(elems) == 0 {
				return nil, fmt.Errorf("property before element")
			}
			e := &elems[len(elems)-1]
			var p plyProp
			if len(fs) == 5 && fs[1] == "list" {
				p = plyProp{name: fs[4], typ: fs[3], countTyp: fs[2]}
				if plySize(p.countTyp) == 0 {
					return nil, fmt.Errorf("unknown type in %q", s)
				}
			} else if len(fs) == 3 {
				p = plyProp{name: fs[2], typ: fs[1]}
			} else {
				return nil, fmt.Errorf("bad property line %q", s)
			}
			if plySize(p.typ) == 0 {
				return nil, fmt.Errorf("unknown type in %q", s)
			}
			e.props = append(e.props, p)
		}
		if fs[0] == "end_header" {
			break
		}
	}
	var order binary.ByteOrder
	switch format {
	case "ascii":
	case "binary_little_endian":
		order = binary.LittleEndian
	case "binary_big_endian":
		order = binary.BigEndian
	default:
		return nil, fmt.Errorf("unsupported PLY format %q", format)
	}
	var fields []string // ASCII tokens of the current line
	next := func(typ string) (float64, error) {
		if order == nil {
			for len(fields) == 0 {
				s, err := readLine()
				if err != nil {
					return 0, err
				}
				fields = strings.Fields(s)
			}
			v, err := strconv.ParseFloat(fields[0], 64)
			fields = fields[1:]
			return v, err
		}
		var b [8]byte
		n := plySize(typ)
		if _, err := io.ReadFull(r, b[:n]); err != nil {
			return 0, err
		}
		switch typ {
		case "char", "int8":
			return float64(int8(b[0])), nil
		case "uchar", "uint8":
			return float64(b[0]), nil
		case "short", "int16":
			return float64(int16(order.Uint16(b[:]))), nil
		case "ushort", "uint16":
			return float64(order.Uint16(b[:])), nil
		case "int", "int32":
			return float64(int32(order.Uint32(b[:]))), nil
		case "uint", "uint32":
			return float64(order.Uint32(b[:])), nil
		case "float", "float32":
			return float64(math.Float32frombits(order.Uint32(b[:]))), nil
		default:
			return math.Float64frombits(order.Uint64(b[:])), nil
		}
	}
	m := &Mesh{}
	var poly []int32
	for _, e := range elems {
		for range e.n {
			var xyz [3]float32
			for _, p := range e.props {
				if p.countTyp != "" {
					c, err := next(p.countTyp)
					if err != nil {
						return nil, err
					}
					poly = poly[:0]
					for range int(c) {
						v, err := next(p.typ)
						if err != nil {
							return nil, err
						}
						poly = append(poly, int32(v))
					}
					if e.name == "face" && (p.name == "vertex_indices" || p.name == "vertex_index") {
						for i := 1; i+1 < len(poly); i++ {
							m.Faces = append(m.Faces, poly[0], poly[i], poly[i+1])
						}
					}
					continue
				}
				v, err := next(p.typ)
				if err != nil {
					return nil, err
				}
				if e.name == "vertex" {
					switch p.name {
					case "x":
						xyz[0] = float32(v)
					case "y":
						xyz[1] = float32(v)
					case "z":
						xyz[2] = float32(v)
					}
				}
			}
			if e.name == "vertex" {
				m.Vertices = append(m.Vertices, xyz[:]...)
			}
			if order == nil {
				fields = fields[:0]
			}
		}
	}
	return m, nil
}
