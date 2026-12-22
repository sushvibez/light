package cli

import (
	"flag"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"time"

	"github.com/sushvibez/light/engine"
	"github.com/sushvibez/light/mesh"
	"github.com/sushvibez/light/models"
)

// cmdNeDO simulates a cloth mesh with NeDO, the Neural Deformable Optimizer:
// every time step's implicit solve is done by its learned graph optimizer.
func cmdNeDO(args []string) error {
	fs := flag.NewFlagSet("nedo", flag.ContinueOnError)
	dev := fs.String("device", "", "cpu, webgpu or gpu (default: CUDA when present, else cpu)")
	weights := fs.String("weights", "", "NeDO checkpoint (.pt, e.g. checkpoints/2026-12-05.pt from github.com/zhojyu/nedo) or .safetensors")
	steps := fs.Int("steps", 300, "time steps (1/300 s each)")
	iters := fs.Int("iterations", 30, "solver iterations per step")
	every := fs.Int("every", 10, "write a frame every this many steps")
	out := fs.String("o", "nedo-out", "output folder for the frames")
	format := fs.String("format", "obj", "frame format: obj, ply or glb")
	pin := fs.String("pin", "", "pinned vertices: none, top (the highest vertices) or corners (two corners of one edge; the sheet's default)")
	ground := fs.Float64("ground", math.NaN(), "height of the ground plane (default: 0.25 below the lowest vertex)")
	noGround := fs.Bool("no-ground", false, "no ground plane")
	res := fs.Int("sheet", 31, "vertices per side of the built-in 1 m sheet (for the input sheet)")
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, "usage: light nedo -weights <nedo.pt> [flags] <cloth.obj | sheet>\n\nDrops a cloth mesh (its rest shape is the mesh as given; y is up) under gravity onto a\nground plane, stepping it with NeDO, and writes frames to a folder. `sheet` is a\nbuilt-in 1 m square sheet, flat at y = 0.5. Self-collision is not simulated yet.\n\nflags:")
		fs.PrintDefaults()
	}
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	if fs.NArg() != 1 || *weights == "" {
		fs.Usage()
		return fmt.Errorf("want -weights and one mesh")
	}
	var m *mesh.Mesh
	var err error
	if fs.Arg(0) == "sheet" {
		m = nedoSheet(*res)
		if *pin == "" {
			*pin = "corners"
		}
	} else if m, err = mesh.Read(fs.Arg(0)); err != nil {
		return err
	} else if len(m.Faces) == 0 {
		return fmt.Errorf("%s: a point cloud; nedo wants a triangle mesh", fs.Arg(0))
	}
	V := m.NumVertices()
	pinned, err := nedoPins(m, *pin)
	if err != nil {
		return err
	}
	d, err := engine.PickDevice(*dev)
	if err != nil {
		return err
	}
	net, err := models.LoadNeDO(*weights, d)
	if err != nil {
		return err
	}
	cloth, err := models.NewNeDOCloth(m.Vertices, m.Faces, pinned, models.DefaultNeDOMaterial())
	if err != nil {
		return err
	}
	s, err := models.NewNeDOSolver(net, cloth, models.DefaultNeDOPhysics(), *iters)
	if err != nil {
		return err
	}
	if !*noGround {
		y := *ground
		if math.IsNaN(y) {
			y = math.Inf(1)
			for v := range V {
				y = math.Min(y, float64(m.Vertices[3*v+1]))
			}
			y -= 0.25
		}
		s.Planes = []models.NeDOPlane{{Point: [3]float32{0, float32(y), 0}, Normal: [3]float32{0, 1, 0}}}
	}
	if err := os.MkdirAll(*out, 0o755); err != nil {
		return err
	}
	write := func(st *models.NeDOState) error {
		fr := &mesh.Mesh{Vertices: st.Positions, Faces: m.Faces}
		return mesh.Write(filepath.Join(*out, fmt.Sprintf("frame_%05d.%s", st.Frame, *format)), fr)
	}
	fmt.Fprintf(os.Stderr, "%d vertices, %d faces, %d pinned, %d steps x %d iterations on %v\n",
		V, m.NumFaces(), len(s.Pins()), *steps, *iters, d)
	st := s.NewState(m.Vertices, nil)
	if err := write(st); err != nil {
		return err
	}
	t0 := time.Now()
	for st.Frame < *steps {
		if err := s.Step(st, nil); err != nil {
			return err
		}
		if st.Frame%max(*every, 1) == 0 || st.Frame == *steps {
			if err := write(st); err != nil {
				return err
			}
			fmt.Fprintf(os.Stderr, "\rstep %d/%d, %.1f ms/step", st.Frame, *steps,
				float64(time.Since(t0).Milliseconds())/float64(st.Frame))
		}
	}
	fmt.Fprintf(os.Stderr, "\nframes in %s\n", *out)
	return nil
}

// nedoSheet is a 1 m square sheet of n × n vertices at y = 0.5, split into
// triangles as NeDO's cloth_sphere scene does.
func nedoSheet(n int) *mesh.Mesh {
	n = max(n, 2)
	m := &mesh.Mesh{}
	for i := range n {
		for j := range n {
			u, w := float32(i)/float32(n-1)-0.5, float32(j)/float32(n-1)-0.5
			m.Vertices = append(m.Vertices, u, 0.5, w)
		}
	}
	for i := range n - 1 {
		for j := range n - 1 {
			a := int32(i*n + j)
			b := a + int32(n)
			m.Faces = append(m.Faces, a, b+1, b, a, a+1, b+1)
		}
	}
	return m
}

// nedoPins picks the pinned vertices: "top" are those within 1% of the
// height range of the highest; "corners" the two vertices of the lowest x
// that are furthest apart in z.
func nedoPins(m *mesh.Mesh, mode string) ([]bool, error) {
	V := m.NumVertices()
	p := make([]bool, V)
	switch mode {
	case "", "none":
	case "top":
		lo, hi := math.Inf(1), math.Inf(-1)
		for v := range V {
			y := float64(m.Vertices[3*v+1])
			lo, hi = math.Min(lo, y), math.Max(hi, y)
		}
		for v := range V {
			if float64(m.Vertices[3*v+1]) >= hi-0.01*(hi-lo) {
				p[v] = true
			}
		}
	case "corners":
		xmin := math.Inf(1)
		for v := range V {
			xmin = math.Min(xmin, float64(m.Vertices[3*v]))
		}
		a, b := -1, -1
		for v := range V {
			if float64(m.Vertices[3*v]) > xmin+1e-6 {
				continue
			}
			z := m.Vertices[3*v+2]
			if a < 0 || z < m.Vertices[3*a+2] {
				a = v
			}
			if b < 0 || z > m.Vertices[3*b+2] {
				b = v
			}
		}
		p[a], p[b] = true, true
	default:
		return nil, fmt.Errorf("unknown -pin %q (want none, top or corners)", mode)
	}
	return p, nil
}
