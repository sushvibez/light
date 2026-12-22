package cli

import (
	"flag"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"slices"
	"strings"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/engine"
	"github.com/sushvibez/light/mesh"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/npy"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// cmdMeshFM writes MeshFM features (threedle/MeshFM) for a mesh or point
// cloud: one 1536-wide row per vertex, face, surface sample or given point.
func cmdMeshFM(args []string) error {
	fs := flag.NewFlagSet("meshfm", flag.ContinueOnError)
	dev := fs.String("device", "", "cpu, webgpu or gpu (default: CUDA when present, else cpu)")
	weights := fs.String("weights", "", "MeshFM weights: the released meshfm.pth (Google Drive, see threedle/MeshFM) or a .safetensors with its names")
	out := fs.String("o", "", "output .npy of features, N x 1536 (default: <input name>_meshfm.npy)")
	mode := fs.String("mode", "vertex", "where to read features: vertex (row i is the file's vertex i), face (face centroids), surface (the sampled points)")
	points := fs.String("points", "", "read features at these points instead (x y z per line, in the input's own frame); overrides -mode")
	nSample := fs.Int("n", 100000, "surface points fed to the encoder")
	nQuery := fs.Int("num-query", 0, "-mode surface: keep this many of the sampled points (0: all)")
	seed := fs.Uint64("seed", 0, "surface sampling seed (Light's generator: not upstream's torch draws)")
	fp16 := fs.Bool("fp16", false, "store the features as float16 (half the file)")
	pca := fs.String("pca", "", "also write a .ply coloured by a 3-component PCA of the features (a mesh for -mode vertex, else points)")
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, "usage: light meshfm -weights meshfm.pth [flags] <mesh.obj|.ply|points.xyz>\n\nPer-point 1536-dim shape features from MeshFM: the input is centred and scaled into the unit sphere, sampled over its surface (or subsampled, for a point cloud), encoded to a feature triplane in one forward pass, and read at the vertices, face centroids, sampled points or given points. Writes an .npy and, with -pca, a coloured .ply.\n\nflags:")
		fs.PrintDefaults()
	}
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	if fs.NArg() != 1 {
		fs.Usage()
		return fmt.Errorf("want one mesh or point cloud")
	}
	if *weights == "" {
		return fmt.Errorf("meshfm: -weights is required (the checkpoint is on Google Drive, linked from github.com/threedle/MeshFM)")
	}
	in := fs.Arg(0)
	if *out == "" {
		*out = strings.TrimSuffix(in, ext(in)) + "_meshfm.npy"
	}
	msh, err := mesh.Read(in)
	if err != nil {
		return err
	}
	v64 := make([]float64, len(msh.Vertices))
	for i, x := range msh.Vertices {
		v64[i] = float64(x)
	}
	vn, centre, scale, err := models.MeshFMNormalize(v64)
	if err != nil {
		return err
	}
	d, err := engine.PickDevice(*dev)
	if err != nil {
		return err
	}
	t0 := time.Now()
	m, err := models.LoadMeshFM(*weights, d)
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "loaded MeshFM in %.1f s (triplane %d^2 x %d)\n", time.Since(t0).Seconds(), m.Cfg.Resolution, m.Cfg.TriplaneDim)
	sample, err := models.MeshFMSampleSurface(vn, msh.Faces, *nSample, *seed)
	if err != nil {
		return err
	}
	var q []float32
	switch {
	case *points != "":
		read := mesh.Read
		switch strings.ToLower(ext(*points)) {
		case ".obj", ".ply":
		default:
			read = mesh.ReadPoints
		}
		pm, err := read(*points)
		if err != nil {
			return err
		}
		q = make([]float32, len(pm.Vertices))
		for i, x := range pm.Vertices {
			q[i] = float32((float64(x) - centre[i%3]) / scale)
		}
	case *mode == "vertex":
		q = make([]float32, len(vn))
		for i, x := range vn {
			q[i] = float32(x)
		}
	case *mode == "face":
		if len(msh.Faces) == 0 {
			return fmt.Errorf("meshfm: -mode face needs a mesh with faces")
		}
		for f := range msh.NumFaces() {
			for c := range 3 {
				s := 0.0
				for k := range 3 {
					s += vn[3*int(msh.Faces[3*f+k])+c]
				}
				q = append(q, float32(s/3))
			}
		}
	case *mode == "surface":
		q = sample
		if n := len(q) / 3; *nQuery > 0 && *nQuery < n {
			rng := rand.New(rand.NewPCG(*seed, 1))
			keep := rng.Perm(n)[:*nQuery]
			sub := make([]float32, 0, 3**nQuery)
			for _, i := range keep {
				sub = append(sub, q[3*i:3*i+3]...)
			}
			q = sub
		}
	default:
		return fmt.Errorf("meshfm: unknown -mode %q (vertex, face or surface)", *mode)
	}
	t1 := time.Now()
	tri, err := m.Encode(sample)
	if err != nil {
		return err
	}
	feats, err := m.Query(tri, q)
	if err != nil {
		return err
	}
	if feats, err = feats.To(device.CPU()); err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "encoded %d points, %d features of %d in %.1f s\n", len(sample)/3, feats.Dim(0), feats.Dim(1), time.Since(t1).Seconds())
	save := feats
	if *fp16 {
		if save, err = ops.Cast(feats, dtype.F16); err != nil {
			return err
		}
	}
	if err := npy.WriteFile(*out, save); err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "wrote %s\n", *out)
	if *pca != "" {
		cols := meshfmPCAColors(tensor.MustSlice[float32](feats), feats.Dim(1))
		pm := &mesh.Mesh{Colors: cols, ColorChannels: 3}
		if *points == "" && *mode == "vertex" {
			pm.Vertices, pm.Faces = msh.Vertices, msh.Faces
		} else {
			pm.Vertices = make([]float32, len(q))
			for i, x := range q {
				pm.Vertices[i] = float32(float64(x)*scale + centre[i%3])
			}
		}
		if err := mesh.WritePLY(*pca, pm); err != nil {
			return err
		}
		fmt.Fprintf(os.Stderr, "wrote %s\n", *pca)
	}
	return nil
}

// meshfmPCAColors maps rows (N × C) to RGB in [0, 1] by their first three
// principal components (fitted on up to 8192 evenly spaced rows by power
// iteration), each clipped to its 1st..99th percentile, as MeshFM's
// pca_colors does.
func meshfmPCAColors(x []float32, C int) []float32 {
	n := len(x) / C
	step := max(1, n/8192)
	var rows []int
	for i := 0; i < n; i += step {
		rows = append(rows, i)
	}
	mean := make([]float64, C)
	for _, i := range rows {
		for c := range C {
			mean[c] += float64(x[i*C+c])
		}
	}
	for c := range mean {
		mean[c] /= float64(len(rows))
	}
	fit := make([][]float64, len(rows))
	for k, i := range rows {
		fit[k] = make([]float64, C)
		for c := range C {
			fit[k][c] = float64(x[i*C+c]) - mean[c]
		}
	}
	var comps [][]float64
	rng := rand.New(rand.NewPCG(1, 2))
	for range 3 {
		v := make([]float64, C)
		for c := range v {
			v[c] = rng.NormFloat64()
		}
		for range 60 {
			w := make([]float64, C)
			for _, r := range fit {
				dot := 0.0
				for c := range C {
					dot += r[c] * v[c]
				}
				for c := range C {
					w[c] += dot * r[c]
				}
			}
			for _, u := range comps { // deflate
				dot := 0.0
				for c := range C {
					dot += w[c] * u[c]
				}
				for c := range C {
					w[c] -= dot * u[c]
				}
			}
			norm := 0.0
			for _, a := range w {
				norm += a * a
			}
			norm = math.Sqrt(norm)
			if norm == 0 {
				break
			}
			for c := range C {
				v[c] = w[c] / norm
			}
		}
		comps = append(comps, v)
	}
	out := make([]float32, 3*n)
	for k, u := range comps {
		proj := make([]float64, n)
		for i := range n {
			dot := 0.0
			for c := range C {
				dot += (float64(x[i*C+c]) - mean[c]) * u[c]
			}
			proj[i] = dot
		}
		sorted := slices.Clone(proj)
		slices.Sort(sorted)
		lo, hi := sorted[int(0.01*float64(n-1))], sorted[int(0.99*float64(n-1))]
		span := hi - lo
		if span <= 1e-8 {
			span = 1
		}
		for i := range n {
			out[3*i+k] = float32(min(max((proj[i]-lo)/span, 0), 1))
		}
	}
	return out
}
