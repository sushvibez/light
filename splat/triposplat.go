package splat

import (
	"encoding/binary"
	"math"
	"os"
	"sort"
)

// TripoSplatPLYRows returns the vertex rows TripoSplat's Gaussian.save_ply
// writes: PLYRows' layout and transform, with rotations converted by its
// _matrix_to_quat (the trace branch, so w ≥ 0, unless 1 + trace is 0).
func TripoSplatPLYRows(g *Gaussians) []float32 { return plyRows(g, tripoRotation) }

// WriteTripoSplatPLY writes g as TripoSplat's Gaussian.save_ply does
// (TripoSplatPLYRows).
func WriteTripoSplatPLY(path string, g *Gaussians) error {
	return writePLYRows(path, len(g.Opacity), TripoSplatPLYRows(g))
}

// tripoRotation is _matrix_to_quat(T · _quat_to_matrix(q)) (triposplat.py),
// q = (w, x, y, z).
func tripoRotation(q [4]float64) [4]float64 {
	nq := math.Sqrt(q[0]*q[0] + q[1]*q[1] + q[2]*q[2] + q[3]*q[3])
	w, x, y, z := q[0]/nq, q[1]/nq, q[2]/nq, q[3]/nq
	R := [3][3]float64{
		{1 - 2*(y*y+z*z), 2 * (x*y - w*z), 2 * (x*z + w*y)},
		{2 * (x*y + w*z), 1 - 2*(x*x+z*z), 2 * (y*z - w*x)},
		{2 * (x*z - w*y), 2 * (y*z + w*x), 1 - 2*(x*x+y*y)},
	}
	m := [3][3]float64{R[0], {-R[2][0], -R[2][1], -R[2][2]}, R[1]} // T·R
	var o [4]float64
	if s := math.Sqrt(math.Max(m[0][0]+m[1][1]+m[2][2]+1, 0)) * 2; s != 0 {
		o = [4]float64{0.25 * s, (m[2][1] - m[1][2]) / s, (m[0][2] - m[2][0]) / s, (m[1][0] - m[0][1]) / s}
	} else if m[0][0] >= m[1][1] && m[0][0] >= m[2][2] {
		s := math.Sqrt(math.Max(1+m[0][0]-m[1][1]-m[2][2], 0)) * 2
		o = [4]float64{(m[2][1] - m[1][2]) / s, 0.25 * s, (m[0][1] + m[1][0]) / s, (m[0][2] + m[2][0]) / s}
	} else if m[1][1] >= m[2][2] {
		s := math.Sqrt(math.Max(1+m[1][1]-m[0][0]-m[2][2], 0)) * 2
		o = [4]float64{(m[0][2] - m[2][0]) / s, (m[0][1] + m[1][0]) / s, 0.25 * s, (m[1][2] + m[2][1]) / s}
	} else {
		s := math.Sqrt(math.Max(1+m[2][2]-m[0][0]-m[1][1], 0)) * 2
		o = [4]float64{(m[1][0] - m[0][1]) / s, (m[0][2] + m[2][0]) / s, (m[1][2] + m[2][1]) / s, 0.25 * s}
	}
	n := math.Sqrt(o[0]*o[0] + o[1]*o[1] + o[2]*o[2] + o[3]*o[3])
	for i := range o {
		o[i] /= n
	}
	return o
}

// SplatBytes encodes g in the .splat format (antimatter15's viewer, as
// TripoSplat's Gaussian.to_splat_bytes writes it): 32 bytes per Gaussian
// in the y-up frame — position and activated scale (3 × F32 each), RGBA
// (RGB from the SH DC term, A the opacity) and the unit rotation as
// q·128 + 128, all bytes truncated after clamping to [0, 255] — sorted by
// opacity × scale volume, largest first.
func SplatBytes(g *Gaussians) []byte {
	n := len(g.Opacity)
	key := make([]float32, n)
	order := make([]int, n)
	for i := range n {
		key[i] = -g.Opacity[i] * (g.Scaling[3*i] * g.Scaling[3*i+1] * g.Scaling[3*i+2])
		order[i] = i
	}
	sort.SliceStable(order, func(a, b int) bool { return key[order[a]] < key[order[b]] })
	u8 := func(v float64) byte { return byte(math.Min(math.Max(v, 0), 255)) }
	const c0 = 0.28209479177387814
	out := make([]byte, 32*n)
	for j, i := range order {
		b := out[32*j : 32*(j+1)]
		x, y, z := g.XYZ[3*i], g.XYZ[3*i+1], g.XYZ[3*i+2]
		for k, v := range []float32{x, -z, y, g.Scaling[3*i], g.Scaling[3*i+1], g.Scaling[3*i+2]} {
			binary.LittleEndian.PutUint32(b[4*k:], math.Float32bits(v))
		}
		for k := range 3 {
			b[24+k] = u8(float64((g.FeaturesDC[3*i+k]*float32(c0) + 0.5) * 255))
		}
		b[27] = u8(float64(g.Opacity[i] * 255))
		q := tripoRotation([4]float64{float64(g.Rotation[4*i]), float64(g.Rotation[4*i+1]), float64(g.Rotation[4*i+2]), float64(g.Rotation[4*i+3])})
		for k := range 4 {
			b[28+k] = u8(q[k]*128 + 128)
		}
	}
	return out
}

// WriteSplat writes g as a .splat file (SplatBytes).
func WriteSplat(path string, g *Gaussians) error { return os.WriteFile(path, SplatBytes(g), 0o644) }
