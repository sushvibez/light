package mesh

import (
	"math"
	"slices"
)

// FillHoles closes boundary loops of at most maxEdges edges (meshfix's
// fill_small_boundaries as AniGen's postprocess_mesh calls it, without its
// refinement: the loop is triangulated by ear clipping, shortest new edge
// first, with no interior vertices) and returns the mesh with the new
// faces appended (vertices unchanged) and the number of holes filled.
// Loops through a non-manifold boundary vertex are left open.
func FillHoles(m *Mesh, maxEdges int) (*Mesh, int) {
	type edge struct{ a, b int32 }
	F := m.NumFaces()
	half := make(map[edge]bool, 3*F)
	for f := range F {
		for k := range 3 {
			half[edge{m.Faces[3*f+k], m.Faces[3*f+(k+1)%3]}] = true
		}
	}
	// The missing twins of boundary half-edges, keyed by their start.
	next := map[int32][]int32{}
	for e := range half {
		if !half[edge{e.b, e.a}] {
			next[e.b] = append(next[e.b], e.a)
		}
	}
	out := &Mesh{Vertices: m.Vertices, Faces: append([]int32(nil), m.Faces...), Colors: m.Colors, ColorChannels: m.ColorChannels}
	used := map[int32]bool{}
	filled := 0
	pos := func(v int32) [3]float64 {
		return [3]float64{float64(m.Vertices[3*v]), float64(m.Vertices[3*v+1]), float64(m.Vertices[3*v+2])}
	}
	dist := func(a, b int32) float64 {
		p, q := pos(a), pos(b)
		return math.Sqrt((p[0]-q[0])*(p[0]-q[0]) + (p[1]-q[1])*(p[1]-q[1]) + (p[2]-q[2])*(p[2]-q[2]))
	}
	starts := make([]int32, 0, len(next))
	for v := range next {
		starts = append(starts, v)
	}
	slices.Sort(starts)
	for _, start := range starts {
		outs := next[start]
		if used[start] || len(outs) != 1 {
			continue
		}
		loop := []int32{start}
		ok := true
		for v := outs[0]; v != start; {
			nv := next[v]
			if len(nv) != 1 || used[v] || len(loop) > maxEdges {
				ok = false
				break
			}
			loop = append(loop, v)
			v = nv[0]
		}
		if !ok || len(loop) < 3 || len(loop) > maxEdges {
			continue
		}
		for _, v := range loop {
			used[v] = true
		}
		// Ear clipping: the loop runs along the missing twins, so the ear
		// (l[i−1], l[i], l[i+1]) is a correctly oriented face.
		l := loop
		for len(l) > 3 {
			best, bestLen := -1, math.Inf(1)
			for i := range l {
				a, c := l[(i+len(l)-1)%len(l)], l[(i+1)%len(l)]
				if half[edge{a, c}] || half[edge{c, a}] { // the diagonal is already an edge
					continue
				}
				if d := dist(a, c); d < bestLen {
					best, bestLen = i, d
				}
			}
			if best < 0 {
				best = 0
			}
			a, b, c := l[(best+len(l)-1)%len(l)], l[best], l[(best+1)%len(l)]
			out.Faces = append(out.Faces, a, b, c)
			half[edge{a, b}], half[edge{b, c}], half[edge{c, a}] = true, true, true
			l = append(append([]int32(nil), l[:best]...), l[best+1:]...)
		}
		out.Faces = append(out.Faces, l[0], l[1], l[2])
		filled++
	}
	return out, filled
}

// FillHolesFan closes boundary loops whose perimeter is below maxPerimeter
// the way CuMesh's fill_holes does (TRELLIS.2's Mesh.fill_holes, 0.03 by
// default): one new vertex per loop at the mean of its edges' midpoints and
// a fan of triangles from each boundary edge to it. Unlike CuMesh, whose
// fan faces take each edge's vertices in index order, the faces here
// follow the loop so they keep the surrounding faces' orientation. Loops
// through a non-manifold boundary vertex are left open. Returns the mesh
// with the new vertices (coloured with the loop's mean colour) and faces
// appended, and the number of holes filled.
func FillHolesFan(m *Mesh, maxPerimeter float64) (*Mesh, int) {
	type edge struct{ a, b int32 }
	F := m.NumFaces()
	half := make(map[edge]bool, 3*F)
	for f := range F {
		for k := range 3 {
			half[edge{m.Faces[3*f+k], m.Faces[3*f+(k+1)%3]}] = true
		}
	}
	next := map[int32][]int32{}
	for e := range half {
		if !half[edge{e.b, e.a}] {
			next[e.b] = append(next[e.b], e.a)
		}
	}
	out := &Mesh{Vertices: append([]float32(nil), m.Vertices...), Faces: append([]int32(nil), m.Faces...),
		ColorChannels: m.ColorChannels}
	if m.Colors != nil {
		out.Colors = append([]float32(nil), m.Colors...)
	}
	pos := func(v int32) [3]float64 {
		return [3]float64{float64(m.Vertices[3*v]), float64(m.Vertices[3*v+1]), float64(m.Vertices[3*v+2])}
	}
	starts := make([]int32, 0, len(next))
	for v := range next {
		starts = append(starts, v)
	}
	slices.Sort(starts)
	used := map[int32]bool{}
	filled := 0
	for _, start := range starts {
		if used[start] || len(next[start]) != 1 {
			continue
		}
		loop := []int32{start}
		ok := true
		for v := next[start][0]; v != start; {
			nv := next[v]
			if len(nv) != 1 || used[v] || len(loop) > len(next) {
				ok = false
				break
			}
			loop = append(loop, v)
			v = nv[0]
		}
		if !ok || len(loop) < 3 {
			continue
		}
		for _, v := range loop {
			used[v] = true
		}
		var per float64
		var mid [3]float64
		for i, a := range loop {
			p, q := pos(a), pos(loop[(i+1)%len(loop)])
			d := sub3(q, p)
			per += math.Sqrt(dot3(d, d))
			for k := range 3 {
				mid[k] += (p[k] + q[k]) / 2
			}
		}
		if per >= maxPerimeter {
			continue
		}
		c := int32(out.NumVertices())
		for k := range 3 {
			out.Vertices = append(out.Vertices, float32(mid[k]/float64(len(loop))))
		}
		if out.Colors != nil {
			C := out.ColorChannels
			col := make([]float32, C)
			for _, v := range loop {
				for k := range C {
					col[k] += m.Colors[int(v)*C+k] / float32(len(loop))
				}
			}
			out.Colors = append(out.Colors, col...)
		}
		for i, a := range loop {
			out.Faces = append(out.Faces, a, loop[(i+1)%len(loop)], c)
		}
		filled++
	}
	return out, filled
}

// Compact drops the vertices no face uses (with their colours) and
// renumbers the faces.
func Compact(m *Mesh) *Mesh {
	V := m.NumVertices()
	remap := make([]int32, V)
	for i := range remap {
		remap[i] = -1
	}
	out := &Mesh{ColorChannels: m.ColorChannels}
	for _, f := range m.Faces {
		if remap[f] < 0 {
			remap[f] = int32(out.NumVertices())
			out.Vertices = append(out.Vertices, m.Vertices[3*f:3*f+3]...)
			if m.Colors != nil {
				C := m.ColorChannels
				out.Colors = append(out.Colors, m.Colors[int(f)*C:int(f+1)*C]...)
			}
		}
		out.Faces = append(out.Faces, remap[f])
	}
	return out
}

// BoundaryEdges counts the edges with a single face (0 for a closed mesh).
func BoundaryEdges(m *Mesh) int {
	type edge struct{ a, b int32 }
	n := map[edge]int{}
	for f := range m.NumFaces() {
		for k := range 3 {
			a, b := m.Faces[3*f+k], m.Faces[3*f+(k+1)%3]
			if a > b {
				a, b = b, a
			}
			n[edge{a, b}]++
		}
	}
	c := 0
	for _, k := range n {
		if k == 1 {
			c++
		}
	}
	return c
}

// Watertight reports whether every edge has exactly two faces that use it
// in opposite directions (a closed, consistently oriented 2-manifold
// edge structure).
func Watertight(m *Mesh) bool {
	type edge struct{ a, b int32 }
	n := map[edge]int{}
	for f := range m.NumFaces() {
		for k := range 3 {
			n[edge{m.Faces[3*f+k], m.Faces[3*f+(k+1)%3]}]++
		}
	}
	for e, k := range n {
		if k != 1 || n[edge{e.b, e.a}] != 1 {
			return false
		}
	}
	return len(n) > 0
}

// TransferAttributes re-samples per-vertex attributes (C per vertex) of
// src onto points by barycentric interpolation on the closest triangle
// (AniGen's barycentric_transfer_attributes: clipped, renormalised
// barycentrics), through a uniform grid of the triangles.
func TransferAttributes(src *Mesh, attrs []float32, C int, points []float32) []float32 {
	F := src.NumFaces()
	P := len(points) / 3
	out := make([]float32, P*C)
	if F == 0 {
		return out
	}
	vp := func(i int32) [3]float64 {
		return [3]float64{float64(src.Vertices[3*i]), float64(src.Vertices[3*i+1]), float64(src.Vertices[3*i+2])}
	}
	lo, hi := [3]float64{math.Inf(1), math.Inf(1), math.Inf(1)}, [3]float64{math.Inf(-1), math.Inf(-1), math.Inf(-1)}
	for i := range src.NumVertices() {
		p := vp(int32(i))
		for k := range 3 {
			lo[k], hi[k] = math.Min(lo[k], p[k]), math.Max(hi[k], p[k])
		}
	}
	n := max(1, int(math.Cbrt(float64(F)/2)))
	size := 0.0
	for k := range 3 {
		size = math.Max(size, hi[k]-lo[k])
	}
	cell := size/float64(n) + 1e-12
	dims := [3]int{}
	for k := range 3 {
		dims[k] = max(1, int((hi[k]-lo[k])/cell)+1)
	}
	idx := func(c [3]int) int { return (c[2]*dims[1]+c[1])*dims[0] + c[0] }
	cellOf := func(p [3]float64) [3]int {
		var c [3]int
		for k := range 3 {
			c[k] = min(dims[k]-1, max(0, int((p[k]-lo[k])/cell)))
		}
		return c
	}
	grid := make([][]int32, dims[0]*dims[1]*dims[2])
	for f := range F {
		a, b, c := vp(src.Faces[3*f]), vp(src.Faces[3*f+1]), vp(src.Faces[3*f+2])
		var mn, mx [3]float64
		for k := range 3 {
			mn[k] = math.Min(a[k], math.Min(b[k], c[k]))
			mx[k] = math.Max(a[k], math.Max(b[k], c[k]))
		}
		c0, c1 := cellOf(mn), cellOf(mx)
		for z := c0[2]; z <= c1[2]; z++ {
			for y := c0[1]; y <= c1[1]; y++ {
				for x := c0[0]; x <= c1[0]; x++ {
					grid[idx([3]int{x, y, z})] = append(grid[idx([3]int{x, y, z})], int32(f))
				}
			}
		}
	}
	for i := range P {
		p := [3]float64{float64(points[3*i]), float64(points[3*i+1]), float64(points[3*i+2])}
		pc := cellOf(p)
		best, bestD := int32(-1), math.Inf(1)
		var bestQ [3]float64
		for r := 0; ; r++ {
			for z := pc[2] - r; z <= pc[2]+r; z++ {
				for y := pc[1] - r; y <= pc[1]+r; y++ {
					for x := pc[0] - r; x <= pc[0]+r; x++ {
						if x < 0 || y < 0 || z < 0 || x >= dims[0] || y >= dims[1] || z >= dims[2] {
							continue
						}
						if max(abs(x-pc[0]), abs(y-pc[1]), abs(z-pc[2])) != r {
							continue
						}
						for _, f := range grid[idx([3]int{x, y, z})] {
							q := closestOnTriangle(p, vp(src.Faces[3*f]), vp(src.Faces[3*f+1]), vp(src.Faces[3*f+2]))
							d := (q[0]-p[0])*(q[0]-p[0]) + (q[1]-p[1])*(q[1]-p[1]) + (q[2]-p[2])*(q[2]-p[2])
							if d < bestD {
								best, bestD, bestQ = f, d, q
							}
						}
					}
				}
			}
			// Cells beyond ring r are at least r·cell away from p.
			if best >= 0 && math.Sqrt(bestD) <= float64(r)*cell {
				break
			}
			if r > dims[0]+dims[1]+dims[2] {
				break
			}
		}
		fv := [3]int32{src.Faces[3*best], src.Faces[3*best+1], src.Faces[3*best+2]}
		bary := barycentric(bestQ, vp(fv[0]), vp(fv[1]), vp(fv[2]))
		for c := range C {
			var s float64
			for k := range 3 {
				s += bary[k] * float64(attrs[int(fv[k])*C+c])
			}
			out[i*C+c] = float32(s)
		}
	}
	return out
}

func abs(x int) int {
	if x < 0 {
		return -x
	}
	return x
}

func sub3(a, b [3]float64) [3]float64 { return [3]float64{a[0] - b[0], a[1] - b[1], a[2] - b[2]} }
func dot3(a, b [3]float64) float64    { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2] }

// closestOnTriangle is the point of triangle abc nearest p (Ericson's
// region test).
func closestOnTriangle(p, a, b, c [3]float64) [3]float64 {
	ab, ac, ap := sub3(b, a), sub3(c, a), sub3(p, a)
	d1, d2 := dot3(ab, ap), dot3(ac, ap)
	if d1 <= 0 && d2 <= 0 {
		return a
	}
	bp := sub3(p, b)
	d3, d4 := dot3(ab, bp), dot3(ac, bp)
	if d3 >= 0 && d4 <= d3 {
		return b
	}
	at := func(o, d [3]float64, t float64) [3]float64 {
		return [3]float64{o[0] + t*d[0], o[1] + t*d[1], o[2] + t*d[2]}
	}
	vc := d1*d4 - d3*d2
	if vc <= 0 && d1 >= 0 && d3 <= 0 {
		return at(a, ab, d1/(d1-d3))
	}
	cp := sub3(p, c)
	d5, d6 := dot3(ab, cp), dot3(ac, cp)
	if d6 >= 0 && d5 <= d6 {
		return c
	}
	vb := d5*d2 - d1*d6
	if vb <= 0 && d2 >= 0 && d6 <= 0 {
		return at(a, ac, d2/(d2-d6))
	}
	va := d3*d6 - d5*d4
	if va <= 0 && d4-d3 >= 0 && d5-d6 >= 0 {
		return at(b, sub3(c, b), (d4-d3)/((d4-d3)+(d5-d6)))
	}
	den := 1 / (va + vb + vc)
	v, w := vb*den, vc*den
	return [3]float64{a[0] + ab[0]*v + ac[0]*w, a[1] + ab[1]*v + ac[1]*w, a[2] + ab[2]*v + ac[2]*w}
}

// barycentric is barycentric_transfer_attributes' weights of q in abc:
// the dot-product solve, clipped at 0 and renormalised.
func barycentric(q, a, b, c [3]float64) [3]float64 {
	e0, e1, w := sub3(b, a), sub3(c, a), sub3(q, a)
	d00, d01, d11 := dot3(e0, e0), dot3(e0, e1), dot3(e1, e1)
	d20, d21 := dot3(w, e0), dot3(w, e1)
	den := d00*d11 - d01*d01
	if math.Abs(den) < 1e-12 {
		den = 1e-12
	}
	b1 := (d11*d20 - d01*d21) / den
	b2 := (d00*d21 - d01*d20) / den
	r := [3]float64{math.Max(1-b1-b2, 0), math.Max(b1, 0), math.Max(b2, 0)}
	s := math.Max(r[0]+r[1]+r[2], 1e-12)
	return [3]float64{r[0] / s, r[1] / s, r[2] / s}
}
