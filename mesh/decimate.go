package mesh

import (
	"container/heap"
	"math"
	"slices"
)

// Decimation by quadric edge collapse (Garland and Heckbert), the
// operation behind AniGen's postprocess_mesh (pyvista's decimate:
// vtkQuadricDecimation). Every vertex carries the sum of its faces'
// plane quadrics (area weighted); boundary edges add a heavy plane
// perpendicular to their face, so open borders stay in place. Edges
// collapse cheapest first to the point minimising the summed quadric (an
// endpoint or the midpoint when that system is singular), and a collapse
// is refused when it would break the surface: the endpoints' common
// neighbours must be just the edge's opposite vertices (the link
// condition: a closed manifold stays closed and manifold), no face may
// flip or degenerate, and an interior edge between two boundary vertices
// may not close a border.

type quadric [10]float64 // a2 ab ac ad b2 bc bd c2 cd d2

func planeQuadric(a, b, c, d, w float64) quadric {
	return quadric{w * a * a, w * a * b, w * a * c, w * a * d, w * b * b, w * b * c, w * b * d, w * c * c, w * c * d, w * d * d}
}

func (q *quadric) add(o quadric) {
	for i := range q {
		q[i] += o[i]
	}
}

func (q *quadric) eval(x, y, z float64) float64 {
	return q[0]*x*x + 2*q[1]*x*y + 2*q[2]*x*z + 2*q[3]*x + q[4]*y*y + 2*q[5]*y*z + 2*q[6]*y + q[7]*z*z + 2*q[8]*z + q[9]
}

// optimum solves ∇q = 0; ok is false when the system is (near) singular.
func (q *quadric) optimum() (x, y, z float64, ok bool) {
	a := [3][3]float64{{q[0], q[1], q[2]}, {q[1], q[4], q[5]}, {q[2], q[5], q[7]}}
	b := [3]float64{-q[3], -q[6], -q[8]}
	det := a[0][0]*(a[1][1]*a[2][2]-a[1][2]*a[2][1]) - a[0][1]*(a[1][0]*a[2][2]-a[1][2]*a[2][0]) + a[0][2]*(a[1][0]*a[2][1]-a[1][1]*a[2][0])
	scale := math.Abs(a[0][0]) + math.Abs(a[1][1]) + math.Abs(a[2][2])
	if scale == 0 || math.Abs(det) < 1e-12*scale*scale*scale {
		return 0, 0, 0, false
	}
	solve := func(col int) float64 {
		m := a
		for r := range 3 {
			m[r][col] = b[r]
		}
		return (m[0][0]*(m[1][1]*m[2][2]-m[1][2]*m[2][1]) - m[0][1]*(m[1][0]*m[2][2]-m[1][2]*m[2][0]) + m[0][2]*(m[1][0]*m[2][1]-m[1][1]*m[2][0])) / det
	}
	return solve(0), solve(1), solve(2), true
}

type collapse struct {
	cost   float64
	u, v   int32
	su, sv uint32
	p      [3]float64
}

type collapseHeap []collapse

func (h collapseHeap) Len() int           { return len(h) }
func (h collapseHeap) Less(i, j int) bool { return h[i].cost < h[j].cost }
func (h collapseHeap) Swap(i, j int)      { h[i], h[j] = h[j], h[i] }
func (h *collapseHeap) Push(x any)        { *h = append(*h, x.(collapse)) }
func (h *collapseHeap) Pop() any {
	old := *h
	x := old[len(old)-1]
	*h = old[:len(old)-1]
	return x
}

type decimator struct {
	pos      [][3]float64
	faces    [][3]int32
	dead     []bool // faces
	gone     []bool // vertices
	vf       [][]int32
	q        []quadric
	stamp    []uint32
	boundary []bool
	h        collapseHeap
	alive    int
}

func (d *decimator) normal(a, b, c [3]float64) ([3]float64, float64) {
	e1 := [3]float64{b[0] - a[0], b[1] - a[1], b[2] - a[2]}
	e2 := [3]float64{c[0] - a[0], c[1] - a[1], c[2] - a[2]}
	n := [3]float64{e1[1]*e2[2] - e1[2]*e2[1], e1[2]*e2[0] - e1[0]*e2[2], e1[0]*e2[1] - e1[1]*e2[0]}
	l := math.Sqrt(n[0]*n[0] + n[1]*n[1] + n[2]*n[2])
	return n, l
}

// faceList drops dead faces from v's incidence list and returns it.
func (d *decimator) faceList(v int32) []int32 {
	fs := d.vf[v][:0]
	for _, f := range d.vf[v] {
		if !d.dead[f] {
			fs = append(fs, f)
		}
	}
	d.vf[v] = fs
	return fs
}

func (d *decimator) neighbours(v int32, out map[int32]bool) {
	for _, f := range d.faceList(v) {
		for _, w := range d.faces[f] {
			if w != v {
				out[w] = true
			}
		}
	}
}

func (d *decimator) push(u, v int32) {
	if u > v {
		u, v = v, u
	}
	q := d.q[u]
	q.add(d.q[v])
	var p [3]float64
	cost := math.Inf(1)
	if x, y, z, ok := q.optimum(); ok {
		p, cost = [3]float64{x, y, z}, q.eval(x, y, z)
	}
	a, b := d.pos[u], d.pos[v]
	for _, c := range [][3]float64{a, b, {(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2}} {
		if e := q.eval(c[0], c[1], c[2]); e < cost {
			p, cost = c, e
		}
	}
	heap.Push(&d.h, collapse{cost: math.Max(cost, 0), u: u, v: v, su: d.stamp[u], sv: d.stamp[v], p: p})
}

// valid reports whether collapsing (u, v) to p keeps the surface sound.
func (d *decimator) valid(u, v int32, p [3]float64) bool {
	nu, nv := map[int32]bool{}, map[int32]bool{}
	d.neighbours(u, nu)
	d.neighbours(v, nv)
	if !nu[v] {
		return false
	}
	common := 0
	for w := range nu {
		if nv[w] {
			common++
		}
	}
	shared := 0 // faces on the edge
	for _, f := range d.vf[u] {
		fc := d.faces[f]
		if fc[0] == v || fc[1] == v || fc[2] == v {
			shared++
		}
	}
	if shared == 0 || common != shared {
		return false
	}
	if shared == 2 && d.boundary[u] && d.boundary[v] {
		return false
	}
	if len(nu)+len(nv) <= 4 { // a tetrahedron or smaller
		return false
	}
	for _, w := range []int32{u, v} {
		for _, f := range d.vf[w] {
			fc := d.faces[f]
			if (fc[0] == u || fc[1] == u || fc[2] == u) && (fc[0] == v || fc[1] == v || fc[2] == v) {
				continue
			}
			var o, n [3][3]float64
			for k, x := range fc {
				o[k] = d.pos[x]
				n[k] = o[k]
				if x == w {
					n[k] = p
				}
			}
			no, lo := d.normal(o[0], o[1], o[2])
			nn, ln := d.normal(n[0], n[1], n[2])
			if ln <= 1e-12*lo || no[0]*nn[0]+no[1]*nn[1]+no[2]*nn[2] <= 0.05*lo*ln {
				return false
			}
		}
	}
	return true
}

func (d *decimator) collapse(u, v int32, p [3]float64) {
	for _, f := range d.vf[u] {
		fc := d.faces[f]
		if fc[0] == v || fc[1] == v || fc[2] == v {
			d.dead[f] = true
			d.alive--
		}
	}
	for _, f := range d.faceList(v) {
		for k := range 3 {
			if d.faces[f][k] == v {
				d.faces[f][k] = u
			}
		}
		d.vf[u] = append(d.vf[u], f)
	}
	d.vf[v] = nil
	d.gone[v] = true
	d.pos[u] = p
	d.q[u].add(d.q[v])
	d.boundary[u] = d.boundary[u] || d.boundary[v]
	d.stamp[u]++ // u's queued edges are stale; v's are gone
	d.stamp[v]++
	nb := map[int32]bool{}
	d.neighbours(u, nb)
	ws := make([]int32, 0, len(nb))
	for w := range nb {
		ws = append(ws, w)
	}
	slices.Sort(ws) // deterministic queue order
	for _, w := range ws {
		d.push(u, w) // other edges keep their costs; validity is checked when popped
	}
}

// Decimate reduces m to at most targetFaces triangles (as close as the
// surface allows) by quadric edge collapse. The result has new vertices
// (positions moved to the collapse optima); Colors are carried over from
// the surviving source vertex. VertexMap gives each output vertex's source
// vertex (for attributes the caller re-samples, see TransferAttributes).
func Decimate(m *Mesh, targetFaces int) (*Mesh, []int32) {
	V, F := m.NumVertices(), m.NumFaces()
	d := &decimator{pos: make([][3]float64, V), faces: make([][3]int32, F), dead: make([]bool, F), gone: make([]bool, V),
		vf: make([][]int32, V), q: make([]quadric, V), stamp: make([]uint32, V), boundary: make([]bool, V), alive: F}
	for i := range V {
		d.pos[i] = [3]float64{float64(m.Vertices[3*i]), float64(m.Vertices[3*i+1]), float64(m.Vertices[3*i+2])}
	}
	type edge struct{ a, b int32 }
	edgeFaces := map[edge]int{}
	edgeFace := map[edge]int32{}
	for f := range F {
		fc := [3]int32{m.Faces[3*f], m.Faces[3*f+1], m.Faces[3*f+2]}
		d.faces[f] = fc
		if fc[0] == fc[1] || fc[1] == fc[2] || fc[0] == fc[2] {
			d.dead[f] = true
			d.alive--
			continue
		}
		for _, x := range fc {
			d.vf[x] = append(d.vf[x], int32(f))
		}
		n, l := d.normal(d.pos[fc[0]], d.pos[fc[1]], d.pos[fc[2]])
		if l > 0 {
			a, b, c := n[0]/l, n[1]/l, n[2]/l
			p := d.pos[fc[0]]
			pq := planeQuadric(a, b, c, -(a*p[0] + b*p[1] + c*p[2]), l/2)
			for _, x := range fc {
				d.q[x].add(pq)
			}
		}
		for k := range 3 {
			a, b := fc[k], fc[(k+1)%3]
			if a > b {
				a, b = b, a
			}
			edgeFaces[edge{a, b}]++
			edgeFace[edge{a, b}] = int32(f)
		}
	}
	edges := make([]edge, 0, len(edgeFaces))
	for e := range edgeFaces {
		edges = append(edges, e)
	}
	slices.SortFunc(edges, func(x, y edge) int {
		if x.a != y.a {
			return int(x.a - y.a)
		}
		return int(x.b - y.b)
	})
	// Boundary edges: a heavy plane through the edge, perpendicular to its face.
	for _, e := range edges {
		if edgeFaces[e] != 1 {
			continue
		}
		d.boundary[e.a], d.boundary[e.b] = true, true
		fc := d.faces[edgeFace[e]]
		fn, fl := d.normal(d.pos[fc[0]], d.pos[fc[1]], d.pos[fc[2]])
		pa, pb := d.pos[e.a], d.pos[e.b]
		ev := [3]float64{pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]}
		el := math.Sqrt(ev[0]*ev[0] + ev[1]*ev[1] + ev[2]*ev[2])
		if fl == 0 || el == 0 {
			continue
		}
		pn := [3]float64{ev[1]*fn[2] - ev[2]*fn[1], ev[2]*fn[0] - ev[0]*fn[2], ev[0]*fn[1] - ev[1]*fn[0]}
		pl := math.Sqrt(pn[0]*pn[0] + pn[1]*pn[1] + pn[2]*pn[2])
		a, b, c := pn[0]/pl, pn[1]/pl, pn[2]/pl
		pq := planeQuadric(a, b, c, -(a*pa[0] + b*pa[1] + c*pa[2]), 1000*el*el)
		d.q[e.a].add(pq)
		d.q[e.b].add(pq)
	}
	for _, e := range edges {
		d.push(e.a, e.b)
	}
	for d.alive > targetFaces && d.h.Len() > 0 {
		c := heap.Pop(&d.h).(collapse)
		if d.gone[c.u] || d.gone[c.v] || c.su != d.stamp[c.u] || c.sv != d.stamp[c.v] {
			continue
		}
		if !d.valid(c.u, c.v, c.p) {
			continue
		}
		d.collapse(c.u, c.v, c.p)
	}
	// Compact.
	remap := make([]int32, V)
	var vmap []int32
	out := &Mesh{ColorChannels: m.ColorChannels}
	for i := range V {
		remap[i] = -1
	}
	for f := range F {
		if d.dead[f] {
			continue
		}
		for _, x := range d.faces[f] {
			if remap[x] < 0 {
				remap[x] = int32(len(vmap))
				vmap = append(vmap, x)
				p := d.pos[x]
				out.Vertices = append(out.Vertices, float32(p[0]), float32(p[1]), float32(p[2]))
				if m.Colors != nil {
					cc := m.ColorChannels
					out.Colors = append(out.Colors, m.Colors[int(x)*cc:(int(x)+1)*cc]...)
				}
			}
			out.Faces = append(out.Faces, remap[x])
		}
	}
	return out, vmap
}
