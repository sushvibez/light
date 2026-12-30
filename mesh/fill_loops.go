package mesh

import (
	"math"
	"slices"
	"sort"
)

// FillHoleLoops is Direct3D-V3's fill_holes_torch with its fillhole_cpp
// extension (direct3d/utils/fill_holes.py, third_party/fill_holes): faces
// with exactly two boundary edges and the first face of every edge shared by
// more than two faces are dropped; the boundary edges (reversed) of faces
// with fewer than three are chained into loops (build_boundary_loops1, in
// vertex order), and each loop whose sides and new diagonals are all at most
// maxEdge long is ear-clipped, smallest turning angle first (+10 when the
// diagonal already exists); loops that cannot be finished add nothing.
// maxEdge ≤ 0 means no limit. Vertices are unchanged (unreferenced ones
// stay); returns the mesh and the number of loops filled.
func FillHoleLoops(m *Mesh, maxEdge float64) (*Mesh, int) {
	faces := m.Faces
	F := len(faces) / 3
	if F == 0 {
		return m, 0
	}
	nv := int64(m.NumVertices())
	g := groupEdges(faces, nv)
	keep := make([]bool, F)
	for i := range keep {
		keep[i] = true
	}
	nb := map[int]int{}
	for u, c := range g.counts {
		if c == 1 {
			nb[g.first[u]%F]++
		}
	}
	drop := false
	for f, c := range nb {
		if c == 2 {
			keep[f] = false
			drop = true
		}
	}
	for u, c := range g.counts {
		if c > 2 {
			keep[g.first[u]%F] = false
			drop = true
		}
	}
	if drop {
		kept := make([]int32, 0, len(faces))
		for f := range F {
			if keep[f] {
				kept = append(kept, faces[3*f:3*f+3]...)
			}
		}
		faces = kept
		F = len(faces) / 3
		out := &Mesh{Vertices: m.Vertices, Faces: faces}
		if F == 0 {
			return out, 0
		}
		g = groupEdges(faces, nv)
	}
	out := &Mesh{Vertices: m.Vertices, Faces: faces}
	// Boundary edges, in edge-key order; keep those of faces with < 3.
	var boundary []int
	per := map[int]int{}
	for u, c := range g.counts {
		if c == 1 {
			boundary = append(boundary, g.first[u])
			per[g.first[u]%F]++
		}
	}
	if len(boundary) == 0 {
		return out, 0
	}
	var bedges [][2]int32
	for _, e := range boundary {
		if per[e%F] < 3 {
			a, b := g.edge(faces, e)
			bedges = append(bedges, [2]int32{b, a})
		}
	}
	if len(bedges) == 0 {
		return out, 0
	}
	loops := boundaryLoops(bedges)
	if len(loops) == 0 {
		return out, 0
	}
	edgeKeys := make([]int64, len(g.unique))
	for i, k := range g.unique {
		a, b := k/nv, k%nv
		edgeKeys[i] = a<<32 | b
	}
	slices.Sort(edgeKeys)
	tris, filled := earClipLoops(loops, m.Vertices, edgeKeys, maxEdge)
	out.Faces = append(slices.Clone(faces), tris...)
	return out, filled
}

// edgeGroups are the undirected edges of a face list: edges are numbered
// side by side (all first sides (0, 1), then (1, 2), then (2, 0)).
type edgeGroups struct {
	unique []int64 // sorted keys min·V + max
	counts []int
	first  []int // the lowest edge number of each key
}

func (g edgeGroups) edge(faces []int32, e int) (int32, int32) {
	F := len(faces) / 3
	f, side := e%F, e/F
	return faces[3*f+side], faces[3*f+(side+1)%3]
}

func groupEdges(faces []int32, nv int64) edgeGroups {
	F := len(faces) / 3
	type ke struct {
		k int64
		e int
	}
	all := make([]ke, 3*F)
	for side := range 3 {
		for f := range F {
			a, b := int64(faces[3*f+side]), int64(faces[3*f+(side+1)%3])
			all[side*F+f] = ke{min(a, b)*nv + max(a, b), side*F + f}
		}
	}
	slices.SortFunc(all, func(x, y ke) int {
		if x.k != y.k {
			if x.k < y.k {
				return -1
			}
			return 1
		}
		return x.e - y.e
	})
	var g edgeGroups
	for i := 0; i < len(all); {
		j := i
		for j < len(all) && all[j].k == all[i].k {
			j++
		}
		g.unique = append(g.unique, all[i].k)
		g.counts = append(g.counts, j-i)
		g.first = append(g.first, all[i].e)
		i = j
	}
	return g
}

// boundaryLoops is build_boundary_loops1: walk from each source vertex in
// increasing order, taking the first neighbour (or, at a vertex with
// several, neighbour edge_stat % 2), until the walk repeats a vertex; a walk
// that closes on its start with ≥ 3 vertices is a loop.
func boundaryLoops(edges [][2]int32) [][]int32 {
	next := map[int32][]int32{}
	stat := map[int32]int{}
	for _, e := range edges {
		next[e[0]] = append(next[e[0]], e[1])
	}
	starts := make([]int32, 0, len(next))
	for v := range next {
		starts = append(starts, v)
	}
	slices.Sort(starts)
	visited := map[int32]bool{}
	var loops [][]int32
	for _, start := range starts {
		if visited[start] {
			continue
		}
		loop := []int32{start}
		seen := map[int32]bool{start: true}
		visited[start] = true
		curr, prev := start, int32(-1)
		nextV := int32(-1)
		for {
			nb := next[curr]
			if len(nb) == 0 {
				break
			}
			if len(nb) == 1 || prev == -1 {
				nextV = nb[0]
			} else {
				nextV = nb[stat[curr]%2]
			}
			if seen[nextV] {
				break
			}
			loop = append(loop, nextV)
			seen[nextV] = true
			prev, curr = curr, nextV
		}
		if nextV != loop[0] {
			stat[nextV]++
			continue
		}
		if len(loop) >= 3 {
			for _, v := range loop {
				stat[v]++
				visited[v] = true
			}
			loops = append(loops, loop)
		}
	}
	return loops
}

// earClipLoops is ear_clipping_batch_kernel over the loops (F32 as the
// kernel computes): the triangles of the loops it finishes, in loop order.
func earClipLoops(loops [][]int32, verts []float32, edgeKeys []int64, maxEdge float64) ([]int32, int) {
	limited := maxEdge > 0 && !math.IsInf(maxEdge, 1)
	lim2 := maxEdge * maxEdge
	vert := func(i int32) [3]float32 { return [3]float32{verts[3*i], verts[3*i+1], verts[3*i+2]} }
	within := func(a, b int32) bool {
		p, q := vert(a), vert(b)
		dx, dy, dz := float64(p[0])-float64(q[0]), float64(p[1])-float64(q[1]), float64(p[2])-float64(q[2])
		return dx*dx+dy*dy+dz*dz <= lim2
	}
	exists := func(u, v int32) bool {
		k := int64(min(u, v))<<32 | int64(max(u, v))
		i := sort.Search(len(edgeKeys), func(j int) bool { return edgeKeys[j] >= k })
		return i < len(edgeKeys) && edgeKeys[i] == k
	}
	var out []int32
	filled := 0
loops:
	for _, lp := range loops {
		L := len(lp)
		if limited {
			for i := range L {
				if !within(lp[i], lp[(i+1)%L]) {
					continue loops
				}
			}
		}
		var normal [3]float32
		for i := range L {
			a, b := vert(lp[i]), vert(lp[(i+1)%L])
			normal[0] += a[1]*b[2] - a[2]*b[1]
			normal[1] += a[2]*b[0] - a[0]*b[2]
			normal[2] += a[0]*b[1] - a[1]*b[0]
		}
		nl := float32(math.Sqrt(float64(normal[0]*normal[0]+normal[1]*normal[1]+normal[2]*normal[2]))) + 1e-12
		normal = [3]float32{normal[0] / nl, normal[1] / nl, normal[2] / nl}
		ring := slices.Clone(lp)
		var tris []int32
		for remain := L; remain > 2; remain-- {
			minAngle, minIdx := float32(1e9), -1
			for i := range remain {
				ip, ic, in := ring[(i-1+remain)%remain], ring[i], ring[(i+1)%remain]
				if limited && !within(ip, in) {
					continue
				}
				a := earAngle(vert(ip), vert(ic), vert(in), normal)
				if exists(ip, in) {
					a += 10
				}
				if a < minAngle {
					minAngle, minIdx = a, i
				}
			}
			if minIdx < 0 {
				continue loops
			}
			tris = append(tris, ring[(minIdx-1+remain)%remain], ring[minIdx], ring[(minIdx+1)%remain])
			copy(ring[minIdx:remain-1], ring[minIdx+1:remain])
		}
		out = append(out, tris...)
		filled++
	}
	return out, filled
}

// earAngle is compute_angle_score_device1: the interior angle at curr,
// reflex (2π − θ) when the turn opposes the loop normal.
func earAngle(prev, curr, next [3]float32, n [3]float32) float32 {
	v1 := [3]float32{curr[0] - prev[0], curr[1] - prev[1], curr[2] - prev[2]}
	v2 := [3]float32{next[0] - curr[0], next[1] - curr[1], next[2] - curr[2]}
	l1 := float32(math.Sqrt(float64(v1[0]*v1[0]+v1[1]*v1[1]+v1[2]*v1[2]))) + 1e-8
	l2 := float32(math.Sqrt(float64(v2[0]*v2[0]+v2[1]*v2[1]+v2[2]*v2[2]))) + 1e-8
	d := -(v1[0]*v2[0] + v1[1]*v2[1] + v1[2]*v2[2]) / (l1 * l2)
	d = max(-1, min(1, d))
	theta := float32(math.Acos(float64(d)))
	c := [3]float32{v1[1]*v2[2] - v1[2]*v2[1], v1[2]*v2[0] - v1[0]*v2[2], v1[0]*v2[1] - v1[1]*v2[0]}
	if c[0]*n[0]+c[1]*n[1]+c[2]*n[2] < 0 {
		theta = float32(2*math.Pi - float64(theta))
	}
	return theta
}
