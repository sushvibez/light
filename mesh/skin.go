package mesh

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"sort"
)

// Skin is a skeleton for a Mesh: joint positions (M × 3, in the mesh's
// frame), each joint's parent (−1: a root) and per-vertex skin weights (V ×
// M, rows summing to 1).
type Skin struct {
	Joints  []float32
	Parents []int32
	Weights []float32
}

// NumJoints is the joint count.
func (s *Skin) NumJoints() int { return len(s.Parents) }

// findParentCycles is AniGen's _find_parent_cycles: the cycles (≥ 2
// nodes, in walk order) of the parent pointers (−1 or self: a root).
func findParentCycles(parents []int32) [][]int {
	n := len(parents)
	visited := make([]bool, n)
	var cycles [][]int
	for start := range n {
		if visited[start] {
			continue
		}
		var order []int
		at := map[int]int{}
		cur := start
		for cur >= 0 && cur < n && !visited[cur] {
			if i, ok := at[cur]; ok {
				if len(order)-i >= 2 {
					cycles = append(cycles, append([]int(nil), order[i:]...))
				}
				break
			}
			at[cur] = len(order)
			order = append(order, cur)
			p := int(parents[cur])
			if p == -1 || p == cur {
				break
			}
			cur = p
		}
		for _, v := range order {
			visited[v] = true
		}
	}
	return cycles
}

// RepairSkeletonParents is AniGen's repair_skeleton_parents: out-of-range
// parents become roots; then, up to max(4, M) rounds, each parent cycle is
// broken by re-parenting the cycle joint nearest a joint outside the cycle
// to that joint (a root when every joint is in the cycle or there are no
// positions). joints may be nil.
func RepairSkeletonParents(joints []float32, parents []int32) []int32 {
	n := len(parents)
	p := append([]int32(nil), parents...)
	for i, v := range p {
		if !(v == -1 || (v >= 0 && int(v) < n)) {
			p[i] = -1
		}
	}
	if joints != nil && len(joints) != 3*n {
		joints = nil
	}
	for range max(4, n) {
		cycles := findParentCycles(p)
		if len(cycles) == 0 {
			return p
		}
		for _, cyc := range cycles {
			in := make([]bool, n)
			for _, c := range cyc {
				in[c] = true
			}
			var outside []int
			for i := range n {
				if !in[i] {
					outside = append(outside, i)
				}
			}
			if joints == nil || len(outside) == 0 {
				p[cyc[0]] = -1
				continue
			}
			best, bc, bo := float32(math.Inf(1)), 0, 0
			for _, c := range cyc {
				for _, o := range outside {
					var d float32
					for k := range 3 {
						e := joints[3*c+k] - joints[3*o+k]
						d += e * e
					}
					if d < best {
						best, bc, bo = d, c, o
					}
				}
			}
			p[bc] = int32(bo)
		}
	}
	return p
}

// jointHops is _joint_graph_all_pairs_hops: hop counts on the undirected
// skeleton graph (unreachable: 1 << 29).
func jointHops(parents []int32) []int32 {
	m := len(parents)
	adj := make([][]int, m)
	for i, p := range parents {
		if p == -1 || int(p) == i || p < 0 || int(p) >= m {
			continue
		}
		adj[i] = append(adj[i], int(p))
		adj[p] = append(adj[p], i)
	}
	hops := make([]int32, m*m)
	for i := range hops {
		hops[i] = 1 << 29
	}
	for src := range m {
		d := hops[src*m : (src+1)*m]
		d[src] = 0
		q := []int{src}
		for h := 0; h < len(q); h++ {
			u := q[h]
			for _, v := range adj[u] {
				if d[u]+1 < d[v] {
					d[v] = d[u] + 1
					q = append(q, v)
				}
			}
		}
	}
	return hops
}

// FilterSkinWeights is AniGen's filter_skinning_weights (anchor "skin"):
// per vertex, the weights of joints more than 2·max(1, M / 10) hops from
// its heaviest joint on the (repaired) skeleton are zeroed and the row
// renormalised (one-hot on that joint if nothing is left).
func FilterSkinWeights(w []float32, joints []float32, parents []int32) []float32 {
	M := len(parents)
	if M == 0 {
		return nil
	}
	V := len(w) / M
	hops := jointHops(RepairSkeletonParents(joints, parents))
	maxHops := int32(2 * max(1, M/10))
	out := make([]float32, len(w))
	const eps = 1e-8
	for v := range V {
		row := w[v*M : (v+1)*M]
		o := out[v*M : (v+1)*M]
		a := 0
		for j := range M {
			if row[j] > row[a] {
				a = j
			}
		}
		var s float32
		for j := range M {
			if hops[a*M+j] <= maxHops {
				o[j] = row[j]
				s += row[j]
			}
		}
		if s <= eps {
			clear(o)
			o[a], s = 1, 1
		}
		for j := range M {
			o[j] /= max(s, eps)
		}
	}
	return out
}

// uniqueEdges is trimesh's edges_unique: the sorted vertex pairs of the
// faces' edges, each once.
func uniqueEdges(faces []int32) [][2]int32 {
	seen := map[[2]int32]bool{}
	var e [][2]int32
	for f := 0; f+2 < len(faces); f += 3 {
		for k := range 3 {
			a, b := faces[f+k], faces[f+(k+1)%3]
			if a > b {
				a, b = b, a
			}
			if !seen[[2]int32{a, b}] {
				seen[[2]int32{a, b}] = true
				e = append(e, [2]int32{a, b})
			}
		}
	}
	sort.Slice(e, func(i, j int) bool { return e[i][0] < e[j][0] || e[i][0] == e[j][0] && e[i][1] < e[j][1] })
	return e
}

// SmoothSkinWeights is AniGen's smooth_skin_weights_on_mesh: iterations
// rounds of w ← (1 − α)·w + α·(mean of the edge neighbours' w), clamped
// at 0 and renormalised per vertex (α capped at 1).
func SmoothSkinWeights(faces []int32, w []float32, M, iterations int, alpha float32) []float32 {
	if iterations <= 0 || alpha <= 0 || M == 0 {
		return w
	}
	alpha = min(alpha, 1)
	V := len(w) / M
	edges := uniqueEdges(faces)
	if len(edges) == 0 {
		return w
	}
	deg := make([]float32, V)
	for _, e := range edges {
		deg[e[0]]++
		deg[e[1]]++
	}
	cur := append([]float32(nil), w...)
	sum := make([]float32, len(w))
	for range iterations {
		clear(sum)
		for _, e := range edges {
			i, j := int(e[0]), int(e[1])
			for k := range M {
				sum[i*M+k] += cur[j*M+k]
				sum[j*M+k] += cur[i*M+k]
			}
		}
		for v := range V {
			d := max(deg[v], 1)
			var s float32
			for k := range M {
				x := (1-alpha)*cur[v*M+k] + alpha*(sum[v*M+k]/d)
				x = max(x, 0)
				cur[v*M+k] = x
				s += x
			}
			if s == 0 {
				s = 1
			}
			for k := range M {
				cur[v*M+k] /= s
			}
		}
	}
	return cur
}

// VertexNormals is trimesh's vertex_normals: per vertex the sum of its
// faces' unit normals weighted by the face's angle at the vertex,
// normalised (zero where that sum is zero).
func VertexNormals(vertices []float32, faces []int32) []float32 {
	n := make([]float64, len(vertices))
	for f := 0; f+2 < len(faces); f += 3 {
		var p [3][3]float64
		for k := range 3 {
			for d := range 3 {
				p[k][d] = float64(vertices[3*int(faces[f+k])+d])
			}
		}
		sub := func(a, b [3]float64) [3]float64 { return [3]float64{a[0] - b[0], a[1] - b[1], a[2] - b[2]} }
		e1, e2 := sub(p[1], p[0]), sub(p[2], p[0])
		fn := [3]float64{e1[1]*e2[2] - e1[2]*e2[1], e1[2]*e2[0] - e1[0]*e2[2], e1[0]*e2[1] - e1[1]*e2[0]}
		l := math.Sqrt(fn[0]*fn[0] + fn[1]*fn[1] + fn[2]*fn[2])
		if l == 0 {
			continue
		}
		for d := range 3 {
			fn[d] /= l
		}
		for k := range 3 {
			a, b := sub(p[(k+1)%3], p[k]), sub(p[(k+2)%3], p[k])
			la := math.Sqrt(a[0]*a[0] + a[1]*a[1] + a[2]*a[2])
			lb := math.Sqrt(b[0]*b[0] + b[1]*b[1] + b[2]*b[2])
			if la == 0 || lb == 0 {
				continue
			}
			c := (a[0]*b[0] + a[1]*b[1] + a[2]*b[2]) / (la * lb)
			ang := math.Acos(max(-1, min(1, c)))
			v := int(faces[f+k])
			for d := range 3 {
				n[3*v+d] += fn[d] * ang
			}
		}
	}
	out := make([]float32, len(vertices))
	for v := 0; 3*v < len(n); v++ {
		l := math.Sqrt(n[3*v]*n[3*v] + n[3*v+1]*n[3*v+1] + n[3*v+2]*n[3*v+2])
		if l == 0 {
			continue
		}
		for d := range 3 {
			out[3*v+d] = float32(n[3*v+d] / l)
		}
	}
	return out
}

// TopWeights returns each vertex's 4 heaviest joints (descending weight,
// ties by joint index; fewer joints padded with joint 0, weight 0) and
// their weights renormalised to sum to 1: glTF's JOINTS_0 / WEIGHTS_0, as
// AniGen's convert_to_glb_from_data builds them.
func TopWeights(w []float32, M int) ([]uint16, []float32) {
	V := len(w) / M
	js := make([]uint16, 4*V)
	ws := make([]float32, 4*V)
	idx := make([]int, M)
	for v := range V {
		row := w[v*M : (v+1)*M]
		for j := range idx {
			idx[j] = j
		}
		sort.SliceStable(idx, func(a, b int) bool { return row[idx[a]] > row[idx[b]] })
		var s float32
		for k := range min(4, M) {
			js[4*v+k], ws[4*v+k] = uint16(idx[k]), row[idx[k]]
			s += row[idx[k]]
		}
		if s == 0 {
			s = 1
		}
		for k := range 4 {
			ws[4*v+k] /= s
		}
	}
	return js, ws
}

// WriteSkinnedGLB writes m with its skeleton s as a binary glTF 2.0 file
// (EncodeSkinnedGLB).
func WriteSkinnedGLB(path string, m *Mesh, s *Skin) error {
	b, err := EncodeSkinnedGLB(m, s)
	if err != nil {
		return err
	}
	return os.WriteFile(path, b, 0o644)
}

// EncodeSkinnedGLB returns m (positions as given: rotate to y up first)
// rigged by s as AniGen's convert_to_glb_from_data lays it out: one
// primitive with indices (uint16 when they fit, else uint32), POSITION,
// NORMAL (trimesh's angle-weighted vertex normals), COLOR_0 (float RGB in
// [0, 1], with colours), JOINTS_0 (uint16 VEC4) and WEIGHTS_0 (the 4
// heaviest joints, renormalised); node 0 the skinned mesh, nodes 1..M the
// joints (translation relative to the parent; a "VirtualRoot" node above
// several roots), the skin's inverseBindMatrices the inverse joint
// translations (column-major MAT4); a white metallic 0 / roughness 1
// material. The skeleton is repaired (RepairSkeletonParents) first.
func EncodeSkinnedGLB(m *Mesh, s *Skin) ([]byte, error) {
	if err := m.check(); err != nil {
		return nil, err
	}
	V, F, M := m.NumVertices(), m.NumFaces(), s.NumJoints()
	if V == 0 || F == 0 || M == 0 {
		return nil, fmt.Errorf("mesh: skinned GLB of %d vertices, %d faces, %d joints", V, F, M)
	}
	if len(s.Joints) != 3*M || len(s.Weights) != V*M {
		return nil, fmt.Errorf("mesh: skin has %d joint values, %d weights for %d joints, %d vertices", len(s.Joints), len(s.Weights), M, V)
	}
	for _, a := range [][]float32{m.Vertices, s.Joints, s.Weights} {
		for _, x := range a {
			if math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) {
				return nil, fmt.Errorf("mesh: non-finite values; refusing to write a GLB")
			}
		}
	}
	parents := RepairSkeletonParents(s.Joints, s.Parents)
	le := binary.LittleEndian
	var bin bytes.Buffer
	type view struct {
		Buffer     int `json:"buffer"`
		ByteOffset int `json:"byteOffset"`
		ByteLength int `json:"byteLength"`
		Target     int `json:"target,omitempty"`
	}
	type accessor struct {
		BufferView    int       `json:"bufferView"`
		ComponentType int       `json:"componentType"`
		Count         int       `json:"count"`
		Type          string    `json:"type"`
		Min           []float64 `json:"min,omitempty"`
		Max           []float64 `json:"max,omitempty"`
	}
	var views []view
	var accs []accessor
	add := func(data any, target, comp, count int, typ string, lo, hi []float64) int {
		for bin.Len()%4 != 0 {
			bin.WriteByte(0)
		}
		off := bin.Len()
		binary.Write(&bin, le, data)
		views = append(views, view{0, off, bin.Len() - off, target})
		accs = append(accs, accessor{len(views) - 1, comp, count, typ, lo, hi})
		return len(accs) - 1
	}
	const glUnsignedShort = 5123
	maxIdx := int32(0)
	for _, f := range m.Faces {
		maxIdx = max(maxIdx, f)
	}
	minIdx := maxIdx
	for _, f := range m.Faces {
		minIdx = min(minIdx, f)
	}
	var idx int
	if maxIdx <= 65535 {
		u := make([]uint16, len(m.Faces))
		for i, f := range m.Faces {
			u[i] = uint16(f)
		}
		idx = add(u, glElementBuffer, glUnsignedShort, len(u), "SCALAR", []float64{float64(minIdx)}, []float64{float64(maxIdx)})
	} else {
		u := make([]uint32, len(m.Faces))
		for i, f := range m.Faces {
			u[i] = uint32(f)
		}
		idx = add(u, glElementBuffer, glUnsignedInt, len(u), "SCALAR", []float64{float64(minIdx)}, []float64{float64(maxIdx)})
	}
	lo := []float64{math.Inf(1), math.Inf(1), math.Inf(1)}
	hi := []float64{math.Inf(-1), math.Inf(-1), math.Inf(-1)}
	for i, v := range m.Vertices {
		lo[i%3], hi[i%3] = math.Min(lo[i%3], float64(v)), math.Max(hi[i%3], float64(v))
	}
	attrs := map[string]int{}
	attrs["POSITION"] = add(m.Vertices, glArrayBuffer, glFloat, V, "VEC3", lo, hi)
	attrs["NORMAL"] = add(VertexNormals(m.Vertices, m.Faces), glArrayBuffer, glFloat, V, "VEC3", nil, nil)
	if m.Colors != nil {
		c := make([]float32, 3*V)
		for i := range V {
			for k := range 3 {
				c[3*i+k] = min(max(m.Colors[i*m.ColorChannels+k], 0), 1)
			}
		}
		attrs["COLOR_0"] = add(c, glArrayBuffer, glFloat, V, "VEC3", nil, nil)
	}
	js, ws := TopWeights(s.Weights, M)
	attrs["JOINTS_0"] = add(js, glArrayBuffer, glUnsignedShort, V, "VEC4", nil, nil)
	attrs["WEIGHTS_0"] = add(ws, glArrayBuffer, glFloat, V, "VEC4", nil, nil)
	ibm := make([]float32, 16*M)
	for j := range M {
		b := ibm[16*j : 16*j+16]
		b[0], b[5], b[10], b[15] = 1, 1, 1, 1
		b[12], b[13], b[14] = -s.Joints[3*j], -s.Joints[3*j+1], -s.Joints[3*j+2]
	}
	ibmAcc := add(ibm, 0, glFloat, M, "MAT4", nil, nil)
	for bin.Len()%4 != 0 {
		bin.WriteByte(0)
	}

	type node struct {
		Name        string    `json:"name,omitempty"`
		Mesh        *int      `json:"mesh,omitempty"`
		Skin        *int      `json:"skin,omitempty"`
		Translation []float32 `json:"translation,omitempty"`
		Children    []int     `json:"children,omitempty"`
	}
	zero := 0
	nodes := []node{{Name: "Mesh", Mesh: &zero, Skin: &zero}}
	for i := range M {
		t := append([]float32(nil), s.Joints[3*i:3*i+3]...)
		if p := int(parents[i]); p != -1 && p != i {
			for k := range 3 {
				t[k] -= s.Joints[3*p+k]
			}
		}
		nodes = append(nodes, node{Name: fmt.Sprintf("joint_%d", i), Translation: t})
	}
	for i := range M {
		if p := int(parents[i]); p != -1 && p != i {
			nodes[p+1].Children = append(nodes[p+1].Children, i+1)
		}
	}
	var roots []int
	for i, p := range parents {
		if p == -1 {
			roots = append(roots, i)
		}
	}
	if len(roots) == 0 {
		for i, p := range parents {
			if int(p) == i {
				roots = append(roots, i)
			}
		}
	}
	if len(roots) == 0 {
		return nil, fmt.Errorf("mesh: skeleton without a root joint")
	}
	root := roots[0] + 1
	if len(roots) > 1 {
		vr := node{Name: "VirtualRoot"}
		for _, r := range roots {
			vr.Children = append(vr.Children, r+1)
		}
		nodes = append(nodes, vr)
		root = len(nodes) - 1
	}
	jointNodes := make([]int, M)
	for i := range jointNodes {
		jointNodes[i] = i + 1
	}
	doc := map[string]any{
		"asset":  map[string]any{"version": "2.0", "generator": "light"},
		"scene":  0,
		"scenes": []any{map[string]any{"nodes": []int{0, root}}},
		"nodes":  nodes,
		"meshes": []any{map[string]any{"primitives": []any{map[string]any{"attributes": attrs, "indices": idx, "material": 0, "mode": 4}}}},
		"materials": []any{map[string]any{"pbrMetallicRoughness": map[string]any{
			"baseColorFactor": []float64{1, 1, 1, 1}, "metallicFactor": 0.0, "roughnessFactor": 1.0}}},
		"skins":       []any{map[string]any{"inverseBindMatrices": ibmAcc, "joints": jointNodes, "skeleton": root}},
		"buffers":     []any{map[string]any{"byteLength": bin.Len()}},
		"bufferViews": views,
		"accessors":   accs,
	}
	jsn, err := json.Marshal(doc)
	if err != nil {
		return nil, err
	}
	for len(jsn)%4 != 0 {
		jsn = append(jsn, ' ')
	}
	var out bytes.Buffer
	total := 12 + 8 + len(jsn) + 8 + bin.Len()
	for _, w := range []uint32{glbMagic, 2, uint32(total), uint32(len(jsn)), glbChunkJSON} {
		binary.Write(&out, le, w)
	}
	out.Write(jsn)
	binary.Write(&out, le, uint32(bin.Len()))
	binary.Write(&out, le, uint32(glbChunkBIN))
	out.Write(bin.Bytes())
	return out.Bytes(), nil
}
