package mesh

import (
	"fmt"
	"slices"
)

// mcEdges are the classic marching cubes edges as corner pairs.
var mcEdges = [12][2]int{{0, 1}, {1, 2}, {2, 3}, {3, 0}, {4, 5}, {5, 6}, {6, 7}, {7, 4}, {0, 4}, {1, 5}, {2, 6}, {3, 7}}

// mcCorners are the classic corner offsets (x, y, z) in sparse_mc's order:
// key offsets 0, 1, r + 1, r, r², r² + 1, r² + r + 1, r² + r.
var mcCorners = [8][3]int{{0, 0, 0}, {0, 0, 1}, {0, 1, 1}, {0, 1, 0}, {1, 0, 0}, {1, 0, 1}, {1, 1, 1}, {1, 1, 0}}

// SparseMarchingCubes is Direct3D-V3's sparse_mc_infer before hole filling
// (direct3d/utils/sparse_mc.py): sdf holds patch³ samples per patch
// (patch-local x, y, z order) of a res³ grid; samples on the grid's last
// layer are dropped, threshold is subtracted, and every cell whose eight
// corner samples all exist and change sign gives the classic table's
// triangles (scikit-image's CASESCLASSIC, corner i inside when its value is
// below zero), cells in key (x, y, z) order. Vertices are shared per sample
// pair, numbered in the order of the pairs' (smaller, larger) keys,
// linearly interpolated as torch.lerp does and scaled to [−0.5, 0.5]:
// key / (res − 1) − 0.5. patches must be distinct.
func SparseMarchingCubes(sdf []float32, patches [][3]int32, res, patch int, threshold float32) (*Mesh, error) {
	P := patch
	P3 := P * P * P
	if len(sdf) != len(patches)*P3 {
		return nil, fmt.Errorf("mesh: %d SDF values for %d patches of %d", len(sdf), len(patches), P3)
	}
	if len(patches) == 0 {
		return nil, fmt.Errorf("mesh: the sparse SDF is empty")
	}
	grid := (res + P - 1) / P
	slot := make([]int32, grid*grid*grid)
	for i := range slot {
		slot[i] = -1
	}
	order := make([]int, len(patches))
	for n, p := range patches {
		if p[0] < 0 || p[1] < 0 || p[2] < 0 || int(p[0]) >= grid || int(p[1]) >= grid || int(p[2]) >= grid {
			return nil, fmt.Errorf("mesh: patch %v outside the %d³ grid", p, grid)
		}
		slot[(int(p[0])*grid+int(p[1]))*grid+int(p[2])] = int32(n)
		order[n] = n
	}
	// value returns the sample at (x, y, z) minus threshold; ok is false
	// for missing samples and those on the last layer.
	value := func(x, y, z int) (float32, bool) {
		if x >= res-1 || y >= res-1 || z >= res-1 {
			return 0, false
		}
		n := slot[((x/P)*grid+y/P)*grid+z/P]
		if n < 0 {
			return 0, false
		}
		return sdf[int(n)*P3+((x%P)*P+y%P)*P+z%P] - threshold, true
	}
	slices.SortFunc(order, func(a, b int) int {
		for i := range 3 {
			if d := int(patches[a][i]) - int(patches[b][i]); d != 0 {
				return d
			}
		}
		return 0
	})
	r := int64(res)
	key := func(x, y, z int) int64 { return (int64(x)*r+int64(y))*r + int64(z) }
	type pair struct{ a, b int64 }
	var ends []pair
	any := false
	// Origins in key order: patches grouped by x, then y, sorted by z.
	for s := 0; s < len(order); {
		e := s
		for e < len(order) && patches[order[e]][0] == patches[order[s]][0] {
			e++
		}
		px := int(patches[order[s]][0])
		for lx := range P {
			x := px*P + lx
			for t := s; t < e; {
				u := t
				for u < e && patches[order[u]][1] == patches[order[t]][1] {
					u++
				}
				py := int(patches[order[t]][1])
				for ly := range P {
					y := py*P + ly
					for w := t; w < u; w++ {
						pz := int(patches[order[w]][2])
						for lz := range P {
							z := pz*P + lz
							if _, ok := value(x, y, z); !ok {
								continue
							}
							any = true
							cas := 0
							ok := true
							for c, d := range mcCorners {
								v, has := value(x+d[0], y+d[1], z+d[2])
								if !has {
									ok = false
									break
								}
								if v < 0 {
									cas |= 1 << c
								}
							}
							if !ok || cas == 0 || cas == 255 {
								continue
							}
							for _, ed := range mcClassicTable[cas] {
								if ed < 0 {
									continue
								}
								c0, c1 := mcCorners[mcEdges[ed][0]], mcCorners[mcEdges[ed][1]]
								k0, k1 := key(x+c0[0], y+c0[1], z+c0[2]), key(x+c1[0], y+c1[1], z+c1[2])
								ends = append(ends, pair{min(k0, k1), max(k0, k1)})
							}
						}
					}
				}
				t = u
			}
		}
		s = e
	}
	if !any {
		return nil, fmt.Errorf("mesh: no SDF samples fall inside the voxel grid")
	}
	if len(ends) == 0 {
		return nil, fmt.Errorf("mesh: no surface crosses the requested marching cubes threshold")
	}
	cmp := func(p, q pair) int {
		switch {
		case p.a < q.a:
			return -1
		case p.a > q.a:
			return 1
		case p.b < q.b:
			return -1
		case p.b > q.b:
			return 1
		}
		return 0
	}
	uniq := slices.Clone(ends)
	slices.SortFunc(uniq, cmp)
	uniq = slices.Compact(uniq)
	m := &Mesh{Vertices: make([]float32, 3*len(uniq)), Faces: make([]int32, len(ends))}
	for i, p := range ends {
		j, _ := slices.BinarySearchFunc(uniq, p, cmp)
		m.Faces[i] = int32(j)
	}
	at := func(k int64) ([3]float32, float32) {
		x, y, z := int(k/(r*r)), int(k/r%r), int(k%r)
		v, _ := value(x, y, z)
		return [3]float32{float32(x), float32(y), float32(z)}, v
	}
	scale := float32(res - 1)
	for j, p := range uniq {
		pa, va := at(p.a)
		pb, vb := at(p.b)
		t := va / (va - vb)
		for c := range 3 {
			var v float32
			if t < 0.5 { // torch.lerp
				v = pa[c] + t*(pb[c]-pa[c])
			} else {
				v = pb[c] - (pb[c]-pa[c])*(1-t)
			}
			m.Vertices[3*j+c] = v/scale - 0.5
		}
	}
	return m, nil
}
