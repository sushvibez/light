package mesh

import (
	"math"
	"runtime"
	"slices"
	"sync"
)

// SurfacePatches is Direct3D-V3's voxelize (cudavoxelize plus the patch
// dilation in direct3d/utils/voxelization.py): the voxels of a dim³ grid
// over [−0.5, 0.5]³ that a triangle touches (separating-axis test of the
// triangle against voxel i's cube [i/(dim−1) − 0.5, (i+1)/(dim−1) − 0.5]
// per axis, in F32 as the CUDA kernel computes it), each dilated by one
// voxel towards +x, +y and +z, as patch coordinates (voxel / patch) sorted
// x, then y, then z. vertices are (V × 3) already in the grid's frame.
func SurfacePatches(vertices []float32, faces []int32, dim, patch int) [][3]int32 {
	grid := dim / patch
	words := (grid*grid*grid + 63) / 64
	F := len(faces) / 3
	workers := max(1, min(runtime.GOMAXPROCS(0), F/4096+1))
	bits := make([][]uint64, workers)
	var wg sync.WaitGroup
	for w := range workers {
		bits[w] = make([]uint64, words)
		wg.Add(1)
		go func(w int) {
			defer wg.Done()
			b := bits[w]
			mark := func(i, j, k int) {
				ii := [2]int{i / patch, min(i+1, dim-1) / patch}
				jj := [2]int{j / patch, min(j+1, dim-1) / patch}
				kk := [2]int{k / patch, min(k+1, dim-1) / patch}
				for _, x := range ii {
					for _, y := range jj {
						for _, z := range kk {
							n := (x*grid+y)*grid + z
							b[n>>6] |= 1 << (n & 63)
						}
					}
				}
			}
			for f := w; f < F; f += workers {
				var tri [3][3]float32
				for c := range 3 {
					v := faces[3*f+c]
					tri[c] = [3]float32{vertices[3*v], vertices[3*v+1], vertices[3*v+2]}
				}
				voxelizeTriangle(tri, dim, mark)
			}
		}(w)
	}
	wg.Wait()
	all := bits[0]
	for _, b := range bits[1:] {
		for i, v := range b {
			all[i] |= v
		}
	}
	var out [][3]int32
	for n := range grid * grid * grid {
		if all[n>>6]>>(n&63)&1 != 0 {
			out = append(out, [3]int32{int32(n / (grid * grid)), int32(n / grid % grid), int32(n % grid)})
		}
	}
	return out
}

// voxelizeTriangle calls mark for every voxel the triangle touches. The CUDA
// kernel scans the triangle's voxel bounding box widened by 9 voxels; the
// cube-axis tests reject everything beyond one voxel of the box, so one
// suffices here.
func voxelizeTriangle(t [3][3]float32, dim int, mark func(i, j, k int)) {
	var lo, hi [3]int
	for a := range 3 {
		mn := min(t[0][a], t[1][a], t[2][a])
		mx := max(t[0][a], t[1][a], t[2][a])
		// floorf((min + 0.5) * (DIM − 1)): the sum and product in double.
		lo[a] = max(0, int(math.Floor(float64(float32((float64(mn)+0.5)*float64(dim-1)))))-1)
		hi[a] = min(dim-1, int(math.Floor(float64(float32((float64(mx)+0.5)*float64(dim-1)))))+1)
	}
	h := float32(0.5) / float32(dim-1)
	for i := lo[0]; i <= hi[0]; i++ {
		for j := lo[1]; j <= hi[1]; j++ {
			for k := lo[2]; k <= hi[2]; k++ {
				q := [3]float32{float32(i)/float32(dim-1) - 0.5, float32(j)/float32(dim-1) - 0.5, float32(k)/float32(dim-1) - 0.5}
				if triangleHitsCube(t, q, h) {
					mark(i, j, k)
				}
			}
		}
	}
}

// triangleHitsCube is the kernel's triangleIntersectsCube: the cube from
// corner q with half size h against the triangle, on the 13 separating axes.
func triangleHitsCube(t [3][3]float32, q [3]float32, h float32) bool {
	c := [3]float32{q[0] + h, q[1] + h, q[2] + h}
	var v [3][3]float32
	for p := range 3 {
		v[p] = [3]float32{t[p][0] - c[0], t[p][1] - c[1], t[p][2] - c[2]}
	}
	sub := func(a, b [3]float32) [3]float32 { return [3]float32{a[0] - b[0], a[1] - b[1], a[2] - b[2]} }
	e0, e1, e2 := sub(v[1], v[0]), sub(v[2], v[1]), sub(v[0], v[2])
	n := [3]float32{e0[1]*e1[2] - e0[2]*e1[1], e0[2]*e1[0] - e0[0]*e1[2], e0[0]*e1[1] - e0[1]*e1[0]}
	axes := [13][3]float32{
		{1, 0, 0}, {0, 1, 0}, {0, 0, 1}, n,
		{0, -e0[2], e0[1]}, {0, -e1[2], e1[1]}, {0, -e2[2], e2[1]},
		{e0[2], 0, -e0[0]}, {e1[2], 0, -e1[0]}, {e2[2], 0, -e2[0]},
		{-e0[1], e0[0], 0}, {-e1[1], e1[0], 0}, {-e2[1], e2[0], 0},
	}
	for _, ax := range axes {
		if ax[0] == 0 && ax[1] == 0 && ax[2] == 0 {
			continue
		}
		p0 := v[0][0]*ax[0] + v[0][1]*ax[1] + v[0][2]*ax[2]
		p1 := v[1][0]*ax[0] + v[1][1]*ax[1] + v[1][2]*ax[2]
		p2 := v[2][0]*ax[0] + v[2][1]*ax[1] + v[2][2]*ax[2]
		mn, mx := min(p0, p1, p2), max(p0, p1, p2)
		r := h*abs32(ax[0]) + h*abs32(ax[1]) + h*abs32(ax[2])
		if mn > r || mx < -r {
			return false
		}
	}
	return true
}

func abs32(x float32) float32 {
	if x < 0 {
		return -x
	}
	return x
}

// SortPatches sorts patch coordinates x, then y, then z (torch.nonzero's
// order).
func SortPatches(p [][3]int32) {
	slices.SortFunc(p, func(a, b [3]int32) int {
		for i := range 3 {
			if a[i] != b[i] {
				return int(a[i] - b[i])
			}
		}
		return 0
	})
}
