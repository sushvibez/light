package mesh

import (
	"image"
	"image/color"
	"math"
)

// RenderViews draws a turntable of m as grey clay: views images of w × h
// side by side, the camera turning about the y axis (y up) by 360° / views
// from the front (looking down −z), slightly from above, orthographic and
// framed on the mesh's bounding sphere; faces lit by a light at the camera
// (both sides), on white.
func RenderViews(m *Mesh, views, w, h int) *image.NRGBA {
	out := image.NewNRGBA(image.Rect(0, 0, w*views, h))
	for i := range out.Pix {
		out.Pix[i] = 255
	}
	V := m.NumVertices()
	if V == 0 || views <= 0 {
		return out
	}
	var lo, hi [3]float64
	for a := range 3 {
		lo[a], hi[a] = math.Inf(1), math.Inf(-1)
	}
	for i := range V {
		for a := range 3 {
			v := float64(m.Vertices[3*i+a])
			lo[a], hi[a] = math.Min(lo[a], v), math.Max(hi[a], v)
		}
	}
	var c [3]float64
	rad := 0.0
	for a := range 3 {
		c[a] = (lo[a] + hi[a]) / 2
	}
	for i := range V {
		d := 0.0
		for a := range 3 {
			x := float64(m.Vertices[3*i+a]) - c[a]
			d += x * x
		}
		rad = math.Max(rad, d)
	}
	rad = math.Sqrt(rad)
	if rad == 0 {
		return out
	}
	scale := 0.95 * float64(min(w, h)) / (2 * rad)
	const pitch = 0.3
	proj := make([][3]float64, V)
	depth := make([]float64, w*h)
	for view := range views {
		yaw := 2 * math.Pi * float64(view) / float64(views)
		cy, sy := math.Cos(yaw), math.Sin(yaw)
		cp, sp := math.Cos(pitch), math.Sin(pitch)
		for i := range V {
			x, y, z := float64(m.Vertices[3*i])-c[0], float64(m.Vertices[3*i+1])-c[1], float64(m.Vertices[3*i+2])-c[2]
			x, z = cy*x+sy*z, -sy*x+cy*z // turn about y
			y, z = cp*y-sp*z, sp*y+cp*z  // tilt: look slightly down
			proj[i] = [3]float64{float64(w)/2 + x*scale, float64(h)/2 - y*scale, z * scale}
		}
		for i := range depth {
			depth[i] = math.Inf(-1)
		}
		for f := 0; f+2 < len(m.Faces); f += 3 {
			a, b, d := proj[m.Faces[f]], proj[m.Faces[f+1]], proj[m.Faces[f+2]]
			// Shading from the face normal in view space (camera on +z).
			ux, uy, uz := b[0]-a[0], -(b[1] - a[1]), b[2]-a[2]
			vx, vy, vz := d[0]-a[0], -(d[1] - a[1]), d[2]-a[2]
			nx, ny, nz := uy*vz-uz*vy, uz*vx-ux*vz, ux*vy-uy*vx
			nl := math.Sqrt(nx*nx + ny*ny + nz*nz)
			if nl == 0 {
				continue
			}
			lum := 0.25 + 0.7*math.Abs(nz/nl)
			shade := uint8(math.Min(255, lum*235))
			x0, x1 := max(0, int(math.Floor(min(a[0], b[0], d[0])))), min(w-1, int(math.Ceil(max(a[0], b[0], d[0]))))
			y0, y1 := max(0, int(math.Floor(min(a[1], b[1], d[1])))), min(h-1, int(math.Ceil(max(a[1], b[1], d[1]))))
			area := (b[0]-a[0])*(d[1]-a[1]) - (b[1]-a[1])*(d[0]-a[0])
			if area == 0 {
				continue
			}
			for py := y0; py <= y1; py++ {
				for px := x0; px <= x1; px++ {
					qx, qy := float64(px)+0.5, float64(py)+0.5
					w0 := ((b[0]-qx)*(d[1]-qy) - (b[1]-qy)*(d[0]-qx)) / area
					w1 := ((d[0]-qx)*(a[1]-qy) - (d[1]-qy)*(a[0]-qx)) / area
					w2 := 1 - w0 - w1
					if w0 < 0 || w1 < 0 || w2 < 0 {
						continue
					}
					z := w0*a[2] + w1*b[2] + w2*d[2]
					if z <= depth[py*w+px] {
						continue
					}
					depth[py*w+px] = z
					out.SetNRGBA(view*w+px, py, color.NRGBA{shade, shade, uint8(float64(shade) * 0.97), 255})
				}
			}
		}
	}
	return out
}
