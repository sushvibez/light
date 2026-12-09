package models

import (
	"fmt"
	"math"
	"sort"
)

// The cloth simulation around the NeDO network (nedo/model.py,
// nedo/energy/kernels.py, nedo/solver/solver.py): each time step predicts
// the inertial positions, then runs a fixed number of solver iterations
// in which the incremental potential's gradient (inertia, membrane
// stretching, bending, gravity, body contact and friction) goes through the
// network to give the next update. The energy runs on the host in F32, as
// NeDO's Warp kernels do; the network runs on the model's device.
//
// Not ported yet: self-collision (NeDO's hash-grid contact detection and
// DAT, Divide and Truncate, which its example configs turn on), colliders
// other than planes (NeDO queries the closest point of a moving body mesh),
// stitches and attachments, and volumetric (tetrahedral) bodies.

// NeDOMaterial is NeDO's cloth Material (config.yaml "material").
type NeDOMaterial struct {
	Density float64 // kg/m², per vertex area
	TriKe   float64 // membrane shear stiffness (mu), N/m
	TriKa   float64 // membrane area stiffness, added to TriKe for the bulk term
	EdgeKe  float64 // bending: 0.5·EdgeKe·rest length·angle²
	// Friction is the body-contact friction coefficient.
	Friction float64
}

// NeDOPhysics is NeDO's PhysicsConfig (config.yaml "physics"), less the
// cloth-contact terms.
type NeDOPhysics struct {
	DT, Gravity, DampingRate float64
	BodyContactRadius        float64
	BodyContactStiffness     float64
	FrictionEps              float64 // friction smoothing, a speed (× DT is a distance)
}

// DefaultNeDOMaterial and DefaultNeDOPhysics are NeDO's config.yaml.
func DefaultNeDOMaterial() NeDOMaterial {
	return NeDOMaterial{Density: 0.2, TriKe: 10, TriKa: 20, EdgeKe: 1e-3, Friction: 0.6}
}

func DefaultNeDOPhysics() NeDOPhysics {
	return NeDOPhysics{DT: 1.0 / 300, Gravity: 9.81, BodyContactRadius: 0.002,
		BodyContactStiffness: 1000, FrictionEps: 0.01}
}

// NeDOCloth is the precomputed cloth Model: rest geometry, topology and
// per-element constants.
type NeDOCloth struct {
	Rest   []float32 // V × 3
	Faces  []int32   // F × 3
	Edges  []int32   // E × 2, sorted (a < b), sorted by (a, b)
	Hinges []int32   // H × 4: the two opposite vertices, then the shared edge
	// BendWeight is EdgeKe × the hinge's rest length.
	BendWeight []float32
	// DmInv is the inverse 2 × 2 rest shape matrix per face, row major.
	DmInv  []float32
	Area   []float32 // rest face areas
	Mass   []float32 // vertex mass: Density × a third of the adjacent areas
	Pinned []bool
	Mat    NeDOMaterial
}

func nedoNormalize(v [3]float64) [3]float64 {
	n := math.Max(math.Sqrt(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]), 1e-12)
	return [3]float64{v[0] / n, v[1] / n, v[2] / n}
}

func nedoCross64(a, b [3]float64) [3]float64 {
	return [3]float64{a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]}
}

func nedoDot64(a, b [3]float64) float64 { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2] }

// NewNeDOCloth builds the cloth model from rest positions (V × 3), faces
// (F × 3) and the pinned vertices (nil: none), as ModelBuilder does.
func NewNeDOCloth(rest []float32, faces []int32, pinned []bool, mat NeDOMaterial) (*NeDOCloth, error) {
	V, F := len(rest)/3, len(faces)/3
	if len(rest)%3 != 0 || len(faces)%3 != 0 || F == 0 {
		return nil, fmt.Errorf("nedo: %d rest values, %d face indices", len(rest), len(faces))
	}
	if pinned == nil {
		pinned = make([]bool, V)
	}
	if len(pinned) != V {
		return nil, fmt.Errorf("nedo: %d pin flags for %d vertices", len(pinned), V)
	}
	c := &NeDOCloth{Rest: rest, Faces: faces, Pinned: pinned, Mat: mat,
		DmInv: make([]float32, 4*F), Area: make([]float32, F), Mass: make([]float32, V)}
	p := func(i int32) [3]float64 {
		return [3]float64{float64(rest[3*i]), float64(rest[3*i+1]), float64(rest[3*i+2])}
	}
	area := make([]float64, V)
	for f := range F {
		i, j, k := faces[3*f], faces[3*f+1], faces[3*f+2]
		for _, v := range []int32{i, j, k} {
			if v < 0 || int(v) >= V {
				return nil, fmt.Errorf("nedo: face %d has vertex %d outside %d", f, v, V)
			}
		}
		a, b, o := p(j), p(k), p(i)
		first := [3]float64{a[0] - o[0], a[1] - o[1], a[2] - o[2]}
		second := [3]float64{b[0] - o[0], b[1] - o[1], b[2] - o[2]}
		cr := nedoCross64(first, second)
		ar := 0.5 * math.Sqrt(nedoDot64(cr, cr))
		if ar <= 1e-12 {
			return nil, fmt.Errorf("nedo: rest triangle %d has no area", f)
		}
		b0 := nedoNormalize(first)
		b1 := nedoNormalize(nedoCross64(nedoNormalize(cr), b0))
		d00, d01 := nedoDot64(b0, first), nedoDot64(b0, second)
		d10, d11 := nedoDot64(b1, first), nedoDot64(b1, second)
		det := d00*d11 - d01*d10
		c.DmInv[4*f], c.DmInv[4*f+1] = float32(d11/det), float32(-d01/det)
		c.DmInv[4*f+2], c.DmInv[4*f+3] = float32(-d10/det), float32(d00/det)
		c.Area[f] = float32(ar)
		for _, v := range []int32{i, j, k} {
			area[v] += float64(float32(ar)) / 3
		}
	}
	for v := range V {
		c.Mass[v] = float32(area[v] * mat.Density)
	}
	// mesh_topology: edges sorted; hinges in the order their edge is first
	// met, the faces in the order met.
	type key [2]int32
	adj := map[key][]int32{}
	var order []key
	for f := range F {
		for e := range 3 {
			a, b := faces[3*f+e], faces[3*f+(e+1)%3]
			k := key{min(a, b), max(a, b)}
			if _, ok := adj[k]; !ok {
				order = append(order, k)
			}
			adj[k] = append(adj[k], int32(f))
			if len(adj[k]) > 2 {
				return nil, fmt.Errorf("nedo: edge (%d, %d) belongs to more than two triangles", k[0], k[1])
			}
		}
	}
	sorted := append([]key(nil), order...)
	sort.Slice(sorted, func(i, j int) bool {
		return sorted[i][0] < sorted[j][0] || sorted[i][0] == sorted[j][0] && sorted[i][1] < sorted[j][1]
	})
	for _, k := range sorted {
		c.Edges = append(c.Edges, k[0], k[1])
	}
	for _, k := range order {
		fs := adj[k]
		if len(fs) != 2 {
			continue
		}
		h := [4]int32{-1, -1, k[0], k[1]}
		for s, f := range fs {
			for e := range 3 {
				if v := faces[3*f+int32(e)]; v != k[0] && v != k[1] {
					h[s] = v
				}
			}
		}
		if h[0] < 0 || h[1] < 0 {
			return nil, fmt.Errorf("nedo: degenerate faces at edge (%d, %d)", k[0], k[1])
		}
		c.Hinges = append(c.Hinges, h[:]...)
		a, b := p(k[0]), p(k[1])
		d := [3]float64{b[0] - a[0], b[1] - a[1], b[2] - a[2]}
		c.BendWeight = append(c.BendWeight, float32(mat.EdgeKe*float64(float32(math.Sqrt(nedoDot64(d, d))))))
	}
	return c, nil
}

// NeDOPlane is a static collider plane; vertices are pushed to its Normal
// side. Each plane is one contact shape per vertex, as one component of
// NeDO's body mesh is.
type NeDOPlane struct {
	Point, Normal [3]float32
}

// nedoContacts are ContactPlanes: per vertex and shape, the collider's
// closest point, its motion over the step and the outward normal.
type nedoContacts struct {
	S                       int
	Points, Motion, Normals []float32 // V × S × 3
}

func nedoPlaneContacts(x []float32, planes []NeDOPlane) *nedoContacts {
	if len(planes) == 0 {
		return nil
	}
	V, S := len(x)/3, len(planes)
	ct := &nedoContacts{S: S, Points: make([]float32, V*S*3), Motion: make([]float32, V*S*3), Normals: make([]float32, V*S*3)}
	for s, pl := range planes {
		n := pl.Normal
		l := float32(math.Sqrt(float64(n[0]*n[0] + n[1]*n[1] + n[2]*n[2])))
		n = [3]float32{n[0] / l, n[1] / l, n[2] / l}
		for v := range V {
			var d float32
			for c := range 3 {
				d += (x[3*v+c] - pl.Point[c]) * n[c]
			}
			o := (v*S + s) * 3
			for c := range 3 {
				ct.Points[o+c] = x[3*v+c] - d*n[c]
				ct.Normals[o+c] = n[c]
			}
		}
	}
	return ct
}

type nedoV3 [3]float32

func (a nedoV3) add(b nedoV3) nedoV3 { return nedoV3{a[0] + b[0], a[1] + b[1], a[2] + b[2]} }
func (a nedoV3) sub(b nedoV3) nedoV3 { return nedoV3{a[0] - b[0], a[1] - b[1], a[2] - b[2]} }
func (a nedoV3) mul(s float32) nedoV3 {
	return nedoV3{a[0] * s, a[1] * s, a[2] * s}
}
func (a nedoV3) div(s float32) nedoV3 {
	return nedoV3{a[0] / s, a[1] / s, a[2] / s}
}
func (a nedoV3) dot(b nedoV3) float32 { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2] }
func (a nedoV3) cross(b nedoV3) nedoV3 {
	return nedoV3{a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]}
}
func (a nedoV3) length() float32 { return float32(math.Sqrt(float64(a.dot(a)))) }

func nedoAt(x []float32, i int32) nedoV3 { return nedoV3{x[3*i], x[3*i+1], x[3*i+2]} }

func nedoAddAt(g []float32, i int32, v nedoV3) {
	g[3*i] += v[0]
	g[3*i+1] += v[1]
	g[3*i+2] += v[2]
}

// nedoFrictionGrad is friction_work's gradient: lagged, smoothed Coulomb friction on the
// tangential relative motion (contact.py friction_work).
func nedoFrictionGrad(relative, normal nedoV3, load, eps float32) nedoV3 {
	tangent := relative.sub(normal.mul(relative.dot(normal)))
	dist := tangent.length()
	ratio := min(dist/eps, 1)
	deriv := load
	if dist < eps {
		deriv = load * ratio * (2 - ratio)
	}
	if !(dist > 0) {
		return nedoV3{}
	}
	g := tangent.div(dist).mul(deriv)
	return g.sub(normal.mul(g.dot(normal)))
}

// gradient is the incremental potential's gradient at x (V × 3) for the
// step from current with inertial target inertial: vertex_gradient plus
// elasticity_gradient of nedo/energy/kernels.py.
func (c *NeDOCloth) gradient(x, inertial, current []float32, ct *nedoContacts, ph NeDOPhysics) []float32 {
	V := len(x) / 3
	g := make([]float32, 3*V)
	dt := float32(ph.DT)
	dt2 := dt * dt
	grav := float32(ph.Gravity)
	r, k := float32(ph.BodyContactRadius), float32(ph.BodyContactStiffness)
	mu, eps := float32(c.Mat.Friction), float32(ph.FrictionEps*ph.DT)
	for v := range V {
		i := int32(v)
		xi := nedoAt(x, i)
		m := c.Mass[v]
		tot := xi.sub(nedoAt(inertial, i)).mul(m).div(dt2)
		tot[1] += grav * m
		if ct != nil {
			cur := nedoAt(current, i)
			var contact, slip nedoV3
			for s := range ct.S {
				o := int32(v*ct.S + s)
				n, pt := nedoAt(ct.Normals, o), nedoAt(ct.Points, o)
				gap := xi.sub(pt).dot(n)
				pen := max(r-gap, 0)
				load := k * (pen / r) * pen
				if load > 0 {
					contact = contact.sub(n.mul(load))
					rel := xi.sub(cur).sub(nedoAt(ct.Motion, o))
					slip = slip.add(nedoFrictionGrad(rel, n, mu*load, eps))
				}
			}
			tot = tot.add(contact.add(slip))
		}
		g[3*v], g[3*v+1], g[3*v+2] = tot[0], tot[1], tot[2]
	}
	// stretching: a neo-Hookean-like membrane with the area term clamped
	// and extended linearly near zero area.
	smu := float32(c.Mat.TriKe)
	bulk64 := c.Mat.TriKa + c.Mat.TriKe
	bulk := float32(bulk64)
	slope := float32((bulk64*(1e-10-1) - c.Mat.TriKe) / 2e-10)
	for f := range len(c.Faces) / 3 {
		i, j, kk := c.Faces[3*f], c.Faces[3*f+1], c.Faces[3*f+2]
		xi := nedoAt(x, i)
		a, b := nedoAt(x, j).sub(xi), nedoAt(x, kk).sub(xi)
		d := c.DmInv[4*f : 4*f+4]
		d00, d01, d10, d11 := d[0], d[1], d[2], d[3]
		f0 := a.mul(d00).add(b.mul(d10))
		f1 := a.mul(d01).add(b.mul(d11))
		cr := f0.cross(f1)
		det := cr.dot(cr)
		ratio := float32(math.Sqrt(float64(max(det, 1e-20))))
		deriv := (bulk*(ratio-1) - smu) / (2 * ratio)
		if det < 1e-20 {
			deriv = slope
		}
		ar := c.Area[f]
		p0 := f0.mul(smu).add(f1.cross(cr).mul(2 * deriv)).mul(ar)
		p1 := f1.mul(smu).add(cr.cross(f0).mul(2 * deriv)).mul(ar)
		g1 := p0.mul(d00).add(p1.mul(d01))
		g2 := p0.mul(d10).add(p1.mul(d11))
		nedoAddAt(g, i, nedoV3{}.sub(g1).sub(g2))
		nedoAddAt(g, j, g1)
		nedoAddAt(g, kk, g2)
	}
	// bending: 0.5·w·θ² over the dihedral angle θ (flat rest).
	nd := func(n nedoV3, l float32, gr nedoV3) nedoV3 { return gr.sub(n.mul(n.dot(gr))).div(l) }
	for h := range len(c.Hinges) / 4 {
		hi := c.Hinges[4*h : 4*h+4]
		x0, x1, x2, x3 := nedoAt(x, hi[0]), nedoAt(x, hi[1]), nedoAt(x, hi[2]), nedoAt(x, hi[3])
		a, b, cc, d := x2.sub(x0), x3.sub(x0), x3.sub(x1), x2.sub(x1)
		first, second, edge := a.cross(b), cc.cross(d), x3.sub(x2)
		al, bl, el := first.length(), second.length(), edge.length()
		if !(al >= 1e-6 && bl >= 1e-6 && el >= 1e-6) {
			continue
		}
		n1, n2, t := first.div(al), second.div(bl), edge.div(el)
		cr := n1.cross(n2)
		cos, sin := n1.dot(n2), t.dot(cr)
		angle := float32(math.Atan2(float64(sin), float64(cos)))
		scale := c.BendWeight[h] * angle / (cos*cos + sin*sin)
		dc, ds := -sin*scale, cos*scale
		g1 := nd(n1, al, n2.mul(dc).add(n2.cross(t).mul(ds)))
		g2 := nd(n2, bl, n1.mul(dc).add(t.cross(n1).mul(ds)))
		ge := nd(t, el, cr.mul(ds))
		ga, gb, gc, gd := b.cross(g1), g1.cross(a), d.cross(g2), g2.cross(cc)
		nedoAddAt(g, hi[0], nedoV3{}.sub(ga).sub(gb))
		nedoAddAt(g, hi[1], nedoV3{}.sub(gc).sub(gd))
		nedoAddAt(g, hi[2], ga.add(gd).sub(ge))
		nedoAddAt(g, hi[3], gb.add(gc).add(ge))
	}
	return g
}

// NeDOState is the simulation state: positions and velocities (V × 3) and
// the optimizer's history, carried across steps.
type NeDOState struct {
	Positions, Velocity []float32
	// PrevVelocity is the velocity before the last step (nil before the
	// first, when it is taken to equal Velocity).
	PrevVelocity []float32
	// LastGradient, LastUpdate and LogScale are NeDO's History (nil before
	// the first step).
	LastGradient, LastUpdate []float32
	LogScale                 [3]float32
	Frame                    int
}

// NeDOSolver steps a cloth with a NeDO network (Solver without DAT).
type NeDOSolver struct {
	Net     *NeDO
	Cloth   *NeDOCloth
	Physics NeDOPhysics
	// Iterations per step (config.yaml: 30).
	Iterations int
	// Initialization is how a step's first guess moves along -y: "adaptive"
	// (NeDO's default: by the vertical velocity lost on the last step, up
	// to a gravity step), "gravity" (a full gravity step dt²·g) or
	// "inertial" (none).
	Initialization string
	Planes         []NeDOPlane

	graph *NeDOGraph
	pins  []int
}

// NewNeDOSolver prepares a solver for cloth with net on net's device.
func NewNeDOSolver(net *NeDO, cloth *NeDOCloth, ph NeDOPhysics, iterations int) (*NeDOSolver, error) {
	g, err := NewNeDOGraph(cloth.Edges, len(cloth.Rest)/3, net.dev)
	if err != nil {
		return nil, err
	}
	s := &NeDOSolver{Net: net, Cloth: cloth, Physics: ph, Iterations: iterations, Initialization: "adaptive", graph: g}
	for v, p := range cloth.Pinned {
		if p {
			s.pins = append(s.pins, v)
		}
	}
	return s, nil
}

// Pins lists the pinned vertices in index order: the rows of Step's pin
// targets.
func (s *NeDOSolver) Pins() []int { return s.pins }

// NewState returns the state at the given positions and velocities (nil:
// at rest).
func (s *NeDOSolver) NewState(positions, velocity []float32) *NeDOState {
	if velocity == nil {
		velocity = make([]float32, len(positions))
	}
	return &NeDOState{Positions: append([]float32(nil), positions...), Velocity: append([]float32(nil), velocity...)}
}

func (s *NeDOSolver) predict(st *NeDOState) (inertial, target []float32, err error) {
	ph := s.Physics
	dt := float32(ph.DT)
	vs := dt
	if ph.DampingRate != 0 {
		vs = float32(ph.DT * math.Exp(-ph.DampingRate*ph.DT))
	}
	gstep := float32(ph.Gravity * ph.DT * ph.DT)
	mode := s.Initialization
	switch mode {
	case "", "adaptive", "gravity", "inertial":
	default:
		return nil, nil, fmt.Errorf("nedo: unknown initialization %q", mode)
	}
	n := len(st.Positions)
	inertial = make([]float32, n)
	for i := range n {
		inertial[i] = st.Positions[i] + float32(vs*st.Velocity[i])
	}
	target = append([]float32(nil), inertial...)
	if mode == "inertial" || gstep == 0 {
		return inertial, target, nil
	}
	for v := range n / 3 {
		dy := gstep
		if mode != "gravity" {
			dy = min(max(float32((st.PrevVelocity[3*v+1]-st.Velocity[3*v+1])*dt), 0), gstep)
		}
		target[3*v+1] = inertial[3*v+1] - dy
	}
	return inertial, target, nil
}

// Step advances st by one time step. pinTargets holds the pinned vertices'
// positions at the end of the step (len(Pins()) × 3, in Pins() order); nil
// keeps them where they are.
func (s *NeDOSolver) Step(st *NeDOState, pinTargets []float32) error {
	V := len(s.Cloth.Rest) / 3
	if len(st.Positions) != 3*V || len(st.Velocity) != 3*V {
		return fmt.Errorf("nedo: state has %d / %d values for %d vertices", len(st.Positions), len(st.Velocity), V)
	}
	if pinTargets == nil {
		pinTargets = make([]float32, 0, 3*len(s.pins))
		for _, v := range s.pins {
			pinTargets = append(pinTargets, st.Positions[3*v:3*v+3]...)
		}
	}
	if len(pinTargets) != 3*len(s.pins) {
		return fmt.Errorf("nedo: %d pin target values for %d pins", len(pinTargets), len(s.pins))
	}
	pin := func(x []float32) {
		for p, v := range s.pins {
			copy(x[3*v:3*v+3], pinTargets[3*p:3*p+3])
		}
	}
	ct := nedoPlaneContacts(st.Positions, s.Planes)
	if st.PrevVelocity == nil {
		st.PrevVelocity = append([]float32(nil), st.Velocity...)
	}
	inertial, cand, err := s.predict(st)
	if err != nil {
		return err
	}
	pin(inertial)
	pin(cand)
	if st.LastGradient == nil {
		st.LastGradient, st.LastUpdate = make([]float32, 3*V), make([]float32, 3*V)
		ls := float32(math.Log(s.Net.InitialScale))
		st.LogScale = [3]float32{ls, ls, ls}
	}
	for range s.Iterations {
		g := s.Cloth.gradient(cand, inertial, st.Positions, ct, s.Physics)
		feat, raw := NeDONodeFeatures(g, s.Cloth.Pinned, st.LastGradient, st.LastUpdate, st.LogScale)
		dir, ctl, err := s.Net.Forward(feat, s.graph)
		if err != nil {
			return err
		}
		var ls [3]float32
		var step [3]float32
		for c := range 3 {
			ls[c] = max(st.LogScale[c]+ctl[c], nedoMinLogScale)
			step[c] = float32(math.Exp(float64(ls[c])))
		}
		prop := make([]float32, 3*V)
		for i := range prop {
			prop[i] = cand[i] + float32(step[i%3]*dir[i])
		}
		pin(prop)
		upd := make([]float32, 3*V)
		for i := range upd {
			upd[i] = prop[i] - cand[i]
		}
		st.LastGradient, st.LastUpdate, st.LogScale = raw, upd, ls
		cand = prop
	}
	dt := float32(s.Physics.DT)
	vel := make([]float32, 3*V)
	for i := range vel {
		vel[i] = (cand[i] - st.Positions[i]) / dt
	}
	st.PrevVelocity, st.Velocity, st.Positions = st.Velocity, vel, cand
	st.Frame++
	return nil
}
