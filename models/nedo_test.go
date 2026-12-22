package models

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// nedoCase is one rollout of scripts/verify/ref_nedo.py (cases.json,
// real.json).
type nedoCase struct {
	Steps, Iterations int
	Initialization    string
	Planes            []struct{ Point, Normal [3]float32 }
	Material          struct {
		Density  float64 `json:"density"`
		TriKe    float64 `json:"tri_ke"`
		TriKa    float64 `json:"tri_ka"`
		EdgeKe   float64 `json:"edge_ke"`
		Friction float64 `json:"friction"`
	}
	Physics struct {
		DT                   float64 `json:"dt"`
		Gravity              float64 `json:"gravity"`
		BodyContactRadius    float64 `json:"body_contact_radius"`
		BodyContactStiffness float64 `json:"body_contact_stiffness"`
		FrictionEps          float64 `json:"friction_eps"`
	}
}

func (c nedoCase) material() NeDOMaterial {
	m := c.Material
	return NeDOMaterial{Density: m.Density, TriKe: m.TriKe, TriKa: m.TriKa, EdgeKe: m.EdgeKe, Friction: m.Friction}
}

func (c nedoCase) physics() NeDOPhysics {
	p := c.Physics
	return NeDOPhysics{DT: p.DT, Gravity: p.Gravity, BodyContactRadius: p.BodyContactRadius,
		BodyContactStiffness: p.BodyContactStiffness, FrictionEps: p.FrictionEps}
}

func (c nedoCase) planes() []NeDOPlane {
	var out []NeDOPlane
	for _, p := range c.Planes {
		out = append(out, NeDOPlane{Point: p.Point, Normal: p.Normal})
	}
	return out
}

func loadNeDOCases(t *testing.T, path string) map[string]nedoCase {
	t.Helper()
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var cases map[string]nedoCase
	if err := json.Unmarshal(raw, &cases); err != nil {
		t.Fatal(err)
	}
	return cases
}

type nedoRef map[string]*tensor.Tensor

func (r nedoRef) f32(t *testing.T, name string) []float32 {
	t.Helper()
	x, ok := r[name]
	if !ok {
		t.Fatalf("reference has no %s", name)
	}
	return tensor.MustSlice[float32](x)
}

func (r nedoRef) i32(t *testing.T, name string) []int32 {
	t.Helper()
	x, ok := r[name]
	if !ok {
		t.Fatalf("reference has no %s", name)
	}
	return tensor.MustSlice[int32](x)
}

// nedoMaxDiff returns the largest absolute difference and the largest
// absolute reference value.
func nedoMaxDiff(t *testing.T, name string, got, want []float32) (diff, scale float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: %d values, want %d", name, len(got), len(want))
	}
	for i := range got {
		diff = math.Max(diff, math.Abs(float64(got[i]-want[i])))
		scale = math.Max(scale, math.Abs(float64(want[i])))
	}
	return diff, scale
}

func nedoCheckAbs(t *testing.T, name string, got, want []float32, tol float64) {
	t.Helper()
	d, _ := nedoMaxDiff(t, name, got, want)
	t.Logf("%s: max diff %.3g", name, d)
	if d > tol {
		t.Errorf("%s differs by %.3g (tolerance %.3g)", name, d, tol)
	}
}

func nedoCheckRel(t *testing.T, name string, got, want []float32, tol float64) {
	t.Helper()
	d, s := nedoMaxDiff(t, name, got, want)
	rel := d / math.Max(s, 1e-30)
	t.Logf("%s: max diff %.3g of %.3g (%.3g)", name, d, s, rel)
	if rel > tol {
		t.Errorf("%s differs by %.3g of %.3g (tolerance %.3g relative)", name, d, s, tol)
	}
}

func nedoDevices() []device.Device {
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	return devs
}

// nedoSetup builds the case's cloth and solver from the reference's mesh.
func nedoSetup(t *testing.T, net *NeDO, ref nedoRef, c nedoCase) (*NeDOSolver, []bool) {
	t.Helper()
	pin := ref.i32(t, "pinned")
	pinned := make([]bool, len(pin))
	for i, p := range pin {
		pinned[i] = p != 0
	}
	cloth, err := NewNeDOCloth(ref.f32(t, "rest"), ref.i32(t, "faces"), pinned, c.material())
	if err != nil {
		t.Fatal(err)
	}
	s, err := NewNeDOSolver(net, cloth, c.physics(), c.Iterations)
	if err != nil {
		t.Fatal(err)
	}
	s.Initialization, s.Planes = c.Initialization, c.planes()
	return s, pinned
}

// nedoFirstIteration checks the first solver iteration piece by piece: the
// prediction, plane contacts, energy gradient, features, step size and
// update.
func nedoFirstIteration(t *testing.T, s *NeDOSolver, ref nedoRef, pinned []bool) {
	t.Helper()
	net := s.Net
	st := s.NewState(ref.f32(t, "positions0"), ref.f32(t, "velocity0"))
	st.PrevVelocity = st.Velocity
	inertial, target, err := s.predict(st)
	if err != nil {
		t.Fatal(err)
	}
	for p, v := range s.Pins() {
		targets := ref.f32(t, "pin_targets")
		copy(inertial[3*v:3*v+3], targets[3*p:3*p+3])
		copy(target[3*v:3*v+3], targets[3*p:3*p+3])
	}
	nedoCheckAbs(t, "inertial0", inertial, ref.f32(t, "inertial0"), 1e-6)
	nedoCheckAbs(t, "target0", target, ref.f32(t, "target0"), 1e-6)
	ct := nedoPlaneContacts(st.Positions, s.Planes)
	if ct != nil {
		nedoCheckAbs(t, "plane_points0", ct.Points, ref.f32(t, "plane_points0"), 1e-6)
		nedoCheckAbs(t, "plane_normals0", ct.Normals, ref.f32(t, "plane_normals0"), 1e-6)
	}
	g := s.Cloth.gradient(ref.f32(t, "target0"), ref.f32(t, "inertial0"), st.Positions, ct, s.Physics)
	nedoCheckRel(t, "gradient0", g, ref.f32(t, "gradient0"), 1e-5)
	V := len(pinned)
	ls0 := float32(math.Log(net.InitialScale))
	feat, _ := NeDONodeFeatures(ref.f32(t, "gradient0"), pinned, make([]float32, 3*V), make([]float32, 3*V),
		[3]float32{ls0, ls0, ls0})
	nedoCheckAbs(t, "features0", feat, ref.f32(t, "features0"), 5e-5)
	dirv, ctl, err := net.Forward(ref.f32(t, "features0"), s.graph)
	if err != nil {
		t.Fatal(err)
	}
	var ls [3]float32
	upd := make([]float32, 3*V)
	for c := range 3 {
		ls[c] = max(ls0+ctl[c], nedoMinLogScale)
	}
	for i := range upd {
		upd[i] = float32(math.Exp(float64(ls[i%3]))) * dirv[i]
	}
	nedoCheckAbs(t, "log_scale0", ls[:], ref.f32(t, "log_scale0"), 1e-5)
	nedoCheckRel(t, "update0", upd, ref.f32(t, "update0"), 1e-4)
}

// nedoRollout steps the reference's initial state and compares positions
// (tol) and log step sizes (lsTol) after every step.
func nedoRollout(t *testing.T, s *NeDOSolver, ref nedoRef, c nedoCase, tol, lsTol float64) {
	t.Helper()
	V := len(s.Cloth.Rest) / 3
	st := s.NewState(ref.f32(t, "positions0"), ref.f32(t, "velocity0"))
	pos, ls := ref.f32(t, "positions"), ref.f32(t, "log_scale")
	P := len(s.Pins())
	var targets []float32 // the reference leaves out an empty pin_targets
	if P > 0 {
		targets = ref.f32(t, "pin_targets")
	}
	for step := range c.Steps {
		if err := s.Step(st, targets[step*P*3:(step+1)*P*3]); err != nil {
			t.Fatal(err)
		}
		nedoCheckAbs(t, "positions", st.Positions, pos[step*V*3:(step+1)*V*3], tol)
		nedoCheckAbs(t, "log_scale", st.LogScale[:], ls[step*3:step*3+3], lsTol)
	}
}

// TestNeDOMatchesReference runs NeDO with tiny random weights (width 32,
// depth 2) against NeDO's own network, rest geometry and History with its
// Warp energy and prediction kernels transcribed to torch
// (scripts/verify/ref_nedo.py): a sheet hanging from two moving corners,
// and one sliding on the ground into a wall (contact and friction). The
// cloth model, the first iteration's prediction, gradient, features and
// update, then the whole rollout; CPU and WebGPU.
func TestNeDOMatchesReference(t *testing.T) {
	const dir = "testdata/nedo-tiny/"
	cases := loadNeDOCases(t, dir+"cases.json")
	for _, dev := range nedoDevices() {
		net, err := LoadNeDO(dir+"model.safetensors", dev)
		if err != nil {
			t.Fatal(err)
		}
		if net.Width != 32 || net.Depth != 2 || net.InitialScale != 1e-3 {
			t.Fatalf("loaded width %d depth %d scale %g", net.Width, net.Depth, net.InitialScale)
		}
		for name, c := range cases {
			t.Run(dev.String()+"/"+name, func(t *testing.T) {
				hf, _, err := safetensors.LoadFiles([]string{dir + name + ".safetensors"}, device.CPU())
				if err != nil {
					t.Fatal(err)
				}
				ref := nedoRef(hf)
				s, pinned := nedoSetup(t, net, ref, c)
				cl := s.Cloth
				for _, k := range []struct {
					name string
					got  []int32
				}{{"edges", cl.Edges}, {"hinges", cl.Hinges}} {
					want := ref.i32(t, k.name)
					if len(want) != len(k.got) {
						t.Fatalf("%s: %d values, want %d", k.name, len(k.got), len(want))
					}
					for i := range want {
						if want[i] != k.got[i] {
							t.Fatalf("%s[%d] = %d, want %d", k.name, i, k.got[i], want[i])
						}
					}
				}
				nedoCheckRel(t, "mass", cl.Mass, ref.f32(t, "mass"), 1e-6)
				nedoCheckRel(t, "face_area", cl.Area, ref.f32(t, "face_area"), 1e-6)
				nedoCheckRel(t, "dm_inverse", cl.DmInv, ref.f32(t, "dm_inverse"), 1e-5)
				nedoCheckRel(t, "bending_weight", cl.BendWeight, ref.f32(t, "bending_weight"), 1e-6)

				nedoFirstIteration(t, s, ref, pinned)
				nedoRollout(t, s, ref, c, 1e-4, 1e-3)
			})
		}
	}
}

// TestNeDORealMatchesReference runs NeDO's released checkpoint
// (checkpoints/2026-12-05.pt in zhojyu/nedo) on a 12 x 12 sheet pinned at
// two corners just above the ground, NeDO's config.yaml material and 30
// iterations per step, against scripts/verify/ref_nedo.py --real (whose
// output is in testdata). Runs when LIGHT_NEDO_WEIGHTS names the .pt file.
func TestNeDORealMatchesReference(t *testing.T) {
	weights := os.Getenv("LIGHT_NEDO_WEIGHTS")
	if weights == "" {
		t.Skip("LIGHT_NEDO_WEIGHTS not set")
	}
	const dir = "testdata/nedo-tiny/"
	c := loadNeDOCases(t, dir+"real.json")["real"]
	hf, _, err := safetensors.LoadFiles([]string{filepath.Join(dir, "real.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	ref := nedoRef(hf)
	for _, dev := range nedoDevices() {
		t.Run(dev.String(), func(t *testing.T) {
			net, err := LoadNeDO(weights, dev)
			if err != nil {
				t.Fatal(err)
			}
			if net.Width != 96 || net.Depth != 1 {
				t.Fatalf("loaded width %d depth %d", net.Width, net.Depth)
			}
			s, pinned := nedoSetup(t, net, ref, c)
			nedoFirstIteration(t, s, ref, pinned)
			// After 30 iterations the gradient is at rounding level and the
			// released controller drives the step size to about e^-14, so the
			// step's last log_scale follows float32 noise: NeDO's own
			// reference moves it by up to 1.2 when positions0 changes by
			// 1e-7, and by up to 2.6 in float64. Positions stay within
			// 1e-6 either way, so they carry the check; log_scale only
			// has to stay in the same regime.
			nedoRollout(t, s, ref, c, 1e-4, 4)
		})
	}
}
