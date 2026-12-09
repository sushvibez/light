package models

import (
	"fmt"
	"math"
)

// The MotionBricks runtime's single-character engine around the networks
// (motionbricks/model/{soma,unitree_g1}/kernels.py): it turns the last
// context pose to face a fixed heading, encodes the context and target poses,
// generates, drops the three boundary frames at each end, places the result
// back in the world and corrects the endpoints so the motion starts at the
// last context pose and ends at the first target pose. Host code, float64.

// MotionBricksSOMAJoints are the SOMA model joints in model order.
var MotionBricksSOMAJoints = []string{
	"Hips", "Spine1", "Spine2", "Chest", "Neck1", "Neck2", "Head", "Jaw", "LeftEye", "RightEye",
	"LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand", "LeftHandThumbEnd", "LeftHandMiddleEnd",
	"RightShoulder", "RightArm", "RightForeArm", "RightHand", "RightHandThumbEnd", "RightHandMiddleEnd",
	"LeftLeg", "LeftShin", "LeftFoot", "LeftToeBase", "RightLeg", "RightShin", "RightFoot", "RightToeBase",
}

// MBTransform is a rigid transform: position and rotation (x, y, z, w).
type MBTransform struct {
	P [3]float64
	Q [4]float64
}

// MotionBricksSkeleton is a pose skeleton: joint names, parents (-1 for the
// root, which is joint 0) and the reference local transforms (rest offsets
// and rotations) that joints outside the model keep.
type MotionBricksSkeleton struct {
	Names     []string
	Parents   []int
	Reference []MBTransform
}

// MotionBricksPose is one local transform per skeleton joint (the root's is
// its world transform), SOMA model space: y up, metres.
type MotionBricksPose []MBTransform

// MotionBricksOptions are the generation settings (MotionBricksInferenceConfig).
type MotionBricksOptions struct {
	// TokenCounts the model may choose from, 6..16; nil means 8..14.
	TokenCounts []int
	// NoCorrection keeps the predicted endpoint poses.
	NoCorrection bool
	// Heading is the ground direction the last context pose is turned to
	// face for inference: (x, z) for SOMA, (x, y) for G1; zero means (1, 0).
	Heading [2]float64
}

func (o MotionBricksOptions) allowed(m *MotionBricks) ([]bool, error) {
	counts := o.TokenCounts
	if counts == nil {
		counts = []int{8, 9, 10, 11, 12, 13, 14}
	}
	a := make([]bool, m.MaxTokens-m.MinTokens+1)
	for _, c := range counts {
		if c < m.MinTokens || c > m.MaxTokens {
			return nil, fmt.Errorf("motionbricks: token count %d outside %d..%d", c, m.MinTokens, m.MaxTokens)
		}
		a[c-m.MinTokens] = true
	}
	if len(counts) == 0 {
		return nil, fmt.Errorf("motionbricks: no token count allowed")
	}
	return a, nil
}

func (o MotionBricksOptions) heading() [2]float64 {
	if o.Heading == [2]float64{} {
		return [2]float64{1, 0}
	}
	return o.Heading
}

// conditions marks the given slots: the context and the first n target
// poses; the local root (velocities) is unknown at each token's last given
// pose (write_motionbricks_conditions_kernel).
func mbConditions(n int) (g, l, p [mbSlots]bool) {
	for i := range mbSlots {
		on := i < mbFrames+n
		g[i], p[i] = on, on
		l[i] = on && i != mbFrames-1 && i != mbFrames+n-1
	}
	return g, l, p
}

// --- quaternions (x, y, z, w) and transforms ----------------------------------

func mbQMul(a, b [4]float64) [4]float64 {
	return [4]float64{
		a[3]*b[0] + a[0]*b[3] + a[1]*b[2] - a[2]*b[1],
		a[3]*b[1] - a[0]*b[2] + a[1]*b[3] + a[2]*b[0],
		a[3]*b[2] + a[0]*b[1] - a[1]*b[0] + a[2]*b[3],
		a[3]*b[3] - a[0]*b[0] - a[1]*b[1] - a[2]*b[2],
	}
}

func mbQInv(q [4]float64) [4]float64 {
	n := q[0]*q[0] + q[1]*q[1] + q[2]*q[2] + q[3]*q[3]
	return [4]float64{-q[0] / n, -q[1] / n, -q[2] / n, q[3] / n}
}

func mbQNorm(q [4]float64) [4]float64 {
	n := math.Sqrt(q[0]*q[0] + q[1]*q[1] + q[2]*q[2] + q[3]*q[3])
	if n == 0 {
		return [4]float64{0, 0, 0, 1}
	}
	return [4]float64{q[0] / n, q[1] / n, q[2] / n, q[3] / n}
}

func mbQRot(q [4]float64, v [3]float64) [3]float64 {
	u := [3]float64{q[0], q[1], q[2]}
	t := mbCross(u, v)
	t = [3]float64{2 * t[0], 2 * t[1], 2 * t[2]}
	c := mbCross(u, t)
	return [3]float64{v[0] + q[3]*t[0] + c[0], v[1] + q[3]*t[1] + c[1], v[2] + q[3]*t[2] + c[2]}
}

func mbQAxisAngle(axis [3]float64, a float64) [4]float64 {
	s := math.Sin(a / 2)
	return [4]float64{axis[0] * s, axis[1] * s, axis[2] * s, math.Cos(a / 2)}
}

// mbQFromMat converts a row-major rotation matrix.
func mbQFromMat(m [9]float64) [4]float64 {
	w, x, y, z := mbMatQuat(m)
	return mbQNorm([4]float64{x, y, z, w})
}

// MBQuatToMat converts a quaternion (x, y, z, w) to a row-major matrix.
func MBQuatToMat(q [4]float64) [9]float64 { return mbQuatMat(q[3], q[0], q[1], q[2]) }

// MBMatToQuat converts a row-major rotation matrix to a quaternion (x, y, z, w).
func MBMatToQuat(m [9]float64) [4]float64 { return mbQFromMat(m) }

// mbQSlerp interpolates from the identity to q by t along the shorter arc.
func mbQSlerpI(q [4]float64, t float64) [4]float64 {
	q = mbQNorm(q)
	if q[3] < 0 {
		q = [4]float64{-q[0], -q[1], -q[2], -q[3]}
	}
	a := math.Acos(math.Min(1, q[3]))
	if a < 1e-9 {
		return [4]float64{0, 0, 0, 1}
	}
	s := math.Sin(t*a) / math.Sin(a)
	return mbQNorm([4]float64{q[0] * s, q[1] * s, q[2] * s, math.Sin((1-t)*a)/math.Sin(a) + q[3]*s})
}

// MBMul composes transforms: a then b in a's frame.
func MBMul(a, b MBTransform) MBTransform {
	return MBTransform{P: mbAdd3(a.P, mbQRot(a.Q, b.P)), Q: mbQMul(a.Q, b.Q)}
}

func mbTInv(t MBTransform) MBTransform {
	qi := mbQInv(t.Q)
	p := mbQRot(qi, t.P)
	return MBTransform{P: [3]float64{-p[0], -p[1], -p[2]}, Q: qi}
}

// mbBlendI scales a transform delta by w: position linearly, rotation by slerp.
func mbBlendI(d MBTransform, w float64) MBTransform {
	return MBTransform{P: [3]float64{d.P[0] * w, d.P[1] * w, d.P[2] * w}, Q: mbQSlerpI(d.Q, w)}
}

func mbRootDelta(gen, guide MBTransform) MBTransform {
	return MBTransform{P: mbSub3(guide.P, gen.P), Q: mbQNorm(mbQMul(mbQInv(mbQNorm(gen.Q)), mbQNorm(guide.Q)))}
}

func mbApplyRootDeltas(root, start, end MBTransform, ew float64) MBTransform {
	sw := 1 - ew
	q := mbQMul(mbQMul(root.Q, mbQSlerpI(start.Q, sw)), mbQSlerpI(end.Q, ew))
	return MBTransform{P: [3]float64{root.P[0] + start.P[0]*sw + end.P[0]*ew, root.P[1] + start.P[1]*sw + end.P[1]*ew,
		root.P[2] + start.P[2]*sw + end.P[2]*ew}, Q: mbQNorm(q)}
}

// --- SOMA ------------------------------------------------------------------------

// WorldPose computes the world transforms of a pose (parents before children).
func (s *MotionBricksSkeleton) WorldPose(p MotionBricksPose) []MBTransform {
	w := make([]MBTransform, len(p))
	for j := range p {
		if s.Parents[j] < 0 {
			w[j] = p[j]
		} else {
			w[j] = MBMul(w[s.Parents[j]], p[j])
		}
	}
	return w
}

func (s *MotionBricksSkeleton) index(name string) int {
	for i, n := range s.Names {
		if n == name {
			return i
		}
	}
	return -1
}

// mbHipsHeading is the ground heading from the right and left leg joints:
// the forward direction is up × (right − left) (compute_heading_method
// hips_pos).
func mbHipsHeading(right, left [3]float64) float64 {
	ax, az := right[0]-left[0], right[2]-left[2]
	n := math.Hypot(ax, az)
	if n <= 1e-6 {
		return 0
	}
	ax, az = ax/n, az/n
	return math.Atan2(az, -ax) // forward = (az, 0, −ax)
}

// GenerateSOMA generates the motion from four context poses to one to four
// target poses on skeleton sk (which must hold the SOMA joint names, root
// first). It returns 4·tokens − 6 frames (the first is the last context
// pose, the last the first target pose after correction), their foot
// contacts (left heel, left toe, right heel, right toe; 0..1) and the token
// count.
func (m *MotionBricks) GenerateSOMA(sk *MotionBricksSkeleton, context, targets []MotionBricksPose, opt MotionBricksOptions) ([]MotionBricksPose, [][4]float32, int, error) {
	if m.Cfg.Rig != "soma" {
		return nil, nil, 0, fmt.Errorf("motionbricks: GenerateSOMA on a %s model", m.Cfg.Rig)
	}
	if len(context) != mbFrames || len(targets) < 1 || len(targets) > mbFrames {
		return nil, nil, 0, fmt.Errorf("motionbricks: %d context and %d target poses, want 4 and 1..4", len(context), len(targets))
	}
	nj := len(sk.Names)
	modelToPose := make([]int, len(MotionBricksSOMAJoints))
	for i, n := range MotionBricksSOMAJoints {
		if modelToPose[i] = sk.index(n); modelToPose[i] < 0 {
			return nil, nil, 0, fmt.Errorf("motionbricks: the skeleton has no %s joint", n)
		}
	}
	if modelToPose[0] != 0 {
		return nil, nil, 0, fmt.Errorf("motionbricks: Hips must be the skeleton's first joint")
	}
	poseToModel := make([]int, nj)
	for i := range poseToModel {
		poseToModel[i] = -1
	}
	for mj, pj := range modelToPose {
		if par := sk.Parents[pj]; par == -1 || poseToModel[par] >= 0 {
			poseToModel[pj] = mj
		}
	}
	allowed, err := opt.allowed(m)
	if err != nil {
		return nil, nil, 0, err
	}
	world := make([][]MBTransform, mbSlots)
	for i := range mbSlots {
		p := context[min(i, 3)]
		if i >= mbFrames {
			p = targets[min(i-mbFrames, len(targets)-1)]
		}
		if len(p) != nj {
			return nil, nil, 0, fmt.Errorf("motionbricks: a pose of %d joints, the skeleton has %d", len(p), nj)
		}
		world[i] = sk.WorldPose(p)
	}
	right, left := sk.index("RightLeg"), sk.index("LeftLeg")
	h := opt.heading()
	last := world[mbFrames-1]
	cur := mbHipsHeading(last[right].P, last[left].P)
	align := MBTransform{P: [3]float64{last[0].P[0], 0, last[0].P[2]}, Q: mbQAxisAngle([3]float64{0, 1, 0}, cur-math.Atan2(h[0], h[1]))}
	ai := mbQInv(align.Q)
	aligned := func(p [3]float64) [3]float64 { return mbQRot(ai, mbSub3(p, align.P)) }

	J, P := m.J, m.PoseDim()
	in := MotionBricksInputs{GlobalRoot: make([]float32, mbSlots*5), LocalRoot: make([]float32, mbSlots*4), LocalPoses: make([]float32, mbSlots*P)}
	in.HasGlobalRoot, in.HasLocalRoot, in.HasPose = mbConditions(len(targets))
	in.Allowed = allowed
	for f := range mbSlots {
		next := min(f+1, mbSlots-1)
		if f == mbFrames-1 {
			next = f
		}
		ch, nh := aligned(world[f][0].P), aligned(world[next][0].P)
		curH := mbHipsHeading(aligned(world[f][right].P), aligned(world[f][left].P))
		nextH := mbHipsHeading(aligned(world[next][right].P), aligned(world[next][left].P))
		d := math.Atan2(math.Sin(nextH-curH), math.Cos(nextH-curH))
		g := in.GlobalRoot[f*5:]
		g[0], g[1], g[2], g[3], g[4] = float32(ch[0]), float32(ch[1]), float32(ch[2]), float32(math.Cos(curH)), float32(math.Sin(curH))
		l := in.LocalRoot[f*4:]
		l[0], l[1], l[2], l[3] = float32(d*mbFPS), float32((nh[0]-ch[0])*mbFPS), float32((nh[2]-ch[2])*mbFPS), float32(ch[1])
		lp := in.LocalPoses[f*P:]
		for mj, pj := range modelToPose {
			jp := aligned(world[f][pj].P)
			jr := mbQMul(ai, world[f][pj].Q)
			if mj > 0 {
				o := (mj - 1) * 3
				lp[o], lp[o+1], lp[o+2] = float32(jp[0]-ch[0]), float32(jp[1]), float32(jp[2]-ch[2])
			}
			x, y := mbQRot(jr, [3]float64{1, 0, 0}), mbQRot(jr, [3]float64{0, 1, 0})
			o := (J-1)*3 + mj*6
			for c := range 3 {
				lp[o+c], lp[o+3+c] = float32(x[c]), float32(y[c])
			}
		}
	}
	res, err := m.PredictSOMA(in)
	if err != nil {
		return nil, nil, 0, err
	}
	Dg := m.MotionDim()
	fc := max(0, res.Frames()-2*(mbFrames-1))
	out := make([]MotionBricksPose, fc)
	contacts := make([][4]float32, fc)
	ro := 5 + (J-1)*3
	rotOf := func(g []float32, mj int) [4]float64 { return mbQFromMat(mbSixToMat(g[ro+mj*6 : ro+mj*6+6])) }
	for f := range fc {
		g := res.Motion[(mbFrames-1+f)*Dg : (mbFrames+f)*Dg]
		for c := range 4 {
			contacts[f][c] = float32(math.Min(1, math.Max(0, float64(g[Dg-4+c]))))
		}
		pose := make(MotionBricksPose, nj)
		pose[0] = MBMul(align, MBTransform{P: [3]float64{float64(g[0]), float64(g[1]), float64(g[2])}, Q: rotOf(g, 0)})
		for j := 1; j < nj; j++ {
			mj := poseToModel[j]
			if mj < 0 {
				pose[j] = sk.Reference[j]
				continue
			}
			pq := rotOf(g, poseToModel[sk.Parents[j]])
			pose[j] = MBTransform{P: sk.Reference[j].P, Q: mbQNorm(mbQMul(mbQInv(pq), rotOf(g, mj)))}
		}
		out[f] = pose
	}
	if !opt.NoCorrection && fc >= 2 {
		lf := fc - 1
		start, end := make([]MBTransform, nj), make([]MBTransform, nj)
		start[0] = mbRootDelta(out[0][0], context[3][0])
		end[0] = mbRootDelta(out[lf][0], targets[0][0])
		for j := 1; j < nj; j++ {
			start[j] = MBMul(mbTInv(out[0][j]), context[3][j])
			end[j] = MBMul(mbTInv(out[lf][j]), targets[0][j])
		}
		for f := range fc {
			ew := float64(f) / float64(lf)
			out[f][0] = mbApplyRootDeltas(out[f][0], start[0], end[0], ew)
			for j := 1; j < nj; j++ {
				t := MBMul(out[f][j], mbBlendI(start[j], 1-ew))
				out[f][j] = MBMul(t, mbBlendI(end[j], ew))
			}
		}
	}
	return out, contacts, res.NumTokens, nil
}

// --- Unitree G1 --------------------------------------------------------------------

// mbG1RootFilter low-passes the root position over 7 frames at 30 Hz.
var mbG1RootFilter = [7]float64{-0.0465, 0.0639, 0.2827, 0.3998, 0.2827, 0.0639, -0.0465}

func mbG1Root(q []float32) MBTransform {
	return MBTransform{P: mbVec32(q[:3]), Q: mbQNorm([4]float64{float64(q[3]), float64(q[4]), float64(q[5]), float64(q[6])})}
}

func mbG1SetRoot(q []float32, t MBTransform) {
	r := mbQNorm(t.Q)
	for c := range 3 {
		q[c] = float32(t.P[c])
	}
	for c := range 4 {
		q[3+c] = float32(r[c])
	}
}

// GenerateG1 generates G1 joint coordinates (36 per frame: root position,
// root rotation x, y, z, w, 29 hinges; MuJoCo world, z up) from four context
// frames to one to four target frames. It returns 4·tokens − 6 frames, their
// foot contacts and the token count.
func (m *MotionBricks) GenerateG1(context, targets [][]float32, opt MotionBricksOptions) ([][]float32, [][4]float32, int, error) {
	const C = MotionBricksG1Coords
	if m.Cfg.Rig != "g1" {
		return nil, nil, 0, fmt.Errorf("motionbricks: GenerateG1 on a %s model", m.Cfg.Rig)
	}
	if len(context) != mbFrames || len(targets) < 1 || len(targets) > mbFrames {
		return nil, nil, 0, fmt.Errorf("motionbricks: %d context and %d target frames, want 4 and 1..4", len(context), len(targets))
	}
	allowed, err := opt.allowed(m)
	if err != nil {
		return nil, nil, 0, err
	}
	h := opt.heading()
	last := mbG1Root(context[3])
	fw := mbQRot(last.Q, [3]float64{1, 0, 0})
	align := MBTransform{P: [3]float64{last.P[0], last.P[1], 0},
		Q: mbQAxisAngle([3]float64{0, 0, 1}, math.Atan2(fw[1], fw[0])-math.Atan2(h[1], h[0]))}
	ai := mbQInv(align.Q)
	qpos := make([]float32, mbSlots*C)
	for i := range mbSlots {
		src := context[min(i, 3)]
		if i >= mbFrames {
			src = targets[min(i-mbFrames, len(targets)-1)]
		}
		if len(src) != C {
			return nil, nil, 0, fmt.Errorf("motionbricks: a G1 frame of %d values, want 36", len(src))
		}
		root := mbG1Root(src)
		p := mbQRot(ai, mbSub3(root.P, align.P))
		dst := qpos[i*C : (i+1)*C]
		mbG1SetRoot(dst, MBTransform{P: [3]float64{p[0], p[1], root.P[2]}, Q: mbQMul(ai, root.Q)})
		copy(dst[7:], src[7:])
	}
	g, l, p := mbConditions(len(targets))
	pred, contacts, res, err := m.PredictG1(qpos, g, l, p, allowed)
	if err != nil {
		return nil, nil, 0, err
	}
	raw := res.Frames()
	fc := max(0, raw-2*(mbFrames-1))
	out := make([][]float32, fc)
	cs := make([][4]float32, fc)
	for f := range fc {
		rf := f + mbFrames - 1
		for c := range 4 {
			cs[f][c] = float32(math.Min(1, math.Max(0, float64(contacts[rf*4+c]))))
		}
		var pos [3]float64
		for tap, w := range mbG1RootFilter {
			src := min(max(rf+tap-3, 0), raw-1)
			r := mbVec32(pred[src*C : src*C+3])
			for c := range 3 {
				pos[c] += w * r[c]
			}
		}
		root := MBMul(align, MBTransform{P: pos, Q: mbG1Root(pred[rf*C:]).Q})
		root.P[2] = pos[2]
		o := make([]float32, C)
		mbG1SetRoot(o, root)
		copy(o[7:], pred[rf*C+7:(rf+1)*C])
		out[f] = o
	}
	if !opt.NoCorrection && fc >= 2 {
		lf := fc - 1
		start := mbRootDelta(mbG1Root(out[0]), mbG1Root(context[3]))
		end := mbRootDelta(mbG1Root(out[lf]), mbG1Root(targets[0]))
		d0, d1 := make([]float32, C), make([]float32, C)
		for i := 7; i < C; i++ {
			d0[i] = context[3][i] - out[0][i]
			d1[i] = targets[0][i] - out[lf][i]
		}
		fade := math.Min(0.3*mbFPS, 0.5*float64(lf))
		for f := range fc {
			ew := float64(f) / float64(lf)
			mbG1SetRoot(out[f], mbApplyRootDeltas(mbG1Root(out[f]), start, end, ew))
			sw, ewa := mbQuadFade(float64(f)/fade), mbQuadFade(float64(lf-f)/fade)
			for i := 7; i < C; i++ {
				out[f][i] += float32(float64(d0[i])*sw + float64(d1[i])*ewa)
			}
		}
	}
	return out, cs, res.NumTokens, nil
}

// mbQuadFade fades from 1 to 0 with a quadratic ease as v goes 0 → 1.
func mbQuadFade(v float64) float64 {
	t := math.Min(1, math.Max(0, v))
	if t < 0.5 {
		return 1 - 2*t*t
	}
	return 2 * (1 - t) * (1 - t)
}
