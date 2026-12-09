package models

import (
	"fmt"
	"math"
)

// Unitree G1 joint coordinates (qpos, 36 values a frame): root position
// (MuJoCo world, z up, metres), root rotation as a quaternion x, y, z, w,
// then the 29 hinge angles in MuJoCo order. The exporter's rig
// (tools/onnx/models/g1/rig.py) turns them into model-space features with
// forward kinematics and back; the rig data is motionbricks_rigdata.go.

// PredictG1 runs one G1 generation from four context and four target qpos
// frames (8 x 36; unused target slots still need finite values) and returns
// the 64 x 36 predicted qpos frames, 64 x 4 foot contacts (left heel, left
// toe, right heel, right toe) and the result (4·NumTokens frames are valid).
func (m *MotionBricks) PredictG1(qpos []float32, hasGlobalRoot, hasLocalRoot, hasPose [mbSlots]bool, allowed []bool) (pred, contacts []float32, res *MotionBricksResult, err error) {
	if m.Cfg.Rig != "g1" {
		return nil, nil, nil, fmt.Errorf("motionbricks: PredictG1 on a %s model", m.Cfg.Rig)
	}
	if len(qpos) != mbSlots*MotionBricksG1Coords {
		return nil, nil, nil, fmt.Errorf("motionbricks: %d qpos values, want 8·36", len(qpos))
	}
	g, l, p := MotionBricksG1Encode(qpos)
	res, err = m.Predict(MotionBricksInputs{GlobalRoot: g, LocalRoot: l, LocalPoses: p,
		HasGlobalRoot: hasGlobalRoot, HasLocalRoot: hasLocalRoot, HasPose: hasPose, Allowed: allowed})
	if err != nil {
		return nil, nil, nil, err
	}
	pred, contacts = MotionBricksG1Decode(res.Motion)
	return pred, contacts, res, nil
}

// MotionBricksG1Encode turns 8 qpos frames (4 context, 4 target) into the
// networks' inputs (G1PlacedPosePreprocess): global root (8 x 5), local root
// (8 x 4) per token window and local poses (8 x 303).
func MotionBricksG1Encode(qpos []float32) (globalRoot, localRoot, localPoses []float32) {
	const S, J = mbSlots, 34
	globalRoot = make([]float32, S*5)
	localRoot = make([]float32, S*4)
	localPoses = make([]float32, S*((J-1)*3+J*6))
	root := make([][3]float64, S)
	heading := make([]float64, S)
	P := (J-1)*3 + J*6
	for t := range S {
		pos, rot := mbG1FK(qpos[t*MotionBricksG1Coords : (t+1)*MotionBricksG1Coords])
		root[t] = pos[0]
		heading[t] = math.Atan2(rot[0][2], rot[0][8])
		g := globalRoot[t*5:]
		g[0], g[1], g[2] = float32(pos[0][0]), float32(pos[0][1]), float32(pos[0][2])
		g[3], g[4] = float32(math.Cos(heading[t])), float32(math.Sin(heading[t]))
		lp := localPoses[t*P:]
		for j := 1; j < J; j++ {
			lp[(j-1)*3] = float32(pos[j][0] - pos[0][0])
			lp[(j-1)*3+1] = float32(pos[j][1])
			lp[(j-1)*3+2] = float32(pos[j][2] - pos[0][2])
		}
		for j := range J {
			o := (J-1)*3 + j*6
			for r := range 3 {
				lp[o+r] = float32(rot[j][r*3])
				lp[o+3+r] = float32(rot[j][r*3+1])
			}
		}
	}
	for _, start := range []int{0, 4} {
		for i := range 3 {
			t := start + i
			l := localRoot[t*4:]
			l[0] = float32(mbWrap(heading[t+1]-heading[t]) * mbFPS)
			l[1] = float32((root[t+1][0] - root[t][0]) * mbFPS)
			l[2] = float32((root[t+1][2] - root[t][2]) * mbFPS)
			l[3] = float32(root[t][1])
		}
		localRoot[(start+3)*4+3] = float32(root[start+3][1])
	}
	return globalRoot, localRoot, localPoses
}

// mbWrap wraps an angle to [-π, π) as Python's modulo does.
func mbWrap(v float64) float64 {
	m := v + math.Pi
	return m - 2*math.Pi*math.Floor(m/(2*math.Pi)) - math.Pi
}

// mbQuatMat turns a w, x, y, z quaternion into a row-major rotation matrix.
func mbQuatMat(r, i, j, k float64) [9]float64 {
	s := 2 / (r*r + i*i + j*j + k*k)
	return [9]float64{
		1 - s*(j*j+k*k), s * (i*j - k*r), s * (i*k + j*r),
		s * (i*j + k*r), 1 - s*(i*i+k*k), s * (j*k - i*r),
		s * (i*k - j*r), s * (j*k + i*r), 1 - s*(i*i+j*j),
	}
}

func mbApply3(m [9]float64, v [3]float64) [3]float64 {
	return [3]float64{m[0]*v[0] + m[1]*v[1] + m[2]*v[2], m[3]*v[0] + m[4]*v[1] + m[5]*v[2], m[6]*v[0] + m[7]*v[1] + m[8]*v[2]}
}

func mbSub3(a, b [3]float64) [3]float64 { return [3]float64{a[0] - b[0], a[1] - b[1], a[2] - b[2]} }
func mbAdd3(a, b [3]float64) [3]float64 { return [3]float64{a[0] + b[0], a[1] + b[1], a[2] + b[2]} }

func mbVec32(v []float32) [3]float64 { return [3]float64{float64(v[0]), float64(v[1]), float64(v[2])} }

// mbG1FK computes the 34 model joints' positions and rotations (model space,
// y up) from one qpos frame (G1Rig.fk).
func mbG1FK(q []float32) (pos [][3]float64, rot [][9]float64) {
	const nm = 30 // MuJoCo bodies including the root
	basis := mbMat32(mbG1Basis[:])
	positions := make([][3]float64, nm)
	rotations := make([][9]float64, nm)
	rotations[0] = mbQuatMat(float64(q[6]), float64(q[3]), float64(q[4]), float64(q[5]))
	positions[0] = mbAdd3(mbVec32(q[:3]), mbVec32(mbG1Rest[0:3]))
	for joint := 1; joint < nm; joint++ {
		k := joint - 1
		d := float64(q[7+k])
		c, s := math.Cos(d/2), math.Sin(d/2)
		ax := mbVec32(mbG1Axes[k*3:])
		local := mbMul3(mbMat32(mbG1Q2T[mbG1Mapping[k]*9:]), mbQuatMat(c, s*ax[0], s*ax[1], s*ax[2]))
		parent := mbG1Parents[joint]
		positions[joint] = mbAdd3(positions[parent], mbApply3(rotations[parent], mbSub3(mbVec32(mbG1Rest[joint*3:]), mbVec32(mbG1Rest[parent*3:]))))
		rotations[joint] = mbMul3(rotations[parent], local)
	}
	pos = make([][3]float64, len(mbG1Reverse))
	rot = make([][9]float64, len(mbG1Reverse))
	ident := [9]float64{1, 0, 0, 0, 1, 0, 0, 0, 1}
	for joint, ri := range mbG1Reverse {
		if ri >= 0 {
			pos[joint] = mbApply3(basis, positions[ri])
			rot[joint] = mbMul3(mbMul3(basis, rotations[ri]), mbT3(basis))
			continue
		}
		parent := mbG1ModelParents[joint]
		pos[joint] = mbAdd3(pos[parent], mbApply3(rot[parent], mbSub3(mbVec32(mbG1Neutral[joint*3:]), mbVec32(mbG1Neutral[parent*3:]))))
		rot[joint] = ident
	}
	return pos, rot
}

// MotionBricksG1Decode turns global motion features (frames x 414) into qpos
// frames (x 36) and foot contacts (x 4) (G1PlacedPosePostprocess).
func MotionBricksG1Decode(motion []float32) (qpos, contacts []float32) {
	const J, Dg = 34, 414
	n := len(motion) / Dg
	qpos = make([]float32, n*MotionBricksG1Coords)
	contacts = make([]float32, n*4)
	basis := mbMat32(mbG1Basis[:])
	bt := mbT3(basis)
	ro := 5 + (J-1)*3
	for f := range n {
		g := motion[f*Dg : (f+1)*Dg]
		r := make([][9]float64, J)
		for j := range J {
			r[j] = mbSixToMat(g[ro+j*6 : ro+j*6+6])
		}
		local := make([][9]float64, J)
		for j := range J {
			pr := [9]float64{1, 0, 0, 0, 1, 0, 0, 0, 1}
			if j > 0 {
				pr = r[mbG1ModelParents[j]]
			}
			local[j] = mbMul3(mbMat32(mbG1F2Q[j*9:]), mbMul3(mbT3(pr), r[j]))
		}
		out := qpos[f*MotionBricksG1Coords:]
		rp := mbApply3(bt, mbVec32(g[0:3]))
		out[0], out[1], out[2] = float32(rp[0]), float32(rp[1]), float32(rp[2])
		w, x, y, z := mbMatQuat(mbMul3(mbMul3(bt, local[0]), basis))
		out[3], out[4], out[5], out[6] = float32(x), float32(y), float32(z), float32(w)
		for k, mi := range mbG1Mapping {
			h := local[mi]
			a := [3]float64{math.Atan2(h[7], h[8]), math.Atan2(h[2], h[0]), math.Atan2(h[3], h[4])}
			ax := mbVec32(mbG1ModelAxes[k*3:])
			out[7+k] = float32(a[0]*ax[0] + a[1]*ax[1] + a[2]*ax[2])
		}
		copy(contacts[f*4:], g[Dg-4:])
	}
	return qpos, contacts
}

// mbMatQuat turns a row-major rotation matrix into a w, x, y, z quaternion,
// from the best conditioned of the four forms (matrix_quat).
func mbMatQuat(m [9]float64) (w, x, y, z float64) {
	a := [4]float64{1 + m[0] + m[4] + m[8], 1 + m[0] - m[4] - m[8], 1 - m[0] + m[4] - m[8], 1 - m[0] - m[4] + m[8]}
	best := 0
	for i := range a {
		a[i] = math.Sqrt(math.Max(a[i], 0))
		if a[i] > a[best] {
			best = i
		}
	}
	var row [4]float64
	switch best {
	case 0:
		row = [4]float64{a[0] * a[0], m[7] - m[5], m[2] - m[6], m[3] - m[1]}
	case 1:
		row = [4]float64{m[7] - m[5], a[1] * a[1], m[3] + m[1], m[2] + m[6]}
	case 2:
		row = [4]float64{m[2] - m[6], m[3] + m[1], a[2] * a[2], m[5] + m[7]}
	default:
		row = [4]float64{m[3] - m[1], m[6] + m[2], m[7] + m[5], a[3] * a[3]}
	}
	d := 2 * math.Max(a[best], 0.1)
	return row[0] / d, row[1] / d, row[2] / d, row[3] / d
}
