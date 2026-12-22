package models

import (
	"github.com/sushvibez/light/internal/testfix"
	"math"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// TestMotionBricksMatchesReference runs MotionBricks with tiny random weights
// against MotionBricks' own exporter classes
// (scripts/verify/ref_motionbricks.py): SOMA with all slots, one target pose
// and targets without a body pose (and one where the root path replaces
// the decoded root); G1 qpos in and out with all slots and one
// target. It checks the token count, the root path, the pose tokens, the
// decoder output and the motion of the generated frames. CPU and WebGPU.
func TestMotionBricksMatchesReference(t *testing.T) {
	testfix.Need(t)
	var dir = testfix.Path("testdata/motionbricks-tiny/")
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	// cmp compares the first rows·width values; angle wraps a difference
	// to (-π, π] first, sign compares quaternions (x, y, z, w) up to sign.
	cmp := func(t *testing.T, name string, got []float32, want *tensor.Tensor, rows, width int, angle bool) {
		t.Helper()
		wv := tensor.MustSlice[float32](want)
		if want.NumElements() < rows*width || len(got) < rows*width {
			t.Fatalf("%s: %d values, want %d (reference %d)", name, len(got), rows*width, want.NumElements())
		}
		md := 0.0
		for i := range rows * width {
			if got[i] == wv[i] { // also the -Inf of masked logits
				continue
			}
			d := float64(got[i] - wv[i])
			if angle {
				d = math.Remainder(d, 2*math.Pi)
			}
			md = math.Max(md, math.Abs(d)/(1+math.Abs(float64(wv[i]))))
		}
		t.Logf("%s: max relative diff %.3g", name, md)
		if md > 2e-4 {
			t.Errorf("%s differs by %.3g", name, md)
		}
	}
	mask := func(ref map[string]*tensor.Tensor, name string) (m [mbSlots]bool) {
		for i, v := range tensor.MustSlice[float32](ref[name]) {
			m[i] = v != 0
		}
		return m
	}
	allowed := func(ref map[string]*tensor.Tensor) []bool {
		var a []bool
		for _, v := range tensor.MustSlice[float32](ref["allowed"]) {
			a = append(a, v != 0)
		}
		return a
	}
	common := func(t *testing.T, m *MotionBricks, res *MotionBricksResult, ref map[string]*tensor.Tensor) int {
		t.Helper()
		n := int(tensor.MustSlice[float32](ref["num_tokens"])[0])
		cmp(t, "num_token_logits", res.NumTokenLogits, ref["num_token_logits"], 1, len(res.NumTokenLogits), false)
		if res.NumTokens != n {
			t.Fatalf("%d tokens, want %d", res.NumTokens, n)
		}
		cmp(t, "root path", res.RootValues, ref["pred_global_root_values"], 64, 5, false)
		H := m.vqHeads
		wt := tensor.MustSlice[float32](ref["pose_tokens"])
		for i := range n * H {
			if res.PoseTokens[i] != int(wt[i]) {
				t.Fatalf("pose token %d (position %d, head %d) is %d, want %d", i, i/H, i%H, res.PoseTokens[i], int(wt[i]))
			}
		}
		cmp(t, "decoder", res.Recon, ref["recon"], 4*n, 4+m.bodyDim(), false)
		cmp(t, "core motion", res.Core, ref["core_motion"], 4*n, m.MotionDim(), false)
		return n
	}
	for _, dev := range devs {
		soma, err := LoadMotionBricks(dir+"soma", dev)
		if err != nil {
			t.Fatal(err)
		}
		g1, err := LoadMotionBricks(dir+"g1", dev)
		if err != nil {
			t.Fatal(err)
		}
		if soma.Cfg.Rig != "soma" || soma.J != 30 || g1.Cfg.Rig != "g1" || g1.J != 34 || soma.MinTokens != 6 || soma.MaxTokens != 16 {
			t.Fatalf("rigs %s/%d, %s/%d, tokens %d..%d", soma.Cfg.Rig, soma.J, g1.Cfg.Rig, g1.J, soma.MinTokens, soma.MaxTokens)
		}
		for _, name := range []string{"soma_full", "soma_one_target", "soma_targets_without_body", "soma_height_fix"} {
			t.Run(dev.String()+"/"+name, func(t *testing.T) {
				ref, _, err := safetensors.LoadFiles([]string{dir + "soma/" + name + ".safetensors"}, device.CPU())
				if err != nil {
					t.Fatal(err)
				}
				res, err := soma.PredictSOMA(MotionBricksInputs{
					GlobalRoot:    tensor.MustSlice[float32](ref["global_root_values"]),
					LocalRoot:     tensor.MustSlice[float32](ref["local_root_values"]),
					LocalPoses:    tensor.MustSlice[float32](ref["local_poses"]),
					HasGlobalRoot: mask(ref, "has_global_root_values"), HasLocalRoot: mask(ref, "has_local_root_values"),
					HasPose: mask(ref, "has_local_poses"), Allowed: allowed(ref),
				})
				if err != nil {
					t.Fatal(err)
				}
				n := common(t, soma, res, ref)
				cmp(t, "motion", res.Motion, ref["motion"], 4*n, soma.MotionDim(), false)
			})
		}
		for _, name := range []string{"g1_full", "g1_one_target"} {
			t.Run(dev.String()+"/"+name, func(t *testing.T) {
				ref, _, err := safetensors.LoadFiles([]string{dir + "g1/" + name + ".safetensors"}, device.CPU())
				if err != nil {
					t.Fatal(err)
				}
				q := tensor.MustSlice[float32](ref["qpos"])
				gr, lr, lp := MotionBricksG1Encode(q)
				cmp(t, "encoded global root", gr, ref["enc_global_root"], 8, 5, false)
				cmp(t, "encoded local root", lr, ref["enc_local_root"], 8, 4, false)
				cmp(t, "encoded local poses", lp, ref["enc_local_poses"], 8, g1.PoseDim(), false)
				pred, contacts, res, err := g1.PredictG1(q, mask(ref, "has_global_root_values"), mask(ref, "has_local_root_values"),
					mask(ref, "has_local_poses"), allowed(ref))
				if err != nil {
					t.Fatal(err)
				}
				n := common(t, g1, res, ref)
				want := tensor.MustSlice[float32](ref["pred_qpos"])
				// Root position, rotation up to sign, hinge angles modulo 2π.
				var root, quat, hinge []float32
				var wroot, wquat, whinge []float32
				for f := range 4 * n {
					g, w := pred[f*36:(f+1)*36], want[f*36:(f+1)*36]
					s := float32(1)
					if g[3]*w[3]+g[4]*w[4]+g[5]*w[5]+g[6]*w[6] < 0 {
						s = -1
					}
					root, wroot = append(root, g[:3]...), append(wroot, w[:3]...)
					for i := 3; i < 7; i++ {
						quat, wquat = append(quat, s*g[i]), append(wquat, w[i])
					}
					hinge, whinge = append(hinge, g[7:]...), append(whinge, w[7:]...)
				}
				tw := func(v []float32, dims ...int) *tensor.Tensor {
					x, err := tensor.New(v, dims, device.CPU())
					if err != nil {
						t.Fatal(err)
					}
					return x
				}
				cmp(t, "qpos root", root, tw(wroot, 4*n, 3), 4*n, 3, false)
				cmp(t, "qpos rotation", quat, tw(wquat, 4*n, 4), 4*n, 4, false)
				cmp(t, "qpos hinges", hinge, tw(whinge, 4*n, 29), 4*n, 29, true)
				cmp(t, "foot contacts", contacts, ref["pred_foot_contacts"], 4*n, 4, false)
			})
		}
	}
}
