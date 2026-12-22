package models

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"sort"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// TestMotionBricksRealMatchesReference replays scripts/verify/ref_motionbricks_real.py
// (nvidia/MotionBricks's released SOMA and G1 checkpoints in MotionBricks'
// own exporter graphs, F32 on the CPU) with LoadMotionBricks on the Hub
// snapshot's soma/ and g1/ folders, on the CPU and CUDA when present: the
// token-count logits and count, the root path, the pose tokens, the
// decoder output, the motion before the output step and the output (SOMA
// motion; G1 encoded inputs, qpos with the rotation up to sign and the
// hinges modulo 2 pi, foot contacts), as the tiny test checks them.
//
//	LIGHT_MOTIONBRICKS_REF=<out>/motionbricks go test ./models -run TestMotionBricksRealMatchesReference -v -timeout 30m
//
// Bars: max |diff| / (1 + |ref|) within 1e-3 (the tiny test's 2e-4,
// loosened for the 16-layer, 1024-wide pose transformer), the four foot
// contact columns of the decoder output and the motion within 5e-3 (the
// first real run, G1 with 16 tokens: core motion's worst value was in the
// contacts on every case, 1.75e-4 on the CPU and 1.16e-3 on CUDA, while
// the qpos made from the other columns stayed within 6.6e-5; contacts are
// clamped to 0..1 and read as on / off); the token count
// and every pose token exact unless the reference's top-2 margin there is
// under 1e-3 (a near tie: logged, the rest of the case skipped).
func TestMotionBricksRealMatchesReference(t *testing.T) {
	dir := os.Getenv("LIGHT_MOTIONBRICKS_REF")
	if dir == "" {
		t.Skip("set LIGHT_MOTIONBRICKS_REF to the folder of scripts/verify/ref_motionbricks_real.py")
	}
	var meta struct {
		Rigs map[string]struct {
			Folder string  `json:"folder"`
			LoadS  float64 `json:"load_s"`
		} `json:"rigs"`
		Cases map[string]struct {
			Rig     string  `json:"rig"`
			Seconds float64 `json:"seconds"`
		} `json:"cases"`
	}
	raw, err := os.ReadFile(filepath.Join(dir, "ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &meta); err != nil {
		t.Fatal(err)
	}
	const tol, tie, contactTol = 1e-3, 1e-3, 5e-3
	devs := []device.Device{device.CPU()}
	if device.CUDAAvailable() {
		if d, err := device.CUDA(0); err == nil {
			devs = append(devs, d)
		}
	}
	// cmpC checks rows x width values; the last contacts columns (the foot
	// contacts) against contactTol, the rest against tol. The worst value
	// of each part is logged with its (frame, column).
	cmpC := func(t *testing.T, name string, got []float32, want *tensor.Tensor, rows, width, contacts int, angle bool) {
		t.Helper()
		wv := tensor.MustSlice[float32](want)
		if want.NumElements() < rows*width || len(got) < rows*width {
			t.Fatalf("%s: %d values, want %d (reference %d)", name, len(got), rows*width, want.NumElements())
		}
		var md, mc float64
		var at, atC int
		for i := range rows * width {
			if got[i] == wv[i] {
				continue
			}
			d := float64(got[i] - wv[i])
			if angle {
				d = math.Remainder(d, 2*math.Pi)
			}
			r := math.Abs(d) / (1 + math.Abs(float64(wv[i])))
			switch {
			case i%width >= width-contacts:
				if r > mc {
					mc, atC = r, i
				}
			case r > md:
				md, at = r, i
			}
		}
		t.Logf("%s: max relative diff %.3g (frame %d, column %d)", name, md, at/width, at%width)
		if !(md <= tol) {
			t.Errorf("%s differs by %.3g", name, md)
		}
		if contacts > 0 {
			t.Logf("%s, foot contacts: max relative diff %.3g (frame %d, column %d)", name, mc, atC/width, atC%width)
			if !(mc <= contactTol) {
				t.Errorf("%s, foot contacts differ by %.3g", name, mc)
			}
		}
	}
	cmp := func(t *testing.T, name string, got []float32, want *tensor.Tensor, rows, width int, angle bool) {
		t.Helper()
		cmpC(t, name, got, want, rows, width, 0, angle)
	}
	mask := func(ref map[string]*tensor.Tensor, name string) (m [mbSlots]bool) {
		for i, v := range tensor.MustSlice[float32](ref[name]) {
			m[i] = v != 0
		}
		return m
	}
	allowed := func(ref map[string]*tensor.Tensor) (a []bool) {
		for _, v := range tensor.MustSlice[float32](ref["allowed"]) {
			a = append(a, v != 0)
		}
		return a
	}
	// common checks what both rigs share; false when a near tie ends the case.
	common := func(t *testing.T, m *MotionBricks, res *MotionBricksResult, ref map[string]*tensor.Tensor) (int, bool) {
		t.Helper()
		n := int(tensor.MustSlice[float32](ref["num_tokens"])[0])
		tm := float64(tensor.MustSlice[float32](ref["token_margin"])[0])
		pm := float64(tensor.MustSlice[float32](ref["pose_margin"])[0])
		cmp(t, "num_token_logits", res.NumTokenLogits, ref["num_token_logits"], 1, len(res.NumTokenLogits), false)
		if res.NumTokens != n {
			if tm < tie {
				t.Logf("%d tokens, reference %d: a near tie (margin %.3g)", res.NumTokens, n, tm)
				return n, false
			}
			t.Fatalf("%d tokens, want %d (margin %.3g)", res.NumTokens, n, tm)
		}
		cmp(t, "root path", res.RootValues, ref["pred_global_root_values"], 64, 5, false)
		H := m.vqHeads
		wt := tensor.MustSlice[float32](ref["pose_tokens"])
		for i := range n * H {
			if res.PoseTokens[i] != int(wt[i]) {
				if pm < tie {
					t.Logf("pose token %d differs: a near tie (smallest margin %.3g)", i, pm)
					return n, false
				}
				t.Fatalf("pose token %d (position %d, head %d) is %d, want %d (smallest margin %.3g)", i, i/H, i%H, res.PoseTokens[i], int(wt[i]), pm)
			}
		}
		cmpC(t, "decoder", res.Recon, ref["recon"], 4*n, 4+m.bodyDim(), 4, false)
		cmpC(t, "core motion", res.Core, ref["core_motion"], 4*n, m.MotionDim(), 4, false)
		return n, true
	}
	names := make([]string, 0, len(meta.Cases))
	for name := range meta.Cases {
		names = append(names, name)
	}
	sort.Strings(names)
	for _, dev := range devs {
		loaded := map[string]*MotionBricks{}
		for rig, r := range meta.Rigs {
			t0 := time.Now()
			m, err := LoadMotionBricks(r.Folder, dev)
			if err != nil {
				t.Fatal(err)
			}
			if m.Cfg.Rig != rig {
				t.Fatalf("%s loaded as the %s rig", r.Folder, m.Cfg.Rig)
			}
			t.Logf("%s on %v: loaded in %.1f s (exporter %.1f s)", rig, dev, time.Since(t0).Seconds(), r.LoadS)
			loaded[rig] = m
		}
		for _, name := range names {
			c := meta.Cases[name]
			m := loaded[c.Rig]
			t.Run(dev.String()+"/"+name, func(t *testing.T) {
				ref, _, err := safetensors.LoadFiles([]string{filepath.Join(dir, c.Rig, name+".safetensors")}, device.CPU())
				if err != nil {
					t.Fatal(err)
				}
				t0 := time.Now()
				if c.Rig == "soma" {
					res, err := m.PredictSOMA(MotionBricksInputs{
						GlobalRoot:    tensor.MustSlice[float32](ref["global_root_values"]),
						LocalRoot:     tensor.MustSlice[float32](ref["local_root_values"]),
						LocalPoses:    tensor.MustSlice[float32](ref["local_poses"]),
						HasGlobalRoot: mask(ref, "has_global_root_values"), HasLocalRoot: mask(ref, "has_local_root_values"),
						HasPose: mask(ref, "has_local_poses"), Allowed: allowed(ref),
					})
					if err != nil {
						t.Fatal(err)
					}
					t.Logf("%d tokens in %.2f s (exporter graph %.2f s)", res.NumTokens, time.Since(t0).Seconds(), c.Seconds)
					if n, ok := common(t, m, res, ref); ok {
						cmp(t, "motion", res.Motion, ref["motion"], 4*n, m.MotionDim(), false)
					}
					return
				}
				q := tensor.MustSlice[float32](ref["qpos"])
				gr, lr, lp := MotionBricksG1Encode(q)
				cmp(t, "encoded global root", gr, ref["enc_global_root"], 8, 5, false)
				cmp(t, "encoded local root", lr, ref["enc_local_root"], 8, 4, false)
				cmp(t, "encoded local poses", lp, ref["enc_local_poses"], 8, m.PoseDim(), false)
				pred, contacts, res, err := m.PredictG1(q, mask(ref, "has_global_root_values"), mask(ref, "has_local_root_values"),
					mask(ref, "has_local_poses"), allowed(ref))
				if err != nil {
					t.Fatal(err)
				}
				t.Logf("%d tokens in %.2f s (exporter graph %.2f s)", res.NumTokens, time.Since(t0).Seconds(), c.Seconds)
				n, ok := common(t, m, res, ref)
				if !ok {
					return
				}
				want := tensor.MustSlice[float32](ref["pred_qpos"])
				var root, quat, hinge, wroot, wquat, whinge []float32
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
				cmpC(t, "foot contacts", contacts, ref["pred_foot_contacts"], 4*n, 4, 4, false)
			})
		}
	}
}
