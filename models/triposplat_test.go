package models

import (
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"github.com/sushvibez/light/internal/testfix"
	"math"
	"os"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/splat"
	"github.com/sushvibez/light/tensor"
)

// tripoSplatTinyConfig is scripts/verify/ref_triposplat.py's tiny model.
func tripoSplatTinyConfig() *IdolConfig {
	c := TripoSplatConfig()
	c.ImageSize, c.MaxVoxelLevel = 64, 3
	c.Denoiser.Args = IdolDenoiserArgs{QTokenLength: 24, InChannels: 16, CamChannels: 5, ModelChannels: 128,
		CondChannels: 32, Cond2Channels: 8, NumBlocks: 2, NumRefinerBlocks: 2, NumHeads: 2, MLPRatio: 2}
	c.Decoder.Args = IdolDecoderArgs{ModelChannels: 128, CondChannels: 16, NumBlocks: 2, NumHeads: 2, MLPRatio: 2}
	gs := &c.DecoderGS.Args
	gs.ModelChannels, gs.NumBlocks, gs.NumHeads, gs.MLPRatio = 128, 2, 2, 2
	gs.Representation.NumGaussians = 4
	return c
}

// TestTripoSplatSobol checks pos_pe against torch's scrambled Sobol draw
// at the released length.
func TestTripoSplatSobol(t *testing.T) {
	raw, err := os.ReadFile("testdata/triposplat-tiny.json")
	if err != nil {
		t.Fatal(err)
	}
	var ref struct {
		Sobol struct {
			N      int
			Rows   []int
			Values []float32
			Sum    float64
		}
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	s := TripoSplatSobol(ref.Sobol.N)
	var sum float64
	for _, v := range s {
		sum += float64(v)
	}
	for i, r := range ref.Sobol.Rows {
		for d := range 3 {
			if got, want := s[3*r+d], ref.Sobol.Values[3*i+d]; math.Abs(float64(got-want)) > 1e-7 {
				t.Errorf("row %d dim %d: %v, want %v", r, d, got, want)
			}
		}
	}
	if math.Abs(sum-ref.Sobol.Sum) > 1e-3 {
		t.Errorf("sum %v, want %v", sum, ref.Sobol.Sum)
	}
}

// Tiny TripoSplat (scripts/verify/ref_triposplat.py: upstream's own model.py
// classes, FP16 checkpoints in the released layout, F32 compute) against
// upstream: one flow-model forward (pos_pe from TripoSplatSobol), a 3-step
// guided Euler sample (guidance 3: v = 3·cond − 2·uncond), the octree
// logits and anchors (rand fixed at 0.5), the Gaussian decoder, the
// activated Gaussians and the PLY / .splat encodings.
func TestTripoSplatTinyMatchesUpstream(t *testing.T) {
	testfix.Need(t)
	raw, err := os.ReadFile("testdata/triposplat-tiny.json")
	if err != nil {
		t.Fatal(err)
	}
	var ref map[string]map[string]json.RawMessage
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	f := func(sec, k string) []float32 {
		var v []float32
		if err := json.Unmarshal(ref[sec][k], &v); err != nil {
			t.Fatalf("%s.%s: %v", sec, k, err)
		}
		return v
	}
	num := func(sec, k string) float64 {
		var v float64
		if err := json.Unmarshal(ref[sec][k], &v); err != nil {
			t.Fatalf("%s.%s: %v", sec, k, err)
		}
		return v
	}
	cmpS := func(t *testing.T, name string, got, want []float32, tol float64) {
		t.Helper()
		if len(got) != len(want) {
			t.Fatalf("%s: %d values, want %d", name, len(got), len(want))
		}
		md, mr := 0.0, 0.0
		for i := range got {
			md = math.Max(md, math.Abs(float64(got[i]-want[i])))
			mr = math.Max(mr, math.Abs(float64(want[i])))
		}
		t.Logf("%s: max diff %.3g (max |ref| %.3g)", name, md, mr)
		if md > tol*math.Max(1, mr) {
			t.Errorf("%s differs by %.3g", name, md)
		}
	}
	host := func(t *testing.T, x *tensor.Tensor) []float32 {
		t.Helper()
		c, err := x.To(device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		return tensor.MustSlice[float32](c)
	}
	devs := []device.Device{device.CPU()}
	if gpu, err := device.WebGPU(0); err == nil {
		devs = append(devs, gpu)
	}
	for _, dev := range devs {
		t.Run(fmt.Sprint(dev), func(t *testing.T) {
			m, err := LoadTripoSplat(testfix.Path("testdata/triposplat-tiny/flow.safetensors"), testfix.Path("testdata/triposplat-tiny/decoder.safetensors"),
				tripoSplatTinyConfig(), dev)
			if err != nil {
				t.Fatal(err)
			}
			nt := func(v []float32, dims ...int) *tensor.Tensor {
				x, err := tensor.New(v, dims, dev)
				if err != nil {
					t.Fatal(err)
				}
				return x
			}
			a := m.Cfg.Denoiser.Args
			N, Lc := a.QTokenLength, int(num("flow", "cond_len"))
			f1 := nt(f("flow", "feature1"), 1, Lc, a.CondChannels)
			f2 := nt(f("flow", "feature2"), 1, Lc, a.Cond2Channels)
			vl, vc, err := m.Denoiser.Forward(IdolInputs{Latent: nt(f("flow", "latent"), 1, N, a.InChannels),
				Camera: nt(f("flow", "camera"), 1, 1, a.CamChannels), T: []float32{float32(num("flow", "t"))}, Feature1: f1, Feature2: f2})
			if err != nil {
				t.Fatal(err)
			}
			cmpS(t, "flow latent velocity", host(t, vl), f("flow", "v_latent"), 1e-4)
			cmpS(t, "flow camera velocity", host(t, vc), f("flow", "v_camera"), 1e-4)

			lat, cam, err := IdolSample(m.Denoiser, nt(f("sample", "noise_latent"), 1, N, a.InChannels),
				nt(f("sample", "noise_camera"), 1, 1, a.CamChannels), f1, f2,
				IdolSampleOptions{Steps: int(num("sample", "steps")), CFG: num("sample", "guidance") - 1, Shift: num("sample", "shift")})
			if err != nil {
				t.Fatal(err)
			}
			cmpS(t, "sample latent", host(t, lat), f("sample", "latent"), 2e-4)
			cmpS(t, "sample camera", host(t, cam), f("sample", "camera"), 2e-4)

			oc := f("octree", "cond")
			cond := nt(oc, 1, len(oc)/16, 16)
			cells := f("octree", "cells")
			logits, err := m.Octree.Forward(nt(cells, 1, len(cells)/3, 3), int(num("octree", "res")), cond)
			if err != nil {
				t.Fatal(err)
			}
			cmpS(t, "octree logits", host(t, logits), f("octree", "logits"), 1e-4)
			anchors, err := IdolSampleAnchors(m.Octree, cond, int(num("octree", "num_points")), int(num("octree", "level")),
				func() float32 { return 0.5 })
			if err != nil {
				t.Fatal(err)
			}
			cmpS(t, "octree anchors", anchors, f("octree", "anchors"), 1e-6)

			pts := f("gaussians", "points")
			feats, err := m.Gaussian.Forward(nt(pts, 1, len(pts)/3, 3), cond)
			if err != nil {
				t.Fatal(err)
			}
			cmpS(t, "gaussian decoder", host(t, feats), f("gaussians", "features"), 1e-4)
			gs, err := m.Gaussian.ToGaussians(pts, feats)
			if err != nil {
				t.Fatal(err)
			}
			cmpS(t, "xyz", gs.XYZ, f("gaussians", "xyz"), 1e-4)
			cmpS(t, "features_dc", gs.FeaturesDC, f("gaussians", "features_dc"), 1e-4)
			cmpS(t, "scaling", gs.Scaling, f("gaussians", "scaling"), 1e-4)
			cmpS(t, "rotation", gs.Rotation, f("gaussians", "rotation"), 1e-4)
			cmpS(t, "opacity", gs.Opacity, f("gaussians", "opacity"), 1e-4)

			sg := &splat.Gaussians{XYZ: gs.XYZ, FeaturesDC: gs.FeaturesDC, Scaling: gs.Scaling, Rotation: gs.Rotation, Opacity: gs.Opacity}
			cmpS(t, "PLY rows", splat.TripoSplatPLYRows(sg), f("gaussians", "ply_rows"), 1e-4)
			var b64 string
			if err := json.Unmarshal(ref["gaussians"]["splat"], &b64); err != nil {
				t.Fatal(err)
			}
			want, err := base64.StdEncoding.DecodeString(b64)
			if err != nil {
				t.Fatal(err)
			}
			got := splat.SplatBytes(sg)
			if len(got) != len(want) {
				t.Fatalf(".splat: %d bytes, want %d", len(got), len(want))
			}
			var fd float64
			bd := 0
			for r := 0; r < len(got); r += 32 {
				for k := range 6 {
					a := math.Float32frombits(binary.LittleEndian.Uint32(got[r+4*k:]))
					b := math.Float32frombits(binary.LittleEndian.Uint32(want[r+4*k:]))
					fd = math.Max(fd, math.Abs(float64(a-b)))
				}
				for k := 24; k < 32; k++ {
					bd = max(bd, int(math.Abs(float64(got[r+k])-float64(want[r+k]))))
				}
			}
			t.Logf(".splat: position / scale max diff %.3g, colour / rotation bytes max diff %d", fd, bd)
			if fd > 1e-4 || bd > 1 {
				t.Errorf(".splat differs (floats %.3g, bytes %d)", fd, bd)
			}
		})
	}
}
