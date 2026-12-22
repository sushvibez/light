package models

import (
	"fmt"
	"github.com/sushvibez/light/internal/testfix"
	"math"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// trellis2Tiny is the tiny TRELLIS.2 written by scripts/verify/ref_trellis2.py
// (TRELLIS.2's own classes, CPU, F32 from BF16 / F16-rounded weights).
var trellis2Tiny = testfix.Path("../diffusion/testdata/trellis2-tiny")

func trellis2Ref(t *testing.T) map[string]*tensor.Tensor {
	t.Helper()
	ref, _, err := safetensors.LoadFiles([]string{trellis2Tiny + "/ref.safetensors"}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	return ref
}

func trellis2Devices() []device.Device {
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	return devs
}

// trellis2Close compares got with want at 1e-4 of max(1, max |want|).
func trellis2Close(t *testing.T, name string, got []float32, want []float32) {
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
	if md > 1e-4*math.Max(1, mr) || math.IsNaN(md) {
		t.Errorf("%s differs by %.3g", name, md)
	}
}

func trellis2Values(t *testing.T, x *tensor.Tensor) []float32 {
	t.Helper()
	h, err := x.To(device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	if h, err = h.Contiguous(); err != nil {
		t.Fatal(err)
	}
	return append([]float32(nil), tensor.MustSlice[float32](h)...)
}

func trellis2Upload(t *testing.T, ref map[string]*tensor.Tensor, name string, dev device.Device) *tensor.Tensor {
	t.Helper()
	x, ok := ref[name]
	if !ok {
		t.Fatalf("reference has no %s", name)
	}
	d, err := x.To(dev)
	if err != nil {
		t.Fatal(err)
	}
	return d
}

func trellis2SameCoords(t *testing.T, name string, got [][3]int32, want [][4]int32) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: %d voxels, want %d", name, len(got), len(want))
	}
	for i := range got {
		if got[i] != [3]int32{want[i][1], want[i][2], want[i][3]} {
			t.Fatalf("%s: voxel %d is %v, want %v", name, i, got[i], want[i])
		}
	}
}

// One forward of each tiny flow model against TRELLIS.2's: the dense
// sparse-structure DiT (3-D RoPE over the 4³ grid, shared modulation, qk
// RMS norms), the sparse shape DiT on the sparse structure's voxels and
// the texture DiT with its concat_cond channels.
func TestTrellis2FlowsMatchReference(t *testing.T) {
	testfix.Need(t)
	ref := trellis2Ref(t)
	for _, dev := range trellis2Devices() {
		t.Run(fmt.Sprint(dev), func(t *testing.T) {
			ss, err := LoadTrellis2Flow(trellis2Tiny+"/ckpts/ss_flow", dev)
			if err != nil {
				t.Fatal(err)
			}
			if ss.Sparse || ss.Args.PEMode != "rope" || !ss.Args.ShareMod {
				t.Fatalf("ss flow args %+v", ss.Args)
			}
			out, err := ss.Forward(trellis2Upload(t, ref, "ssflow.x", dev), []float32{600}, trellis2Upload(t, ref, "dino.tokens_lr", dev))
			if err != nil {
				t.Fatal(err)
			}
			trellis2Close(t, "ss flow", trellis2Values(t, out), trellisF32(t, ref["ssflow.out"]))

			lr, err := LoadTrellis2Flow(trellis2Tiny+"/ckpts/shape_flow_lr", dev)
			if err != nil {
				t.Fatal(err)
			}
			g, err := NewTrellisGrid(trellisCoords4(t, ref["ss.coords"]), dev)
			if err != nil {
				t.Fatal(err)
			}
			out, err = lr.ForwardSparse(g, trellis2Upload(t, ref, "slatflow.x", dev), []float32{637.5}, trellis2Upload(t, ref, "dino.tokens_lr", dev), nil)
			if err != nil {
				t.Fatal(err)
			}
			trellis2Close(t, "shape slat flow", trellis2Values(t, out), trellisF32(t, ref["slatflow.out"]))

			tex, err := LoadTrellis2Flow(trellis2Tiny+"/ckpts/tex_flow", dev)
			if err != nil {
				t.Fatal(err)
			}
			hg, err := NewTrellisGrid(trellisCoords4(t, ref["cas.coords_hr"]), dev)
			if err != nil {
				t.Fatal(err)
			}
			out, err = tex.ForwardSparse(hg, trellis2Upload(t, ref, "texflow.x", dev), []float32{250}, trellis2Upload(t, ref, "dino.tokens_hr", dev),
				trellis2Upload(t, ref, "texflow.cond", dev))
			if err != nil {
				t.Fatal(err)
			}
			trellis2Close(t, "tex slat flow", trellis2Values(t, out), trellisF32(t, ref["texflow.out"]))
		})
	}
}

// The tiny shape and texture decoders on the reference's latents: the
// cascade's upsample(·, 4) voxels, the shape decoder's 7 channels on its
// final grid and the subdivisions it chose, flexible_dual_grid_to_mesh's
// mesh, the texture decoder following those subdivisions, and
// query_vertex_attrs on the mesh.
func TestTrellis2DecodersMatchReference(t *testing.T) {
	testfix.Need(t)
	ref := trellis2Ref(t)
	res := int(tensor.MustSlice[int32](ref["meta.res"])[0])
	for _, dev := range trellis2Devices() {
		t.Run(fmt.Sprint(dev), func(t *testing.T) {
			sd, err := LoadTrellis2Decoder(trellis2Tiny+"/ckpts/shape_dec", dev)
			if err != nil {
				t.Fatal(err)
			}
			td, err := LoadTrellis2Decoder(trellis2Tiny+"/ckpts/tex_dec", dev)
			if err != nil {
				t.Fatal(err)
			}
			if !sd.PredSubdiv() || td.PredSubdiv() || sd.Name != "FlexiDualGridVaeDecoder" {
				t.Fatalf("decoders: shape %s pred %v, tex pred %v", sd.Name, sd.PredSubdiv(), td.PredSubdiv())
			}
			lg, err := NewTrellisGrid(trellisCoords4(t, ref["ss.coords"]), dev)
			if err != nil {
				t.Fatal(err)
			}
			up, err := sd.Upsample(lg, trellis2Upload(t, ref, "cas.slat_lr", dev), 4)
			if err != nil {
				t.Fatal(err)
			}
			trellis2SameCoords(t, "upsampled", up.Coords, trellisCoords4(t, ref["cas.up_coords"]))

			g, err := NewTrellisGrid(trellisCoords4(t, ref["cas.coords_hr"]), dev)
			if err != nil {
				t.Fatal(err)
			}
			feats, fg, subs, err := sd.Forward(g, trellis2Upload(t, ref, "cas.slat", dev), nil)
			if err != nil {
				t.Fatal(err)
			}
			trellis2SameCoords(t, "shape decoder", fg.Coords, trellisCoords4(t, ref["sdec.coords"]))
			for i, s := range subs {
				want := tensor.MustSlice[uint8](ref[fmt.Sprintf("sdec.sub%d", i)])
				for v := range s {
					for k := range 8 {
						if (s[v]>>k&1 == 1) != (want[v*8+k] != 0) {
							t.Fatalf("subdivision %d: voxel %d child %d differs", i, v, k)
						}
					}
				}
			}
			trellis2Close(t, "shape decoder", trellis2Values(t, feats), trellisF32(t, ref["sdec.feats"]))
			m, err := Trellis2DualGridMesh(fg, feats, res, sd.Args.VoxelMargin)
			if err != nil {
				t.Fatal(err)
			}
			trellis2Close(t, "mesh vertices", m.Vertices, trellisF32(t, ref["mesh.vertices"]))
			wf := tensor.MustSlice[int32](ref["mesh.faces"])
			if len(wf) != len(m.Faces) {
				t.Fatalf("mesh: %d faces, want %d", len(m.Faces)/3, len(wf)/3)
			}
			for i := range wf {
				if wf[i] != m.Faces[i] {
					t.Fatalf("mesh face index %d is %d, want %d", i, m.Faces[i], wf[i])
				}
			}
			t.Logf("mesh: %d vertices, %d faces at %d³", m.NumVertices(), m.NumFaces(), res)

			tf, tg, _, err := td.Forward(g, trellis2Upload(t, ref, "tex.slat", dev), subs)
			if err != nil {
				t.Fatal(err)
			}
			trellis2SameCoords(t, "texture decoder", tg.Coords, trellisCoords4(t, ref["tdec.coords"]))
			trellis2Close(t, "texture decoder", trellis2Values(t, tf), trellisF32(t, ref["tdec.feats"]))
		})
	}
	// query_vertex_attrs on the reference mesh and voxels (host code).
	tc := trellisCoords4(t, ref["tdec.coords"])
	c3 := make([][3]int32, len(tc))
	for i, c := range tc {
		c3[i] = [3]int32{c[1], c[2], c[3]}
	}
	got := Trellis2SampleVoxels(c3, trellisF32(t, ref["tex.attrs"]), 6, res, trellisF32(t, ref["mesh.vertices"]))
	trellis2Close(t, "vertex attributes", got, trellisF32(t, ref["mesh.attrs"]))
}

// The sampler's guidance arithmetic on a closed-form velocity (no model):
// v(x, t, c) = x·c, so cond 1 / neg 0 give v = x and v = 0; with strength w,
// interval and rescale as TRELLIS.2's pipeline.json.
func TestTrellis2SampleGuidance(t *testing.T) {
	x0 := []float32{0.5, -1, 2, 0.25}
	noise, _ := tensor.New(x0, []int{1, 4}, device.CPU())
	one, _ := tensor.New([]float32{1}, []int{1, 1}, device.CPU())
	v := func(x *tensor.Tensor, ts []float32, c *tensor.Tensor) (*tensor.Tensor, error) {
		cv := tensor.MustSlice[float32](c)[0]
		xv := tensor.MustSlice[float32](x)
		out := make([]float32, len(xv))
		for i := range xv {
			out[i] = xv[i] * cv
		}
		return tensor.New(out, x.Shape().Dims(), x.Device())
	}
	o := Trellis2SampleOptions{Steps: 3, Guidance: 7.5, Rescale: 0.7, Interval: [2]float64{0.6, 1}, RescaleT: 5, SigmaMin: 1e-5}
	got, err := Trellis2Sample(v, 1, noise, one, nil, o)
	if err != nil {
		t.Fatal(err)
	}
	// Reference arithmetic in F64.
	grid := []float64{1, 2.0 / 3, 1.0 / 3, 0}
	for i := range grid {
		grid[i] = 5 * grid[i] / (1 + 4*grid[i])
	}
	want := make([]float64, 4)
	for i, f := range x0 {
		want[i] = float64(f)
	}
	for s := range 3 {
		tt, tp := grid[s], grid[s+1]
		pred := append([]float64(nil), want...) // v(cond) = x
		if 0.6 <= tt && tt <= 1 {
			x := append([]float64(nil), want...)
			a, b := 1-1e-5, 1e-5+(1-1e-5)*tt
			x0p, x0c := make([]float64, 4), make([]float64, 4)
			for i := range x {
				pred[i] = 7.5 * x[i] // w·x + (1 − w)·0
				x0p[i] = a*x[i] - b*x[i]
				x0c[i] = a*x[i] - b*pred[i]
			}
			r := trellis2Std(x0p) / trellis2Std(x0c)
			for i := range x {
				x0 := 0.7*x0c[i]*r + 0.3*x0c[i]
				pred[i] = (a*x[i] - x0) / b
			}
		}
		for i := range want {
			want[i] -= (tt - tp) * pred[i]
		}
	}
	gv := tensor.MustSlice[float32](got)
	for i := range want {
		if math.Abs(float64(gv[i])-want[i]) > 1e-5*math.Max(1, math.Abs(want[i])) {
			t.Errorf("value %d: %g, want %g", i, gv[i], want[i])
		}
	}
}
