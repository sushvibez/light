package models

import (
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// The tiny SparseDiT of scripts/verify/ref_direct3d.py (Direct3D-V3's own
// classes, CPU, F32).
const direct3dTiny = "testdata/direct3d-tiny"

func direct3dRef(t *testing.T) (map[string]*tensor.Tensor, *Direct3DDiT, *Direct3DConfig, [][3]int32) {
	t.Helper()
	ref, _, err := safetensors.LoadFiles([]string{direct3dTiny + "/ref.safetensors"}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	m, cfg, err := LoadDirect3DDiT(direct3dTiny, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	c := tensor.MustSlice[int32](ref["coords"])
	coords := make([][3]int32, len(c)/4)
	for i := range coords {
		coords[i] = [3]int32{c[4*i+1], c[4*i+2], c[4*i+3]}
	}
	return ref, m, cfg, coords
}

func TestDirect3DForwardMatchesReference(t *testing.T) {
	ref, m, _, coords := direct3dRef(t)
	m.Chunk, m.DecChunk = 16, 8 // exercise the row chunks
	g, err := m.NewGrid(coords)
	if err != nil {
		t.Fatal(err)
	}
	ctx, err := m.Context(ref["cond"])
	if err != nil {
		t.Fatal(err)
	}
	out, err := m.Forward(g, ref["x"], tensor.MustSlice[float32](ref["t"])[0], ctx)
	if err != nil {
		t.Fatal(err)
	}
	trellis2Close(t, "out", trellis2Values(t, out), tensor.MustSlice[float32](ref["out"]))
}

func TestDirect3DSampleMatchesReference(t *testing.T) {
	ref, m, cfg, coords := direct3dRef(t)
	g, err := m.NewGrid(coords)
	if err != nil {
		t.Fatal(err)
	}
	cond, err := m.Context(ref["cond"])
	if err != nil {
		t.Fatal(err)
	}
	zero, err := tensor.Zeros(dtype.F32, ref["cond"].Shape().Dims(), device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	uncond, err := m.Context(zero)
	if err != nil {
		t.Fatal(err)
	}
	noise := tensor.MustSlice[float32](ref["noise"])
	per := len(coords) * 8
	got, err := Direct3DSample(m, g, cond, uncond, func(i int) ([]float32, error) {
		return noise[i*per : (i+1)*per], nil
	}, cfg.SamplingOptions(), nil)
	if err != nil {
		t.Fatal(err)
	}
	trellis2Close(t, "sample", trellis2Values(t, got), tensor.MustSlice[float32](ref["sample"]))
}
