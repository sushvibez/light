package models

import (
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// h3NativeFPBar is TestMiniMaxH3NativeFP's bound on the FP8 model with
// native compute against the 16-bit model (relative L2 of the outputs).
const h3NativeFPBar = 0.08

// MiniMax-H3's fused blocks with 8-bit attention (kernels/cpu/attn8.go, the
// arithmetic of kernels/cuda/src/attn8.cu) against BF16 attention, with F16
// and with E4M3 P·V: held to the bound -native-fp's FP8 run meets against
// the 16-bit model, alone and on top of -fp8 -native-fp (the FP8 weights
// and activations); logged beside what native FP8 compute moves.
func TestMiniMaxH3Attention8(t *testing.T) {
	if !h3WithCPUKernels(t) {
		return
	}
	defer SetMiniMaxH3Attention8(false)
	defer nn.SetNativeFP(false)
	// The refiner blocks (unfused) keep BF16 attention: the fused blocks'
	// calls of it go.
	calls16 := -1
	run := func(m *MiniMaxH3Transformer, attn8 bool, pv ops.Attn8PV) []float32 {
		t.Helper()
		SetMiniMaxH3Attention8(attn8)
		m.attn8PV, m.scratch, m.FFRows = pv, nil, -1
		calls := h3FlashCalls
		out := h3RunWide(t, m)
		n16 := h3FlashCalls - calls
		if !attn8 && calls16 < 0 {
			calls16 = n16
		}
		if ran8 := m.scratch != nil && m.scratch.w8 != nil; ran8 != attn8 || attn8 != (n16 == calls16-len(m.Blocks)) {
			t.Fatalf("attention 8 %v: the 8-bit kernel ran %v, the BF16 one %d times (%d with BF16 attention, %d fused blocks)",
				attn8, ran8, n16, calls16, len(m.Blocks))
		}
		return out
	}
	m := h3LoadWide(t, h3WideDir(t, false), MiniMaxH3TransformerLoadOptions{})
	x, err := tensor.Zeros(dtype.F32, []int{300, m.Cfg.Hidden}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	if !m.fusedOK(x) {
		t.Fatal("the fused path does not run")
	}
	base := run(m, false, ops.Attn8Auto)
	pvs := []ops.Attn8PV{ops.Attn8F16, ops.Attn8FP8}
	for _, pv := range pvs {
		r := h3RelL2(run(m, true, pv), base)
		t.Logf("16-bit weights, 8-bit attention (%v P·V) vs BF16 attention: relative L2 %.3g (at most %g)", pv, r, h3NativeFPBar)
		if r > h3NativeFPBar {
			t.Errorf("%v P·V: relative L2 %.3g from BF16 attention, at most %g", pv, r, h3NativeFPBar)
		}
	}

	f8 := h3LoadWide(t, h3WideDir(t, true), MiniMaxH3TransformerLoadOptions{KeepFP8: true})
	h3Attn8NativeFP(t, f8, base, run)
}

// h3Attn8NativeFP runs the FP8 model f8 widened, native, and native with
// 8-bit attention, against the 16-bit model's base output.
func h3Attn8NativeFP(t *testing.T, f8 *MiniMaxH3Transformer, base []float32, run func(*MiniMaxH3Transformer, bool, ops.Attn8PV) []float32) {
	t.Helper()
	pvs := []ops.Attn8PV{ops.Attn8F16}
	if h3Attn8FP8On(f8) {
		pvs = append(pvs, ops.Attn8FP8)
	}
	nn.SetNativeFP(false)
	wide := run(f8, false, ops.Attn8Auto)
	nn.SetNativeFP(true)
	nat := run(f8, false, ops.Attn8Auto)
	t.Logf("FP8 weights: widened %.3g from the 16-bit model; native %.3g (native vs widened %.3g)",
		h3RelL2(wide, base), h3RelL2(nat, base), h3RelL2(nat, wide))
	for _, pv := range pvs {
		got := run(f8, true, pv)
		r := h3RelL2(got, base)
		t.Logf("FP8 weights, native, 8-bit attention (%v P·V): %.3g from the 16-bit model (at most %g), %.3g from native with BF16 attention",
			pv, r, h3NativeFPBar, h3RelL2(got, nat))
		if r > h3NativeFPBar {
			t.Errorf("-fp8 -native-fp with %v P·V attention: relative L2 %.3g from the 16-bit model, at most %g", pv, r, h3NativeFPBar)
		}
	}
}

// h3Attn8FP8On reports whether m's device multiplies E4M3 P·V: the CPU
// reference does, CUDA from compute capability 8.9.
func h3Attn8FP8On(m *MiniMaxH3Transformer) bool {
	dev := m.ProjIn.W.Device()
	if !device.IsCUDA(dev) {
		return true
	}
	major, minor, err := device.CUDAComputeCapability(dev.Ordinal())
	return err == nil && major*10+minor >= 89
}

// The same on CUDA (kernels/cuda/src/attn8.cu against the BF16 flash
// attention kernels): F16 P·V from compute capability 7.5, E4M3 from 8.9.
func TestMiniMaxH3Attention8CUDA(t *testing.T) {
	dev, err := device.CUDA(0)
	if err != nil {
		t.Skip("no CUDA")
	}
	defer SetMiniMaxH3Attention8(false)
	defer nn.SetNativeFP(false)
	run := func(m *MiniMaxH3Transformer, attn8 bool, pv ops.Attn8PV) []float32 {
		t.Helper()
		SetMiniMaxH3Attention8(attn8)
		m.attn8PV, m.scratch, m.FFRows = pv, nil, -1
		out := h3RunWide(t, m)
		if ran8 := m.scratch != nil && m.scratch.w8 != nil; ran8 != attn8 {
			t.Fatalf("attention 8 %v: the 8-bit kernel ran %v", attn8, ran8)
		}
		return out
	}
	m := h3LoadWideOn(t, h3WideDir(t, false), dev, MiniMaxH3TransformerLoadOptions{})
	x, err := tensor.Zeros(dtype.F32, []int{300, m.Cfg.Hidden}, dev)
	if err != nil {
		t.Fatal(err)
	}
	if !m.fusedOK(x) {
		t.Fatal("the fused path does not run")
	}
	base := run(m, false, ops.Attn8Auto)
	pvs := []ops.Attn8PV{ops.Attn8F16}
	if h3Attn8FP8On(m) {
		pvs = append(pvs, ops.Attn8FP8)
	}
	for _, pv := range pvs {
		r := h3RelL2(run(m, true, pv), base)
		t.Logf("16-bit weights, 8-bit attention (%v P·V) vs BF16 attention: relative L2 %.3g (at most %g)", pv, r, h3NativeFPBar)
		if r > h3NativeFPBar {
			t.Errorf("%v P·V: relative L2 %.3g from BF16 attention, at most %g", pv, r, h3NativeFPBar)
		}
	}
	h3Attn8NativeFP(t, h3LoadWideOn(t, h3WideDir(t, true), dev, MiniMaxH3TransformerLoadOptions{KeepFP8: true}), base, run)
}
