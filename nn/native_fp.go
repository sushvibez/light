package nn

import (
	"fmt"
	"os"
	"sync/atomic"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// nativeFP: see SetNativeFP.
var nativeFP atomic.Bool

func init() { nativeFP.Store(os.Getenv("LIGHT_NATIVE_FP") == "1") }

// SetNativeFP turns on native FP8 / NVFP4 compute for the whole process
// (LIGHT_NATIVE_FP=1 starts with it on): a Linear whose weight is stored in
// one of them rounds its input to the same format and multiplies on those
// tensor cores (ops.QuantAct) instead of widening the weight to BF16. It is
// faster and less exact. Layers marked KeepWide, inputs of fewer than
// ops.NativeFPMinRows rows and devices without native kernels are not
// affected (ops.NativeFPOK; Metal has FP8 ones, without FP8 speed).
// Set it before a model loads: the loaders size their buffers by it.
func SetNativeFP(on bool) { nativeFP.Store(on) }

// NativeFP reports the setting.
func NativeFP() bool { return nativeFP.Load() }

// NativeFormat reports whether the layer's GEMM for M rows runs on the FP8
// or NVFP4 tensor cores, and which.
func (l *Linear) NativeFormat(M int) (nvfp4, ok bool) {
	if !nativeFP.Load() || l.KeepWide {
		return false, false
	}
	if l.WFP4 != nil {
		N, K := l.WFP4.Dims()
		return true, ops.NativeFPOK(l.WFP4.Codes.Device(), true, M, N, K)
	}
	if l.W == nil || l.W.DType() != dtype.F8E4M3 || !l.F8WeightOnly || l.WBlockScale != nil || !l.W.IsContiguous() {
		return false, false
	}
	return false, ops.NativeFPOK(l.W.Device(), false, M, l.W.Dim(0), l.W.Dim(1))
}

// NativeInto is the layer's product with the rounded input a into out (M,
// N) F32, without bias and adapters.
func (l *Linear) NativeInto(out *tensor.Tensor, a *ops.QuantAct) error {
	if l.WFP4 != nil {
		return a.MatMulNVFP4Into(out, l.WFP4)
	}
	return a.MatMulF8Into(out, l.W, l.WScale)
}

// SetNVFP4 installs a 4-bit NVFP4 weight of shape (outFeatures, inFeatures).
func (l *Linear) SetNVFP4(w *ops.NVFP4Matrix) error {
	if err := w.Validate(); err != nil {
		return err
	}
	if N, K := w.Dims(); N != l.outFeatures || K != l.inFeatures {
		return fmt.Errorf("nn.Linear.SetNVFP4: want (%d, %d), got (%d, %d)", l.outFeatures, l.inFeatures, N, K)
	}
	l.WFP4, l.W = w, nil
	return nil
}

// WeightDevice is where the weight is, whatever its format.
func (l *Linear) WeightDevice() device.Device {
	if l.WFP4 != nil {
		return l.WFP4.Codes.Device()
	}
	return l.W.Device()
}

// WeightIsF32 reports a full-precision weight.
func (l *Linear) WeightIsF32() bool { return l.WFP4 == nil && l.W != nil && l.W.DType() == dtype.F32 }

// matMulFP is flat (M, in) times a weight-only FP8 or NVFP4 weight, at
// flat's dtype: natively when NativeFormat says so; an NVFP4 weight
// otherwise widened in a scratch buffer (BF16 when mixed, on CUDA).
func (l *Linear) matMulFP(flat *tensor.Tensor, native, nvfp4, mixed bool) (*tensor.Tensor, error) {
	x, err := flat.Contiguous()
	if err != nil {
		return nil, err
	}
	out, err := tensor.Empty(dtype.F32, []int{x.Dim(0), l.outFeatures}, x.Device())
	if err != nil {
		return nil, err
	}
	if native {
		err = ops.WithSharedAct(nvfp4, x, func(a *ops.QuantAct) error { return l.NativeInto(out, a) })
	} else {
		in, want := x, x.DType()
		if mixed {
			want = dtype.BF16
		} else if !device.IsCUDA(x.Device()) {
			want = dtype.F32
		}
		if in.DType() != want {
			if in, err = ops.Cast(in, want); err != nil {
				return nil, err
			}
		}
		err = ops.MatMulNVFP4WInto(out, in, l.WFP4)
	}
	if err != nil || flat.DType() == dtype.F32 {
		return out, err
	}
	return ops.Cast(out, flat.DType())
}
