package ops

import (
	"fmt"
	"sync"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/shape"
	"github.com/sushvibez/light/tensor"
)

// GEMMs that run on the FP8 and FP4 tensor cores themselves. A weight-only
// FP8 or NVFP4 matmul widens the weight to BF16 and runs a BF16 GEMM; here
// the activations are rounded to the weight's format too and cuBLASLt
// multiplies the codes: twice (FP8) and up to eight times (NVFP4) the BF16
// rate at peak on Blackwell, at the price of the rounding. Accumulation and
// output are F32. Nothing is read back to the host.

// NVFP4Matrix is one NVFP4 weight: value(n, k) = e2m1(code) · scale(n, k/16)
// · Global. See NVFP4Weight for the layout of the codes.
type NVFP4Matrix struct {
	Codes  *tensor.Tensor // U8 (N, K/2)
	Scales *tensor.Tensor // F8E4M3 (N, K/16)
	Global float32
}

// Dims are the matrix's rows and columns.
func (w *NVFP4Matrix) Dims() (N, K int) { return w.Codes.Dim(0), 2 * w.Codes.Dim(1) }

// Validate checks the two tensors against each other.
func (w *NVFP4Matrix) Validate() error {
	if w == nil || w.Codes == nil || w.Scales == nil || w.Codes.Rank() != 2 || w.Codes.DType() != dtype.U8 || w.Scales.DType() != dtype.F8E4M3 {
		return fmt.Errorf("nvfp4: want U8 codes (N, K/2) and F8E4M3 scales (N, K/16)")
	}
	N, K := w.Dims()
	if K%16 != 0 || !w.Scales.Shape().Equal(shape.New(N, K/16)) || !w.Codes.IsContiguous() || !w.Scales.IsContiguous() ||
		!w.Scales.Device().SameAs(w.Codes.Device()) {
		return fmt.Errorf("nvfp4: codes %v on %v, scales %v on %v", w.Codes.Shape(), w.Codes.Device(), w.Scales.Shape(), w.Scales.Device())
	}
	return nil
}

// To copies the matrix to dev.
func (w *NVFP4Matrix) To(dev device.Device) (*NVFP4Matrix, error) {
	c, err := w.Codes.To(dev)
	if err != nil {
		return nil, err
	}
	s, err := w.Scales.To(dev)
	if err != nil {
		return nil, err
	}
	return &NVFP4Matrix{Codes: c, Scales: s, Global: w.Global}, nil
}

// DequantizeNVFP4Into widens w into out (N, K), F32 or BF16.
func DequantizeNVFP4Into(out *tensor.Tensor, w *NVFP4Matrix) error {
	if err := w.Validate(); err != nil {
		return err
	}
	N, K := w.Dims()
	if !out.Shape().Equal(shape.New(N, K)) || !out.IsContiguous() || !out.Device().SameAs(w.Codes.Device()) {
		return fmt.Errorf("ops.DequantizeNVFP4Into: (%d, %d) into %v on %v", N, K, out.Shape(), out.Device())
	}
	k, err := registry.Lookup(registry.Key{Op: "nvfp4_dequant", Dev: out.Device().Kind(), DType: out.DType()})
	if err != nil {
		return err
	}
	return k(&registry.Context{Inputs: []*tensor.Tensor{w.Codes, w.Scales}, Output: out, Attrs: map[string]any{"global": w.Global}})
}

// MatMulNVFP4WInto is x (M, K) times the weight w (N, K), transposed, into
// out (M, N) F32, the weight widened in the shared scratch buffer: to BF16
// for a BF16 GEMM with F32 accumulation when x is BF16 (CUDA), to F32 when x
// is F32.
func MatMulNVFP4WInto(out, x *tensor.Tensor, w *NVFP4Matrix) error {
	if err := w.Validate(); err != nil {
		return err
	}
	N, K := w.Dims()
	if x.Rank() != 2 || x.Dim(1) != K || (x.DType() != dtype.F32 && x.DType() != dtype.BF16) {
		return fmt.Errorf("ops.MatMulNVFP4WInto: x %v %v, w (%d, %d)", x.DType(), x.Shape(), N, K)
	}
	fp8ScratchMu.Lock()
	defer fp8ScratchMu.Unlock()
	dq, err := weightScratch(x.Device(), x.DType(), N, K)
	if err != nil {
		return err
	}
	if err := DequantizeNVFP4Into(dq, w); err != nil {
		return err
	}
	wT, err := dq.Transpose(0, 1)
	if err != nil {
		return err
	}
	if x.DType() == dtype.BF16 {
		return MatMulMixedF32OutInto(out, x, wT)
	}
	y, err := MatMul(x, wT)
	if err != nil {
		return err
	}
	return CastInto(out, y)
}

// NativeFPMinRows is the fewest rows a native GEMM is used for: below it the
// rounding saves nothing, and layers of a few rows (timestep and modulation
// projections) steer every token.
const NativeFPMinRows = 64

// NativeFPOK reports whether x (M, K) @ w (N, K)ᵀ can run on dev's FP8
// (nvfp4 false) or NVFP4 tensor cores: FP8 on Ada, Hopper and Blackwell
// (compute capability 8.9+), NVFP4 on Blackwell (10.0+), with cuBLASLt's
// alignments. The CPU has reference kernels for both; Metal has FP8 ones
// (no FP8 units there: the codes are widened in the shader and summed in
// F32, the same rounding as on CUDA without its speed).
func NativeFPOK(dev device.Device, nvfp4 bool, M, N, K int) bool {
	align, need := 16, 89
	if nvfp4 {
		align, need = 32, 100
	}
	if M < NativeFPMinRows || N%4 != 0 || K%align != 0 {
		return false
	}
	switch dev.Kind() {
	case device.KindCPU:
		return true
	case device.KindCUDA:
		return cudaCapability(dev.Ordinal()) >= need
	case device.KindMetal:
		return !nvfp4
	}
	return false
}

// cudaCaps caches the GPUs' compute capabilities (major · 10 + minor).
var cudaCaps sync.Map

func cudaCapability(ord int) int {
	if v, ok := cudaCaps.Load(ord); ok {
		return v.(int)
	}
	major, minor, err := device.CUDAComputeCapability(ord)
	if err != nil {
		return 0
	}
	cudaCaps.Store(ord, major*10+minor)
	return major*10 + minor
}

// QuantAct holds activations rounded to FP8 or NVFP4 in buffers it reuses:
// layers that read the same input (q / k / v, a gated MLP's two projections)
// round it once. Reuse is safe because a device's work runs in order.
type QuantAct struct {
	NVFP4  bool
	M, K   int
	codes  *tensor.Tensor // F8E4M3 (n), or U8 (n/2)
	scales *tensor.Tensor // NVFP4: F8E4M3 (n/16)
	scale  *tensor.Tensor // F32 (1): FP8's scale, or NVFP4's global one
}

// NewQuantAct allocates buffers for up to n values on dev.
func NewQuantAct(nvfp4 bool, n int, dev device.Device) (*QuantAct, error) {
	a := &QuantAct{NVFP4: nvfp4}
	var err error
	if a.scale, err = tensor.Zeros(dtype.F32, []int{1}, dev); err != nil {
		return nil, err
	}
	return a, a.grow(n, dev)
}

func (a *QuantAct) grow(n int, dev device.Device) (err error) {
	n = (n + 31) / 32 * 32
	if !a.NVFP4 {
		a.codes, err = tensor.Empty(dtype.F8E4M3, []int{n}, dev)
		return err
	}
	if a.codes, err = tensor.Empty(dtype.U8, []int{n / 2}, dev); err == nil {
		a.scales, err = tensor.Empty(dtype.F8E4M3, []int{n / 16}, dev)
	}
	return err
}

// view is the first (r, c) elements of buf.
func nfView(buf *tensor.Tensor, r, c int) (*tensor.Tensor, error) {
	v, err := buf.Narrow(0, 0, r*c)
	if err != nil {
		return nil, err
	}
	return v.Reshape(r, c)
}

// Set rounds x (M, K), F32 or BF16, contiguous at any offset. FP8 takes one
// scale, max|x| / 448; NVFP4 a scale per 16 values of a row over a global
// one, max|x| / (6 · 448).
func (a *QuantAct) Set(x *tensor.Tensor) error {
	if x.Rank() != 2 || !x.IsContiguous() || (x.DType() != dtype.F32 && x.DType() != dtype.BF16) || x.Dim(1)%16 != 0 || x.NumElements() == 0 {
		return fmt.Errorf("ops.QuantAct: x %v %v, want contiguous F32 or BF16 (M, K) with K a multiple of 16", x.DType(), x.Shape())
	}
	dev := x.Device()
	have := a.codes.NumElements()
	if a.NVFP4 {
		have *= 2
	}
	if have < x.NumElements() {
		if err := a.grow(x.NumElements(), dev); err != nil {
			return err
		}
	}
	a.M, a.K = x.Dim(0), x.Dim(1)
	op, in := "quant_act_f8", []*tensor.Tensor{x, a.scale}
	if a.NVFP4 {
		op, in = "quant_act_nvfp4", append(in, a.scales)
	}
	k, err := registry.Lookup(registry.Key{Op: op, Dev: dev.Kind(), DType: x.DType()})
	if err != nil {
		return err
	}
	return k(&registry.Context{Inputs: in, Output: a.codes})
}

func (a *QuantAct) checkOut(out *tensor.Tensor, N, K int) error {
	if a.K != K || !packed(out, dtype.F32, a.M*N) || out.Rank() != 2 || out.Dim(0) != a.M {
		return fmt.Errorf("ops.QuantAct: activations (%d, %d) x weight (%d, %d) into %v %v", a.M, a.K, N, K, out.DType(), out.Shape())
	}
	return nil
}

// MatMulF8Into is the rounded activations times the FP8 weight w (N, K) ·
// wScale (0 means 1), transposed, into out (M, N) F32.
func (a *QuantAct) MatMulF8Into(out, w *tensor.Tensor, wScale float32) error {
	if a.NVFP4 || w.DType() != dtype.F8E4M3 || w.Rank() != 2 || !w.IsContiguous() {
		return fmt.Errorf("ops.QuantAct.MatMulF8Into: weight %v %v, NVFP4 activations %v", w.DType(), w.Shape(), a.NVFP4)
	}
	if err := a.checkOut(out, w.Dim(0), w.Dim(1)); err != nil {
		return err
	}
	if wScale == 0 {
		wScale = 1
	}
	x, err := nfView(a.codes, a.M, a.K)
	if err != nil {
		return err
	}
	k, err := registry.Lookup(registry.Key{Op: "matmul_f8_act", Dev: w.Device().Kind(), DType: dtype.F32})
	if err != nil {
		return err
	}
	return k(&registry.Context{Inputs: []*tensor.Tensor{x, a.scale, w}, Output: out, Attrs: map[string]any{"w_scale": wScale}})
}

// MatMulNVFP4Into is the rounded activations times w, transposed, into out
// (M, N) F32.
func (a *QuantAct) MatMulNVFP4Into(out *tensor.Tensor, w *NVFP4Matrix) error {
	if err := w.Validate(); err != nil {
		return err
	}
	N, K := w.Dims()
	if !a.NVFP4 {
		return fmt.Errorf("ops.QuantAct.MatMulNVFP4Into: the activations are FP8")
	}
	if err := a.checkOut(out, N, K); err != nil {
		return err
	}
	x, err := nfView(a.codes, a.M, K/2)
	if err != nil {
		return err
	}
	xs, err := nfView(a.scales, a.M, K/16)
	if err != nil {
		return err
	}
	k, err := registry.Lookup(registry.Key{Op: "matmul_nvfp4_act", Dev: w.Codes.Device().Kind(), DType: dtype.F32})
	if err != nil {
		return err
	}
	return k(&registry.Context{Inputs: []*tensor.Tensor{x, a.scale, xs, w.Codes, w.Scales}, Output: out, Attrs: map[string]any{"w_global": w.Global}})
}

// sharedActs are the activation buffers of WithSharedAct, per device and format.
var sharedActs = map[string]*QuantAct{}

// WithSharedAct rounds x in buffers shared by the whole process and hands
// them to f, which queues the GEMMs that read them.
func WithSharedAct(nvfp4 bool, x *tensor.Tensor, f func(*QuantAct) error) error {
	fp8ScratchMu.Lock()
	defer fp8ScratchMu.Unlock()
	key := fmt.Sprint(x.Device(), nvfp4)
	a := sharedActs[key]
	if a == nil {
		var err error
		if a, err = NewQuantAct(nvfp4, x.NumElements(), x.Device()); err != nil {
			return err
		}
		sharedActs[key] = a
	}
	if err := a.Set(x); err != nil {
		return err
	}
	return f(a)
}
