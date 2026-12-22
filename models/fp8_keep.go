package models

import (
	"fmt"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// Weight-only FP8 transformer folders (scripts/verify/make_flux3_fp8_real.py,
// make_zimage_fp8_real.py): 2-D weights F8E4M3, optionally with a per-tensor
// F32 <name>.weight_scale (W ≈ codes · scale; ComfyUI's "scaled fp8" calls
// it scale_weight), everything else as the source checkpoint stored it.

// fp8ScaleKey is the key of weight `name`'s FP8 scale in hf: <base>.weight_scale
// or ComfyUI's <base>.scale_weight ("" when it has none).
func fp8ScaleKey(hf map[string]*tensor.Tensor, name string) string {
	base := strings.TrimSuffix(name, ".weight")
	for _, k := range []string{base + ".weight_scale", base + ".scale_weight"} {
		if _, ok := hf[k]; ok {
			return k
		}
	}
	return ""
}

// fp8ScaleIsPerRow tells a per-tensor FP8 scale (one element: shape (),
// (1) or (1, 1)) from a per-output-row one ((rows, 1) or (rows), as
// lightx2v's "fp8_e4m3fn_scaled" checkpoints store weight_scale: W[i, :] ≈
// codes[i, :] · scale[i]) for a weight of `rows` rows; other shapes are an
// error.
func fp8ScaleIsPerRow(shape []int, rows int) (bool, error) {
	n := 1
	for _, d := range shape {
		n *= d
	}
	switch {
	case n == 1:
		return false, nil
	case n == rows && (len(shape) == 1 || (len(shape) == 2 && shape[1] == 1)):
		return true, nil
	}
	return false, fmt.Errorf("FP8 scale of shape %v for %d rows: only per-tensor or per-row scales are supported", shape, rows)
}

// fp8Scales reads F8E4M3 weight `name`'s scale from hf: per tensor (scalar,
// 0 when there is none) or per output row (row: F32 (rows, 1) on the host).
// keep leaves the scale tensor in hf (streamed loads read it again).
func fp8Scales(hf map[string]*tensor.Tensor, name string, rows int, keep bool) (scalar float32, row *tensor.Tensor, err error) {
	k := fp8ScaleKey(hf, name)
	if k == "" {
		return 0, nil, nil
	}
	s := hf[k]
	perRow, err := fp8ScaleIsPerRow(s.Shape().Dims(), rows)
	if err != nil {
		return 0, nil, fmt.Errorf("%s: %w", k, err)
	}
	s32, err := ops.Cast(s, dtype.F32)
	if err != nil {
		return 0, nil, err
	}
	if s32, err = s32.Contiguous(); err != nil {
		return 0, nil, err
	}
	if !keep {
		delete(hf, k)
	}
	if !perRow {
		return tensor.MustSlice[float32](s32)[0], nil, nil
	}
	row, err = s32.Reshape(rows, 1)
	return 0, row, err
}

// dequantFP8 is an F8E4M3 weight (rows, cols) widened to F32 times its
// scales (fp8Scales), on the host.
func dequantFP8(w *tensor.Tensor, scalar float32, row *tensor.Tensor) (*tensor.Tensor, error) {
	w32, err := ops.Cast(w, dtype.F32)
	if err != nil {
		return nil, err
	}
	if row != nil {
		return ops.Mul(w32, row)
	}
	if scalar != 0 && scalar != 1 {
		return ops.Affine(w32, float64(scalar), 0)
	}
	return w32, nil
}

// fp8Scale is an FP8 weight's scale as fp8Scales reads it: per tensor (s;
// 0 or 1 for none) or per output row (row, F32 (rows, 1) on the host).
type fp8Scale struct {
	s   float32
	row *tensor.Tensor
}

// readFP8Scale is fp8Scales as an fp8Scale, 1 when the weight has none.
func readFP8Scale(hf map[string]*tensor.Tensor, name string, rows int, keep bool) (fp8Scale, error) {
	s, row, err := fp8Scales(hf, name, rows, keep)
	if s == 0 && row == nil {
		s = 1
	}
	return fp8Scale{s, row}, err
}

// set makes the F8E4M3 Linear l weight-only FP8 with this scale
// (setFP8Scale); l's weight must be set.
func (s fp8Scale) set(l *nn.Linear, dev device.Device) error { return setFP8Scale(l, s.s, s.row, dev) }

// setFP8Scale gives the F8E4M3 Linear l its scales (fp8Scales) and makes
// it weight-only FP8: a per-tensor scale as WScale, a per-row one as a
// block scale of one row by the whole width (WBlockScale (rows, 1), block
// (1, cols), on dev), both widened inside the matmul (ops.MatMulF8W).
func setFP8Scale(l *nn.Linear, scalar float32, row *tensor.Tensor, dev device.Device) error {
	l.F8WeightOnly, l.WScale, l.WBlockScale = true, scalar, nil
	if row == nil {
		return nil
	}
	s, err := row.To(dev)
	if err != nil {
		return err
	}
	l.WScale, l.WBlockScale, l.WBlock = 0, s, [2]int{1, l.W.Dim(1)}
	return nil
}

// dequantFP8Scales widens every scaled F8E4M3 weight in hf to F32 times its
// scale (per tensor or per row; on the host, the scale tensors removed), so
// a loader that casts at load reads the dequantized values; unscaled FP8
// weights are left for the cast.
func dequantFP8Scales(hf map[string]*tensor.Tensor) error {
	for name, t := range hf {
		if t.DType() != dtype.F8E4M3 || !strings.HasSuffix(name, ".weight") || t.Rank() != 2 {
			continue
		}
		sc, row, err := fp8Scales(hf, name, t.Dim(0), false)
		if err != nil {
			return err
		}
		if sc == 0 && row == nil {
			continue
		}
		w, err := dequantFP8(t, sc, row)
		if err != nil {
			return err
		}
		hf[name] = w
	}
	return nil
}

// loadLinearKeepFP8 fills a placeholder Linear (nil weight) from hf: an
// F8E4M3 weight stays 8-bit, widened inside the matmul (nn.Linear.F8WeightOnly
// with its per-tensor scale; BF16 GEMMs on CUDA under Mixed16), any other at
// the weight-storage scope's dtype. The bias, if any, is F32.
func loadLinearKeepFP8(l *nn.Linear, hf map[string]*tensor.Tensor, name string, dev device.Device) error {
	src, ok := hf[name+".weight"]
	if !ok {
		return fmt.Errorf("missing tensor %q", name+".weight")
	}
	if src.Rank() != 2 {
		return fmt.Errorf("%s.weight: rank %d, want 2", name, src.Rank())
	}
	wdt, mixed := nn.WeightStorage(src.Dim(1))
	fp8 := src.DType() == dtype.F8E4M3
	if fp8 {
		wdt = dtype.F8E4M3
	}
	w, err := tensor.Zeros(wdt, src.Shape().Dims(), dev)
	if err != nil {
		return err
	}
	if err := l.SetWeight(w); err != nil {
		return fmt.Errorf("%s: %w", name, err)
	}
	if fp8 {
		sc, row, err := fp8Scales(hf, name+".weight", src.Dim(0), false)
		if err != nil {
			return err
		}
		if err := setFP8Scale(l, sc, row, dev); err != nil {
			return err
		}
	}
	l.Mixed16 = mixed && wdt != dtype.F32
	if err := copyExactCast(l.W, hf, name+".weight"); err != nil {
		return err
	}
	if l.B != nil {
		return copyExactCast(l.B, hf, name+".bias")
	}
	return nil
}

// prepareLlamaFP8 readies a Llama-family checkpoint whose linears are
// weight-only FP8 (2-D F8E4M3 weights with an optional per-tensor or
// per-row `weight_scale`, e.g. scripts/verify/make_flux2_encoder_fp8_real.py,
// ideogram-ai/ideogram-4-fp8's Qwen3-VL).
// Under 16-bit weight storage (an F32 model loaded inside
// nn.WithWeightStorage16, as LoadMinistralFromHF keeps FP8) the FP8
// linears stay F8E4M3: it returns their scales by weight name and sets
// cfg.LazyLinear, so no 16-bit weight is ever allocated for them (install
// with installLlamaFP8 after NewLlama). Otherwise (F32 storage, BF16
// models, MoE) the scaled weights are dequantized to F32 in hf, which the
// regular mapping then casts; it returns nil.
func prepareLlamaFP8(cfg *LlamaConfig, hf map[string]*tensor.Tensor, weightDT dtype.DType) (map[string]fp8Scale, error) {
	fp8 := false
	for name, t := range hf {
		if t.DType() == dtype.F8E4M3 && t.Rank() == 2 && strings.HasSuffix(name, ".weight") {
			fp8 = true
			break
		}
	}
	if !fp8 {
		return nil, nil
	}
	keep := weightDT == dtype.F32 && cfg.NumExperts == 0 && !cfg.HeadwiseGate && !cfg.LazyLinear
	if keep {
		dt, _ := nn.WeightStorage(cfg.HiddenSize)
		keep = dt != dtype.F32
	}
	if !keep {
		return nil, dequantFP8Scales(hf)
	}
	scales := map[string]fp8Scale{}
	for name, t := range hf {
		if t.DType() != dtype.F8E4M3 || t.Rank() != 2 || !strings.HasSuffix(name, ".weight") {
			continue
		}
		sc, err := readFP8Scale(hf, name, t.Dim(0), false)
		if err != nil {
			return nil, err
		}
		scales[name] = sc
	}
	cfg.LazyLinear = true
	return scales, nil
}

// installLlamaFP8 installs the decoder linears (names under prefix) of a
// lazily built (placeholder) Llama from hf: the FP8 ones as F8E4M3 weights
// times their scale (F8WeightOnly, removed from hf), any other
// at the 16-bit storage dtype (left in hf for mapHFToLlama, which copies
// it in place).
func installLlamaFP8(m *Llama, hf map[string]*tensor.Tensor, prefix string, scales map[string]fp8Scale, dev device.Device) error {
	for mod, l := range llamaLinears(m, prefix) {
		name := mod + ".weight"
		w, ok := hf[name]
		if !ok {
			continue // e.g. a tied head; mapHFToLlama reports what is missing
		}
		dt, mixed := nn.WeightStorage(l.InFeatures())
		sc, fp8 := scales[name]
		if !fp8 {
			if w.DType() != dt {
				var err error
				if w, err = ops.Cast(w, dt); err != nil {
					return fmt.Errorf("%s: %w", name, err)
				}
				hf[name] = w
			}
		}
		t, err := w.To(dev)
		if err != nil {
			return err
		}
		if err := l.SetWeight(t); err != nil {
			return fmt.Errorf("%s: %w", name, err)
		}
		l.Mixed16 = mixed
		if fp8 {
			if err := sc.set(l, dev); err != nil {
				return fmt.Errorf("%s: %w", name, err)
			}
			l.KeepWide = true // an encoder: never rounds its activations
			delete(hf, name)
		}
	}
	return nil
}

// nvfp4MatrixOf is mod's NVFP4 weight in hf (nvfp4Module), leaving hf as it
// is: streamed blocks read it every step.
func nvfp4MatrixOf(hf map[string]*tensor.Tensor, mod string) (*ops.NVFP4Matrix, error) {
	g, err := scalarF32(hf[mod+".weight_scale_2"])
	if err != nil {
		return nil, fmt.Errorf("%s.weight_scale_2: %w", mod, err)
	}
	w := &ops.NVFP4Matrix{Codes: hf[mod+".weight"], Scales: hf[mod+".weight_scale"], Global: g}
	if err := w.Validate(); err != nil {
		return nil, fmt.Errorf("%s: %w", mod, err)
	}
	return w, nil
}
