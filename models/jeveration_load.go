package models

import (
	"fmt"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/pth"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// LoadJeverationWeights opens a released torch.save checkpoint and loads
// the tensors under key ("ema" for jeveration.pt, "ema_plain" for
// decoder512.pt; a bare decoder state dict is also accepted). Callers that
// need several parts of jeveration.pt should open it once with pth.Open(path,
// "") and use JeverationWeightsFrom / LoadJeverationAdapters instead.
func LoadJeverationWeights(path, key string, dev device.Device, storage16 bool) (JeverationWeights, error) {
	var f *pth.File
	var err error
	if key == "ema_plain" {
		f, err = OpenJeverationDecoder(path)
	} else {
		f, err = pth.Open(path, key)
	}
	if err != nil {
		return nil, err
	}
	defer f.Close()
	return JeverationWeightsFrom(f, "", dev, storage16)
}

// OpenJeverationDecoder opens decoder512.pt at its ema_plain state dict;
// upstream also accepts a bare decoder state dict.
func OpenJeverationDecoder(path string) (*pth.File, error) {
	f, err := pth.Open(path, "ema_plain")
	if err != nil {
		bare, e := pth.Open(path, "")
		if e == nil {
			if _, ok := bare.Infos()["decoder_embed.weight"]; ok {
				return bare, nil
			}
			bare.Close()
		}
	}
	return f, err
}

// jevSkip reports whether a checkpoint tensor (prefix stripped) is unused
// by text-to-image: the frozen backbone's own weights and LoRA factors
// (lm.*), the vision tower and the dense heads.
func jevSkip(n string) bool {
	return strings.HasPrefix(n, "lm.") || strings.HasPrefix(n, "visual.") || strings.HasPrefix(n, "dense_")
}

// jevName maps a checkpoint name to its JeverationWeights key.
func jevName(n string) string {
	n = strings.ReplaceAll(n, ".in_proj_weight", ".in_proj.weight")
	return strings.ReplaceAll(n, ".in_proj_bias", ".in_proj.bias")
}

// JeverationStorageDType is the dtype a Jeveration weight named n of the
// given rank is stored at: F16 for matrices named *weight under 16-bit
// storage, F32 otherwise.
func JeverationStorageDType(n string, rank int, storage16 bool) dtype.DType {
	if storage16 && rank == 2 && strings.HasSuffix(n, "weight") {
		return dtype.F16
	}
	return dtype.F32
}

// JeverationWeightsFrom loads every tensor named prefix+X from an opened
// checkpoint as X, one storage at a time (see jevSkip for what is left out).
func JeverationWeightsFrom(f *pth.File, prefix string, dev device.Device, storage16 bool) (JeverationWeights, error) {
	w := JeverationWeights{}
	for _, full := range f.Names() {
		n, ok := strings.CutPrefix(full, prefix)
		if !ok || jevSkip(n) {
			continue
		}
		t, err := f.Get(full, device.CPU())
		if err != nil {
			return nil, err
		}
		t, err = jevWeight(t, n, dev, storage16)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", n, err)
		}
		w[jevName(n)] = t
	}
	return w, nil
}

func jevWeight(t *tensor.Tensor, n string, dev device.Device, storage16 bool) (*tensor.Tensor, error) {
	dt := JeverationStorageDType(n, t.Rank(), storage16)
	var err error
	if t.DType() != dt {
		t, err = ops.Cast(t, dt)
		if err != nil {
			return nil, err
		}
	}
	return t.To(dev)
}

// LoadJeverationAdapters installs the released rank-256, alpha=rank LoRAs
// from an opened checkpoint; prefix is "ema." for jeveration.pt opened at
// its top level.
func LoadJeverationAdapters(m *Qwen35, f *pth.File, prefix string, dev device.Device) error {
	for name, l := range m.JeverationLinears() {
		a, err := f.Get(prefix+name+".lora_A", device.CPU())
		if err != nil {
			return err
		}
		b, err := f.Get(prefix+name+".lora_B", device.CPU())
		if err != nil {
			return err
		}
		a, err = ops.Cast(a, dtype.F32)
		if err != nil {
			return err
		}
		b, err = ops.Cast(b, dtype.F32)
		if err != nil {
			return err
		}
		ad, err := nn.NewLoRA(a, b, 1, dev)
		if err != nil {
			return err
		}
		if err = l.AddLoRA(ad); err != nil {
			return err
		}
	}
	return nil
}

// Converted checkpoints (JeverationEntries) hold the weights under their
// JeverationWeights names at their storage dtypes, and each adapter as the
// F32 factors nn.LoRA multiplies by: lora.<module>.AT = Aᵀ (in, r) and
// lora.<module>.BT = Bᵀ (r, out), contiguous, so loading maps them in
// place.
const jevLoRAPrefix = "lora."

// JeverationEntries lists an opened checkpoint's tensors under prefix as
// safetensors entries in the converted layout: weights as
// JeverationWeightsFrom stores them, and with adapters, every lm.*.lora_A /
// lora_B pair as the transposed F32 factors. Each entry reads its tensor
// from f when written, so f must stay open until then.
func JeverationEntries(f *pth.File, prefix string, storage16, adapters bool) ([]safetensors.Entry, error) {
	var out []safetensors.Entry
	infos := f.Infos()
	for _, full := range f.Names() {
		n, ok := strings.CutPrefix(full, prefix)
		if !ok {
			continue
		}
		info := infos[full]
		if mod, isA := strings.CutSuffix(n, ".lora_A"); isA && adapters && strings.HasPrefix(n, "lm.") {
			bName := prefix + mod + ".lora_B"
			bInfo, ok := infos[bName]
			if !ok || len(info.Shape) != 2 || len(bInfo.Shape) != 2 || info.Shape[0] != bInfo.Shape[1] {
				return nil, fmt.Errorf("jeveration: adapter %s: A %v, B %v", mod, info.Shape, bInfo.Shape)
			}
			out = append(out,
				JeverationEntry(f, full, jevLoRAPrefix+mod+".AT", dtype.F32, true),
				JeverationEntry(f, bName, jevLoRAPrefix+mod+".BT", dtype.F32, true))
			continue
		}
		if jevSkip(n) {
			continue
		}
		out = append(out, JeverationEntry(f, full, jevName(n), JeverationStorageDType(n, len(info.Shape), storage16), false))
	}
	return out, nil
}

// JeverationEntry is one tensor of f written as name at dt, transposed
// (rank 2) when transpose is set.
func JeverationEntry(f *pth.File, src, name string, dt dtype.DType, transpose bool) safetensors.Entry {
	shape := append([]int(nil), f.Infos()[src].Shape...)
	if transpose && len(shape) == 2 {
		shape[0], shape[1] = shape[1], shape[0]
	}
	return safetensors.Entry{Name: name, DType: dt, Shape: shape, Data: func() (*tensor.Tensor, error) {
		t, err := f.Get(src, device.CPU())
		if err != nil {
			return nil, err
		}
		if t.DType() != dt {
			if t, err = ops.Cast(t, dt); err != nil {
				return nil, err
			}
		}
		if transpose {
			if t, err = t.Transpose(0, 1); err != nil {
				return nil, err
			}
			if t, err = t.Contiguous(); err != nil {
				return nil, err
			}
		}
		return t, nil
	}}
}

// JeverationConverted splits tensors loaded from a converted checkpoint
// (mapped by safetensors.LoadFiles) into the model's weights, moved to dev,
// and, when m is non-nil, installs its adapters on m's released LoRA
// targets. Nothing is cast or copied on the CPU.
func JeverationConverted(tensors map[string]*tensor.Tensor, m *Qwen35, dev device.Device) (JeverationWeights, error) {
	w := JeverationWeights{}
	if m != nil {
		for name, l := range m.JeverationLinears() {
			at, bt := tensors[jevLoRAPrefix+name+".AT"], tensors[jevLoRAPrefix+name+".BT"]
			if at == nil || bt == nil {
				return nil, fmt.Errorf("jeveration: converted checkpoint has no adapter for %s", name)
			}
			if at.DType() != dtype.F32 || bt.DType() != dtype.F32 || at.Rank() != 2 || bt.Rank() != 2 || at.Dim(1) != bt.Dim(0) || at.Dim(0) != l.InFeatures() || bt.Dim(1) != l.OutFeatures() {
				return nil, fmt.Errorf("jeveration: adapter %s: Aᵀ %v %v, Bᵀ %v %v for a (%d → %d) layer", name, at.DType(), at.Shape(), bt.DType(), bt.Shape(), l.InFeatures(), l.OutFeatures())
			}
			var err error
			if at, err = at.To(dev); err != nil {
				return nil, err
			}
			if bt, err = bt.To(dev); err != nil {
				return nil, err
			}
			if err = l.AddLoRA(&nn.LoRA{AT: at, BT: bt, Scale: 1}); err != nil {
				return nil, err
			}
		}
	}
	for n, t := range tensors {
		if strings.HasPrefix(n, jevLoRAPrefix) {
			continue
		}
		var err error
		if w[n], err = t.To(dev); err != nil {
			return nil, err
		}
	}
	return w, nil
}
