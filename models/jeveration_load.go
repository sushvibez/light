package models

import (
	"fmt"
	"strings"

	"light/device"
	"light/dtype"
	"light/nn"
	"light/ops"
	"light/pth"
	"light/tensor"
)

// LoadJeverationWeights opens a released torch.save checkpoint and loads
// the tensors under key ("ema" for jeveration.pt, "ema_plain" for
// decoder512.pt; a bare decoder state dict is also accepted). Callers that
// need several parts of jeveration.pt should open it once with pth.Open(path,
// "") and use JeverationWeightsFrom / LoadJeverationAdapters instead.
func LoadJeverationWeights(path, key string, dev device.Device, storage16 bool) (JeverationWeights, error) {
	f, err := pth.Open(path, key)
	if err != nil && key == "ema_plain" {
		// Upstream accepts either {ema_plain: state_dict} or a bare decoder.
		bare, e := pth.Open(path, "")
		if e == nil {
			if _, ok := bare.Infos()["decoder_embed.weight"]; ok {
				f, err = bare, nil
			} else {
				bare.Close()
			}
		}
	}
	if err != nil {
		return nil, err
	}
	defer f.Close()
	return JeverationWeightsFrom(f, "", dev, storage16)
}

// JeverationWeightsFrom loads every tensor named prefix+X from an opened
// checkpoint as X, one storage at a time. The frozen backbone's own
// weights and LoRA factors (lm.*), the vision tower and the dense heads are
// skipped: text-to-image does not use them from here.
func JeverationWeightsFrom(f *pth.File, prefix string, dev device.Device, storage16 bool) (JeverationWeights, error) {
	w := JeverationWeights{}
	for _, full := range f.Names() {
		n, ok := strings.CutPrefix(full, prefix)
		if !ok || strings.HasPrefix(n, "lm.") || strings.HasPrefix(n, "visual.") || strings.HasPrefix(n, "dense_") {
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
		n = strings.ReplaceAll(n, ".in_proj_weight", ".in_proj.weight")
		n = strings.ReplaceAll(n, ".in_proj_bias", ".in_proj.bias")
		w[n] = t
	}
	return w, nil
}

func jevWeight(t *tensor.Tensor, n string, dev device.Device, storage16 bool) (*tensor.Tensor, error) {
	dt := dtype.F32
	if storage16 && t.Rank() == 2 && strings.HasSuffix(n, "weight") {
		dt = dtype.F16
	}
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
