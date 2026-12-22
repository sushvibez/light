package models

import (
	"fmt"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// WanLoRA is a Wan DiT adapter: W + Scale · (alpha / rank) · up · down.
// With F32 weights it is merged into them at load. With 16-bit or FP8
// weights it runs as a side path (nn.LoRA, BF16 factors), as diffusers'
// PEFT layers run it: merging into 16-bit weights rounds away every part
// of the update smaller than half a BF16 step of the weight, which for
// Wan2.2-Lightning's rank-64 adapters is most of it. Both ways keep Wan's
// fused CUDA path and work with streamed blocks.
type WanLoRA struct {
	Path  string  // a .safetensors adapter
	Scale float32 // strength (0: 1)
}

// Wan LoRA layouts (read from the files' headers): the Wan repo's names
// under "diffusion_model." (blocks.N.self_attn.q, cross_attn.o, ffn.0 ...)
// with lora_down / lora_up / alpha (lightx2v, Kijai, ComfyUI), or diffusers'
// names under "transformer." with PEFT's lora_A / lora_B. A key that names
// no weight of the model is an error: no part of an adapter is skipped.

// wanLoRAPairs reads one adapter: per diffusers weight name, (down, up,
// alpha / rank).
func wanLoRAPairs(path string) (map[string][3]any, error) {
	hf, _, err := safetensors.LoadFiles([]string{path}, device.CPU())
	if err != nil {
		return nil, err
	}
	out := map[string][3]any{}
	for k, down := range hf {
		var base, upKey, alphaKey string
		switch {
		case strings.HasSuffix(k, ".lora_down.weight"):
			base = strings.TrimSuffix(k, ".lora_down.weight")
			upKey, alphaKey = base+".lora_up.weight", base+".alpha"
		case strings.HasSuffix(k, ".lora_A.weight"):
			base = strings.TrimSuffix(k, ".lora_A.weight")
			upKey, alphaKey = base+".lora_B.weight", base+".alpha"
		case strings.HasSuffix(k, ".lora_up.weight"), strings.HasSuffix(k, ".lora_B.weight"), strings.HasSuffix(k, ".alpha"):
			continue
		default:
			return nil, fmt.Errorf("wan lora %s: %s is not a LoRA tensor (lora_down / lora_up / alpha or lora_A / lora_B)", path, k)
		}
		up, ok := hf[upKey]
		if !ok {
			return nil, fmt.Errorf("wan lora %s: no %s for %s", path, upKey, k)
		}
		if down.Rank() != 2 || up.Rank() != 2 || up.Dim(1) != down.Dim(0) {
			return nil, fmt.Errorf("wan lora %s: %s %v and %v", path, base, down.Shape(), up.Shape())
		}
		r := down.Dim(0)
		scale := float32(1)
		if a, ok := hf[alphaKey]; ok {
			av, err := scalarF32(a)
			if err != nil {
				return nil, fmt.Errorf("wan lora %s: %s: %w", path, alphaKey, err)
			}
			scale = av / float32(r)
		}
		name := strings.TrimPrefix(strings.TrimPrefix(base, "diffusion_model."), "transformer.")
		if strings.Contains(name, ".self_attn.") || strings.Contains(name, ".cross_attn.") || strings.Contains(name, ".ffn.0") || strings.Contains(name, ".ffn.2") ||
			strings.HasPrefix(name, "time_embedding.") || strings.HasPrefix(name, "text_embedding.") || strings.HasPrefix(name, "time_projection.") || strings.HasPrefix(name, "head.head") {
			for _, rn := range wanOriginalRenames {
				name = strings.ReplaceAll(name+".", rn[0], rn[1])
				name = strings.TrimSuffix(name, ".")
			}
		}
		out[name+".weight"] = [3]any{down, up, scale}
	}
	return out, nil
}

// scalarF32 is a 0-d or 1-element tensor's value as float32.
func scalarF32(t *tensor.Tensor) (float32, error) {
	if t.NumElements() != 1 {
		return 0, fmt.Errorf("shape %v, want a scalar", t.Shape())
	}
	c, err := ops.Cast(t, dtype.F32)
	if err != nil {
		return 0, err
	}
	if c, err = c.Contiguous(); err != nil {
		return 0, err
	}
	return tensor.MustSlice[float32](c)[0], nil
}

// mergeWanLoRAs adds the adapters into hf's weights (diffusers names, on
// the host), computing each update on dev in F32 and storing it back at
// the weight's dtype (F32 weights: exact).
func mergeWanLoRAs(hf map[string]*tensor.Tensor, loras []WanLoRA, dev device.Device) error {
	_, err := wanLoRAsFor(hf, loras, dev, true)
	return err
}

// wanSideLoRAs builds the adapters as side paths on dev, per diffusers
// weight name, chained where several adapt one weight.
func wanSideLoRAs(hf map[string]*tensor.Tensor, loras []WanLoRA, dev device.Device) (map[string]*nn.LoRA, error) {
	return wanLoRAsFor(hf, loras, dev, false)
}

func wanLoRAsFor(hf map[string]*tensor.Tensor, loras []WanLoRA, dev device.Device, merge bool) (map[string]*nn.LoRA, error) {
	side := map[string]*nn.LoRA{}
	for _, l := range loras {
		pairs, err := wanLoRAPairs(l.Path)
		if err != nil {
			return nil, err
		}
		s := l.Scale
		if s == 0 {
			s = 1
		}
		for name, p := range pairs {
			w, ok := hf[name]
			if !ok {
				return nil, fmt.Errorf("wan lora %s: the model has no %s", l.Path, name)
			}
			down, up, scale := p[0].(*tensor.Tensor), p[1].(*tensor.Tensor), p[2].(float32)*s
			if up.Dim(0) != w.Dim(0) || down.Dim(1) != w.Dim(1) {
				return nil, fmt.Errorf("wan lora %s: %s is %v, the adapter %d x %d", l.Path, name, w.Shape(), up.Dim(0), down.Dim(1))
			}
			if !merge {
				ad, err := nn.NewLoRA16(down, up, float64(scale), dev)
				if err != nil {
					return nil, fmt.Errorf("wan lora %s: %s: %w", l.Path, name, err)
				}
				if last := side[name]; last != nil {
					for last.Next != nil {
						last = last.Next
					}
					last.Next = ad
				} else {
					side[name] = ad
				}
				continue
			}
			if w.DType() != dtype.F32 && w.DType() != dtype.BF16 && w.DType() != dtype.F16 {
				return nil, fmt.Errorf("wan lora %s: %s is %v (merging into FP8 weights is not supported)", l.Path, name, w.DType())
			}
			nw, err := mergeOne(w, down, up, scale, dev)
			if err != nil {
				return nil, fmt.Errorf("wan lora %s: %s: %w", l.Path, name, err)
			}
			hf[name] = nw
		}
	}
	return side, nil
}

// mergeOne is w + scale · up · down at w's dtype, on the host.
func mergeOne(w, down, up *tensor.Tensor, scale float32, dev device.Device) (*tensor.Tensor, error) {
	f32 := func(x *tensor.Tensor) (*tensor.Tensor, error) {
		x, err := x.To(dev)
		if err != nil {
			return nil, err
		}
		if x.DType() != dtype.F32 {
			return ops.Cast(x, dtype.F32)
		}
		return x, nil
	}
	d, err := f32(down)
	if err != nil {
		return nil, err
	}
	u, err := f32(up)
	if err != nil {
		return nil, err
	}
	delta, err := ops.MatMul(u, d)
	if err != nil {
		return nil, err
	}
	if delta, err = ops.Affine(delta, float64(scale), 0); err != nil {
		return nil, err
	}
	wd, err := f32(w)
	if err != nil {
		return nil, err
	}
	sum, err := ops.Add(wd, delta)
	if err != nil {
		return nil, err
	}
	if w.DType() != dtype.F32 {
		if sum, err = ops.Cast(sum, w.DType()); err != nil {
			return nil, err
		}
	}
	return sum.To(device.CPU())
}
