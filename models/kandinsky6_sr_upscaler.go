package models

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// Kandinsky 6.0 VSR's latent upscaler bank (diffusers'
// Kandinsky6SRLatentUpscalerBank): per scale a conv net on K-VAE latents
// (scaled by scaling_factor) that returns latents 2x or 4x larger in space.
// Residual blocks of norm -> SiLU -> 3x3x3 conv twice, the norms channel RMS
// modulated by the input latents (nearest-resized); 3-D convs pad time by
// replicating the edge frames and space with zeros; upsamplers are nearest
// 2x plus a per-frame conv residual and a pointwise conv. The x4 model is
// input conv -> 5 blocks -> up -> 3 blocks -> up -> 3 blocks -> head; the x2
// model, as diffusers runs it, its own input conv -> the x2 tail (2 adapter
// blocks, a finisher, 3 blocks, up, 3 blocks, head). Only the weights of the
// loaded scale's path are read.

// k6uConv is a Conv3d; with rep it is Kandinsky6SRLatentUpscalerConv3d
// (kT/2 copies of the edge frames on each side in time, zeros in space).
type k6uConv struct {
	c   *wanConv
	rep int
}

func (c *k6uConv) forward(x *tensor.Tensor) (*tensor.Tensor, error) {
	if c.rep == 0 {
		return c.c.conv(x)
	}
	T := x.Dim(2)
	first, err := narrowContig(x, 2, 0, 1)
	if err != nil {
		return nil, err
	}
	last, err := narrowContig(x, 2, T-1, 1)
	if err != nil {
		return nil, err
	}
	parts := make([]*tensor.Tensor, 0, T+2*c.rep)
	for range c.rep {
		parts = append(parts, first)
	}
	parts = append(parts, x)
	for range c.rep {
		parts = append(parts, last)
	}
	in, err := ops.Concat(parts, 2)
	if err != nil {
		return nil, err
	}
	return c.c.conv(in)
}

// k6uNorm is the modulated norm: rms(x)·conv_y(zq) + conv_b(zq).
type k6uNorm struct {
	Gamma        *tensor.Tensor
	ConvY, ConvB *k6uConv
}

func (n *k6uNorm) forward(x, zq *tensor.Tensor) (*tensor.Tensor, error) {
	y, err := chanRMS(x, n.Gamma)
	if err != nil {
		return nil, err
	}
	z := zq
	if zq.Dim(2) != x.Dim(2) || zq.Dim(3) != x.Dim(3) || zq.Dim(4) != x.Dim(4) {
		if z, err = cogNearest(zq, x.Dim(2), x.Dim(3), x.Dim(4)); err != nil {
			return nil, err
		}
	}
	a, err := n.ConvY.forward(z)
	if err != nil {
		return nil, err
	}
	b, err := n.ConvB.forward(z)
	if err != nil {
		return nil, err
	}
	if y, err = ops.Mul(y, a); err != nil {
		return nil, err
	}
	return ops.Add(y, b)
}

type k6uRes struct {
	Norm1, Norm2 k6uNorm
	Conv1, Conv2 *k6uConv
	Shortcut     *k6uConv
}

func (r *k6uRes) forward(x, zq *tensor.Tensor) (*tensor.Tensor, error) {
	h, err := r.Norm1.forward(x, zq)
	if err == nil {
		h, err = ops.SiLU(h)
	}
	if err == nil {
		h, err = r.Conv1.forward(h)
	}
	if err == nil {
		h, err = r.Norm2.forward(h, zq)
	}
	if err == nil {
		h, err = ops.SiLU(h)
	}
	if err == nil {
		h, err = r.Conv2.forward(h)
	}
	if err != nil {
		return nil, err
	}
	if r.Shortcut != nil {
		if x, err = r.Shortcut.forward(x); err != nil {
			return nil, err
		}
	}
	return ops.Add(x, h)
}

// k6uMix is linear(x + spatial_conv(x)), after a nearest 2x when up.
type k6uMix struct {
	Spatial, Linear *k6uConv
	up              bool
}

func (m *k6uMix) forward(x *tensor.Tensor) (*tensor.Tensor, error) {
	var err error
	if m.up {
		if x, err = cogNearest(x, x.Dim(2), 2*x.Dim(3), 2*x.Dim(4)); err != nil {
			return nil, err
		}
	}
	c, err := m.Spatial.forward(x)
	if err != nil {
		return nil, err
	}
	if x, err = ops.Add(x, c); err != nil {
		return nil, err
	}
	return m.Linear.forward(x)
}

// k6uStep is one stage of the path: a conv (In), blocks, or a mix.
type k6uStep struct {
	In   *k6uConv
	Res  *k6uRes
	Mix  *k6uMix
	Head *k6uRes // Norm1 + Conv1 only: the output head
}

// Kandinsky6SRUpscaler is one scale's loaded upscaler (F32).
type Kandinsky6SRUpscaler struct {
	Scale         int
	ScalingFactor float64
	steps         []k6uStep
}

// Kandinsky6SRUpscalerScales lists the bank's scales (its config's scales,
// diffusers' default 2 and 4).
func Kandinsky6SRUpscalerScales(dir string) ([]int, float64, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, 0, err
	}
	c := struct {
		Scales []int   `json:"scales"`
		Scale  float64 `json:"scaling_factor"`
	}{Scales: []int{2, 4}, Scale: 0.910344004631042}
	if err := json.Unmarshal(raw, &c); err != nil {
		return nil, 0, fmt.Errorf("kandinsky6 sr upscaler config: %w", err)
	}
	return c.Scales, c.Scale, nil
}

// LoadKandinsky6SRUpscaler loads the bank's model for scale (2 or 4) as F32
// on dev.
func LoadKandinsky6SRUpscaler(dir string, scale int, dev device.Device) (*Kandinsky6SRUpscaler, error) {
	scales, sf, err := Kandinsky6SRUpscalerScales(dir)
	if err != nil {
		return nil, err
	}
	i := slices.Index(scales, scale)
	if i < 0 {
		return nil, fmt.Errorf("kandinsky6 sr upscaler: no x%d model (scales %v)", scale, scales)
	}
	w, err := loadCheckpointTensors(dir)
	if err != nil {
		return nil, err
	}
	return kandinsky6SRUpscalerFromTensors(w, fmt.Sprintf("_models.%d.", i), scale, sf, dev)
}

func kandinsky6SRUpscalerFromTensors(w map[string]*tensor.Tensor, pre string, scale int, sf float64, dev device.Device) (*Kandinsky6SRUpscaler, error) {
	var lerr error
	get := func(name string) *tensor.Tensor {
		if lerr != nil {
			return nil
		}
		src, ok := w[pre+name]
		if !ok {
			lerr = fmt.Errorf("missing %s%s", pre, name)
			return nil
		}
		var t *tensor.Tensor
		if t, lerr = ops.Cast(src, dtype.F32); lerr != nil {
			return nil
		}
		t, lerr = t.To(dev)
		return t
	}
	// conv: k3 with replicate time padding (rep) or the plain convs (pad
	// 1 in space for the 1 x 3 x 3 ones).
	conv := func(name string, rep bool) *k6uConv {
		wt, b := get(name+".weight"), get(name+".bias")
		if lerr != nil {
			return nil
		}
		d := wt.Shape().Dims()
		if len(d) != 5 {
			lerr = fmt.Errorf("%s%s: weight %v", pre, name, wt.Shape())
			return nil
		}
		c := &k6uConv{c: &wanConv{W: wt, B: b, stride: [3]int{1, 1, 1}, padHW: [2]int{d[3] / 2, d[4] / 2}}}
		if rep {
			c.rep = d[2] / 2
		}
		return c
	}
	norm := func(p string) k6uNorm {
		g := get(p + ".norm.gamma")
		if lerr == nil {
			g, lerr = g.Reshape(g.NumElements())
		}
		return k6uNorm{Gamma: g, ConvY: conv(p+".conv_y", false), ConvB: conv(p+".conv_b", false)}
	}
	res := func(p string) *k6uRes {
		r := &k6uRes{Norm1: norm(p + ".norm1"), Conv1: conv(p+".conv1", true), Norm2: norm(p + ".norm2"), Conv2: conv(p+".conv2", true)}
		if _, ok := w[pre+p+".shortcut.weight"]; ok {
			r.Shortcut = conv(p+".shortcut", false)
		}
		return r
	}
	blocks := func(p string) []k6uStep {
		var s []k6uStep
		for i := 0; ; i++ {
			if _, ok := w[fmt.Sprintf("%s%s.%d.conv1.weight", pre, p, i)]; !ok {
				return s
			}
			s = append(s, k6uStep{Res: res(fmt.Sprintf("%s.%d", p, i))})
		}
	}
	mix := func(p string, up bool) k6uStep {
		return k6uStep{Mix: &k6uMix{Spatial: conv(p+".spatial_conv", false), Linear: conv(p+".linear", false), up: up}}
	}
	head := func(p string) k6uStep {
		return k6uStep{Head: &k6uRes{Norm1: norm(p + ".norm"), Conv1: conv(p+".conv", true)}}
	}
	u := &Kandinsky6SRUpscaler{Scale: scale, ScalingFactor: sf}
	add := func(s ...k6uStep) { u.steps = append(u.steps, s...) }
	switch scale {
	case 2:
		add(k6uStep{In: conv("mid_input_proj.0", true)})
		add(blocks("x2_branch.adapter")...)
		add(mix("x2_branch.finisher", false))
		add(blocks("x2_branch.mid_blocks")...)
		add(mix("x2_branch.upsample", true))
		add(blocks("x2_branch.blocks")...)
		add(head("x2_branch.output_proj"))
	case 4:
		add(k6uStep{In: conv("input_proj.0", true)})
		add(blocks("pre_blocks")...)
		add(mix("upsample_1", true))
		add(blocks("mid_blocks")...)
		add(mix("upsample_2", true))
		add(blocks("post_blocks")...)
		add(head("output_proj"))
	default:
		return nil, fmt.Errorf("kandinsky6 sr upscaler: scale %d (2 or 4)", scale)
	}
	if lerr != nil {
		return nil, fmt.Errorf("LoadKandinsky6SRUpscaler: %w", lerr)
	}
	return u, nil
}

// Forward upscales latents (1, 64, T, h, w), scaled by ScalingFactor, to
// (1, 64, T, Scale·h, Scale·w).
func (u *Kandinsky6SRUpscaler) Forward(z *tensor.Tensor) (*tensor.Tensor, error) {
	z, err := toF32Dev(z, u.steps[0].In.c.W.Device())
	if err != nil {
		return nil, err
	}
	var h *tensor.Tensor
	for i, s := range u.steps {
		switch {
		case s.In != nil:
			h, err = s.In.forward(z)
		case s.Res != nil:
			h, err = s.Res.forward(h, z)
		case s.Mix != nil:
			h, err = s.Mix.forward(h)
		default:
			if h, err = s.Head.Norm1.forward(h, z); err == nil {
				if h, err = ops.SiLU(h); err == nil {
					h, err = s.Head.Conv1.forward(h)
				}
			}
		}
		if err != nil {
			return nil, fmt.Errorf("kandinsky6 sr upscaler step %d: %w", i, err)
		}
	}
	return h, nil
}
