package models

import (
	"encoding/json"
	"fmt"
	"image"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// DepthAnythingConfig is transformers' DepthAnythingConfig (the inference
// fields) with its DINOv2 backbone_config.
type DepthAnythingConfig struct {
	Backbone struct {
		DINOv2Config
		OutIndices  []int    `json:"out_indices"`
		OutFeatures []string `json:"out_features"`
	} `json:"backbone_config"`
	PatchSize         int       `json:"patch_size"`
	ReassembleFactors []float64 `json:"reassemble_factors"`
	NeckHiddenSizes   []int     `json:"neck_hidden_sizes"`
	FusionHiddenSize  int       `json:"fusion_hidden_size"`
	HeadInIndex       int       `json:"head_in_index"`
	HeadHiddenSize    int       `json:"head_hidden_size"`
	DepthType         string    `json:"depth_estimation_type"`
	MaxDepth          *float64  `json:"max_depth"`
}

// DepthAnything is DepthAnythingForDepthEstimation (Depth-Anything V1 / V2
// in the transformers layout): a DINOv2 backbone whose stages (each
// through the backbone's final LayerNorm) a DPT neck reassembles into four
// feature maps and fuses, then a three-convolution head to a relative
// (ReLU) or metric (sigmoid · max_depth) depth map at the input size.
type DepthAnything struct {
	Cfg      DepthAnythingConfig
	Backbone *DINOv2
	Stages   []int
	Reasm    []daReassemble
	NeckConv []conv2dLayer
	Fusion   []daFusion
	Head1    conv2dLayer
	Head2    conv2dLayer
	Head3    conv2dLayer
	Proc     ImageProcessorConfig
	dev      device.Device
}

// conv2dLayer is an nn.Conv2d (bias optional).
type conv2dLayer struct {
	W, B        *tensor.Tensor
	Stride, Pad int
}

func (c conv2dLayer) forward(o *iop, x *tensor.Tensor) *tensor.Tensor {
	return o.do(func() (*tensor.Tensor, error) {
		return ops.Conv2d(x, c.W, c.B, [2]int{c.Stride, c.Stride}, [2]int{c.Pad, c.Pad})
	})
}

// patchConvT is an nn.ConvTranspose2d with kernel = stride (no overlap) as
// one matmul: x (B, C, H, W) → (B, Cout, H·k, W·k).
type patchConvT struct {
	W *tensor.Tensor // (Cin, Cout·k·k)
	B *tensor.Tensor // (Cout, 1, 1)
	K int
}

func (c patchConvT) forward(o *iop, x *tensor.Tensor) *tensor.Tensor {
	B, C, H, W := x.Dim(0), x.Dim(1), x.Dim(2), x.Dim(3)
	k := c.K
	Cout := c.W.Dim(1) / (k * k)
	t := o.reshape(o.perm(x, 0, 2, 3, 1), B*H*W, C)
	y := o.do(func() (*tensor.Tensor, error) { return ops.MatMul(t, c.W) })
	y = o.perm(o.reshape(y, B, H, W, Cout, k, k), 0, 3, 1, 4, 2, 5)
	y = o.reshape(y, B, Cout, H*k, W*k)
	if c.B != nil {
		y = o.add(y, c.B)
	}
	return y
}

type daReassemble struct {
	Proj   *nn.Linear // the 1x1 projection, on channels-last tokens
	Up     *patchConvT
	Down   *conv2dLayer
	Factor float64
}

type daResidual struct{ C1, C2 conv2dLayer }

func (r daResidual) forward(o *iop, x *tensor.Tensor) *tensor.Tensor {
	h := r.C1.forward(o, o.un(ops.Relu, x))
	h = r.C2.forward(o, o.un(ops.Relu, h))
	return o.add(h, x)
}

type daFusion struct {
	Proj       conv2dLayer
	Res1, Res2 daResidual
}

// conv2d loads an nn.Conv2d at F32.
func (l *idolLoader) conv2d(name string, stride, pad int) conv2dLayer {
	c := conv2dLayer{W: l.param(name + ".weight"), Stride: stride, Pad: pad}
	if _, ok := l.hf[name+".bias"]; ok {
		c.B = l.param(name + ".bias")
	}
	return c
}

// convAsLinear loads a 1x1 nn.Conv2d as a linear over channels.
func (l *idolLoader) convAsLinear(name string) *nn.Linear {
	if w, ok := l.hf[name+".weight"]; ok && w.Rank() == 4 {
		r, err := w.Reshape(w.Dim(0), w.Dim(1))
		if err != nil {
			l.err = err
			return nil
		}
		l.hf[name+".weight"] = r
	}
	return l.linear(name)
}

// patchConvT loads an nn.ConvTranspose2d whose kernel equals its stride.
func (l *idolLoader) patchConvT(name string) *patchConvT {
	if l.err != nil {
		return nil
	}
	w, ok := l.hf[name+".weight"]
	if !ok {
		l.err = fmt.Errorf("missing %s.weight", name)
		return nil
	}
	if w.Dim(2) != w.Dim(3) {
		l.err = fmt.Errorf("%s: kernel %dx%d", name, w.Dim(2), w.Dim(3))
		return nil
	}
	c := &patchConvT{K: w.Dim(2)}
	r, err := w.Reshape(w.Dim(0), w.Dim(1)*w.Dim(2)*w.Dim(3))
	if err != nil {
		l.err = err
		return nil
	}
	l.hf[name+".weight2d"] = r
	c.W = l.param(name + ".weight2d")
	if _, ok := l.hf[name+".bias"]; ok {
		b := l.param(name + ".bias")
		if l.err == nil {
			c.B, l.err = b.Reshape(b.Dim(0), 1, 1)
		}
	}
	return c
}

// LoadDepthAnything loads a DepthAnythingForDepthEstimation folder
// (config.json, model.safetensors, preprocessor_config.json) at F32.
func LoadDepthAnything(dir string, dev device.Device) (*DepthAnything, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, err
	}
	var cfg DepthAnythingConfig
	cfg.Backbone.DINOv2Config = DINOv2Config{LayerNormEps: 1e-6, MLPRatio: 4, PatchSize: 14, HiddenAct: "gelu", HiddenSize: 384, NumHeads: 6, NumLayers: 12, ImageSize: 518}
	cfg.PatchSize, cfg.FusionHiddenSize, cfg.HeadInIndex, cfg.HeadHiddenSize, cfg.DepthType = 14, 64, -1, 32, "relative"
	cfg.ReassembleFactors, cfg.NeckHiddenSizes = []float64{4, 2, 1, 0.5}, []int{48, 96, 192, 384}
	var head struct {
		ModelType string `json:"model_type"`
	}
	if err := json.Unmarshal(raw, &head); err != nil {
		return nil, fmt.Errorf("config.json: %w", err)
	}
	if head.ModelType != "depth_anything" {
		return nil, fmt.Errorf("depth: model_type %q, want depth_anything", head.ModelType)
	}
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return nil, fmt.Errorf("config.json: %w", err)
	}
	if cfg.Backbone.UseSwiGLU {
		return nil, fmt.Errorf("depth: a SwiGLU DINOv2 backbone is not supported")
	}
	if len(cfg.NeckHiddenSizes) != len(cfg.ReassembleFactors) {
		return nil, fmt.Errorf("depth: %d neck sizes for %d reassemble factors", len(cfg.NeckHiddenSizes), len(cfg.ReassembleFactors))
	}
	stages := cfg.Backbone.OutIndices
	if len(stages) == 0 {
		for _, f := range cfg.Backbone.OutFeatures {
			n, err := strconv.Atoi(strings.TrimPrefix(f, "stage"))
			if err != nil {
				return nil, fmt.Errorf("depth: out_features %q", f)
			}
			stages = append(stages, n)
		}
	}
	if len(stages) == 0 {
		stages = []int{9, 10, 11, 12}
	}
	if len(stages) != len(cfg.NeckHiddenSizes) {
		return nil, fmt.Errorf("depth: %d backbone stages for %d neck sizes", len(stages), len(cfg.NeckHiddenSizes))
	}
	paths, _ := filepath.Glob(filepath.Join(dir, "*.safetensors"))
	if len(paths) == 0 {
		return nil, fmt.Errorf("depth: no safetensors in %s", dir)
	}
	hf, _, err := safetensors.LoadFiles(paths, device.CPU())
	if err != nil {
		return nil, err
	}
	bb := map[string]*tensor.Tensor{}
	for k, v := range hf {
		if s, ok := strings.CutPrefix(k, "backbone."); ok {
			bb[s] = v
			delete(hf, k)
		}
	}
	m := &DepthAnything{Cfg: cfg, Stages: stages, dev: dev}
	if m.Backbone, err = loadDINOv2Tensors(bb, cfg.Backbone.DINOv2Config, dev); err != nil {
		return nil, err
	}
	l := &idolLoader{hf: hf, dev: dev}
	for i, f := range cfg.ReassembleFactors {
		p := fmt.Sprintf("neck.reassemble_stage.layers.%d.", i)
		r := daReassemble{Proj: l.convAsLinear(p + "projection"), Factor: f}
		switch {
		case f > 1:
			r.Up = l.patchConvT(p + "resize")
		case f < 1:
			c := l.conv2d(p+"resize", int(1/f), 1)
			r.Down = &c
		}
		m.Reasm = append(m.Reasm, r)
		m.NeckConv = append(m.NeckConv, l.conv2d(fmt.Sprintf("neck.convs.%d", i), 1, 1))
		p = fmt.Sprintf("neck.fusion_stage.layers.%d.", i)
		res := func(n string) daResidual {
			return daResidual{C1: l.conv2d(p+n+".convolution1", 1, 1), C2: l.conv2d(p+n+".convolution2", 1, 1)}
		}
		m.Fusion = append(m.Fusion, daFusion{Proj: l.conv2d(p+"projection", 1, 0), Res1: res("residual_layer1"), Res2: res("residual_layer2")})
	}
	m.Head1, m.Head2, m.Head3 = l.conv2d("head.conv1", 1, 1), l.conv2d("head.conv2", 1, 1), l.conv2d("head.conv3", 1, 0)
	if l.err != nil {
		return nil, fmt.Errorf("depth: %w", l.err)
	}
	if m.Proc, err = LoadImageProcessor(dir, "dpt"); err != nil {
		return nil, err
	}
	return m, nil
}

// Forward is predicted_depth (B, H, W) for normalised pixels (B, 3, H, W),
// H and W multiples of the patch size.
func (m *DepthAnything) Forward(pixels *tensor.Tensor) (*tensor.Tensor, error) {
	hs, err := m.Backbone.Stages(pixels, m.Stages)
	if err != nil {
		return nil, err
	}
	o := &iop{}
	B, H, W := pixels.Dim(0), pixels.Dim(2), pixels.Dim(3)
	P := m.Cfg.PatchSize
	ph, pw := H/P, W/P
	bb := m.Backbone
	feats := make([]*tensor.Tensor, len(hs))
	for i, h := range hs {
		h = o.ln(h, bb.NormW, bb.NormB, bb.Cfg.LayerNormEps)
		t := o.lin(m.Reasm[i].Proj, o.narrow(h, 1, 1+m.Backbone.Cfg.NumRegisterTokens, ph*pw))
		C := m.Cfg.NeckHiddenSizes[i]
		x := o.reshape(o.perm(o.reshape(t, B, ph, pw, C), 0, 3, 1, 2), B, C, ph, pw)
		switch r := m.Reasm[i]; {
		case r.Up != nil:
			x = r.Up.forward(o, x)
		case r.Down != nil:
			x = r.Down.forward(o, x)
		}
		feats[i] = m.NeckConv[i].forward(o, x)
	}
	// Fusion from the coarsest map up.
	var fused *tensor.Tensor
	var all []*tensor.Tensor
	n := len(feats)
	for idx := range n {
		f := feats[n-1-idx]
		ly := m.Fusion[idx]
		var x *tensor.Tensor
		if fused == nil {
			x = f
		} else {
			res := f
			if o.err == nil && (res.Dim(2) != fused.Dim(2) || res.Dim(3) != fused.Dim(3)) {
				res = o.do(func() (*tensor.Tensor, error) {
					return ops.UpsampleBilinear2d(res, fused.Dim(2), fused.Dim(3), false)
				})
			}
			x = o.add(fused, ly.Res1.forward(o, res))
		}
		x = ly.Res2.forward(o, x)
		if o.err != nil {
			return nil, o.err
		}
		oh, ow := 2*x.Dim(2), 2*x.Dim(3)
		if idx != n-1 {
			nx := feats[n-2-idx]
			oh, ow = nx.Dim(2), nx.Dim(3)
		}
		x = o.do(func() (*tensor.Tensor, error) { return ops.UpsampleBilinear2d(x, oh, ow, true) })
		fused = ly.Proj.forward(o, x)
		all = append(all, fused)
	}
	hi := m.Cfg.HeadInIndex
	if hi < 0 {
		hi += n
	}
	if hi < 0 || hi >= n {
		return nil, fmt.Errorf("depth: head_in_index %d", m.Cfg.HeadInIndex)
	}
	d := m.Head1.forward(o, all[hi])
	d = o.do(func() (*tensor.Tensor, error) { return ops.UpsampleBilinear2d(d, ph*P, pw*P, true) })
	d = o.un(ops.Relu, m.Head2.forward(o, d))
	d = m.Head3.forward(o, d)
	if m.Cfg.DepthType == "metric" {
		md := 1.0
		if m.Cfg.MaxDepth != nil {
			md = *m.Cfg.MaxDepth
		}
		d = o.affine(o.un(ops.Sigmoid, d), md, 0)
	} else {
		d = o.un(ops.Relu, d)
		if m.Cfg.MaxDepth != nil && *m.Cfg.MaxDepth != 1 {
			d = o.affine(d, *m.Cfg.MaxDepth, 0)
		}
	}
	return o.reshape(d, B, ph*P, pw*P), o.err
}

// Predict runs the processor, the model and post_process_depth_estimation
// (bicubic back to the image size): relative depth (larger is nearer for
// Depth-Anything), row-major h x w.
func (m *DepthAnything) Predict(img image.Image) ([]float32, int, int, error) {
	p, err := PreprocessImage(img, m.Proc)
	if err != nil {
		return nil, 0, 0, err
	}
	px, err := tensor.New(p.Pixels, []int{1, 3, p.H, p.W}, m.dev)
	if err != nil {
		return nil, 0, 0, err
	}
	d, err := m.Forward(px)
	if err != nil {
		return nil, 0, 0, err
	}
	if d, err = d.To(device.CPU()); err != nil {
		return nil, 0, 0, err
	}
	v := tensor.MustSlice[float32](d)
	return BicubicResize(v, 1, d.Dim(1), d.Dim(2), p.OrigH, p.OrigW), p.OrigW, p.OrigH, nil
}

// DepthGray is the depth-estimation pipeline's image: depth · 255 / max,
// truncated to uint8 (row-major).
func DepthGray(depth []float32) []uint8 {
	mx := float32(0)
	for _, v := range depth {
		mx = max(mx, v)
	}
	out := make([]uint8, len(depth))
	if mx <= 0 {
		return out
	}
	for i, v := range depth {
		out[i] = uint8(min(max(v*255/mx, 0), 255))
	}
	return out
}

// DepthGray16 maps depth min..max to 0..65535 (row-major), for a 16-bit PNG.
func DepthGray16(depth []float32) []uint16 {
	lo, hi := float32(math.Inf(1)), float32(math.Inf(-1))
	for _, v := range depth {
		lo, hi = min(lo, v), max(hi, v)
	}
	out := make([]uint16, len(depth))
	if hi <= lo {
		return out
	}
	for i, v := range depth {
		out[i] = uint16(math.Round(float64((v - lo) / (hi - lo) * 65535)))
	}
	return out
}
