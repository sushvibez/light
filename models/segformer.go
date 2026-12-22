package models

import (
	"encoding/json"
	"fmt"
	"image"
	"math"
	"os"
	"path/filepath"
	"strconv"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// SegformerConfig is transformers' SegformerConfig (the inference fields).
type SegformerConfig struct {
	NumChannels       int               `json:"num_channels"`
	NumEncoderBlocks  int               `json:"num_encoder_blocks"`
	Depths            []int             `json:"depths"`
	SRRatios          []int             `json:"sr_ratios"`
	HiddenSizes       []int             `json:"hidden_sizes"`
	PatchSizes        []int             `json:"patch_sizes"`
	Strides           []int             `json:"strides"`
	NumAttentionHeads []int             `json:"num_attention_heads"`
	MLPRatios         []int             `json:"mlp_ratios"`
	HiddenAct         string            `json:"hidden_act"`
	DecoderHiddenSize int               `json:"decoder_hidden_size"`
	ReshapeLastStage  *bool             `json:"reshape_last_stage"`
	ID2Label          map[string]string `json:"id2label"`
}

// Segformer is SegformerForSemanticSegmentation (MiT encoder and the
// all-MLP decode head), e.g. mattmdjaga/segformer_b2_clothes: per stage an
// overlapping patch embedding (strided conv + LayerNorm), blocks of
// efficient self-attention (keys and values from a sr x sr strided conv of
// the tokens, LayerNorm) and a Mix-FFN (linear, 3x3 depthwise conv, GELU,
// linear), a LayerNorm; the head projects every stage to
// decoder_hidden_size, upsamples to the first stage's size, fuses (1x1 conv,
// BatchNorm, ReLU) and classifies at a quarter of the input size.
type Segformer struct {
	Cfg    SegformerConfig
	Labels []string // by class id
	Stages []segStage
	Head   segHead
	Proc   ImageProcessorConfig
	dev    device.Device
}

type segStage struct {
	Patch        conv2dLayer
	PatchNW      *tensor.Tensor
	PatchNB      *tensor.Tensor
	Blocks       []segBlock
	NormW, NormB *tensor.Tensor
	Heads, SR    int
}

type segBlock struct {
	N1W, N1B, N2W, N2B *tensor.Tensor
	Q, K, V, O         *nn.Linear
	SR                 *conv2dLayer
	SRNW, SRNB         *tensor.Tensor
	FC1, FC2           *nn.Linear
	DW, DWB            *tensor.Tensor // depthwise (C, 1, 3, 3)
}

type segHead struct {
	Proj         []*nn.Linear
	Fuse         *nn.Linear     // the 1x1 linear_fuse (no bias), over channels
	BNScale, BNB *tensor.Tensor // eval BatchNorm folded: x·scale + shift, (C, 1, 1)
	Cls          *nn.Linear
}

// segLNEps is nn.LayerNorm's default: SegFormer's norms do not take
// config.layer_norm_eps.
const segLNEps = 1e-5

// LoadSegformer loads a SegformerForSemanticSegmentation folder
// (config.json, model.safetensors in the Hub checkpoints' layout,
// preprocessor_config.json) at F32.
func LoadSegformer(dir string, dev device.Device) (*Segformer, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, err
	}
	cfg := SegformerConfig{NumChannels: 3, HiddenAct: "gelu", DecoderHiddenSize: 256}
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return nil, fmt.Errorf("segformer config.json: %w", err)
	}
	n := cfg.NumEncoderBlocks
	for _, l := range [][]int{cfg.Depths, cfg.SRRatios, cfg.HiddenSizes, cfg.PatchSizes, cfg.Strides, cfg.NumAttentionHeads, cfg.MLPRatios} {
		if len(l) != n {
			return nil, fmt.Errorf("segformer: %d encoder blocks but a per-stage list of %d", n, len(l))
		}
	}
	if cfg.ReshapeLastStage != nil && !*cfg.ReshapeLastStage {
		return nil, fmt.Errorf("segformer: reshape_last_stage false is not supported")
	}
	if cfg.HiddenAct != "gelu" {
		return nil, fmt.Errorf("segformer: hidden_act %q not supported", cfg.HiddenAct)
	}
	paths, _ := filepath.Glob(filepath.Join(dir, "*.safetensors"))
	if len(paths) == 0 {
		return nil, fmt.Errorf("segformer: no safetensors in %s", dir)
	}
	hf, _, err := safetensors.LoadFiles(paths, device.CPU())
	if err != nil {
		return nil, err
	}
	l := &idolLoader{hf: hf, dev: dev}
	m := &Segformer{Cfg: cfg, dev: dev}
	for i := range n {
		p := fmt.Sprintf("segformer.encoder.patch_embeddings.%d.", i)
		st := segStage{Patch: l.conv2d(p+"proj", cfg.Strides[i], cfg.PatchSizes[i]/2), PatchNW: l.param(p + "layer_norm.weight"),
			PatchNB: l.param(p + "layer_norm.bias"), Heads: cfg.NumAttentionHeads[i], SR: cfg.SRRatios[i]}
		for j := range cfg.Depths[i] {
			b := fmt.Sprintf("segformer.encoder.block.%d.%d.", i, j)
			blk := segBlock{N1W: l.param(b + "layer_norm_1.weight"), N1B: l.param(b + "layer_norm_1.bias"),
				N2W: l.param(b + "layer_norm_2.weight"), N2B: l.param(b + "layer_norm_2.bias"),
				Q: l.linear(b + "attention.self.query"), K: l.linear(b + "attention.self.key"), V: l.linear(b + "attention.self.value"),
				O: l.linear(b + "attention.output.dense"), FC1: l.linear(b + "mlp.dense1"), FC2: l.linear(b + "mlp.dense2"),
				DW: l.param(b + "mlp.dwconv.dwconv.weight"), DWB: l.param(b + "mlp.dwconv.dwconv.bias")}
			if st.SR > 1 {
				c := l.conv2d(b+"attention.self.sr", st.SR, 0)
				blk.SR, blk.SRNW, blk.SRNB = &c, l.param(b+"attention.self.layer_norm.weight"), l.param(b+"attention.self.layer_norm.bias")
			}
			st.Blocks = append(st.Blocks, blk)
		}
		st.NormW, st.NormB = l.param(fmt.Sprintf("segformer.encoder.layer_norm.%d.weight", i)), l.param(fmt.Sprintf("segformer.encoder.layer_norm.%d.bias", i))
		m.Stages = append(m.Stages, st)
	}
	for i := range n {
		m.Head.Proj = append(m.Head.Proj, l.linear(fmt.Sprintf("decode_head.linear_c.%d.proj", i)))
	}
	m.Head.Fuse, m.Head.Cls = l.convAsLinear("decode_head.linear_fuse"), l.convAsLinear("decode_head.classifier")
	if l.err != nil {
		return nil, fmt.Errorf("segformer: %w", l.err)
	}
	// Eval BatchNorm as a per-channel scale and shift.
	w, b, mean, vr := l.host("decode_head.batch_norm.weight"), l.host("decode_head.batch_norm.bias"),
		l.host("decode_head.batch_norm.running_mean"), l.host("decode_head.batch_norm.running_var")
	if l.err != nil {
		return nil, fmt.Errorf("segformer: %w", l.err)
	}
	C := len(w)
	scale, shift := make([]float32, C), make([]float32, C)
	for c := range C {
		s := float64(w[c]) / math.Sqrt(float64(vr[c])+1e-5)
		scale[c], shift[c] = float32(s), float32(float64(b[c])-float64(mean[c])*s)
	}
	if m.Head.BNScale, err = tensor.New(scale, []int{C, 1, 1}, dev); err != nil {
		return nil, err
	}
	if m.Head.BNB, err = tensor.New(shift, []int{C, 1, 1}, dev); err != nil {
		return nil, err
	}
	m.Labels = make([]string, m.Head.Cls.W.Dim(0))
	for k, v := range cfg.ID2Label {
		if i, err := strconv.Atoi(k); err == nil && i >= 0 && i < len(m.Labels) {
			m.Labels[i] = v
		}
	}
	if m.Proc, err = LoadImageProcessor(dir, "segformer"); err != nil {
		return nil, err
	}
	return m, nil
}

// tokens is (B, C, H, W) as (B, H·W, C).
func segTokens(o *iop, x *tensor.Tensor) *tensor.Tensor {
	B, C, H, W := x.Dim(0), x.Dim(1), x.Dim(2), x.Dim(3)
	return o.reshape(o.perm(o.reshape(x, B, C, H*W), 0, 2, 1), B, H*W, C)
}

// image is (B, H·W, C) as (B, C, H, W).
func segImage(o *iop, t *tensor.Tensor, H, W int) *tensor.Tensor {
	B, C := t.Dim(0), t.Dim(2)
	return o.reshape(o.perm(t, 0, 2, 1), B, C, H, W)
}

func (b *segBlock) attention(o *iop, x *tensor.Tensor, H, W, heads int) *tensor.Tensor {
	B, N, C := x.Dim(0), x.Dim(1), x.Dim(2)
	d := C / heads
	kv := x
	if b.SR != nil {
		r := b.SR.forward(o, segImage(o, x, H, W))
		if o.err != nil {
			return nil
		}
		kv = o.ln(segTokens(o, r), b.SRNW, b.SRNB, segLNEps)
	}
	M := kv.Dim(1)
	q := o.perm(o.reshape(o.lin(b.Q, x), B, N, heads, d), 0, 2, 1, 3)
	k := o.perm(o.reshape(o.lin(b.K, kv), B, M, heads, d), 0, 2, 3, 1)
	v := o.perm(o.reshape(o.lin(b.V, kv), B, M, heads, d), 0, 2, 1, 3)
	q, k, v = o.reshape(q, B*heads, N, d), o.reshape(k, B*heads, d, M), o.reshape(v, B*heads, M, d)
	s := o.affine(o.matmul(q, k), 1/math.Sqrt(float64(d)), 0)
	p := o.do(func() (*tensor.Tensor, error) { return ops.Softmax(s, 2) })
	ctx := o.reshape(o.perm(o.reshape(o.matmul(p, v), B, heads, N, d), 0, 2, 1, 3), B, N, C)
	return o.lin(b.O, ctx)
}

func (b *segBlock) mixFFN(o *iop, x *tensor.Tensor, H, W int) *tensor.Tensor {
	h := o.lin(b.FC1, x)
	if o.err != nil {
		return nil
	}
	img := segImage(o, h, H, W)
	img = o.do(func() (*tensor.Tensor, error) {
		return ops.Conv2dGrouped(img, b.DW, b.DWB, [2]int{1, 1}, [2]int{1, 1}, b.DW.Dim(0))
	})
	h = o.un(ops.GeluErf, segTokens(o, img))
	return o.lin(b.FC2, h)
}

// Forward is the logits (B, labels, H/4, W/4) for normalised pixels
// (B, 3, H, W).
func (m *Segformer) Forward(pixels *tensor.Tensor) (*tensor.Tensor, error) {
	o := &iop{}
	x := pixels
	var feats []*tensor.Tensor
	for i := range m.Stages {
		st := &m.Stages[i]
		e := st.Patch.forward(o, x)
		if o.err != nil {
			return nil, o.err
		}
		H, W := e.Dim(2), e.Dim(3)
		t := o.ln(segTokens(o, e), st.PatchNW, st.PatchNB, segLNEps)
		for j := range st.Blocks {
			b := &st.Blocks[j]
			t = o.add(t, b.attention(o, o.ln(t, b.N1W, b.N1B, segLNEps), H, W, st.Heads))
			t = o.add(t, b.mixFFN(o, o.ln(t, b.N2W, b.N2B, segLNEps), H, W))
		}
		t = o.ln(t, st.NormW, st.NormB, segLNEps)
		if o.err != nil {
			return nil, o.err
		}
		x = segImage(o, t, H, W)
		feats = append(feats, x)
	}
	if o.err != nil {
		return nil, o.err
	}
	H0, W0 := feats[0].Dim(2), feats[0].Dim(3)
	ups := make([]*tensor.Tensor, len(feats))
	for i, f := range feats {
		H, W := f.Dim(2), f.Dim(3)
		u := segImage(o, o.lin(m.Head.Proj[i], segTokens(o, f)), H, W)
		if H != H0 || W != W0 {
			u = o.do(func() (*tensor.Tensor, error) { return ops.UpsampleBilinear2d(u, H0, W0, false) })
		}
		ups[len(feats)-1-i] = u // the head concatenates the coarsest first
	}
	h := segImage(o, o.lin(m.Head.Fuse, segTokens(o, o.cat(1, ups...))), H0, W0)
	h = o.un(ops.Relu, o.add(o.mul(h, m.Head.BNScale), m.Head.BNB))
	return segImage(o, o.lin(m.Head.Cls, segTokens(o, h)), H0, W0), o.err
}

// Predict runs the processor and the model, upsamples the logits
// bilinearly to the image size and takes the argmax: a class id per pixel,
// row-major, and the width and height.
func (m *Segformer) Predict(img image.Image) ([]uint8, int, int, error) {
	p, err := PreprocessImage(img, m.Proc)
	if err != nil {
		return nil, 0, 0, err
	}
	px, err := tensor.New(p.Pixels, []int{1, 3, p.H, p.W}, m.dev)
	if err != nil {
		return nil, 0, 0, err
	}
	logits, err := m.Forward(px)
	if err != nil {
		return nil, 0, 0, err
	}
	up, err := ops.UpsampleBilinear2d(logits, p.OrigH, p.OrigW, false)
	if err != nil {
		return nil, 0, 0, err
	}
	if up, err = up.To(device.CPU()); err != nil { // argmax on the host (not every device has it)
		return nil, 0, 0, err
	}
	am, err := ops.Argmax(up, 1, false)
	if err != nil {
		return nil, 0, 0, err
	}
	ids := tensor.MustSlice[int64](am)
	out := make([]uint8, len(ids))
	for i, v := range ids {
		out[i] = uint8(v)
	}
	return out, p.OrigW, p.OrigH, nil
}
