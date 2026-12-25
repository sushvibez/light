package models

import (
	"encoding/json"
	"fmt"
	"math"
	"os"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// Emu35VQConfig is BAAI/Emu3.5-VisionTokenizer's config.json (the same
// ddconfig as its config.yaml).
type Emu35VQConfig struct {
	Ch           int   `json:"ch"`
	ChMult       []int `json:"ch_mult"`
	NumResBlocks int   `json:"num_res_blocks"`
	ZChannels    int   `json:"z_channels"`
	EmbedDim     int   `json:"embed_dim"`
	CodebookSize int   `json:"codebook_size"`
	InChannels   int   `json:"in_channels"`
	OutCh        int   `json:"out_ch"`
	DoubleZ      bool  `json:"double_z"`
}

// Factor is the pixels per token side.
func (c Emu35VQConfig) Factor() int { return 1 << (len(c.ChMult) - 1) }

// emu35Attn is the tokenizer's AttnBlock: GroupNorm(32), 1x1 q / k / v,
// one head over the positions, 1x1 out, plus the input.
type emu35Attn struct {
	ng, nb       *tensor.Tensor
	q, k, v, out *nn.Conv2d
}

type emu35Level struct {
	blocks   []*bdResBlock
	attn     []*emu35Attn // empty, or one per block
	resample *nn.Conv2d   // encoder: the stride-2 conv; decoder: the conv after the 2x nearest upsample; nil at the end level
}

type emu35Half struct {
	convIn           *nn.Conv2d
	levels           []emu35Level
	mid1, mid2       *bdResBlock
	midAttn          *emu35Attn
	normG, normB     *tensor.Tensor
	convOut          *nn.Conv2d
	quant, postQuant *nn.Conv2d // quant_conv (encoder) / post_quant_conv (decoder)
}

// Emu35VQ is Emu3.5's vision tokenizer (IBQ): a VQGAN encoder and decoder
// (taming's, attention in the blocks of the coarsest level and the middle)
// around a codebook of 131072 entries. Encoding picks the code with the
// largest dot product (not the nearest); pixels are in [-1, 1].
type Emu35VQ struct {
	Cfg      Emu35VQConfig
	enc, dec *emu35Half // enc nil when the checkpoint has no encoder
	Codebook []float32  // (CodebookSize, EmbedDim) on the host
	book     *tensor.Tensor
	dev      device.Device
}

// LoadEmu35VQ reads config.json and model.safetensors of repo (a Hub repo
// or a folder) with convolution weights at wdt.
func LoadEmu35VQ(repo string, dev device.Device, wdt dtype.DType) (*Emu35VQ, error) {
	p, err := hub.Download(repo, "main", "config.json")
	if err != nil {
		return nil, err
	}
	raw, err := os.ReadFile(p)
	if err != nil {
		return nil, err
	}
	v := &Emu35VQ{dev: dev}
	if err := json.Unmarshal(raw, &v.Cfg); err != nil {
		return nil, fmt.Errorf("emu3.5 vq config: %w", err)
	}
	c := v.Cfg
	if len(c.ChMult) == 0 || c.NumResBlocks <= 0 || c.EmbedDim <= 0 || c.CodebookSize <= 0 || c.DoubleZ {
		return nil, fmt.Errorf("emu3.5 vq: unsupported config %+v", c)
	}
	wp, err := hub.Download(repo, "main", "model.safetensors")
	if err != nil {
		return nil, err
	}
	hf, _, err := safetensors.LoadFiles([]string{wp}, device.CPU())
	if err != nil {
		return nil, err
	}
	w := &bdWeights{hf: hf, file: "model.safetensors", tag: "emu3.5 vq", dev: dev, wdt: wdt}
	if _, ok := hf["encoder.conv_in.weight"]; ok {
		if v.enc, err = w.emu35Half("encoder", len(c.ChMult), c.NumResBlocks, true); err != nil {
			return nil, err
		}
	}
	if v.dec, err = w.emu35Half("decoder", len(c.ChMult), c.NumResBlocks+1, false); err != nil {
		return nil, err
	}
	book, err := w.get("quantize.embedding.weight")
	if err != nil {
		return nil, err
	}
	if book.Dim(0) != c.CodebookSize || book.Dim(1) != c.EmbedDim {
		return nil, fmt.Errorf("emu3.5 vq: codebook %v, config %d x %d", book.Shape(), c.CodebookSize, c.EmbedDim)
	}
	if v.book, err = w.up(book, dtype.F32); err != nil {
		return nil, err
	}
	hb, err := v.book.To(device.CPU())
	if err != nil {
		return nil, err
	}
	v.Codebook = tensor.MustSlice[float32](hb)
	return v, nil
}

func (w *bdWeights) emu35Attn(p string) (*emu35Attn, error) {
	a := &emu35Attn{}
	var err error
	if a.ng, err = w.vec(p + "norm.weight"); err != nil {
		return nil, err
	}
	if a.nb, err = w.vec(p + "norm.bias"); err != nil {
		return nil, err
	}
	for _, x := range []struct {
		dst  **nn.Conv2d
		name string
	}{{&a.q, "q"}, {&a.k, "k"}, {&a.v, "v"}, {&a.out, "proj_out"}} {
		if *x.dst, err = w.conv(p+x.name, 1, 0); err != nil {
			return nil, err
		}
	}
	return a, nil
}

// emu35Half loads the encoder (blocks per level, down) or the decoder
// (blocks+1 per level, up) under prefix.
func (w *bdWeights) emu35Half(prefix string, nLevels, blocks int, encoder bool) (*emu35Half, error) {
	h := &emu35Half{levels: make([]emu35Level, nLevels)}
	var err error
	if h.convIn, err = w.conv(prefix+".conv_in", 1, 1); err != nil {
		return nil, err
	}
	group, resample, stride, pad := "up", "upsample", 1, 1
	if encoder {
		group, resample, stride, pad = "down", "downsample", 2, 0
	}
	for l := range nLevels {
		lv := &h.levels[l]
		for i := range blocks {
			p := fmt.Sprintf("%s.%s.%d.", prefix, group, l)
			r, err := w.resBlock(fmt.Sprintf("%sblock.%d.", p, i))
			if err != nil {
				return nil, err
			}
			lv.blocks = append(lv.blocks, r)
			if _, ok := w.hf[fmt.Sprintf("%sattn.%d.q.weight", p, i)]; ok {
				a, err := w.emu35Attn(fmt.Sprintf("%sattn.%d.", p, i))
				if err != nil {
					return nil, err
				}
				lv.attn = append(lv.attn, a)
			}
		}
		if len(lv.attn) != 0 && len(lv.attn) != len(lv.blocks) {
			return nil, fmt.Errorf("emu3.5 vq: %s level %d has %d attention blocks for %d blocks", prefix, l, len(lv.attn), len(lv.blocks))
		}
		if (encoder && l != nLevels-1) || (!encoder && l != 0) {
			if lv.resample, err = w.conv(fmt.Sprintf("%s.%s.%d.%s.conv", prefix, group, l, resample), stride, pad); err != nil {
				return nil, err
			}
		}
	}
	if h.mid1, err = w.resBlock(prefix + ".mid.block_1."); err != nil {
		return nil, err
	}
	if h.midAttn, err = w.emu35Attn(prefix + ".mid.attn_1."); err != nil {
		return nil, err
	}
	if h.mid2, err = w.resBlock(prefix + ".mid.block_2."); err != nil {
		return nil, err
	}
	if h.normG, err = w.vec(prefix + ".norm_out.weight"); err != nil {
		return nil, err
	}
	if h.normB, err = w.vec(prefix + ".norm_out.bias"); err != nil {
		return nil, err
	}
	if h.convOut, err = w.conv(prefix+".conv_out", 1, 1); err != nil {
		return nil, err
	}
	q := "post_quant_conv"
	if encoder {
		q = "quant_conv"
	}
	if encoder {
		h.quant, err = w.conv(q, 1, 0)
	} else {
		h.postQuant, err = w.conv(q, 1, 0)
	}
	if err != nil {
		return nil, err
	}
	return h, nil
}

func (a *emu35Attn) forward(x *tensor.Tensor) (*tensor.Tensor, error) {
	B, C, H, W := x.Dim(0), x.Dim(1), x.Dim(2), x.Dim(3)
	h, err := ops.GroupNorm(x, a.ng, a.nb, 32, 1e-6)
	if err != nil {
		return nil, err
	}
	flat := func(c *nn.Conv2d, t bool) (*tensor.Tensor, error) {
		y, err := c.Forward(h)
		if err != nil {
			return nil, err
		}
		if y, err = y.Reshape(B, C, H*W); err != nil {
			return nil, err
		}
		if !t {
			return y.Contiguous()
		}
		if y, err = y.Transpose(1, 2); err != nil {
			return nil, err
		}
		return y.Contiguous()
	}
	q, err := flat(a.q, true) // (B, HW, C)
	if err != nil {
		return nil, err
	}
	k, err := flat(a.k, false) // (B, C, HW)
	if err != nil {
		return nil, err
	}
	v, err := flat(a.v, true) // (B, HW, C)
	if err != nil {
		return nil, err
	}
	s, err := ops.MatMul(q, k)
	if err != nil {
		return nil, err
	}
	if s, err = mulScalarF32(s, 1/math.Sqrt(float64(C))); err != nil {
		return nil, err
	}
	if s, err = ops.Softmax(s, -1); err != nil {
		return nil, err
	}
	o, err := ops.MatMul(s, v) // (B, HW, C)
	if err != nil {
		return nil, err
	}
	if o, err = o.Transpose(1, 2); err != nil {
		return nil, err
	}
	if o, err = o.Contiguous(); err != nil {
		return nil, err
	}
	if o, err = o.Reshape(B, C, H, W); err != nil {
		return nil, err
	}
	if o, err = a.out.Forward(o); err != nil {
		return nil, err
	}
	return ops.Add(x, o)
}

func (lv *emu35Level) run(x *tensor.Tensor) (*tensor.Tensor, error) {
	var err error
	for i, r := range lv.blocks {
		if x, err = r.forward(x); err != nil {
			return nil, err
		}
		if len(lv.attn) > 0 {
			if x, err = lv.attn[i].forward(x); err != nil {
				return nil, err
			}
		}
	}
	return x, nil
}

func (h *emu35Half) middle(x *tensor.Tensor) (*tensor.Tensor, error) {
	x, err := h.mid1.forward(x)
	if err != nil {
		return nil, err
	}
	if x, err = h.midAttn.forward(x); err != nil {
		return nil, err
	}
	return h.mid2.forward(x)
}

func (h *emu35Half) out(x *tensor.Tensor) (*tensor.Tensor, error) {
	x, err := bdGNSwish(x, h.normG, h.normB)
	if err != nil {
		return nil, err
	}
	return h.convOut.Forward(x)
}

// Latent is quant_conv(encoder(x)) for an image x (1, 3, H, W) in [-1, 1]
// with H and W multiples of the factor: (1, EmbedDim, H/f, W/f) F32.
func (v *Emu35VQ) Latent(x *tensor.Tensor) (*tensor.Tensor, error) {
	if v.enc == nil {
		return nil, fmt.Errorf("emu3.5 vq: the checkpoint has no encoder")
	}
	f := v.Cfg.Factor()
	if x.Rank() != 4 || x.Dim(1) != v.Cfg.InChannels || x.Dim(2)%f != 0 || x.Dim(3)%f != 0 {
		return nil, fmt.Errorf("emu3.5 vq: want (1, %d, H, W) with H, W multiples of %d, got %v", v.Cfg.InChannels, f, x.Shape())
	}
	h := v.enc
	x, err := x.To(v.dev)
	if err != nil {
		return nil, err
	}
	if x, err = h.convIn.Forward(x); err != nil {
		return nil, err
	}
	for l := range h.levels {
		lv := &h.levels[l]
		if x, err = lv.run(x); err != nil {
			return nil, err
		}
		if lv.resample != nil { // pad right and bottom by one, then the stride-2 conv
			if x, err = ops.Pad(x, 3, 0, 1); err != nil {
				return nil, err
			}
			if x, err = ops.Pad(x, 2, 0, 1); err != nil {
				return nil, err
			}
			if x, err = lv.resample.Forward(x); err != nil {
				return nil, err
			}
		}
	}
	if x, err = h.middle(x); err != nil {
		return nil, err
	}
	if x, err = h.out(x); err != nil {
		return nil, err
	}
	return h.quant.Forward(x)
}

// Encode returns the codes (row-major, h·w) of an image x (1, 3, H, W) in
// [-1, 1]: the largest dot product of each latent with the codebook.
func (v *Emu35VQ) Encode(x *tensor.Tensor) ([]int64, int, int, error) {
	z, err := v.Latent(x)
	if err != nil {
		return nil, 0, 0, err
	}
	C, h, w := z.Dim(1), z.Dim(2), z.Dim(3)
	if z, err = z.Reshape(C, h*w); err != nil {
		return nil, 0, 0, err
	}
	if z, err = z.Transpose(0, 1); err != nil {
		return nil, 0, 0, err
	}
	if z, err = z.Contiguous(); err != nil { // (hw, C)
		return nil, 0, 0, err
	}
	bt, err := v.book.Transpose(0, 1)
	if err != nil {
		return nil, 0, 0, err
	}
	if bt, err = bt.Contiguous(); err != nil { // (C, N)
		return nil, 0, 0, err
	}
	codes := make([]int64, 0, h*w)
	const rows = 256 // positions per product: 256 x 131072 F32 is 128 MiB
	for s := 0; s < h*w; s += rows {
		n := min(rows, h*w-s)
		zr, err := narrowContig(z, 0, s, n)
		if err != nil {
			return nil, 0, 0, err
		}
		lg, err := ops.MatMul(zr, bt)
		if err != nil {
			return nil, 0, 0, err
		}
		am, err := ops.Argmax(lg, -1, false)
		if err != nil {
			return nil, 0, 0, err
		}
		if am, err = am.To(device.CPU()); err != nil {
			return nil, 0, 0, err
		}
		if am.DType() != dtype.I64 {
			if am, err = ops.Cast(am, dtype.I64); err != nil {
				return nil, 0, 0, err
			}
		}
		codes = append(codes, tensor.MustSlice[int64](am)...)
	}
	return codes, h, w, nil
}

// Decode turns codes (row-major h·w) into the image (1, 3, h·f, w·f), F32
// in about [-1, 1] (decode_code).
func (v *Emu35VQ) Decode(codes []int64, h, w int) (*tensor.Tensor, error) {
	C := v.Cfg.EmbedDim
	if len(codes) != h*w || h <= 0 || w <= 0 {
		return nil, fmt.Errorf("emu3.5 vq: %d codes for a %d x %d grid", len(codes), h, w)
	}
	zq := make([]float32, C*h*w) // (C, h, w)
	for i, c := range codes {
		if c < 0 || int(c) >= v.Cfg.CodebookSize {
			return nil, fmt.Errorf("emu3.5 vq: code %d out of range", c)
		}
		row := v.Codebook[int(c)*C : (int(c)+1)*C]
		for j, x := range row {
			zq[j*h*w+i] = x
		}
	}
	x, err := tensor.New(zq, []int{1, C, h, w}, v.dev)
	if err != nil {
		return nil, err
	}
	d := v.dec
	if x, err = d.postQuant.Forward(x); err != nil {
		return nil, err
	}
	if x, err = d.convIn.Forward(x); err != nil {
		return nil, err
	}
	if x, err = d.middle(x); err != nil {
		return nil, err
	}
	for l := len(d.levels) - 1; l >= 0; l-- {
		lv := &d.levels[l]
		if x, err = lv.run(x); err != nil {
			return nil, err
		}
		if lv.resample != nil {
			if x, err = ops.UpsampleNearest(x, [2]int{2, 2}); err != nil {
				return nil, err
			}
			if x, err = lv.resample.Forward(x); err != nil {
				return nil, err
			}
		}
	}
	return d.out(x)
}
