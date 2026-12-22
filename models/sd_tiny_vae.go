package models

import (
	"fmt"
	"strconv"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// The tiny autoencoders for live restyling: the same latents as the models'
// own VAEs, from a hundredth of the work.
const (
	TinyVAERepoSD   = "madebyollin/taesd"   // SD 1.x, 2.x, SD-Turbo
	TinyVAERepoSDXL = "madebyollin/taesdxl" // SDXL, SDXL-Turbo
)

// TinyVAE is diffusers' AutoencoderTiny (TAESD): plain 3 x 3 convolutions and
// ReLU, distilled from a VAE. Its latents are the diffusion model's: there is
// no scaling factor, no mean and variance. All layers compute in one type.
type TinyVAE struct {
	// Latent is the latent channels, Factor the pixels per latent.
	Latent, Factor int
	enc, dec       []tinyVAELayer
	dt             dtype.DType
}

// tinyVAELayer is one entry of the encoder's or decoder's Sequential: a
// convolution, a residual block of three, or (both unset) ReLU or the x2
// nearest upsample.
type tinyVAELayer struct {
	conv  *nn.Conv2d
	block *[3]*nn.Conv2d
	up    bool
}

type tinyVAEJSON struct {
	Class     string `json:"_class_name"`
	Act       string `json:"act_fn"`
	Upsample  string `json:"upsample_fn"`
	In        int    `json:"in_channels"`
	Out       int    `json:"out_channels"`
	Latent    int    `json:"latent_channels"`
	EncBlocks []int  `json:"num_encoder_blocks"`
	DecBlocks []int  `json:"num_decoder_blocks"`
	EncCh     []int  `json:"encoder_block_out_channels"`
	DecCh     []int  `json:"decoder_block_out_channels"`
	UpFactor  int    `json:"upsampling_scaling_factor"`
	// Factors other than these would have to be applied around the model.
	Scale *float64 `json:"scaling_factor"`
	Shift float64  `json:"shift_factor"`
}

// LoadTinyVAE loads an AutoencoderTiny repo or folder at wdt: F32, BF16 or
// F16 (the 16-bit types need CUDA).
func LoadTinyVAE(repo string, wdt dtype.DType, dev device.Device) (*TinyVAE, error) {
	if wdt != dtype.F32 && !(device.IsCUDA(dev) && (wdt == dtype.BF16 || wdt == dtype.F16)) {
		return nil, fmt.Errorf("tiny VAE %s: weights in %v on %v: want F32 (BF16, F16: CUDA only)", repo, wdt, dev)
	}
	j := tinyVAEJSON{Act: "relu", Upsample: "nearest", In: 3, Out: 3, Latent: 4, UpFactor: 2,
		EncBlocks: []int{1, 3, 3, 3}, DecBlocks: []int{3, 3, 3, 1}, EncCh: []int{64, 64, 64, 64}, DecCh: []int{64, 64, 64, 64}}
	if err := readRepoJSON(repo, "config.json", &j); err != nil {
		return nil, fmt.Errorf("tiny VAE config: %w", err)
	}
	n := len(j.EncBlocks)
	switch {
	case j.Class != "AutoencoderTiny":
		return nil, fmt.Errorf("tiny VAE %s: a %s, want an AutoencoderTiny", repo, j.Class)
	case j.Act != "relu" || j.Upsample != "nearest" || j.UpFactor != 2 || j.In != 3 || j.Out != 3 || j.Shift != 0 || (j.Scale != nil && *j.Scale != 1):
		return nil, fmt.Errorf("tiny VAE %s: config not supported (%+v)", repo, j)
	case n == 0 || len(j.DecBlocks) != n || len(j.EncCh) != n || len(j.DecCh) != n:
		return nil, fmt.Errorf("tiny VAE %s: %d encoder and %d decoder stages, %d and %d channel counts", repo, n, len(j.DecBlocks), len(j.EncCh), len(j.DecCh))
	}
	w, err := loadComponentSafetensors(repo, "", dev)
	if err != nil {
		return nil, fmt.Errorf("tiny VAE: %w", err)
	}
	v := &TinyVAE{Latent: j.Latent, Factor: 1 << (n - 1), dt: wdt}
	conv := func(name string, in, out, stride int, bias bool) *nn.Conv2d {
		if err != nil {
			return nil
		}
		var c *nn.Conv2d
		if c, err = nn.NewConv2dUninit(in, out, 3, 3, [2]int{stride, stride}, [2]int{1, 1}, bias, wdt, dev); err != nil {
			return nil
		}
		if err = copyExactCast(c.Weight, w, name+".weight"); err != nil || !bias {
			return c
		}
		if wdt != dtype.F32 { // added in F32 by the fused kernel
			if c.Bias, err = tensor.Empty(dtype.F32, []int{out}, dev); err != nil {
				return nil
			}
		}
		err = copyExactCast(c.Bias, w, name+".bias")
		return c
	}
	var ls []tinyVAELayer
	prefix := ""
	name := func() string { return prefix + strconv.Itoa(len(ls)) }
	blocks := func(count, ch int) {
		for range count {
			p := name() + ".conv."
			ls = append(ls, tinyVAELayer{block: &[3]*nn.Conv2d{conv(p+"0", ch, ch, 1, true), conv(p+"2", ch, ch, 1, true), conv(p+"4", ch, ch, 1, true)}})
		}
	}
	prefix = "encoder.layers."
	for i, count := range j.EncBlocks {
		if c := j.EncCh[i]; i == 0 {
			ls = append(ls, tinyVAELayer{conv: conv(name(), j.In, c, 1, true)})
		} else {
			ls = append(ls, tinyVAELayer{conv: conv(name(), c, c, 2, false)})
		}
		blocks(count, j.EncCh[i])
	}
	ls = append(ls, tinyVAELayer{conv: conv(name(), j.EncCh[n-1], j.Latent, 1, true)})
	v.enc, ls, prefix = ls, nil, "decoder.layers."
	ls = append(ls, tinyVAELayer{conv: conv(name(), j.Latent, j.DecCh[0], 1, true)})
	ls = append(ls, tinyVAELayer{}) // ReLU
	for i, count := range j.DecBlocks {
		c := j.DecCh[i]
		blocks(count, c)
		if i < n-1 {
			ls = append(ls, tinyVAELayer{up: true})
			ls = append(ls, tinyVAELayer{conv: conv(name(), c, c, 1, false)})
		} else {
			ls = append(ls, tinyVAELayer{conv: conv(name(), c, j.Out, 1, true)})
		}
	}
	v.dec = ls
	if err != nil {
		return nil, fmt.Errorf("tiny VAE %s: %w", repo, err)
	}
	return v, nil
}

// DType is the type the layers compute in.
func (v *TinyVAE) DType() dtype.DType { return v.dt }

// Encode is the latents (B, Latent, H / Factor, W / Factor) of images (B, 3,
// H, W) in [-1, 1], in F32.
func (v *TinyVAE) Encode(x *tensor.Tensor) (*tensor.Tensor, error) {
	x, err := tinyAffine(x, 0.5, 0.5)
	if err != nil {
		return nil, err
	}
	return v.run(v.enc, x)
}

// Decode is the images (B, 3, H, W), about [-1, 1], of latents (B, Latent,
// H / Factor, W / Factor), in F32.
func (v *TinyVAE) Decode(z *tensor.Tensor) (*tensor.Tensor, error) {
	// tanh(z / 3) · 3
	z, err := tinyAffine(z, 1.0/3, 0)
	if err != nil {
		return nil, err
	}
	if z, err = ops.Tanh(z); err != nil {
		return nil, err
	}
	if z, err = tinyAffine(z, 3, 0); err != nil {
		return nil, err
	}
	x, err := v.run(v.dec, z)
	if err != nil {
		return nil, err
	}
	return tinyAffine(x, 2, -1)
}

// tinyAffine is x·a + b in F32.
func tinyAffine(x *tensor.Tensor, a, b float64) (*tensor.Tensor, error) {
	x, err := castNil(x, dtype.F32)
	if err != nil {
		return nil, err
	}
	return ops.Affine(x, a, b)
}

func (v *TinyVAE) run(ls []tinyVAELayer, x *tensor.Tensor) (*tensor.Tensor, error) {
	var err error
	for i := 0; i < len(ls); i++ {
		if x, err = castNil(x, v.dt); err != nil {
			return nil, err
		}
		switch l := ls[i]; {
		case l.block != nil:
			h := x
			for k, c := range l.block {
				res := x
				if k < 2 {
					res = nil
				}
				if h, err = tinyConvRelu(c, h, res); err != nil {
					return nil, err
				}
			}
			x = h
		case l.conv != nil && i+1 < len(ls) && ls[i+1] == (tinyVAELayer{}):
			x, err = tinyConvRelu(l.conv, x, nil)
			i++
		case l.conv != nil:
			x, err = tinyConv(l.conv, x)
		case l.up:
			x, err = ops.UpsampleNearest(x, [2]int{2, 2})
		default:
			x, err = ops.Relu(x)
		}
		if err != nil {
			return nil, err
		}
	}
	return castNil(x, dtype.F32)
}

// tinyConv is c(x), in F32 after a 16-bit convolution's bias.
func tinyConv(c *nn.Conv2d, x *tensor.Tensor) (*tensor.Tensor, error) {
	if c.Bias == nil || c.Bias.DType() == c.Weight.DType() {
		return c.Forward(x)
	}
	x, err := castNil(x, dtype.F32)
	if err != nil {
		return nil, err
	}
	return c.Forward(x) // casts around the 16-bit convolution
}

// tinyConvRelu is ReLU(c(x) + res) (res nil: ReLU(c(x))), the bias, the
// residual and the ReLU in one pass on CUDA.
func tinyConvRelu(c *nn.Conv2d, x, res *tensor.Tensor) (*tensor.Tensor, error) {
	if device.IsCUDA(x.Device()) && (x.Dim(2)*x.Dim(3))%4 == 0 {
		h, err := ops.Conv2d(x, c.Weight, nil, [2]int{1, 1}, [2]int{1, 1})
		if err != nil {
			return nil, err
		}
		return ops.SDBiasRelu(h, c.Bias, res)
	}
	h, err := c.Forward(x)
	if err != nil {
		return nil, err
	}
	if res != nil {
		if h, err = ops.Add(h, res); err != nil {
			return nil, err
		}
	}
	return ops.Relu(h)
}

// sdImageEncoder makes an edit's latents: the VAE's encoder or a TinyVAE.
type sdImageEncoder interface {
	// encodeImage is the latents of x (1, 3, h, w) in [-1, 1], as the UNet
	// takes them (1, C, h / f, w / f), in F32; scale is the VAE's scaling
	// factor.
	encodeImage(x *tensor.Tensor, scale float32) (*tensor.Tensor, error)
	Parameters() []*tensor.Tensor
}

func (v *TinyVAE) encodeImage(x *tensor.Tensor, _ float32) (*tensor.Tensor, error) {
	return v.Encode(x)
}

// Parameters are the weights of both halves.
func (v *TinyVAE) Parameters() []*tensor.Tensor {
	var ps []*tensor.Tensor
	for _, l := range append(v.enc[:len(v.enc):len(v.enc)], v.dec...) {
		if l.conv != nil {
			ps = append(ps, l.conv.Parameters()...)
		}
		if l.block != nil {
			for _, c := range l.block {
				ps = append(ps, c.Parameters()...)
			}
		}
	}
	return ps
}

// sdEncoder is the encoder of a pipeline with an optional tiny VAE (nil
// without either).
func sdEncoder(tiny *TinyVAE, enc *VAEEncoder) sdImageEncoder {
	if tiny != nil {
		return tiny
	}
	if enc != nil {
		return enc
	}
	return nil
}

// sdDecode is the picture (1, 3, H, W) of a UNet's latents.
func sdDecode(gs *sdGraphs, tiny *TinyVAE, vae *VAEDecoder, latent *tensor.Tensor, scale float32) (*tensor.Tensor, error) {
	if tiny != nil {
		return gs.run("decode", sdState(tiny.Parameters()), func(in []*tensor.Tensor) (*tensor.Tensor, error) { return tiny.Decode(in[0]) }, latent)
	}
	latent, err := castNil(latent, vae.ConvIn.Weight.DType())
	if err != nil {
		return nil, err
	}
	if gs == nil || latent.DType() != dtype.F32 || scale == 0 {
		return vae.DecodeWithScaling(latent, scale)
	}
	return gs.run("decode", sdState(vae.Parameters(), scale), func(in []*tensor.Tensor) (*tensor.Tensor, error) {
		z, err := ops.Affine(in[0], 1/float64(scale), 0)
		if err != nil {
			return nil, err
		}
		return vae.Decode(z)
	}, latent)
}

// checkTinyVAE checks v against a pipeline's UNet and pixels per latent.
func checkTinyVAE(v *TinyVAE, unet *SDUNet, factor int) error {
	if factor == 0 {
		factor = 8
	}
	if v != nil && (v.Latent != unet.Cfg.OutChannels || v.Factor != factor) {
		return fmt.Errorf("tiny VAE: %d latent channels at 1/%d, the pipeline has %d at 1/%d", v.Latent, v.Factor, unet.Cfg.OutChannels, factor)
	}
	return nil
}

// SetTinyVAE encodes and decodes pictures with v instead of the pipeline's
// VAE (nil: the VAE again).
func (s *StableDiffusion) SetTinyVAE(v *TinyVAE) error {
	if err := checkTinyVAE(v, s.UNet, s.LatentScale); err != nil {
		return err
	}
	s.tiny = v
	return nil
}

// SetTinyVAE is StableDiffusion.SetTinyVAE for SDXL.
func (s *StableDiffusionXL) SetTinyVAE(v *TinyVAE) error {
	if err := checkTinyVAE(v, s.UNet, s.LatentScale); err != nil {
		return err
	}
	s.tiny = v
	return nil
}

// SetTinyVAE is StableDiffusion.SetTinyVAE for the session's pipeline.
func (r *Restyler) SetTinyVAE(v *TinyVAE) error {
	if r.sdxl != nil {
		return r.sdxl.SetTinyVAE(v)
	}
	return r.sd.SetTinyVAE(v)
}
