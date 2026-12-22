package models

import (
	"fmt"
	"strconv"

	"github.com/sushvibez/light/autograd"
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// SDControlNet is diffusers' ControlNetModel for SD 1.x / SDXL: a copy of
// the UNet's encoder half (conv_in, time / addition embeddings, down and
// mid blocks) whose input is the noisy latent plus an embedded control
// image (controlnet_cond_embedding: 3 x 3 convolutions with SiLU, stride 2
// down to the latent size), and one zero-initialised 1 x 1 convolution per
// UNet skip connection and for the mid block. The outputs, times the
// conditioning scale, are added into the UNet (SDUNet.ForwardControl).
type SDControlNet struct {
	Cfg      SDUNetConfig
	base     *SDUNet      // noUp: the encoder half
	condIn   *nn.Conv2d   // controlnet_cond_embedding.conv_in
	condBlks []*nn.Conv2d // controlnet_cond_embedding.blocks
	condOut  *nn.Conv2d   // controlnet_cond_embedding.conv_out
	down     []*nn.Conv2d // controlnet_down_blocks
	mid      *nn.Conv2d   // controlnet_mid_block
}

// LoadSDControlNet loads a ControlNetModel folder (config.json + safetensors,
// e.g. lllyasviel/sd-controlnet-canny or diffusers/controlnet-canny-sdxl-1.0)
// at wdt.
func LoadSDControlNet(repo string, wdt dtype.DType, dev device.Device) (*SDControlNet, error) {
	return loadSDControlNetDir(repo, "", wdt, dev)
}

func loadSDControlNetDir(repo, subdir string, wdt dtype.DType, dev device.Device) (*SDControlNet, error) {
	if err := sdWeightDType(wdt, dev); err != nil {
		return nil, err
	}
	file := "config.json"
	if subdir != "" {
		file = subdir + "/config.json"
	}
	var j sdUNetJSON
	if err := readRepoJSON(repo, file, &j); err != nil {
		return nil, fmt.Errorf("controlnet config: %w", err)
	}
	if j.GlobalPool {
		return nil, fmt.Errorf("controlnet: global_pool_conditions not supported")
	}
	if j.CondChannelOrder != "" && j.CondChannelOrder != "rgb" {
		return nil, fmt.Errorf("controlnet: conditioning channel order %s not supported", j.CondChannelOrder)
	}
	cfg, err := j.config()
	if err != nil {
		return nil, fmt.Errorf("controlnet: %w", err)
	}
	cfg.InChannels, cfg.noUp = j.InChannels, true
	if cfg.InChannels == 0 {
		cfg.InChannels = 4
	}
	cfg.setWeights(wdt)
	w, err := loadComponentSafetensors(repo, subdir, dev)
	if err != nil {
		return nil, err
	}
	base, err := loadSDUNetWeights(cfg, w, dev)
	if err != nil {
		return nil, fmt.Errorf("controlnet: %w", err)
	}
	c := &SDControlNet{Cfg: cfg, base: base}
	// The control-image embedding and the zero convolutions take the
	// encoder copy's dtype, which is what DType reports and what callers
	// cast the inputs to: F32 in 16 bits too where only its blocks'
	// convolutions and GEMMs are 16-bit (sdMixed).
	cdt := c.DType()
	var lerr error
	conv := func(name string, in, out, k, stride, pad int) *nn.Conv2d {
		if lerr != nil {
			return nil
		}
		m, err := nn.NewConv2dUninit(in, out, k, k, [2]int{stride, stride}, [2]int{pad, pad}, true, cdt, dev)
		if err != nil {
			lerr = err
			return nil
		}
		if lerr = copyExactCast(m.Weight, w, name+".weight"); lerr == nil {
			lerr = copyExactCast(m.Bias, w, name+".bias")
		}
		return m
	}
	ce := j.CondEmbedOut
	if len(ce) == 0 {
		ce = []int{16, 32, 96, 256}
	}
	cc := j.CondChannels
	if cc == 0 {
		cc = 3
	}
	c.condIn = conv("controlnet_cond_embedding.conv_in", cc, ce[0], 3, 1, 1)
	for i := range len(ce) - 1 {
		k := 2 * i
		c.condBlks = append(c.condBlks,
			conv("controlnet_cond_embedding.blocks."+strconv.Itoa(k), ce[i], ce[i], 3, 1, 1),
			conv("controlnet_cond_embedding.blocks."+strconv.Itoa(k+1), ce[i], ce[i+1], 3, 2, 1))
	}
	c.condOut = conv("controlnet_cond_embedding.conv_out", ce[len(ce)-1], cfg.BlockOutChannels[0], 3, 1, 1)
	// One 1 x 1 projection per skip connection, in the UNet's order.
	bOC := cfg.BlockOutChannels
	chans := []int{bOC[0]}
	for i, ch := range bOC {
		for range cfg.LayersPerBlock {
			chans = append(chans, ch)
		}
		if i < len(bOC)-1 {
			chans = append(chans, ch)
		}
	}
	for i, ch := range chans {
		c.down = append(c.down, conv("controlnet_down_blocks."+strconv.Itoa(i), ch, ch, 1, 1, 0))
	}
	c.mid = conv("controlnet_mid_block", bOC[len(bOC)-1], bOC[len(bOC)-1], 1, 1, 0)
	if lerr != nil {
		return nil, fmt.Errorf("controlnet: %w", lerr)
	}
	return c, nil
}

// DType is the weight storage dtype (activations follow it).
func (c *SDControlNet) DType() dtype.DType { return c.base.ConvIn.Weight.DType() }

// Forward is ControlNetModel.forward (guess_mode off): the noisy latent
// (B, 4, h, w), the sinusoidal timestep embedding, the text context (and
// SDXL's addition embedding), and the control image (B, 3, h·s, w·s) in
// [0, 1]. It returns the down residuals (one per UNet skip) and the mid
// residual, each times scale.
func (c *SDControlNet) Forward(latent, timestepEmb, ctx, addEmb, cond *tensor.Tensor, scale float32) ([]*tensor.Tensor, *tensor.Tensor, error) {
	m := c.base
	temb, err := m.embed(timestepEmb, addEmb)
	if err != nil {
		return nil, nil, err
	}
	h, err := m.ConvIn.Forward(latent)
	if err != nil {
		return nil, nil, err
	}
	e, err := c.condIn.Forward(cond)
	if err != nil {
		return nil, nil, err
	}
	if e, err = autograd.SiLU(e); err != nil {
		return nil, nil, err
	}
	for _, b := range c.condBlks {
		if e, err = b.Forward(e); err != nil {
			return nil, nil, err
		}
		if e, err = autograd.SiLU(e); err != nil {
			return nil, nil, err
		}
	}
	if e, err = c.condOut.Forward(e); err != nil {
		return nil, nil, err
	}
	if h, err = autograd.Add(h, e); err != nil {
		return nil, nil, fmt.Errorf("controlnet: control image embedding %v vs latent features %v: %w", e.Shape(), h.Shape(), err)
	}
	skips := []*tensor.Tensor{h}
	for i := range m.DownBlocks {
		var bs []*tensor.Tensor
		if h, bs, err = m.DownBlocks[i].forward(h, temb, ctx); err != nil {
			return nil, nil, fmt.Errorf("controlnet down block %d: %w", i, err)
		}
		skips = append(skips, bs...)
	}
	if h, err = m.Mid.forward(h, temb, ctx); err != nil {
		return nil, nil, err
	}
	if len(skips) != len(c.down) {
		return nil, nil, fmt.Errorf("controlnet: %d skips for %d projections", len(skips), len(c.down))
	}
	times := func(y *tensor.Tensor) (*tensor.Tensor, error) { return ops.Affine(y, float64(scale), 0) }
	if h.DType() != dtype.F32 {
		s, err := tensor.New([]float32{scale}, []int{1}, h.Device())
		if err != nil {
			return nil, nil, err
		}
		if s, err = ops.Cast(s, h.DType()); err != nil {
			return nil, nil, err
		}
		times = func(y *tensor.Tensor) (*tensor.Tensor, error) { return autograd.Mul(y, s) }
	}
	out := make([]*tensor.Tensor, len(skips))
	for i, x := range skips {
		y, err := c.down[i].Forward(x)
		if err != nil {
			return nil, nil, err
		}
		if out[i], err = times(y); err != nil {
			return nil, nil, err
		}
	}
	mid, err := c.mid.Forward(h)
	if err != nil {
		return nil, nil, err
	}
	if mid, err = times(mid); err != nil {
		return nil, nil, err
	}
	return out, mid, nil
}
