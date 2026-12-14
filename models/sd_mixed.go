package models

import (
	"fmt"
	"os"

	"light/device"
	"light/dtype"
	"light/nn"
	"light/ops"
	"light/tensor"
)

// sdMixed reports whether an SD UNet, ControlNet or VAE asked for at wdt on
// dev computes only its convolutions and GEMMs in BF16: the residual streams,
// norms, biases and time embedding stay F32, so the blocks run on the fused
// kernels (sd_perf.go) and nothing but a layer's own input and output is
// rounded to 16 bits. LIGHT_SD_MIXED=0 keeps everything in BF16, as on the
// devices without those kernels.
func sdMixed(wdt dtype.DType, dev device.Device) bool {
	return wdt == dtype.BF16 && os.Getenv("LIGHT_SD_MIXED") != "0" && ops.SDFlashOK(64, dev)
}

// sdWeightDType checks the type asked for an SD model's weights. F16 is an
// error: SDUNetConfig takes it, its type's zero value, for "not set", which
// once made an F32 UNet out of it without a word.
func sdWeightDType(wdt dtype.DType) error {
	if wdt != dtype.F32 && wdt != dtype.BF16 {
		return fmt.Errorf("SD weights in %v: want F32 or BF16", wdt)
	}
	return nil
}

// sdToF32 gives freshly built layers F32 tensors, before a loader fills them.
// It keeps the first error.
type sdToF32 struct {
	dev device.Device
	err error
}

func (s *sdToF32) tensors(ts ...**tensor.Tensor) {
	for _, t := range ts {
		if s.err != nil || *t == nil || (*t).DType() == dtype.F32 {
			continue
		}
		*t, s.err = tensor.Empty(dtype.F32, (*t).Shape().Dims(), s.dev)
	}
}

func (s *sdToF32) groupNorm(n *nn.GroupNorm) {
	if n != nil {
		s.tensors(&n.Gamma, &n.Beta)
	}
}

func (s *sdToF32) layerNorm(n *nn.LayerNorm) {
	if n != nil {
		s.tensors(&n.Gamma, &n.Beta)
	}
}

// linear makes l all F32.
func (s *sdToF32) linear(ls ...*nn.Linear) {
	for _, l := range ls {
		if l == nil || s.err != nil {
			continue
		}
		w := l.W
		if s.tensors(&w); s.err == nil {
			s.err = l.SetWeight(w)
		}
		s.tensors(&l.B)
	}
}

// conv makes c all F32.
func (s *sdToF32) conv(cs ...*nn.Conv2d) {
	for _, c := range cs {
		if c != nil {
			s.tensors(&c.Weight, &c.Bias)
		}
	}
}

// convBias, linearBias leave the weight in BF16.
func (s *sdToF32) convBias(cs ...*nn.Conv2d) {
	for _, c := range cs {
		if c != nil {
			s.tensors(&c.Bias)
		}
	}
}

func (s *sdToF32) linearBias(ls ...*nn.Linear) {
	for _, l := range ls {
		if l != nil {
			s.tensors(&l.B)
		}
	}
}

func (s *sdToF32) resnets(rs ...*resnetBlock2D) {
	for _, r := range rs {
		s.groupNorm(r.N1)
		s.groupNorm(r.N2)
		s.linear(r.TimeEmbProj)
		s.convBias(r.Conv1, r.Conv2, r.ConvShortcut)
	}
}

func (s *sdToF32) transformers(ts ...*transformer2DModel) {
	for _, t := range ts {
		s.groupNorm(t.GN)
		s.linearBias(t.ProjIn, t.ProjOut)
		for _, b := range t.Blocks {
			s.layerNorm(b.N1)
			s.layerNorm(b.N2)
			s.layerNorm(b.N3)
			for _, a := range []*nn.CrossAttention{b.Attn1, b.Attn2} {
				s.linearBias(a.QProj, a.KProj, a.VProj, a.OProj)
			}
			s.linearBias(b.FF.GEGLU.Proj, b.FF.Out)
		}
	}
}

func (s *sdToF32) vaeMid(m *vaeMidBlock) {
	s.resnets(m.R0, m.R1)
	if a := m.Attn; a != nil {
		s.groupNorm(a.GN)
		s.linear(a.ToQ, a.ToK, a.ToV, a.ToOut)
		if s.err == nil {
			a.scale, s.err = ops.Cast(a.scale, dtype.F32)
		}
	}
}

// f32Streams turns a BF16 UNet just built into one of sdMixed's.
func (m *SDUNet) f32Streams(dev device.Device) error {
	s := &sdToF32{dev: dev}
	s.conv(m.ConvIn, m.ConvOut)
	s.linear(m.TimeEmbed1, m.TimeEmbed2, m.AddEmbed1, m.AddEmbed2)
	s.groupNorm(m.NormOut)
	for _, b := range m.DownBlocks {
		if b.CA != nil {
			s.resnets(b.CA.Resnets...)
			s.transformers(b.CA.Attns...)
			if d := b.CA.Downsample; d != nil {
				s.convBias(d.Conv)
			}
		} else {
			s.resnets(b.Plain.Resnets...)
			if d := b.Plain.Downsample; d != nil {
				s.convBias(d.Conv)
			}
		}
	}
	s.resnets(m.Mid.R0, m.Mid.R1)
	s.transformers(m.Mid.Attn)
	for _, b := range m.UpBlocks {
		if b.CA != nil {
			s.resnets(b.CA.Resnets...)
			s.transformers(b.CA.Attns...)
			if u := b.CA.Upsample; u != nil {
				s.convBias(u.Conv)
			}
		} else {
			s.resnets(b.Plain.Resnets...)
			if u := b.Plain.Upsample; u != nil {
				s.convBias(u.Conv)
			}
		}
	}
	return s.err
}

// f32Streams is SDUNet.f32Streams for the decoder.
func (v *VAEDecoder) f32Streams(dev device.Device) error {
	s := &sdToF32{dev: dev}
	s.conv(v.PostQuantConv, v.ConvIn, v.ConvOut)
	s.groupNorm(v.NormOut)
	s.vaeMid(v.Mid)
	for _, b := range v.Up {
		s.resnets(b.Resnets...)
		if b.Up != nil {
			s.convBias(b.Up.Conv)
		}
	}
	return s.err
}

// f32Streams is SDUNet.f32Streams for the encoder.
func (e *VAEEncoder) f32Streams(dev device.Device) error {
	s := &sdToF32{dev: dev}
	s.conv(e.ConvIn, e.ConvOut, e.QuantConv)
	s.groupNorm(e.NormOut)
	s.vaeMid(e.Mid)
	for _, b := range e.Down {
		s.resnets(b.Resnets...)
		s.convBias(b.Down)
	}
	return s.err
}
