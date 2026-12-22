package models

import (
	"fmt"
	"os"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// sdMixed reports whether an SD UNet, ControlNet or VAE asked for at wdt on
// dev computes only its convolutions and GEMMs in 16 bits: the residual streams,
// norms, biases and time embedding stay F32, so the blocks run on the fused
// kernels (sd_perf.go) and nothing but a layer's own input and output is
// rounded to 16 bits. LIGHT_SD_MIXED=0 keeps everything in BF16, as on the
// devices without those kernels; F16 runs only this way (its range, 65504,
// does not hold every stream).
func sdMixed(wdt dtype.DType, dev device.Device) bool {
	return (wdt == dtype.F16 || wdt == dtype.BF16 && os.Getenv("LIGHT_SD_MIXED") != "0") && ops.SDFlashOK(64, dev)
}

// sdBuildDType is the type layers are built at before f32Streams: wdt, but
// BF16 for sdMixed's F16 (some constructors take F16 for "not set").
func sdBuildDType(wdt dtype.DType, dev device.Device) dtype.DType {
	if wdt == dtype.F16 && sdMixed(wdt, dev) {
		return dtype.BF16
	}
	return wdt
}

// setWeights sets the weights' type, F16 included.
func (c *SDUNetConfig) setWeights(wdt dtype.DType) {
	c.WeightDType, c.F16Weights = wdt, wdt == dtype.F16
}

// sdWeightDType checks the type asked for an SD model's weights on dev.
func sdWeightDType(wdt dtype.DType, dev device.Device) error {
	if wdt == dtype.F32 || wdt == dtype.BF16 || sdMixed(wdt, dev) {
		return nil
	}
	return fmt.Errorf("SD weights in %v on %v: want F32 or BF16 (F16: CUDA only)", wdt, dev)
}

// sdToF32 gives freshly built layers F32 tensors, and the convolutions and
// GEMMs weights of type wdt, before a loader fills them. It keeps the first
// error.
type sdToF32 struct {
	wdt dtype.DType
	dev device.Device
	err error
}

func (s *sdToF32) tensors(ts ...**tensor.Tensor) { s.as(dtype.F32, ts...) }

func (s *sdToF32) as(dt dtype.DType, ts ...**tensor.Tensor) {
	for _, t := range ts {
		if s.err != nil || *t == nil || (*t).DType() == dt {
			continue
		}
		*t, s.err = tensor.Empty(dt, (*t).Shape().Dims(), s.dev)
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

// conv16, linear16 leave only the bias in F32.
func (s *sdToF32) conv16(cs ...*nn.Conv2d) {
	for _, c := range cs {
		if c != nil {
			s.as(s.wdt, &c.Weight)
			s.tensors(&c.Bias)
		}
	}
}

func (s *sdToF32) linear16(ls ...*nn.Linear) {
	for _, l := range ls {
		if l != nil {
			s.as(s.wdt, &l.W)
			s.tensors(&l.B)
		}
	}
}

func (s *sdToF32) resnets(rs ...*resnetBlock2D) {
	for _, r := range rs {
		s.groupNorm(r.N1)
		s.groupNorm(r.N2)
		s.linear(r.TimeEmbProj)
		s.conv16(r.Conv1, r.Conv2, r.ConvShortcut)
	}
}

func (s *sdToF32) transformers(ts ...*transformer2DModel) {
	for _, t := range ts {
		s.groupNorm(t.GN)
		s.linear16(t.ProjIn, t.ProjOut)
		for _, b := range t.Blocks {
			s.layerNorm(b.N1)
			s.layerNorm(b.N2)
			s.layerNorm(b.N3)
			for _, a := range []*nn.CrossAttention{b.Attn1, b.Attn2} {
				s.linear16(a.QProj, a.KProj, a.VProj, a.OProj)
			}
			s.linear16(b.FF.GEGLU.Proj, b.FF.Out)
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

// f32Streams turns a BF16 UNet just built into one of sdMixed's at wdt.
func (m *SDUNet) f32Streams(wdt dtype.DType, dev device.Device) error {
	s := &sdToF32{wdt: wdt, dev: dev}
	s.conv(m.ConvIn, m.ConvOut)
	s.linear(m.TimeEmbed1, m.TimeEmbed2, m.AddEmbed1, m.AddEmbed2)
	s.groupNorm(m.NormOut)
	for _, b := range m.DownBlocks {
		if b.CA != nil {
			s.resnets(b.CA.Resnets...)
			s.transformers(b.CA.Attns...)
			if d := b.CA.Downsample; d != nil {
				s.conv16(d.Conv)
			}
		} else {
			s.resnets(b.Plain.Resnets...)
			if d := b.Plain.Downsample; d != nil {
				s.conv16(d.Conv)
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
				s.conv16(u.Conv)
			}
		} else {
			s.resnets(b.Plain.Resnets...)
			if u := b.Plain.Upsample; u != nil {
				s.conv16(u.Conv)
			}
		}
	}
	return s.err
}

// f32Streams is SDUNet.f32Streams for the decoder.
func (v *VAEDecoder) f32Streams(wdt dtype.DType, dev device.Device) error {
	s := &sdToF32{wdt: wdt, dev: dev}
	s.conv(v.PostQuantConv, v.ConvIn, v.ConvOut)
	s.groupNorm(v.NormOut)
	s.vaeMid(v.Mid)
	for _, b := range v.Up {
		s.resnets(b.Resnets...)
		if b.Up != nil {
			s.conv16(b.Up.Conv)
		}
	}
	return s.err
}

// f32Streams is SDUNet.f32Streams for the encoder.
func (e *VAEEncoder) f32Streams(wdt dtype.DType, dev device.Device) error {
	s := &sdToF32{wdt: wdt, dev: dev}
	s.conv(e.ConvIn, e.ConvOut, e.QuantConv)
	s.groupNorm(e.NormOut)
	s.vaeMid(e.Mid)
	for _, b := range e.Down {
		s.resnets(b.Resnets...)
		s.conv16(b.Down)
	}
	return s.err
}
