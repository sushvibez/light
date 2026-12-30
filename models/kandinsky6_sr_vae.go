package models

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// Kandinsky 6.0 VSR's K-VAE (diffusers' Kandinsky6SRVAE): a causal 3-D VAE
// with 64 latent channels, 16x in space and 4x in time. Channel RMS norms
// (the decoder's modulated by the latents, as CogVideoX's spatial norm);
// downsamplers add a strided 3 x 3 conv to a pixel-unshuffle average (and in
// time causal convs to a frame-pair average, the first frame kept);
// upsamplers repeat frames (the first once) and pixels with conv residuals.
// Videos run in diffusers' segments (17 then 16 frames; 1 + 4 then 4 latent
// frames) with each causal conv's leftover frames carried to the next.

// Kandinsky6SRVAEConfig is the VAE's config: diffusers' names or the
// release's original keys (ch, ch_mult, ...).
type Kandinsky6SRVAEConfig struct {
	InChannels    int
	OutChannels   int
	Latent        int
	EncChannels   []int
	DecChannels   []int
	Layers        int
	TemporalRatio int
	TemporalStart int
	ScalingFactor float64
}

// ReadKandinsky6SRVAEConfig reads <dir>/config.json.
func ReadKandinsky6SRVAEConfig(dir string) (Kandinsky6SRVAEConfig, error) {
	c := Kandinsky6SRVAEConfig{InChannels: 3, OutChannels: 3, Latent: 64, EncChannels: []int{16, 128, 256, 512, 1024},
		DecChannels: []int{16, 256, 512, 1024, 2048}, Layers: 2, TemporalRatio: 4, TemporalStart: 1, ScalingFactor: 0.910344004631042}
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return c, err
	}
	var r struct {
		In            *int     `json:"in_channels"`
		Out2          *int     `json:"out_channels"`
		Latent        *int     `json:"latent_channels"`
		Z             *int     `json:"z_channels"`
		Enc           []int    `json:"encoder_block_out_channels"`
		Dec           []int    `json:"decoder_block_out_channels"`
		Layers        *int     `json:"layers_per_block"`
		NumRes        *int     `json:"num_res_blocks"`
		TRatio        *int     `json:"temporal_compression_ratio"`
		TRatio2       *int     `json:"temporal_compress_times"`
		TStart        *int     `json:"temporal_compression_start_level"`
		TStart2       *int     `json:"temporal_compress_start_level"`
		Scale         *float64 `json:"scaling_factor"`
		Ch            *float64 `json:"ch"`
		DecCh         *float64 `json:"decoder_ch"`
		NormType      string   `json:"norm_type"`
		Downsample    *int     `json:"downsample_version"`
		SpatialFactor *int     `json:"spatial_factor"`
	}
	if err := json.Unmarshal(raw, &r); err != nil {
		return c, fmt.Errorf("kandinsky6 sr vae config: %w", err)
	}
	var mult struct {
		ChMult    []float64 `json:"ch_mult"`
		DecChMult []float64 `json:"decoder_ch_mult"`
	}
	_ = json.Unmarshal(raw, &mult)
	set := func(dst *int, srcs ...*int) {
		for _, s := range srcs {
			if s != nil {
				*dst = *s
				return
			}
		}
	}
	set(&c.InChannels, r.In)
	set(&c.OutChannels, r.Out2)
	set(&c.Latent, r.Latent, r.Z)
	set(&c.Layers, r.Layers, r.NumRes)
	set(&c.TemporalRatio, r.TRatio, r.TRatio2)
	set(&c.TemporalStart, r.TStart, r.TStart2)
	if r.Scale != nil {
		c.ScalingFactor = *r.Scale
	}
	scaled := func(ch *float64, m []float64) []int {
		out := make([]int, len(m))
		for i, v := range m {
			out[i] = int(*ch * v)
		}
		return out
	}
	switch {
	case r.Enc != nil:
		c.EncChannels = r.Enc
	case r.Ch != nil && mult.ChMult != nil:
		c.EncChannels = scaled(r.Ch, mult.ChMult)
	}
	switch {
	case r.Dec != nil:
		c.DecChannels = r.Dec
	case r.DecCh != nil && mult.DecChMult != nil:
		c.DecChannels = scaled(r.DecCh, mult.DecChMult)
	}
	if r.NormType != "" && r.NormType != "rms_norm" || r.Downsample != nil && *r.Downsample != 2 {
		return c, fmt.Errorf("kandinsky6 sr vae: norm_type %q, downsample_version %v not supported", r.NormType, r.Downsample)
	}
	if len(c.EncChannels) != len(c.DecChannels) || len(c.EncChannels) < 2 || c.TemporalRatio < 1 || c.TemporalRatio&(c.TemporalRatio-1) != 0 {
		return c, fmt.Errorf("kandinsky6 sr vae: unsupported config %+v", c)
	}
	if r.SpatialFactor != nil && *r.SpatialFactor != 1<<(len(c.EncChannels)-1) {
		return c, fmt.Errorf("kandinsky6 sr vae: spatial_factor %d with %d levels", *r.SpatialFactor, len(c.EncChannels))
	}
	return c, nil
}

// k6vConv is a convolution: causal in time (kT − 1 frames in front: copies
// of the first frame in a stream's first segment, the frames the previous
// segment left over after) or a plain one (kT = 1, or not causal).
type k6vConv struct {
	c      *wanConv
	kT, sT int
	causal bool
}

// k6vStream is one encode or decode pass's state across segments.
type k6vStream struct {
	first bool
	cache map[*k6vConv]*tensor.Tensor
}

func (c *k6vConv) forward(x *tensor.Tensor, s *k6vStream) (*tensor.Tensor, error) {
	if !c.causal || c.kT == 1 {
		return c.c.conv(x)
	}
	var in *tensor.Tensor
	var err error
	if s.first {
		first, err := narrowContig(x, 2, 0, 1)
		if err != nil {
			return nil, err
		}
		parts := make([]*tensor.Tensor, 0, c.kT)
		for range c.kT - 1 {
			parts = append(parts, first)
		}
		in, err = ops.Concat(append(parts, x), 2)
		if err != nil {
			return nil, err
		}
	} else if prev := s.cache[c]; prev != nil {
		if in, err = ops.Concat([]*tensor.Tensor{prev, x}, 2); err != nil {
			return nil, err
		}
	} else {
		in = x
	}
	L := in.Dim(2)
	if L < c.kT {
		return nil, fmt.Errorf("kandinsky6 sr vae: %d frames for a temporal kernel of %d", L, c.kT)
	}
	used := ((L-c.kT)/c.sT + 1) * c.sT
	if used < L {
		if s.cache[c], err = narrowContig(in, 2, used, L-used); err != nil {
			return nil, err
		}
	} else {
		s.cache[c] = nil
	}
	return c.c.conv(in)
}

// k6vNorm is the channel RMS norm (gamma), modulated by the latents when
// ConvY is set: norm(x)·conv_y(zq) + conv_b(zq).
type k6vNorm struct {
	Gamma        *tensor.Tensor
	ConvY, ConvB *k6vConv
}

func (n *k6vNorm) forward(x, zq *tensor.Tensor, s *k6vStream) (*tensor.Tensor, error) {
	y, err := chanRMS(x, n.Gamma)
	if err != nil || n.ConvY == nil {
		return y, err
	}
	T, H, W := x.Dim(2), x.Dim(3), x.Dim(4)
	var z *tensor.Tensor
	if s.first {
		zf, err := narrowContig(zq, 2, 0, 1)
		if err != nil {
			return nil, err
		}
		if zf, err = cogNearest(zf, 1, H, W); err != nil {
			return nil, err
		}
		z = zf
		if zq.Dim(2) > 1 {
			zr, err := narrowContig(zq, 2, 1, zq.Dim(2)-1)
			if err != nil {
				return nil, err
			}
			if zr, err = cogNearest(zr, T-1, H, W); err != nil {
				return nil, err
			}
			if z, err = ops.Concat([]*tensor.Tensor{zf, zr}, 2); err != nil {
				return nil, err
			}
		}
	} else if z, err = cogNearest(zq, T, H, W); err != nil {
		return nil, err
	}
	a, err := n.ConvY.forward(z, s)
	if err != nil {
		return nil, err
	}
	b, err := n.ConvB.forward(z, s)
	if err != nil {
		return nil, err
	}
	if y, err = ops.Mul(y, a); err != nil {
		return nil, err
	}
	return ops.Add(y, b)
}

type k6vRes struct {
	Norm1, Norm2 k6vNorm
	Conv1, Conv2 *k6vConv
	Shortcut     *k6vConv // 1 x 1 x 1, nil when in == out
}

func (r *k6vRes) forward(x, zq *tensor.Tensor, s *k6vStream) (*tensor.Tensor, error) {
	h, err := r.Norm1.forward(x, zq, s)
	if err == nil {
		h, err = ops.SiLU(h)
	}
	if err == nil {
		h, err = r.Conv1.forward(h, s)
	}
	if err == nil {
		h, err = r.Norm2.forward(h, zq, s)
	}
	if err == nil {
		h, err = ops.SiLU(h)
	}
	if err == nil {
		h, err = r.Conv2.forward(h, s)
	}
	if err != nil {
		return nil, err
	}
	if r.Shortcut != nil {
		if x, err = r.Shortcut.forward(x, s); err != nil {
			return nil, err
		}
	}
	return ops.Add(x, h)
}

// k6vDown is Kandinsky6SRDownsample.
type k6vDown struct {
	Spatial, Linear *k6vConv
	Temporal        [2]*k6vConv // nil without time compression
}

// pairMean averages pairs along axis ax of x reshaped to dims (the pair
// axis right after ax).
func pairMean(x *tensor.Tensor, dims []int, ax int) (*tensor.Tensor, error) {
	y, err := x.Contiguous()
	if err != nil {
		return nil, err
	}
	if y, err = y.Reshape(dims...); err != nil {
		return nil, err
	}
	return ops.Mean(y, ops.ReduceOptions{Axes: []int{ax}})
}

func (d *k6vDown) forward(x *tensor.Tensor, s *k6vStream) (*tensor.Tensor, error) {
	C, T, H, W := x.Dim(1), x.Dim(2), x.Dim(3), x.Dim(4)
	h, w := H/2, W/2
	// Pixel-unshuffle, averaged over the sub-pixel column: channel 2c + i is
	// the mean over j of x[c, 2y + i, 2x + j].
	u, err := pairMean(x, []int{C, T, h, 2, w, 2}, 5)
	if err != nil {
		return nil, err
	}
	if u, err = permuteContig(u, 0, 3, 1, 2, 4); err != nil {
		return nil, err
	}
	if u, err = u.Reshape(1, 2*C, T, h, w); err != nil {
		return nil, err
	}
	y, err := d.Spatial.forward(x, s)
	if err != nil {
		return nil, err
	}
	if y, err = ops.Add(y, u); err != nil {
		return nil, err
	}
	if d.Temporal[0] == nil {
		return d.Linear.forward(y, s)
	}
	// Frame-pair averages (a stream's first frame on its own).
	C2 := 2 * C
	var pooled *tensor.Tensor
	src := y
	if s.first && T > 1 {
		if src, err = narrowContig(y, 2, 1, T-1); err != nil {
			return nil, err
		}
	} else if s.first {
		src = nil
	}
	if src != nil {
		n := src.Dim(2)
		if n%2 != 0 {
			return nil, fmt.Errorf("kandinsky6 sr vae: %d frames to pair", n)
		}
		if pooled, err = pairMean(src, []int{C2, n / 2, 2, h * w}, 2); err != nil {
			return nil, err
		}
		if pooled, err = pooled.Reshape(1, C2, n/2, h, w); err != nil {
			return nil, err
		}
	}
	if s.first {
		first, err := narrowContig(y, 2, 0, 1)
		if err != nil {
			return nil, err
		}
		if pooled == nil {
			pooled = first
		} else if pooled, err = ops.Concat([]*tensor.Tensor{first, pooled}, 2); err != nil {
			return nil, err
		}
	}
	c, err := d.Temporal[0].forward(y, s)
	if err != nil {
		return nil, err
	}
	if c, err = d.Temporal[1].forward(c, s); err != nil {
		return nil, err
	}
	if c, err = ops.Add(c, pooled); err != nil {
		return nil, err
	}
	return d.Linear.forward(c, s)
}

// k6vUp is Kandinsky6SRUpsample.
type k6vUp struct {
	Spatial, Linear *k6vConv
	Temporal        *k6vConv // nil without time compression
}

func (u *k6vUp) forward(x *tensor.Tensor, s *k6vStream) (*tensor.Tensor, error) {
	var err error
	if u.Temporal != nil {
		r, err := cogDoubleFrames(x)
		if err != nil {
			return nil, err
		}
		if s.first {
			if r, err = narrowContig(r, 2, 1, r.Dim(2)-1); err != nil {
				return nil, err
			}
		}
		c, err := u.Temporal.forward(r, s)
		if err != nil {
			return nil, err
		}
		if x, err = ops.Add(c, r); err != nil {
			return nil, err
		}
	}
	if x, err = cogNearest(x, x.Dim(2), 2*x.Dim(3), 2*x.Dim(4)); err != nil {
		return nil, err
	}
	c, err := u.Spatial.forward(x, s)
	if err != nil {
		return nil, err
	}
	if x, err = ops.Add(x, c); err != nil {
		return nil, err
	}
	return u.Linear.forward(x, s)
}

type k6vLevel struct {
	Res  []*k6vRes
	Down *k6vDown
	Up   *k6vUp
}

// Kandinsky6SRVAE is the loaded K-VAE (F32).
type Kandinsky6SRVAE struct {
	Cfg Kandinsky6SRVAEConfig
	// Encoder.
	EncIn      *k6vConv
	Down       []*k6vLevel
	EncMid     []*k6vRes
	EncNormOut k6vNorm
	EncOut     *k6vConv
	// Decoder: Ups[i] is level i (run from the last to the first).
	DecIn      *k6vConv
	DecMid     []*k6vRes
	Ups        []*k6vLevel
	DecNormOut k6vNorm
	DecOut     *k6vConv
	// DecodeSegment is the latent frames per decode segment after the
	// first (which has one more); 0 means 1. The causal caches make the
	// result the same for any segment length (the release decodes 4 at a
	// time); shorter segments bound the decoder's activations, which at
	// 512 x 512 pixels are several GB per pixel frame.
	DecodeSegment int
}

// SpatialScale is the pixels per latent along each side (16).
func (v *Kandinsky6SRVAE) SpatialScale() int { return 1 << (len(v.Cfg.EncChannels) - 1) }

// TemporalScale is the frames per latent frame after the first (4).
func (v *Kandinsky6SRVAE) TemporalScale() int { return v.Cfg.TemporalRatio }

// LoadKandinsky6SRVAE loads a Kandinsky6SRVAE folder as F32 on dev.
func LoadKandinsky6SRVAE(dir string, dev device.Device) (*Kandinsky6SRVAE, error) {
	cfg, err := ReadKandinsky6SRVAEConfig(dir)
	if err != nil {
		return nil, err
	}
	w, err := loadCheckpointTensors(dir)
	if err != nil {
		return nil, err
	}
	return kandinsky6SRVAEFromTensors(cfg, w, dev)
}

func kandinsky6SRVAEFromTensors(cfg Kandinsky6SRVAEConfig, w map[string]*tensor.Tensor, dev device.Device) (*Kandinsky6SRVAE, error) {
	var lerr error
	get := func(name string) *tensor.Tensor {
		if lerr != nil {
			return nil
		}
		src, ok := w[name]
		if !ok {
			lerr = fmt.Errorf("missing %s", name)
			return nil
		}
		delete(w, name)
		var t *tensor.Tensor
		if t, lerr = ops.Cast(src, dtype.F32); lerr != nil {
			return nil
		}
		t, lerr = t.To(dev)
		return t
	}
	// conv loads name.weight / .bias (out, in, kT, kH, kW): causal convs pad
	// kH/2 in space themselves; plain ones take pad.
	conv := func(name string, in, out int, stride [3]int, causal bool, pad int) *k6vConv {
		wt, b := get(name+".weight"), get(name+".bias")
		if lerr != nil {
			return nil
		}
		d := wt.Shape().Dims()
		if len(d) != 5 || d[0] != out || d[1] != in {
			lerr = fmt.Errorf("%s: weight %v, want (%d, %d, ...)", name, wt.Shape(), out, in)
			return nil
		}
		ph, pw := pad, pad
		if causal {
			ph, pw = d[3]/2, d[4]/2
		}
		return &k6vConv{c: &wanConv{W: wt, B: b, stride: stride, padHW: [2]int{ph, pw}}, kT: d[2], sT: stride[0], causal: causal}
	}
	one := [3]int{1, 1, 1}
	gamma := func(name string, n int) *tensor.Tensor {
		g := get(name)
		if lerr != nil {
			return nil
		}
		if g.NumElements() != n {
			lerr = fmt.Errorf("%s: %v, want %d values", name, g.Shape(), n)
			return nil
		}
		g, lerr = g.Reshape(n)
		return g
	}
	z := cfg.Latent
	norm := func(p string, c int, mod bool) k6vNorm {
		if !mod {
			return k6vNorm{Gamma: gamma(p+".gamma", c)}
		}
		return k6vNorm{Gamma: gamma(p+".norm_layer.gamma", c), ConvY: conv(p+".conv_y", z, c, one, false, 0),
			ConvB: conv(p+".conv_b", z, c, one, false, 0)}
	}
	res := func(p string, in, out int, mod bool) *k6vRes {
		r := &k6vRes{Norm1: norm(p+".norm1", in, mod), Conv1: conv(p+".conv1.conv", in, out, one, true, 0),
			Norm2: norm(p+".norm2", out, mod), Conv2: conv(p+".conv2.conv", out, out, one, true, 0)}
		if in != out {
			r.Shortcut = conv(p+".nin_shortcut", in, out, one, false, 0)
		}
		return r
	}
	n := len(cfg.EncChannels)
	tl := 0
	for r := cfg.TemporalRatio; r > 1; r >>= 1 {
		tl++
	}
	tEnd := tl + cfg.TemporalStart
	v := &Kandinsky6SRVAE{Cfg: cfg}
	ec := cfg.EncChannels
	v.EncIn = conv("encoder.conv_in.conv", cfg.InChannels, ec[0], one, true, 0)
	bin := ec[0]
	for l := range n {
		if l > 0 {
			bin = 2 * ec[l-1]
		}
		lv := &k6vLevel{}
		for i := range cfg.Layers {
			lv.Res = append(lv.Res, res(fmt.Sprintf("encoder.down.%d.block.%d", l, i), bin, ec[l], false))
			bin = ec[l]
		}
		if l != n-1 {
			p := fmt.Sprintf("encoder.down.%d.downsample", l)
			d := &k6vDown{Spatial: conv(p+".spatial_conv", bin, 2*bin, [3]int{1, 2, 2}, false, 1),
				Linear: conv(p+".linear", 2*bin, 2*bin, one, false, 0)}
			if cfg.TemporalStart <= l && l < tEnd {
				d.Temporal = [2]*k6vConv{conv(p+".temporal_conv.0.conv", 2*bin, 2*bin, one, true, 0),
					conv(p+".temporal_conv.1.conv", 2*bin, 2*bin, [3]int{2, 1, 1}, true, 0)}
			}
			lv.Down = d
		}
		v.Down = append(v.Down, lv)
	}
	v.EncMid = []*k6vRes{res("encoder.mid.block_1", bin, bin, false), res("encoder.mid.block_2", bin, bin, false)}
	v.EncNormOut = norm("encoder.norm_out", bin, false)
	v.EncOut = conv("encoder.conv_out.conv", bin, 2*z, one, true, 0)

	dc := cfg.DecChannels
	bin = dc[n-1]
	v.DecIn = conv("decoder.conv_in.conv", z, bin, one, true, 0)
	v.DecMid = []*k6vRes{res("decoder.mid.block_1", bin, bin, true), res("decoder.mid.block_2", bin, bin, true)}
	v.Ups = make([]*k6vLevel, n)
	for l := n - 1; l >= 0; l-- {
		lv := &k6vLevel{}
		for i := range cfg.Layers + 1 {
			lv.Res = append(lv.Res, res(fmt.Sprintf("decoder.up.%d.block.%d", l, i), bin, dc[l], true))
			bin = dc[l]
		}
		if l != 0 {
			p := fmt.Sprintf("decoder.up.%d.upsample", l)
			u := &k6vUp{Spatial: conv(p+".spatial_conv", bin, bin, one, false, 1), Linear: conv(p+".linear", bin, bin, one, false, 0)}
			if n-cfg.TemporalStart > l && l >= n-tEnd {
				u.Temporal = conv(p+".temporal_conv.conv", bin, bin, one, true, 0)
			}
			lv.Up = u
		}
		v.Ups[l] = lv
	}
	v.DecNormOut = norm("decoder.norm_out", bin, true)
	v.DecOut = conv("decoder.conv_out.conv", bin, cfg.OutChannels, one, true, 0)
	if lerr != nil {
		return nil, fmt.Errorf("LoadKandinsky6SRVAE: %w", lerr)
	}
	for k := range w {
		return nil, fmt.Errorf("LoadKandinsky6SRVAE: unused tensor %s", k)
	}
	return v, nil
}

func (v *Kandinsky6SRVAE) encodeSegment(x *tensor.Tensor, s *k6vStream) (*tensor.Tensor, error) {
	h, err := v.EncIn.forward(x, s)
	if err != nil {
		return nil, err
	}
	for l, lv := range v.Down {
		for i, r := range lv.Res {
			if h, err = r.forward(h, nil, s); err != nil {
				return nil, fmt.Errorf("encoder level %d block %d: %w", l, i, err)
			}
		}
		if lv.Down != nil {
			if h, err = lv.Down.forward(h, s); err != nil {
				return nil, fmt.Errorf("encoder level %d downsample: %w", l, err)
			}
		}
	}
	for _, r := range v.EncMid {
		if h, err = r.forward(h, nil, s); err != nil {
			return nil, err
		}
	}
	if h, err = v.EncNormOut.forward(h, nil, s); err != nil {
		return nil, err
	}
	if h, err = ops.SiLU(h); err != nil {
		return nil, err
	}
	return v.EncOut.forward(h, s)
}

// k6vSegment is the pixel frames per encode segment after the first (which
// has one more).
const k6vSegment = 16

// Encode turns a clip (1, 3, 1 + 4k, H, W) in [−1, 1] (H, W multiples of
// 16) into the posterior's mode (1, 64, 1 + k, H/16, W/16), unscaled.
func (v *Kandinsky6SRVAE) Encode(x *tensor.Tensor) (*tensor.Tensor, error) {
	s16 := v.SpatialScale()
	if x.Rank() != 5 || x.Dim(0) != 1 || x.Dim(1) != v.Cfg.InChannels || x.Dim(3)%s16 != 0 || x.Dim(4)%s16 != 0 ||
		(x.Dim(2)-1)%v.Cfg.TemporalRatio != 0 {
		return nil, fmt.Errorf("kandinsky6 sr vae: clip %v, want (1, %d, 1 + %dk, H, W), H, W multiples of %d",
			x.Shape(), v.Cfg.InChannels, v.Cfg.TemporalRatio, s16)
	}
	x, err := toF32Dev(x, v.EncIn.c.W.Device())
	if err != nil {
		return nil, err
	}
	T := x.Dim(2)
	s := &k6vStream{first: true, cache: map[*k6vConv]*tensor.Tensor{}}
	var outs []*tensor.Tensor
	for start := 0; start < T; {
		n := min(k6vSegment, T-start)
		if start == 0 {
			n = min(k6vSegment+1, T)
		}
		seg, err := narrowContig(x, 2, start, n)
		if err != nil {
			return nil, err
		}
		m, err := v.encodeSegment(seg, s)
		if err != nil {
			return nil, fmt.Errorf("kandinsky6 sr vae frames %d-%d: %w", start, start+n, err)
		}
		if m, err = narrowContig(m, 1, 0, v.Cfg.Latent); err != nil {
			return nil, err
		}
		outs = append(outs, m)
		s.first = false
		start += n
	}
	if len(outs) == 1 {
		return outs[0], nil
	}
	return ops.Concat(outs, 2)
}

func (v *Kandinsky6SRVAE) decodeSegment(z *tensor.Tensor, s *k6vStream) (*tensor.Tensor, error) {
	h, err := v.DecIn.forward(z, s)
	if err != nil {
		return nil, err
	}
	for _, r := range v.DecMid {
		if h, err = r.forward(h, z, s); err != nil {
			return nil, err
		}
	}
	for l := len(v.Ups) - 1; l >= 0; l-- {
		lv := v.Ups[l]
		for i, r := range lv.Res {
			if h, err = r.forward(h, z, s); err != nil {
				return nil, fmt.Errorf("decoder level %d block %d: %w", l, i, err)
			}
		}
		if lv.Up != nil {
			if h, err = lv.Up.forward(h, s); err != nil {
				return nil, fmt.Errorf("decoder level %d upsample: %w", l, err)
			}
		}
	}
	if h, err = v.DecNormOut.forward(h, z, s); err != nil {
		return nil, err
	}
	if h, err = ops.SiLU(h); err != nil {
		return nil, err
	}
	return v.DecOut.forward(h, s)
}

// Decode turns latents (1, 64, T, h, w), already divided by the scaling
// factor, into a clip (1, 3, 1 + 4(T − 1), 16h, 16w) in about [−1, 1].
func (v *Kandinsky6SRVAE) Decode(z *tensor.Tensor) (*tensor.Tensor, error) {
	if z.Rank() != 5 || z.Dim(0) != 1 || z.Dim(1) != v.Cfg.Latent {
		return nil, fmt.Errorf("kandinsky6 sr vae: latents %v, want (1, %d, T, h, w)", z.Shape(), v.Cfg.Latent)
	}
	z, err := toF32Dev(z, v.DecIn.c.W.Device())
	if err != nil {
		return nil, err
	}
	T := z.Dim(2)
	seg := max(v.DecodeSegment, 1)
	lens := []int{1}
	if T > 1 {
		lens = nil
		for range (T - 1) / seg {
			lens = append(lens, seg)
		}
		if (T-1)%seg != 0 {
			lens = append(lens, (T-1)%seg)
		}
		lens[0]++
	}
	s := &k6vStream{first: true, cache: map[*k6vConv]*tensor.Tensor{}}
	var outs []*tensor.Tensor
	start := 0
	for _, n := range lens {
		c, err := narrowContig(z, 2, start, n)
		if err != nil {
			return nil, err
		}
		y, err := v.decodeSegment(c, s)
		if err != nil {
			return nil, fmt.Errorf("kandinsky6 sr vae latent frames %d-%d: %w", start, start+n, err)
		}
		outs = append(outs, y)
		s.first = false
		start += n
	}
	if len(outs) == 1 {
		return outs[0], nil
	}
	return ops.Concat(outs, 2)
}
