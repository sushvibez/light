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

// LTX2VAEConfig is diffusers' AutoencoderKLLTX2Video config.
type LTX2VAEConfig struct {
	InChannels              int      `json:"in_channels"`
	OutChannels             int      `json:"out_channels"`
	LatentChannels          int      `json:"latent_channels"`
	BlockOutChannels        []int    `json:"block_out_channels"`
	DecoderBlockOutChannels []int    `json:"decoder_block_out_channels"`
	LayersPerBlock          []int    `json:"layers_per_block"`
	DecoderLayersPerBlock   []int    `json:"decoder_layers_per_block"`
	SpatioTemporalScaling   []bool   `json:"spatio_temporal_scaling"`
	DecoderScaling          []bool   `json:"decoder_spatio_temporal_scaling"`
	DecoderInjectNoise      []bool   `json:"decoder_inject_noise"`
	DownsampleType          []string `json:"downsample_type"`
	UpsampleType            []string `json:"upsample_type"`
	UpsampleResidual        []bool   `json:"upsample_residual"`
	UpsampleFactor          []int    `json:"upsample_factor"`
	TimestepConditioning    bool     `json:"timestep_conditioning"`
	PatchSize               int      `json:"patch_size"`
	PatchSizeT              int      `json:"patch_size_t"`
	ScalingFactor           float64  `json:"scaling_factor"`
	EncoderCausal           bool     `json:"encoder_causal"`
	DecoderCausal           bool     `json:"decoder_causal"`
	EncoderPadding          string   `json:"encoder_spatial_padding_mode"`
	DecoderPadding          string   `json:"decoder_spatial_padding_mode"`
	SpatialRatio            *int     `json:"spatial_compression_ratio"`
	TemporalRatio           *int     `json:"temporal_compression_ratio"`
	ResnetEps               float64  `json:"resnet_norm_eps"`
}

// ltx2Conv is LTX2VideoCausalConv3d (kernel k, stride 1): the time axis
// padded by repeating the first frame (causal: k−1 in front; else the
// first and last (k−1)/2), the spatial axes by zeros or reflection.
type ltx2Conv struct {
	W, B    *tensor.Tensor
	kt, khw int
	reflect bool
}

func (c *ltx2Conv) forward(x *tensor.Tensor, causal bool) (*tensor.Tensor, error) {
	var err error
	if c.kt > 1 {
		T := x.Dim(2)
		first, err := x.Narrow(2, 0, 1)
		if err != nil {
			return nil, err
		}
		var parts []*tensor.Tensor
		front, back := c.kt-1, 0
		if !causal {
			front, back = (c.kt-1)/2, (c.kt-1)/2
		}
		for range front {
			parts = append(parts, first)
		}
		parts = append(parts, x)
		if back > 0 {
			last, err := x.Narrow(2, T-1, 1)
			if err != nil {
				return nil, err
			}
			for range back {
				parts = append(parts, last)
			}
		}
		if x, err = ops.Concat(parts, 2); err != nil {
			return nil, err
		}
	}
	p := c.khw / 2
	pad := [3]int{0, p, p}
	if c.reflect && p > 0 {
		if x, err = reflectPad(x, 3, p); err != nil {
			return nil, err
		}
		if x, err = reflectPad(x, 4, p); err != nil {
			return nil, err
		}
		pad = [3]int{}
	}
	return ops.Conv3d(x, c.W, c.B, [3]int{1, 1, 1}, pad)
}

// reflectPad pads dim by p on each side with mode="reflect" (the edge
// element not repeated).
func reflectPad(x *tensor.Tensor, dim, p int) (*tensor.Tensor, error) {
	n := x.Dim(dim)
	if p >= n {
		return nil, fmt.Errorf("reflect pad %d on a size-%d axis", p, n)
	}
	var parts []*tensor.Tensor
	for i := p; i >= 1; i-- {
		s, err := x.Narrow(dim, i, 1)
		if err != nil {
			return nil, err
		}
		parts = append(parts, s)
	}
	parts = append(parts, x)
	for i := 1; i <= p; i++ {
		s, err := x.Narrow(dim, n-1-i, 1)
		if err != nil {
			return nil, err
		}
		parts = append(parts, s)
	}
	return ops.Concat(parts, dim)
}

// ltx2ChanRMS is PerChannelRMSNorm (x / √(mean over C of x² + 1e-8)),
// optionally followed by SiLU.
func ltx2ChanRMS(x, ones *tensor.Tensor, silu bool) (*tensor.Tensor, error) {
	if ops.WanChanRMSOK(x) && x.DType() == dtype.F32 {
		return ops.WanChanRMS(x, ones, 1e-8, silu, dtype.F32)
	}
	p, err := permuteContig(x, 0, 2, 3, 4, 1)
	if err != nil {
		return nil, err
	}
	if p, err = ops.RMSNorm(p, ones, 1e-8); err != nil {
		return nil, err
	}
	if silu {
		if p, err = ops.SiLU(p); err != nil {
			return nil, err
		}
	}
	return permuteContig(p, 0, 4, 1, 2, 3)
}

type ltx2Res struct {
	Conv1, Conv2   *ltx2Conv
	NormW, NormB   *tensor.Tensor // shortcut LayerNorm over the channels (in != out)
	Shortcut       *ltx2Conv      // 1x1x1
	inOnes, outOne *tensor.Tensor
	eps            float64
}

func (r *ltx2Res) forward(x *tensor.Tensor, causal bool) (*tensor.Tensor, error) {
	h, err := ltx2ChanRMS(x, r.inOnes, true)
	if err != nil {
		return nil, err
	}
	if h, err = r.Conv1.forward(h, causal); err != nil {
		return nil, err
	}
	if h, err = ltx2ChanRMS(h, r.outOne, true); err != nil {
		return nil, err
	}
	if h, err = r.Conv2.forward(h, causal); err != nil {
		return nil, err
	}
	s := x
	if r.Shortcut != nil {
		p, err := permuteContig(x, 0, 2, 3, 4, 1)
		if err != nil {
			return nil, err
		}
		if p, err = ops.LayerNorm(p, r.NormW, r.NormB, r.eps); err != nil {
			return nil, err
		}
		if s, err = permuteContig(p, 0, 4, 1, 2, 3); err != nil {
			return nil, err
		}
		if s, err = r.Shortcut.forward(s, causal); err != nil {
			return nil, err
		}
	}
	return ops.Add(h, s)
}

// spaceToDepth is (B, C, T·st, H·sh, W·sw) → (B, C·st·sh·sw, T, H, W)
// with the sub-positions after the channel (c, it, ih, iw).
func spaceToDepth(x *tensor.Tensor, st, sh, sw int) (*tensor.Tensor, error) {
	B, C, T, H, W := x.Dim(0), x.Dim(1), x.Dim(2)/st, x.Dim(3)/sh, x.Dim(4)/sw
	xc, err := x.Contiguous()
	if err != nil {
		return nil, err
	}
	r, err := xc.Reshape(B*C, T, st, H, sh, W, sw)
	if err != nil {
		return nil, err
	}
	if r, err = permuteContig(r, 0, 2, 4, 6, 1, 3, 5); err != nil {
		return nil, err
	}
	return r.Reshape(B, C*st*sh*sw, T, H, W)
}

// depthToSpace inverts spaceToDepth.
func depthToSpace(x *tensor.Tensor, st, sh, sw int) (*tensor.Tensor, error) {
	B, C, T, H, W := x.Dim(0), x.Dim(1)/(st*sh*sw), x.Dim(2), x.Dim(3), x.Dim(4)
	xc, err := x.Contiguous()
	if err != nil {
		return nil, err
	}
	r, err := xc.Reshape(B*C, st, sh, sw, T, H, W)
	if err != nil {
		return nil, err
	}
	if r, err = permuteContig(r, 0, 4, 1, 5, 2, 6, 3); err != nil {
		return nil, err
	}
	return r.Reshape(B, C, T*st, H*sh, W*sw)
}

// ltx2Down is LTX2VideoDownsampler3d: the first st−1 frames prepended,
// a conv to out/(st·sh·sw) channels then space-to-depth, plus the input's
// space-to-depth averaged over channel groups.
type ltx2Down struct {
	Conv       *ltx2Conv
	st, sh, sw int
	group      int
}

func (d *ltx2Down) forward(x *tensor.Tensor, causal bool) (*tensor.Tensor, error) {
	var err error
	if d.st > 1 {
		head, err := x.Narrow(2, 0, d.st-1)
		if err != nil {
			return nil, err
		}
		if x, err = ops.Concat([]*tensor.Tensor{head, x}, 2); err != nil {
			return nil, err
		}
	}
	res, err := spaceToDepth(x, d.st, d.sh, d.sw)
	if err != nil {
		return nil, err
	}
	B, C, T, H, W := res.Dim(0), res.Dim(1), res.Dim(2), res.Dim(3), res.Dim(4)
	if res, err = res.Reshape(B, C/d.group, d.group, T*H*W); err != nil {
		return nil, err
	}
	if res, err = ops.Mean(res, ops.ReduceOptions{Axes: []int{2}}); err != nil {
		return nil, err
	}
	if res, err = res.Reshape(B, C/d.group, T, H, W); err != nil {
		return nil, err
	}
	h, err := d.Conv.forward(x, causal)
	if err != nil {
		return nil, err
	}
	if h, err = spaceToDepth(h, d.st, d.sh, d.sw); err != nil {
		return nil, err
	}
	return ops.Add(h, res)
}

// ltx2Up is LTX2VideoUpsampler3d: conv then depth-to-space dropping the
// first st−1 frames, plus (residual) the input's depth-to-space tiled
// over the channels.
type ltx2Up struct {
	Conv       *ltx2Conv
	st, sh, sw int
	residual   bool
	repeats    int
}

func (u *ltx2Up) forward(x *tensor.Tensor, causal bool) (*tensor.Tensor, error) {
	var res *tensor.Tensor
	var err error
	trim := func(t *tensor.Tensor) (*tensor.Tensor, error) {
		if u.st <= 1 {
			return t, nil
		}
		return narrowContig(t, 2, u.st-1, t.Dim(2)-(u.st-1))
	}
	if u.residual {
		if res, err = depthToSpace(x, u.st, u.sh, u.sw); err != nil {
			return nil, err
		}
		if u.repeats > 1 {
			parts := make([]*tensor.Tensor, u.repeats)
			for i := range parts {
				parts[i] = res
			}
			if res, err = ops.Concat(parts, 1); err != nil {
				return nil, err
			}
		}
		if res, err = trim(res); err != nil {
			return nil, err
		}
	}
	h, err := u.Conv.forward(x, causal)
	if err != nil {
		return nil, err
	}
	if h, err = depthToSpace(h, u.st, u.sh, u.sw); err != nil {
		return nil, err
	}
	if h, err = trim(h); err != nil {
		return nil, err
	}
	if res != nil {
		return ops.Add(h, res)
	}
	return h, nil
}

type ltx2Stage struct {
	ConvIn *ltx2Res // decoder up blocks when in != out
	Up     *ltx2Up
	Res    []*ltx2Res
	Down   *ltx2Down
}

// LTX2VAE is AutoencoderKLLTX2Video: LTX-2's video VAE (32x spatial, 8x
// temporal, 128 latent channels). The decoder runs over the whole clip.
type LTX2VAE struct {
	Cfg                       LTX2VAEConfig
	Mean, Std                 []float32
	DecConvIn, DecConvOut     *ltx2Conv
	DecMid                    []*ltx2Res
	DecUp                     []*ltx2Stage
	EncConvIn, EncConvOut     *ltx2Conv
	EncDown                   []*ltx2Stage
	EncMid                    []*ltx2Res
	decOutOnes, encOutOnes    *tensor.Tensor
	dev                       device.Device
	spatialRatio, temporalRat int
}

// SpatialScale and TemporalScale are the compression ratios.
func (v *LTX2VAE) SpatialScale() int  { return v.spatialRatio }
func (v *LTX2VAE) TemporalScale() int { return v.temporalRat }

// LoadLTX2VAE loads a vae folder (decoder, and the encoder when its weights
// are present) at F32 on dev.
func LoadLTX2VAE(dir string, dev device.Device) (*LTX2VAE, error) {
	cfg := LTX2VAEConfig{InChannels: 3, OutChannels: 3, LatentChannels: 128, PatchSize: 4, PatchSizeT: 1,
		ScalingFactor: 1, EncoderCausal: true, DecoderCausal: true, EncoderPadding: "zeros", DecoderPadding: "reflect",
		ResnetEps: 1e-6,
		// AutoencoderKLLTX2Video's defaults: Lightricks/LTX-2's vae config
		// leaves both out.
		DownsampleType: []string{"spatial", "temporal", "spatiotemporal", "spatiotemporal"},
		UpsampleType:   []string{"spatiotemporal", "spatiotemporal", "spatiotemporal"}}
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, err
	}
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return nil, fmt.Errorf("ltx2 vae config: %w", err)
	}
	if cfg.TimestepConditioning {
		return nil, fmt.Errorf("ltx2 vae: timestep_conditioning is not supported")
	}
	for _, n := range cfg.DecoderInjectNoise {
		if n {
			return nil, fmt.Errorf("ltx2 vae: decoder_inject_noise is not supported")
		}
	}
	if cfg.PatchSizeT != 1 {
		return nil, fmt.Errorf("ltx2 vae: patch_size_t %d not supported", cfg.PatchSizeT)
	}
	hf, err := loadCheckpointTensors(dir)
	if err != nil {
		return nil, err
	}
	v := &LTX2VAE{Cfg: cfg, dev: dev}
	var lerr error
	get := func(name string) *tensor.Tensor {
		if lerr != nil {
			return nil
		}
		t, ok := hf[name]
		if !ok {
			lerr = fmt.Errorf("ltx2 vae: missing tensor %q", name)
			return nil
		}
		c, err := ops.Cast(t, dtype.F32)
		if err == nil {
			c, err = c.To(dev)
		}
		if err == nil {
			c, err = c.Contiguous()
		}
		lerr = err
		return c
	}
	floats := func(name string) []float32 {
		t := get(name)
		if t == nil {
			return nil
		}
		c, err := t.To(device.CPU())
		if err != nil {
			lerr = err
			return nil
		}
		return tensor.MustSlice[float32](c)
	}
	ones := func(n int) *tensor.Tensor {
		if lerr != nil {
			return nil
		}
		t, err := tensor.Ones(dtype.F32, []int{n}, dev)
		lerr = err
		return t
	}
	conv := func(name string, reflect bool) *ltx2Conv {
		w := get(name + ".conv.weight")
		if w == nil {
			return nil
		}
		return &ltx2Conv{W: w, B: get(name + ".conv.bias"), kt: w.Dim(2), khw: w.Dim(3), reflect: reflect}
	}
	res := func(name string, reflect bool) *ltx2Res {
		r := &ltx2Res{Conv1: conv(name+".conv1", reflect), Conv2: conv(name+".conv2", reflect), eps: cfg.ResnetEps}
		if r.Conv1 == nil || r.Conv2 == nil {
			return nil
		}
		in, out := r.Conv1.W.Dim(1), r.Conv1.W.Dim(0)
		r.inOnes, r.outOne = ones(in), ones(out)
		if _, ok := hf[name+".conv_shortcut.weight"]; ok {
			w := get(name + ".conv_shortcut.weight")
			r.Shortcut = &ltx2Conv{W: w, B: get(name + ".conv_shortcut.bias"), kt: 1, khw: 1}
			r.NormW, r.NormB = get(name+".norm3.weight"), get(name+".norm3.bias")
		}
		return r
	}
	v.Mean, v.Std = floats("latents_mean"), floats("latents_std")
	// Decoder.
	dref := cfg.DecoderPadding == "reflect"
	v.DecConvIn = conv("decoder.conv_in", dref)
	for i := range cfg.DecoderLayersPerBlock[len(cfg.DecoderLayersPerBlock)-1] {
		v.DecMid = append(v.DecMid, res(fmt.Sprintf("decoder.mid_block.resnets.%d", i), dref))
	}
	nUp := len(cfg.DecoderBlockOutChannels)
	revB := func(s []bool, i int) bool { return s[len(s)-1-i] }
	for i := range nUp {
		p := fmt.Sprintf("decoder.up_blocks.%d", i)
		st := &ltx2Stage{}
		if _, ok := hf[p+".conv_in.conv1.conv.weight"]; ok {
			st.ConvIn = res(p+".conv_in", dref)
		}
		if revB(cfg.DecoderScaling, i) {
			s := [3]int{2, 2, 2}
			switch cfg.UpsampleType[i] { // not reversed, as diffusers indexes it
			case "spatial":
				s = [3]int{1, 2, 2}
			case "temporal":
				s = [3]int{2, 1, 1}
			}
			factor := cfg.UpsampleFactor[len(cfg.UpsampleFactor)-1-i]
			c := conv(p+".upsamplers.0.conv", dref)
			st.Up = &ltx2Up{Conv: c, st: s[0], sh: s[1], sw: s[2], residual: revB(cfg.UpsampleResidual, i),
				repeats: s[0] * s[1] * s[2] / factor}
		}
		nres := cfg.DecoderLayersPerBlock[len(cfg.DecoderLayersPerBlock)-2-i]
		for j := range nres {
			st.Res = append(st.Res, res(fmt.Sprintf("%s.resnets.%d", p, j), dref))
		}
		v.DecUp = append(v.DecUp, st)
	}
	v.DecConvOut = conv("decoder.conv_out", dref)
	if lerr != nil {
		return nil, lerr
	}
	v.decOutOnes = ones(v.DecConvOut.W.Dim(1))
	// Encoder (image-to-video), when present.
	if _, ok := hf["encoder.conv_in.conv.weight"]; ok {
		eref := cfg.EncoderPadding == "reflect"
		v.EncConvIn = conv("encoder.conv_in", eref)
		for i := range cfg.BlockOutChannels {
			p := fmt.Sprintf("encoder.down_blocks.%d", i)
			st := &ltx2Stage{}
			for j := range cfg.LayersPerBlock[i] {
				st.Res = append(st.Res, res(fmt.Sprintf("%s.resnets.%d", p, j), eref))
			}
			if cfg.SpatioTemporalScaling[i] {
				s := [3]int{2, 2, 2}
				switch cfg.DownsampleType[i] {
				case "spatial":
					s = [3]int{1, 2, 2}
				case "temporal":
					s = [3]int{2, 1, 1}
				case "spatiotemporal":
				default:
					return nil, fmt.Errorf("ltx2 vae: downsample_type %q not supported", cfg.DownsampleType[i])
				}
				c := conv(p+".downsamplers.0.conv", eref)
				if c == nil {
					return nil, lerr
				}
				in := c.W.Dim(1)
				out := c.W.Dim(0) * s[0] * s[1] * s[2]
				st.Down = &ltx2Down{Conv: c, st: s[0], sh: s[1], sw: s[2], group: in * s[0] * s[1] * s[2] / out}
			}
			v.EncDown = append(v.EncDown, st)
		}
		for i := range cfg.LayersPerBlock[len(cfg.LayersPerBlock)-1] {
			v.EncMid = append(v.EncMid, res(fmt.Sprintf("encoder.mid_block.resnets.%d", i), eref))
		}
		v.EncConvOut = conv("encoder.conv_out", eref)
		if lerr == nil {
			v.encOutOnes = ones(v.EncConvOut.W.Dim(1))
		}
	}
	if lerr != nil {
		return nil, lerr
	}
	if len(v.Mean) != cfg.LatentChannels || len(v.Std) != cfg.LatentChannels {
		return nil, fmt.Errorf("ltx2 vae: latents_mean / latents_std of %d / %d values", len(v.Mean), len(v.Std))
	}
	v.spatialRatio, v.temporalRat = cfg.PatchSize, cfg.PatchSizeT
	for i, s := range cfg.SpatioTemporalScaling {
		if !s {
			continue
		}
		switch cfg.DownsampleType[i] {
		case "spatial":
			v.spatialRatio *= 2
		case "temporal":
			v.temporalRat *= 2
		default:
			v.spatialRatio *= 2
			v.temporalRat *= 2
		}
	}
	if cfg.SpatialRatio != nil {
		v.spatialRatio = *cfg.SpatialRatio
	}
	if cfg.TemporalRatio != nil {
		v.temporalRat = *cfg.TemporalRatio
	}
	return v, nil
}

// Decode maps de-normalised latents (1, C, f, h, w) to a clip (1, 3,
// (f−1)·t + 1, h·s, w·s), about [-1, 1].
func (v *LTX2VAE) Decode(z *tensor.Tensor) (*tensor.Tensor, error) {
	causal := v.Cfg.DecoderCausal
	h, err := v.DecConvIn.forward(z, causal)
	if err != nil {
		return nil, err
	}
	for _, r := range v.DecMid {
		if h, err = r.forward(h, causal); err != nil {
			return nil, err
		}
	}
	for _, st := range v.DecUp {
		if st.ConvIn != nil {
			if h, err = st.ConvIn.forward(h, causal); err != nil {
				return nil, err
			}
		}
		if st.Up != nil {
			if h, err = st.Up.forward(h, causal); err != nil {
				return nil, err
			}
		}
		for _, r := range st.Res {
			if h, err = r.forward(h, causal); err != nil {
				return nil, err
			}
		}
	}
	if h, err = ltx2ChanRMS(h, v.decOutOnes, true); err != nil {
		return nil, err
	}
	if h, err = v.DecConvOut.forward(h, causal); err != nil {
		return nil, err
	}
	// Unpatchify: channel c·p·p + a·p + b is pixel (row b, column a).
	p := v.Cfg.PatchSize
	B, C, T, H, W := h.Dim(0), h.Dim(1)/(p*p), h.Dim(2), h.Dim(3), h.Dim(4)
	r, err := h.Reshape(B*C, p, p, T, H, W) // (a: column, b: row)
	if err != nil {
		return nil, err
	}
	if r, err = permuteContig(r, 0, 3, 4, 2, 5, 1); err != nil {
		return nil, err
	}
	return r.Reshape(B, C, T, H*p, W*p)
}

// EncodeMean is the encoder's posterior mean (1, C, (F−1)/t + 1, H/s,
// W/s) of a clip (1, 3, F, H, W) in [-1, 1] (not normalised).
func (v *LTX2VAE) EncodeMean(x *tensor.Tensor) (*tensor.Tensor, error) {
	if v.EncConvIn == nil {
		return nil, fmt.Errorf("ltx2 vae: no encoder weights")
	}
	causal := v.Cfg.EncoderCausal
	p := v.Cfg.PatchSize
	B, C, T, H, W := x.Dim(0), x.Dim(1), x.Dim(2), x.Dim(3)/p, x.Dim(4)/p
	xc, err := x.Contiguous()
	if err != nil {
		return nil, err
	}
	// Patchify in diffusers' order: (c, column, row) sub-positions.
	r, err := xc.Reshape(B*C, T, H, p, W, p)
	if err != nil {
		return nil, err
	}
	if r, err = permuteContig(r, 0, 5, 3, 1, 2, 4); err != nil {
		return nil, err
	}
	h, err := r.Reshape(B, C*p*p, T, H, W)
	if err != nil {
		return nil, err
	}
	if h, err = v.EncConvIn.forward(h, causal); err != nil {
		return nil, err
	}
	for _, st := range v.EncDown {
		for _, rr := range st.Res {
			if h, err = rr.forward(h, causal); err != nil {
				return nil, err
			}
		}
		if st.Down != nil {
			if h, err = st.Down.forward(h, causal); err != nil {
				return nil, err
			}
		}
	}
	for _, rr := range v.EncMid {
		if h, err = rr.forward(h, causal); err != nil {
			return nil, err
		}
	}
	if h, err = ltx2ChanRMS(h, v.encOutOnes, true); err != nil {
		return nil, err
	}
	if h, err = v.EncConvOut.forward(h, causal); err != nil {
		return nil, err
	}
	return narrowContig(h, 1, 0, v.Cfg.LatentChannels)
}

// DenormalizeLatents is z · std / scaling_factor + mean per channel.
func (v *LTX2VAE) DenormalizeLatents(z *tensor.Tensor) (*tensor.Tensor, error) {
	C := v.Cfg.LatentChannels
	std, mean := make([]float32, C), make([]float32, C)
	for i := range C {
		std[i] = v.Std[i]
		mean[i] = v.Mean[i]
	}
	s, err := tensor.New(std, []int{1, C, 1, 1, 1}, z.Device())
	if err != nil {
		return nil, err
	}
	m, err := tensor.New(mean, []int{1, C, 1, 1, 1}, z.Device())
	if err != nil {
		return nil, err
	}
	y, err := ops.Mul(z, s)
	if err != nil {
		return nil, err
	}
	if v.Cfg.ScalingFactor != 1 {
		if y, err = ops.Affine(y, 1/v.Cfg.ScalingFactor, 0); err != nil {
			return nil, err
		}
	}
	return ops.Add(y, m)
}

// NormalizeLatents is (z − mean) · scaling_factor / std per channel.
func (v *LTX2VAE) NormalizeLatents(z *tensor.Tensor) (*tensor.Tensor, error) {
	C := v.Cfg.LatentChannels
	std, mean := make([]float32, C), make([]float32, C)
	for i := range C {
		std[i] = v.Std[i]
		mean[i] = v.Mean[i]
	}
	s, err := tensor.New(std, []int{1, C, 1, 1, 1}, z.Device())
	if err != nil {
		return nil, err
	}
	m, err := tensor.New(mean, []int{1, C, 1, 1, 1}, z.Device())
	if err != nil {
		return nil, err
	}
	y, err := ops.Sub(z, m)
	if err != nil {
		return nil, err
	}
	if v.Cfg.ScalingFactor != 1 {
		if y, err = ops.Affine(y, v.Cfg.ScalingFactor, 0); err != nil {
			return nil, err
		}
	}
	return ops.Div(y, s)
}

// ResizeRGBBilinear resizes row-major RGB bytes with Pillow's BILINEAR
// (antialiased triangle filter), as LTX-2's image-to-video processor does.
func ResizeRGBBilinear(src []uint8, w, h, ow, oh int) []uint8 {
	return pilResizeRGBWith(src, w, h, ow, oh, func(in, out int) ([]int, [][]int32) {
		return pilCoeffsWith(in, out, pilTriangle, 1)
	})
}
