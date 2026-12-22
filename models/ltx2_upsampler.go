package models

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// LTX2UpsamplerConfig is diffusers' LTX2LatentUpsamplerModel config
// (Lightricks/LTX-2's latent_upsampler/).
type LTX2UpsamplerConfig struct {
	InChannels           int     `json:"in_channels"`
	MidChannels          int     `json:"mid_channels"`
	NumBlocksPerStage    int     `json:"num_blocks_per_stage"`
	Dims                 int     `json:"dims"`
	SpatialUpsample      bool    `json:"spatial_upsample"`
	TemporalUpsample     bool    `json:"temporal_upsample"`
	RationalSpatialScale float64 `json:"rational_spatial_scale"`
	UseRationalResampler *bool   `json:"use_rational_resampler"`
}

// ltx2UpRes is the upsampler's ResBlock: conv, GroupNorm(32), SiLU, conv,
// GroupNorm(32), SiLU of the sum with the input.
type ltx2UpRes struct {
	C1W, C1B, N1W, N1B *tensor.Tensor
	C2W, C2B, N2W, N2B *tensor.Tensor
}

// LTX2LatentUpsampler is LTX2LatentUpsamplerModel (dims 3): 3D
// convolutions around a per-frame spatial resampler (a 2D conv to num²
// times the channels, pixel shuffle by num, then a 5-tap binomial blur at
// stride den for rational scales), or, temporal (the temporal upscaler
// x2), a 3D conv to twice the channels shuffled into frames, the first
// dropped. It works on de-normalised video latents (1, C, F, H, W) and
// returns (1, C, F, H·num/den, W·num/den), or (1, C, 2F − 1, H, W).
type LTX2LatentUpsampler struct {
	Cfg            LTX2UpsamplerConfig
	InitW, InitB   *tensor.Tensor
	NormW, NormB   *tensor.Tensor
	Res, Post      []ltx2UpRes
	UpW, UpB       *tensor.Tensor
	FinalW, FinalB *tensor.Tensor
	num, den       int
	blur           *tensor.Tensor // (mid, 1, 5, 5) depthwise kernel when den > 1
	dev            device.Device
}

// ltx2RationalScales is RATIONAL_RESAMPLER_SCALE_MAPPING.
var ltx2RationalScales = map[float64][2]int{0.75: {3, 4}, 1.5: {3, 2}, 2.0: {2, 1}, 4.0: {4, 1}}

// LoadLTX2LatentUpsampler loads a latent_upsampler folder at F32 on dev.
func LoadLTX2LatentUpsampler(dir string, dev device.Device) (*LTX2LatentUpsampler, error) {
	cfg := LTX2UpsamplerConfig{InChannels: 128, MidChannels: 1024, NumBlocksPerStage: 4, Dims: 3,
		SpatialUpsample: true, RationalSpatialScale: 2}
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, err
	}
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return nil, fmt.Errorf("ltx2 upsampler config: %w", err)
	}
	if cfg.Dims != 3 || cfg.SpatialUpsample == cfg.TemporalUpsample {
		return nil, fmt.Errorf("ltx2 upsampler: dims %d, spatial %v, temporal %v: the 3D spatial or temporal upsampler is supported",
			cfg.Dims, cfg.SpatialUpsample, cfg.TemporalUpsample)
	}
	if cfg.MidChannels%32 != 0 {
		return nil, fmt.Errorf("ltx2 upsampler: mid_channels %d is not a multiple of 32 (GroupNorm groups)", cfg.MidChannels)
	}
	u := &LTX2LatentUpsampler{Cfg: cfg, num: 2, den: 1, dev: dev}
	rational := (cfg.UseRationalResampler == nil || *cfg.UseRationalResampler) && !cfg.TemporalUpsample
	if cfg.TemporalUpsample {
		u.num = 1
	}
	if rational {
		nd, ok := ltx2RationalScales[cfg.RationalSpatialScale]
		if !ok {
			return nil, fmt.Errorf("ltx2 upsampler: rational_spatial_scale %v not supported", cfg.RationalSpatialScale)
		}
		u.num, u.den = nd[0], nd[1]
	}
	hf, err := loadCheckpointTensors(dir)
	if err != nil {
		return nil, err
	}
	var lerr error
	get := func(name string) *tensor.Tensor {
		if lerr != nil {
			return nil
		}
		t, ok := hf[name]
		if !ok {
			lerr = fmt.Errorf("ltx2 upsampler: missing tensor %q", name)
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
	res := func(prefix string) []ltx2UpRes {
		out := make([]ltx2UpRes, cfg.NumBlocksPerStage)
		for i := range out {
			n := fmt.Sprintf("%s.%d.", prefix, i)
			out[i] = ltx2UpRes{C1W: get(n + "conv1.weight"), C1B: get(n + "conv1.bias"), N1W: get(n + "norm1.weight"),
				N1B: get(n + "norm1.bias"), C2W: get(n + "conv2.weight"), C2B: get(n + "conv2.bias"),
				N2W: get(n + "norm2.weight"), N2B: get(n + "norm2.bias")}
		}
		return out
	}
	u.InitW, u.InitB = get("initial_conv.weight"), get("initial_conv.bias")
	u.NormW, u.NormB = get("initial_norm.weight"), get("initial_norm.bias")
	u.Res = res("res_blocks")
	if rational {
		u.UpW, u.UpB = get("upsampler.conv.weight"), get("upsampler.conv.bias")
	} else {
		u.UpW, u.UpB = get("upsampler.0.weight"), get("upsampler.0.bias")
	}
	u.Post = res("post_upsample_res_blocks")
	u.FinalW, u.FinalB = get("final_conv.weight"), get("final_conv.bias")
	if lerr != nil {
		return nil, lerr
	}
	if u.den > 1 { // BlurDownsample's normalised outer product of [1 4 6 4 1]
		k := []float64{1, 4, 6, 4, 1}
		C := cfg.MidChannels
		w := make([]float32, C*25)
		for c := range C {
			for i := range 5 {
				for j := range 5 {
					w[c*25+i*5+j] = float32(k[i] * k[j] / 256)
				}
			}
		}
		if u.blur, err = tensor.New(w, []int{C, 1, 5, 5}, dev); err != nil {
			return nil, err
		}
	}
	return u, nil
}

// Scale is the spatial factor (num / den; 1 for the temporal upsampler).
func (u *LTX2LatentUpsampler) Scale() float64 { return float64(u.num) / float64(u.den) }

// Temporal reports whether this is the temporal upsampler (F → 2F − 1
// latent frames).
func (u *LTX2LatentUpsampler) Temporal() bool { return u.Cfg.TemporalUpsample }

// OutSize is the upsampled latent height or width for n.
func (u *LTX2LatentUpsampler) OutSize(n int) int {
	n *= u.num
	if u.den > 1 { // conv2d, kernel 5, padding 2, stride den
		n = (n-1)/u.den + 1
	}
	return n
}

// ltx2UpNorm is GroupNorm(32) over (B, C, F, H, W), with SiLU when silu.
func ltx2UpNorm(x, w, b *tensor.Tensor, silu bool) (*tensor.Tensor, error) {
	B, C, F, H, W := x.Dim(0), x.Dim(1), x.Dim(2), x.Dim(3), x.Dim(4)
	xc, err := x.Contiguous()
	if err != nil {
		return nil, err
	}
	r, err := xc.Reshape(B, C, F*H, W)
	if err != nil {
		return nil, err
	}
	if r, err = ops.GroupNorm(r, w, b, 32, 1e-5); err != nil {
		return nil, err
	}
	if silu {
		if r, err = ops.SiLU(r); err != nil {
			return nil, err
		}
	}
	return r.Reshape(B, C, F, H, W)
}

func ltx2UpConv(x, w, b *tensor.Tensor) (*tensor.Tensor, error) {
	return ops.Conv3d(x, w, b, [3]int{1, 1, 1}, [3]int{1, 1, 1})
}

func (r *ltx2UpRes) forward(x *tensor.Tensor) (*tensor.Tensor, error) {
	h, err := ltx2UpConv(x, r.C1W, r.C1B)
	if err != nil {
		return nil, err
	}
	if h, err = ltx2UpNorm(h, r.N1W, r.N1B, true); err != nil {
		return nil, err
	}
	if h, err = ltx2UpConv(h, r.C2W, r.C2B); err != nil {
		return nil, err
	}
	if h, err = ltx2UpNorm(h, r.N2W, r.N2B, false); err != nil {
		return nil, err
	}
	if h, err = ops.Add(h, x); err != nil {
		return nil, err
	}
	return ops.SiLU(h)
}

// Forward upsamples de-normalised latents (B, C, F, H, W).
func (u *LTX2LatentUpsampler) Forward(x *tensor.Tensor) (*tensor.Tensor, error) {
	if x.Rank() != 5 || x.Dim(1) != u.Cfg.InChannels {
		return nil, fmt.Errorf("ltx2 upsampler: input %v, want (B, %d, F, H, W)", x.Shape(), u.Cfg.InChannels)
	}
	x, err := ops.Cast(x, dtype.F32)
	if err != nil {
		return nil, err
	}
	if x, err = x.To(u.dev); err != nil {
		return nil, err
	}
	h, err := ltx2UpConv(x, u.InitW, u.InitB)
	if err != nil {
		return nil, err
	}
	if h, err = ltx2UpNorm(h, u.NormW, u.NormB, true); err != nil {
		return nil, err
	}
	for i := range u.Res {
		if h, err = u.Res[i].forward(h); err != nil {
			return nil, err
		}
	}
	if u.Cfg.TemporalUpsample {
		if h, err = u.temporal(h); err != nil {
			return nil, err
		}
		for i := range u.Post {
			if h, err = u.Post[i].forward(h); err != nil {
				return nil, err
			}
		}
		return ltx2UpConv(h, u.FinalW, u.FinalB)
	}
	// Per frame: (B·F, C, H, W) → conv → pixel shuffle → blur.
	B, C, F, H, W := h.Dim(0), h.Dim(1), h.Dim(2), h.Dim(3), h.Dim(4)
	f, err := permuteContig(h, 0, 2, 1, 3, 4)
	if err != nil {
		return nil, err
	}
	if f, err = f.Reshape(B*F, C, H, W); err != nil {
		return nil, err
	}
	if f, err = ops.Conv2d(f, u.UpW, u.UpB, [2]int{1, 1}, [2]int{1, 1}); err != nil {
		return nil, err
	}
	n := u.num
	if f, err = f.Reshape(B*F, C, n, n, H, W); err != nil {
		return nil, err
	}
	if f, err = permuteContig(f, 0, 1, 4, 2, 5, 3); err != nil {
		return nil, err
	}
	H, W = H*n, W*n
	if f, err = f.Reshape(B*F, C, H, W); err != nil {
		return nil, err
	}
	if u.den > 1 {
		if f, err = ops.Conv2dGrouped(f, u.blur, nil, [2]int{u.den, u.den}, [2]int{2, 2}, C); err != nil {
			return nil, err
		}
		H, W = f.Dim(2), f.Dim(3)
	}
	if f, err = f.Reshape(B, F, C, H, W); err != nil {
		return nil, err
	}
	if h, err = permuteContig(f, 0, 2, 1, 3, 4); err != nil {
		return nil, err
	}
	for i := range u.Post {
		if h, err = u.Post[i].forward(h); err != nil {
			return nil, err
		}
	}
	return ltx2UpConv(h, u.FinalW, u.FinalB)
}

// temporal is the temporal upsampler's middle: a 3D conv to 2C channels,
// b (c p) f h w → b c (f p) h w, the first frame dropped.
func (u *LTX2LatentUpsampler) temporal(h *tensor.Tensor) (*tensor.Tensor, error) {
	B, C, F, H, W := h.Dim(0), h.Dim(1), h.Dim(2), h.Dim(3), h.Dim(4)
	t, err := ltx2UpConv(h, u.UpW, u.UpB) // (B, 2C, F, H, W)
	if err != nil {
		return nil, err
	}
	if t, err = t.Reshape(B*C, 2, F, H*W); err != nil {
		return nil, err
	}
	if t, err = permuteContig(t, 0, 2, 1, 3); err != nil { // (B·C, F, 2, H·W)
		return nil, err
	}
	if t, err = t.Reshape(B, C, 2*F, H, W); err != nil {
		return nil, err
	}
	return narrowContig(t, 2, 1, 2*F-1)
}

// LTX2AdaIN is LTX2LatentUpsamplePipeline.adain_filter_latent on host
// values of shape (B, C, n...): each (b, c) slice of x re-standardised to
// ref's mean and unbiased std, then lerp(x, result, factor).
func LTX2AdaIN(x, ref []float32, B, C int, factor float32) []float32 {
	n, m := len(x)/(B*C), len(ref)/(B*C)
	stats := func(v []float32) (float32, float32) {
		var s float64
		for _, a := range v {
			s += float64(a)
		}
		mean := s / float64(len(v))
		var ss float64
		for _, a := range v {
			d := float64(a) - mean
			ss += d * d
		}
		return float32(math.Sqrt(ss / float64(len(v)-1))), float32(mean)
	}
	out := make([]float32, len(x))
	for bc := range B * C {
		xs, rs := x[bc*n:(bc+1)*n], ref[bc*m:(bc+1)*m]
		rsd, rmean := stats(rs)
		isd, imean := stats(xs)
		for i, a := range xs {
			r := (a-imean)/isd*rsd + rmean
			out[bc*n+i] = a + factor*(r-a)
		}
	}
	return out
}

// LTX2ToneMap is tone_map_latents: x · (1 − 0.8·s·sigmoid(4·s·(|x| − 1)))
// with s = 0.75 · compression.
func LTX2ToneMap(x []float32, compression float32) []float32 {
	s := compression * 0.75
	out := make([]float32, len(x))
	for i, a := range x {
		sig := float32(1 / (1 + math.Exp(-float64(4*s*(float32(math.Abs(float64(a)))-1)))))
		out[i] = a * (1 - 0.8*s*sig)
	}
	return out
}
