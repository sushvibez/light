package models

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// HunyuanVideo 1.5's causal 3D VAE (diffusers' AutoencoderKLHunyuanVideo15,
// Apache-2.0 code): 16x spatial, 4x temporal, 32 latent channels.
// Convolutions are causal (edge replication: k−1 copies of the first frame
// in time, k/2 on each side in space); norms are channel RMSNorms (as Wan's
// VAE); down- and upsampling are space-to-channel rearrangements (the first
// frame only in space) with averaged / repeated shortcuts; the mid block's
// attention is causal over frames, one head of all channels. The encoder
// and decoder add channel-averaged / repeated shortcuts around their
// stacks. Decode and encode run whole clips; the tiled variants split the
// picture into overlapping tiles (diffusers' enable_tiling: 256-pixel
// tiles, a quarter overlap, linear blends).

// HunyuanVideo15VAEConfig is vae/config.json.
type HunyuanVideo15VAEConfig struct {
	InChannels     int     `json:"in_channels"`
	OutChannels    int     `json:"out_channels"`
	LatentChannels int     `json:"latent_channels"`
	BlockOut       []int   `json:"block_out_channels"`
	LayersPerBlock int     `json:"layers_per_block"`
	Spatial        int     `json:"spatial_compression_ratio"`
	Temporal       int     `json:"temporal_compression_ratio"`
	DownMatch      bool    `json:"downsample_match_channel"`
	UpMatch        bool    `json:"upsample_match_channel"`
	ScalingFactor  float64 `json:"scaling_factor"`
}

type hv15Res struct {
	N1, N2 *tensor.Tensor // RMS gammas (C)
	C1, C2 *hvConv
	Short  *hvConv // plain 1x1x1
}

type hv15VAttn struct {
	Norm       *tensor.Tensor
	Q, K, V, O *nn.Linear
}

type hv15Mid struct {
	Res  [2]*hv15Res
	Attn *hv15VAttn
}

type hv15Resample struct {
	Conv     *hvConv
	In, Out  int
	Temporal bool
}

type hv15Stage struct {
	Res      []*hv15Res
	Resample *hv15Resample // nil: none
}

// HunyuanVideo15VAE is the loaded VAE (the encoder too when present).
type HunyuanVideo15VAE struct {
	Cfg           HunyuanVideo15VAEConfig
	EncIn, EncOut *hvConv
	Downs         []*hv15Stage
	EncMid        hv15Mid
	EncNorm       *tensor.Tensor
	DecIn, DecOut *hvConv
	Ups           []*hv15Stage
	DecMid        hv15Mid
	DecNorm       *tensor.Tensor
	// TileSample is the tiled paths' tile size in pixels (256) and
	// TileOverlap the overlapping fraction (0.25), as diffusers' defaults.
	TileSample  int
	TileOverlap float64
}

// LoadHunyuanVideo15VAE reads a vae folder at F32.
func LoadHunyuanVideo15VAE(dir string, dev device.Device) (*HunyuanVideo15VAE, error) {
	c := HunyuanVideo15VAEConfig{InChannels: 3, OutChannels: 3, LatentChannels: 32, BlockOut: []int{128, 256, 512, 1024, 1024},
		LayersPerBlock: 2, Spatial: 16, Temporal: 4, DownMatch: true, UpMatch: true, ScalingFactor: 1.03682}
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, err
	}
	if err := json.Unmarshal(raw, &c); err != nil {
		return nil, fmt.Errorf("hunyuanvideo15 vae config: %w", err)
	}
	nb := len(c.BlockOut)
	ls, lt := ilog2(c.Spatial), ilog2(c.Temporal)
	if ls < 0 || lt < 0 || ls >= nb || lt > ls || !c.DownMatch || !c.UpMatch {
		return nil, fmt.Errorf("hunyuanvideo15 vae: compression %d x %d with %d blocks not supported", c.Spatial, c.Temporal, nb)
	}
	hf, err := loadCheckpointTensors(dir)
	if err != nil {
		return nil, err
	}
	var ferr error
	get := func(name string) *tensor.Tensor {
		if ferr != nil {
			return nil
		}
		w, ok := hf[name]
		if !ok {
			ferr = fmt.Errorf("hunyuanvideo15 vae: missing %s", name)
			return nil
		}
		var t *tensor.Tensor
		if t, ferr = tensor.Empty(dtype.F32, w.Shape().Dims(), dev); ferr == nil {
			ferr = copyExactCast(t, hf, name)
		}
		return t
	}
	gamma := func(name string) *tensor.Tensor {
		g := get(name)
		if ferr != nil {
			return nil
		}
		g, ferr = g.Reshape(g.NumElements())
		return g
	}
	has := func(name string) bool { _, ok := hf[name]; return ok }
	conv := func(name string) *hvConv {
		return &hvConv{W: get(name + ".weight"), B: get(name + ".bias"), stride: [3]int{1, 1, 1}}
	}
	res := func(p string) *hv15Res {
		r := &hv15Res{N1: gamma(p + ".norm1.gamma"), N2: gamma(p + ".norm2.gamma"), C1: conv(p + ".conv1.conv"), C2: conv(p + ".conv2.conv")}
		if has(p + ".conv_shortcut.weight") {
			r.Short = conv(p + ".conv_shortcut")
		}
		return r
	}
	lin := func(name string) *nn.Linear {
		w := get(name + ".weight")
		b := get(name + ".bias")
		if ferr != nil {
			return nil
		}
		var l *nn.Linear
		if w, ferr = w.Reshape(w.Dim(0), w.Dim(1)); ferr != nil {
			return nil
		}
		if l, ferr = nn.NewLinearPlaceholder(w.Dim(1), w.Dim(0), false, dev); ferr == nil {
			ferr = l.SetWeight(w)
			l.B = b
		}
		return l
	}
	mid := func(p string) hv15Mid {
		m := hv15Mid{Res: [2]*hv15Res{res(p + ".resnets.0"), res(p + ".resnets.1")}}
		if has(p + ".attentions.0.to_q.weight") {
			a := p + ".attentions.0"
			m.Attn = &hv15VAttn{Norm: gamma(a + ".norm.gamma"), Q: lin(a + ".to_q"), K: lin(a + ".to_k"), V: lin(a + ".to_v"), O: lin(a + ".proj_out")}
		}
		return m
	}
	v := &HunyuanVideo15VAE{Cfg: c, TileSample: 256, TileOverlap: 0.25}
	bo := c.BlockOut
	if has("encoder.conv_in.conv.weight") {
		v.EncIn = conv("encoder.conv_in.conv")
		for i := range nb {
			s := &hv15Stage{}
			for j := range c.LayersPerBlock {
				s.Res = append(s.Res, res(fmt.Sprintf("encoder.down_blocks.%d.resnets.%d", i, j)))
			}
			if i < ls {
				s.Resample = &hv15Resample{Conv: conv(fmt.Sprintf("encoder.down_blocks.%d.downsamplers.0.conv.conv", i)),
					In: bo[i], Out: bo[i+1], Temporal: i >= ls-lt}
			}
			v.Downs = append(v.Downs, s)
		}
		v.EncMid = mid("encoder.mid_block")
		v.EncNorm = gamma("encoder.norm_out.gamma")
		v.EncOut = conv("encoder.conv_out.conv")
	}
	rb := make([]int, nb)
	for i := range nb {
		rb[i] = bo[nb-1-i]
	}
	v.DecIn = conv("decoder.conv_in.conv")
	v.DecMid = mid("decoder.mid_block")
	for i := range nb {
		s := &hv15Stage{}
		for j := range c.LayersPerBlock + 1 {
			s.Res = append(s.Res, res(fmt.Sprintf("decoder.up_blocks.%d.resnets.%d", i, j)))
		}
		if i < ls || i < lt {
			s.Resample = &hv15Resample{Conv: conv(fmt.Sprintf("decoder.up_blocks.%d.upsamplers.0.conv.conv", i)),
				In: rb[i], Out: rb[i+1], Temporal: i < lt}
		}
		v.Ups = append(v.Ups, s)
	}
	v.DecNorm = gamma("decoder.norm_out.gamma")
	v.DecOut = conv("decoder.conv_out.conv")
	if ferr != nil {
		return nil, ferr
	}
	for k := range hf {
		return nil, fmt.Errorf("hunyuanvideo15 vae: unused tensor %s", k)
	}
	return v, nil
}

func ilog2(n int) int {
	for i := 0; i < 31; i++ {
		if 1<<i == n {
			return i
		}
	}
	return -1
}

func (v *HunyuanVideo15VAE) res(r *hv15Res, x *tensor.Tensor) (*tensor.Tensor, error) {
	h, err := chanRMSAct(x, r.N1, dtype.F32)
	if err != nil {
		return nil, err
	}
	if h, err = r.C1.forward(h); err != nil {
		return nil, err
	}
	if h, err = chanRMSAct(h, r.N2, dtype.F32); err != nil {
		return nil, err
	}
	if h, err = r.C2.forward(h); err != nil {
		return nil, err
	}
	if r.Short != nil {
		if x, err = r.Short.forward(x); err != nil {
			return nil, err
		}
	}
	return ops.Add(h, x)
}

// attn is the mid block's attention: RMSNorm, one head over all channels,
// causal over frames (frame f's tokens see frames 0..f), residual.
func (v *HunyuanVideo15VAE) attn(a *hv15VAttn, x *tensor.Tensor) (*tensor.Tensor, error) {
	C, T, H, W := x.Dim(1), x.Dim(2), x.Dim(3), x.Dim(4)
	n, err := chanRMS(x, a.Norm)
	if err != nil {
		return nil, err
	}
	if n, err = permuteContig(n, 0, 2, 3, 4, 1); err != nil { // (1, T, H, W, C)
		return nil, err
	}
	if n, err = n.Reshape(1, T*H*W, C); err != nil {
		return nil, err
	}
	proj := func(l *nn.Linear) (*tensor.Tensor, error) {
		y, err := l.Forward(n)
		if err != nil {
			return nil, err
		}
		return y.Reshape(1, 1, T*H*W, C)
	}
	q, err := proj(a.Q)
	if err != nil {
		return nil, err
	}
	k, err := proj(a.K)
	if err != nil {
		return nil, err
	}
	val, err := proj(a.V)
	if err != nil {
		return nil, err
	}
	HW := H * W
	outs := make([]*tensor.Tensor, T)
	for f := range T {
		qf, err := narrowContig(q, 2, f*HW, HW)
		if err != nil {
			return nil, err
		}
		kf, err := narrowContig(k, 2, 0, (f+1)*HW)
		if err != nil {
			return nil, err
		}
		vf, err := narrowContig(val, 2, 0, (f+1)*HW)
		if err != nil {
			return nil, err
		}
		if outs[f], err = nn.SDPA(qf, kf, vf, nil); err != nil {
			return nil, err
		}
	}
	o := outs[0]
	if T > 1 {
		if o, err = ops.Concat(outs, 2); err != nil { // (1, 1, THW, C)
			return nil, err
		}
	}
	if o, err = o.Reshape(1, T*HW, C); err != nil {
		return nil, err
	}
	if o, err = a.O.Forward(o); err != nil {
		return nil, err
	}
	if o, err = o.Reshape(1, T, H, W, C); err != nil {
		return nil, err
	}
	if o, err = permuteContig(o, 0, 4, 1, 2, 3); err != nil {
		return nil, err
	}
	return ops.Add(o, x)
}

func (v *HunyuanVideo15VAE) mid(m *hv15Mid, x *tensor.Tensor) (*tensor.Tensor, error) {
	x, err := v.res(m.Res[0], x)
	if err != nil {
		return nil, err
	}
	if m.Attn != nil {
		if x, err = v.attn(m.Attn, x); err != nil {
			return nil, err
		}
	}
	return v.res(m.Res[1], x)
}

// dcaeUp is (1, r1·2·2·c, f, h, w) → (1, c, r1·f, 2h, 2w), the sub-pixel
// index outermost in the channels.
func dcaeUp(x *tensor.Tensor, r1 int) (*tensor.Tensor, error) {
	C, f, h, w := x.Dim(1), x.Dim(2), x.Dim(3), x.Dim(4)
	c := C / (r1 * 4)
	y, err := x.Reshape(r1, 2, 2, c, f, h, w)
	if err != nil {
		return nil, err
	}
	if y, err = permuteContig(y, 3, 4, 0, 5, 1, 6, 2); err != nil {
		return nil, err
	}
	return y.Reshape(1, c, f*r1, 2*h, 2*w)
}

// dcaeDown is dcaeUp's inverse: (1, c, r1·f, 2h, 2w) → (1, r1·4·c, f, h, w).
func dcaeDown(x *tensor.Tensor, r1 int) (*tensor.Tensor, error) {
	c, F, H, W := x.Dim(1), x.Dim(2), x.Dim(3), x.Dim(4)
	f, h, w := F/r1, H/2, W/2
	y, err := x.Reshape(c, f, r1, h, 2, w, 2)
	if err != nil {
		return nil, err
	}
	if y, err = permuteContig(y, 2, 4, 6, 0, 1, 3, 5); err != nil {
		return nil, err
	}
	return y.Reshape(1, r1*4*c, f, h, w)
}

// repeatChannels is repeat_interleave(x, n, dim=1) of (1, C, ...).
func repeatChannels(x *tensor.Tensor, n int) (*tensor.Tensor, error) {
	if n == 1 {
		return x, nil
	}
	dims := x.Shape().Dims()
	C := dims[1]
	R := x.NumElements() / C
	y, err := x.Reshape(C, 1, R)
	if err != nil {
		return nil, err
	}
	if y, err = y.Expand(C, n, R); err != nil {
		return nil, err
	}
	if y, err = y.Contiguous(); err != nil {
		return nil, err
	}
	out := append([]int{1, C * n}, dims[2:]...)
	return y.Reshape(out...)
}

// groupMean is view(1, out, g, ...).mean(2) of (1, out·g, ...).
func groupMean(x *tensor.Tensor, out int) (*tensor.Tensor, error) {
	dims := x.Shape().Dims()
	g := dims[1] / out
	if g == 1 {
		return x, nil
	}
	R := x.NumElements() / dims[1]
	y, err := x.Reshape(out, g, R)
	if err != nil {
		return nil, err
	}
	if y, err = ops.Mean(y, ops.ReduceOptions{Axes: []int{1}}); err != nil {
		return nil, err
	}
	return y.Reshape(append([]int{1, out}, dims[2:]...)...)
}

// down is HunyuanVideo15Downsample.
func (r *hv15Resample) down(x *tensor.Tensor) (*tensor.Tensor, error) {
	h, err := r.Conv.forward(x)
	if err != nil {
		return nil, err
	}
	if !r.Temporal {
		if h, err = dcaeDown(h, 1); err != nil {
			return nil, err
		}
		s, err := dcaeDown(x, 1)
		if err != nil {
			return nil, err
		}
		if s, err = groupMean(s, r.Out); err != nil {
			return nil, err
		}
		return ops.Add(h, s)
	}
	T := x.Dim(2)
	hf, err := narrowContig(h, 2, 0, 1)
	if err != nil {
		return nil, err
	}
	if hf, err = dcaeDown(hf, 1); err != nil {
		return nil, err
	}
	if hf, err = ops.Concat([]*tensor.Tensor{hf, hf}, 1); err != nil {
		return nil, err
	}
	xf, err := narrowContig(x, 2, 0, 1)
	if err != nil {
		return nil, err
	}
	if xf, err = dcaeDown(xf, 1); err != nil {
		return nil, err
	}
	if xf, err = groupMean(xf, r.Out); err != nil {
		return nil, err
	}
	first, err := ops.Add(hf, xf)
	if err != nil || T == 1 {
		return first, err
	}
	hn, err := narrowContig(h, 2, 1, T-1)
	if err != nil {
		return nil, err
	}
	if hn, err = dcaeDown(hn, 2); err != nil {
		return nil, err
	}
	xn, err := narrowContig(x, 2, 1, T-1)
	if err != nil {
		return nil, err
	}
	if xn, err = dcaeDown(xn, 2); err != nil {
		return nil, err
	}
	if xn, err = groupMean(xn, r.Out); err != nil {
		return nil, err
	}
	next, err := ops.Add(hn, xn)
	if err != nil {
		return nil, err
	}
	return ops.Concat([]*tensor.Tensor{first, next}, 2)
}

// up is HunyuanVideo15Upsample.
func (r *hv15Resample) up(x *tensor.Tensor) (*tensor.Tensor, error) {
	h, err := r.Conv.forward(x)
	if err != nil {
		return nil, err
	}
	if !r.Temporal {
		if h, err = dcaeUp(h, 1); err != nil {
			return nil, err
		}
		s, err := repeatChannels(x, 4*r.Out/r.In)
		if err != nil {
			return nil, err
		}
		if s, err = dcaeUp(s, 1); err != nil {
			return nil, err
		}
		return ops.Add(h, s)
	}
	T := x.Dim(2)
	rep := 8 * r.Out / r.In
	hf, err := narrowContig(h, 2, 0, 1)
	if err != nil {
		return nil, err
	}
	if hf, err = dcaeUp(hf, 1); err != nil {
		return nil, err
	}
	if hf, err = narrowContig(hf, 1, 0, hf.Dim(1)/2); err != nil {
		return nil, err
	}
	xf, err := narrowContig(x, 2, 0, 1)
	if err != nil {
		return nil, err
	}
	if xf, err = dcaeUp(xf, 1); err != nil {
		return nil, err
	}
	if xf, err = repeatChannels(xf, rep/2); err != nil {
		return nil, err
	}
	first, err := ops.Add(hf, xf)
	if err != nil || T == 1 {
		return first, err
	}
	hn, err := narrowContig(h, 2, 1, T-1)
	if err != nil {
		return nil, err
	}
	if hn, err = dcaeUp(hn, 2); err != nil {
		return nil, err
	}
	xn, err := narrowContig(x, 2, 1, T-1)
	if err != nil {
		return nil, err
	}
	if xn, err = dcaeUp(xn, 2); err != nil {
		return nil, err
	}
	if xn, err = repeatChannels(xn, rep); err != nil {
		return nil, err
	}
	next, err := ops.Add(hn, xn)
	if err != nil {
		return nil, err
	}
	return ops.Concat([]*tensor.Tensor{first, next}, 2)
}

// encodeRaw is the encoder: moments (1, 2·latent, 1+(F−1)/4, H/16, W/16).
func (v *HunyuanVideo15VAE) encodeRaw(x *tensor.Tensor) (*tensor.Tensor, error) {
	h, err := v.EncIn.forward(x)
	if err != nil {
		return nil, err
	}
	for _, s := range v.Downs {
		for _, r := range s.Res {
			if h, err = v.res(r, h); err != nil {
				return nil, err
			}
		}
		if s.Resample != nil {
			if h, err = s.Resample.down(h); err != nil {
				return nil, err
			}
		}
	}
	if h, err = v.mid(&v.EncMid, h); err != nil {
		return nil, err
	}
	short, err := groupMean(h, 2*v.Cfg.LatentChannels)
	if err != nil {
		return nil, err
	}
	if h, err = chanRMSAct(h, v.EncNorm, dtype.F32); err != nil {
		return nil, err
	}
	if h, err = v.EncOut.forward(h); err != nil {
		return nil, err
	}
	return ops.Add(h, short)
}

// decodeRaw is the decoder on unscaled latents.
func (v *HunyuanVideo15VAE) decodeRaw(z *tensor.Tensor) (*tensor.Tensor, error) {
	x, err := v.DecIn.forward(z)
	if err != nil {
		return nil, err
	}
	rep, err := repeatChannels(z, v.Cfg.BlockOut[len(v.Cfg.BlockOut)-1]/v.Cfg.LatentChannels)
	if err != nil {
		return nil, err
	}
	if x, err = ops.Add(x, rep); err != nil {
		return nil, err
	}
	rep = nil
	if x, err = v.mid(&v.DecMid, x); err != nil {
		return nil, err
	}
	for _, s := range v.Ups {
		for _, r := range s.Res {
			if x, err = v.res(r, x); err != nil {
				return nil, err
			}
		}
		if s.Resample != nil {
			if x, err = s.Resample.up(x); err != nil {
				return nil, err
			}
		}
	}
	if x, err = chanRMSAct(x, v.DecNorm, dtype.F32); err != nil {
		return nil, err
	}
	return v.DecOut.forward(x)
}

// EncodeMean encodes a clip x (1, 3, F, H, W) in [−1, 1] in one pass to the
// latent distribution's mean (1, C, 1+(F−1)/4, H/16, W/16), unscaled.
func (v *HunyuanVideo15VAE) EncodeMean(x *tensor.Tensor) (*tensor.Tensor, error) {
	if v.EncIn == nil {
		return nil, fmt.Errorf("hunyuanvideo15 vae: no encoder weights")
	}
	h, err := v.encodeRaw(x)
	if err != nil {
		return nil, err
	}
	return narrowContig(h, 1, 0, v.Cfg.LatentChannels)
}

// Decode turns latents (1, C, T, h, w), already divided by the scaling
// factor, into frames (1, 3, 4(T−1)+1, 16h, 16w) in [−1, 1] in one pass.
func (v *HunyuanVideo15VAE) Decode(z *tensor.Tensor) (*tensor.Tensor, error) { return v.decodeRaw(z) }

// tileStarts is diffusers' tiling of one axis of size n: a tile every
// stride.
func tileStarts(n, stride int) []int {
	var s []int
	for i := 0; i < n; i += stride {
		s = append(s, i)
	}
	return s
}

// tiled runs f on overlapping (in) tiles of x's last two axes and blends
// the outputs as diffusers' tiled_encode / tiled_decode: tiles of tileIn
// every strideIn, blended over blendOut output rows, each cropped to
// limitOut.
func tiled(x *tensor.Tensor, tileIn, strideIn, blendOut, limitOut int, f func(*tensor.Tensor) (*tensor.Tensor, error)) (*tensor.Tensor, error) {
	H, W := x.Dim(3), x.Dim(4)
	ys, xs := tileStarts(H, strideIn), tileStarts(W, strideIn)
	rows := make([][]*tensor.Tensor, len(ys))
	for i, y0 := range ys {
		for _, x0 := range xs {
			t, err := narrowContig(x, 3, y0, min(tileIn, H-y0))
			if err != nil {
				return nil, err
			}
			if t, err = narrowContig(t, 4, x0, min(tileIn, W-x0)); err != nil {
				return nil, err
			}
			o, err := f(t)
			if err != nil {
				return nil, err
			}
			rows[i] = append(rows[i], o)
		}
	}
	var outRows []*tensor.Tensor
	for i := range rows {
		var row []*tensor.Tensor
		for j := range rows[i] {
			t := rows[i][j]
			var err error
			if i > 0 {
				if t, err = blendDim(rows[i-1][j], t, blendOut, 3); err != nil {
					return nil, err
				}
			}
			if j > 0 {
				if t, err = blendDim(rows[i][j-1], t, blendOut, 4); err != nil {
					return nil, err
				}
			}
			rows[i][j] = t // diffusers blends in place: later tiles see this one blended
			c, err := narrowContig(t, 3, 0, min(limitOut, t.Dim(3)))
			if err != nil {
				return nil, err
			}
			if c, err = narrowContig(c, 4, 0, min(limitOut, c.Dim(4))); err != nil {
				return nil, err
			}
			row = append(row, c)
		}
		r := row[0]
		if len(row) > 1 {
			var err error
			if r, err = ops.Concat(row, 4); err != nil {
				return nil, err
			}
		}
		outRows = append(outRows, r)
	}
	if len(outRows) == 1 {
		return outRows[0], nil
	}
	return ops.Concat(outRows, 3)
}

// tileSizes are the latent tile, its stride, the pixel blend and the
// pixel row limit of diffusers' tiling.
func (v *HunyuanVideo15VAE) tileSizes() (tileS, tileL, strideS, strideL, blendS, blendL, limitS, limitL int) {
	tileS = v.TileSample
	tileL = tileS / v.Cfg.Spatial
	strideS = int(float64(tileS) * (1 - v.TileOverlap))
	strideL = int(float64(tileL) * (1 - v.TileOverlap))
	blendS = int(float64(tileS) * v.TileOverlap)
	blendL = int(float64(tileL) * v.TileOverlap)
	return tileS, tileL, strideS, strideL, blendS, blendL, tileS - blendS, tileL - blendL
}

// DecodeTiled is Decode in overlapping spatial tiles (diffusers'
// tiled_decode, used when the latents are larger than a tile).
func (v *HunyuanVideo15VAE) DecodeTiled(z *tensor.Tensor) (*tensor.Tensor, error) {
	_, tileL, _, strideL, blendS, _, limitS, _ := v.tileSizes()
	if z.Dim(3) <= tileL && z.Dim(4) <= tileL {
		return v.decodeRaw(z)
	}
	return tiled(z, tileL, strideL, blendS, limitS, v.decodeRaw)
}

// EncodeMeanTiled is EncodeMean in overlapping spatial tiles (diffusers'
// tiled_encode, used when the picture is larger than a tile).
func (v *HunyuanVideo15VAE) EncodeMeanTiled(x *tensor.Tensor) (*tensor.Tensor, error) {
	if v.EncIn == nil {
		return nil, fmt.Errorf("hunyuanvideo15 vae: no encoder weights")
	}
	tileS, _, strideS, _, _, blendL, _, limitL := v.tileSizes()
	if x.Dim(3) <= tileS && x.Dim(4) <= tileS {
		return v.EncodeMean(x)
	}
	m, err := tiled(x, tileS, strideS, blendL, limitL, v.encodeRaw)
	if err != nil {
		return nil, err
	}
	return narrowContig(m, 1, 0, v.Cfg.LatentChannels)
}
