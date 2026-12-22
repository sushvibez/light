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

// HunyuanVideo's causal 3D VAE (diffusers' AutoencoderKLHunyuanVideo,
// Apache-2.0), used by Kandinsky 6: 8x spatial, 4x temporal, 16 latent
// channels. Causal convolutions pad with edge replication (k−1 copies of the
// first frame in time, k/2 on each side in space). The mid block's attention
// is causal over frames (a frame sees itself and earlier ones), one head of
// all channels. Decode runs in overlapping chunks of 5 latent frames, stride
// 3, blending 4 pixel frames, as diffusers' framewise decoding (its default).

// HunyuanVideoVAEConfig is vae/config.json.
type HunyuanVideoVAEConfig struct {
	InChannels     int     `json:"in_channels"`
	OutChannels    int     `json:"out_channels"`
	LatentChannels int     `json:"latent_channels"`
	BlockOut       []int   `json:"block_out_channels"`
	LayersPerBlock int     `json:"layers_per_block"`
	NormGroups     int     `json:"norm_num_groups"`
	ScalingFactor  float64 `json:"scaling_factor"`
	Spatial        int     `json:"spatial_compression_ratio"`
	Temporal       int     `json:"temporal_compression_ratio"`
	MidAttention   *bool   `json:"mid_block_add_attention"`
}

type hvConv struct {
	W, B   *tensor.Tensor // (out, in, kt, kh, kw)
	stride [3]int
}

type hvRes struct {
	N1G, N1B, N2G, N2B *tensor.Tensor
	C1, C2, Short      *hvConv
}

type hvAttn struct {
	NG, NB     *tensor.Tensor
	Q, K, V, O *nn.Linear
}

type hvMid struct {
	Res  []*hvRes
	Attn *hvAttn
}

type hvUp struct {
	Res    []*hvRes
	Up     *hvConv
	factor [3]int // (t, h, w)
}

type hvDown struct {
	Res  []*hvRes
	Down *hvConv
}

// HunyuanVideoVAE is the loaded VAE (encoder optional).
type HunyuanVideoVAE struct {
	Cfg                HunyuanVideoVAEConfig
	DecIn, DecOut      *hvConv
	PostQuant          *hvConv
	DecMid             hvMid
	Ups                []*hvUp
	DecNormG, DecNormB *tensor.Tensor
	EncIn, EncOut      *hvConv
	Quant              *hvConv
	EncMid             hvMid
	Downs              []*hvDown
	EncNormG, EncNormB *tensor.Tensor
}

// LoadHunyuanVideoVAE reads a vae folder at F32 (the encoder too, when
// present).
func LoadHunyuanVideoVAE(dir string, dev device.Device) (*HunyuanVideoVAE, error) {
	c := HunyuanVideoVAEConfig{InChannels: 3, OutChannels: 3, LatentChannels: 16, BlockOut: []int{128, 256, 512, 512},
		LayersPerBlock: 2, NormGroups: 32, ScalingFactor: 0.476986, Spatial: 8, Temporal: 4}
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, err
	}
	if err := json.Unmarshal(raw, &c); err != nil {
		return nil, fmt.Errorf("hunyuanvideo vae config: %w", err)
	}
	nb := len(c.BlockOut)
	if c.Temporal != 4 || 1<<(nb-1) != c.Spatial {
		return nil, fmt.Errorf("hunyuanvideo vae: compression %d x %d with %d blocks not supported", c.Spatial, c.Temporal, nb)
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
			ferr = fmt.Errorf("hunyuanvideo vae: missing %s", name)
			return nil
		}
		var t *tensor.Tensor
		if t, ferr = tensor.Empty(dtype.F32, w.Shape().Dims(), dev); ferr == nil {
			ferr = copyExactCast(t, hf, name)
		}
		return t
	}
	conv := func(name string, stride [3]int) *hvConv {
		return &hvConv{W: get(name + ".weight"), B: get(name + ".bias"), stride: stride}
	}
	has := func(name string) bool { _, ok := hf[name]; return ok }
	res := func(p string) *hvRes {
		r := &hvRes{N1G: get(p + ".norm1.weight"), N1B: get(p + ".norm1.bias"), N2G: get(p + ".norm2.weight"), N2B: get(p + ".norm2.bias"),
			C1: conv(p+".conv1.conv", [3]int{1, 1, 1}), C2: conv(p+".conv2.conv", [3]int{1, 1, 1})}
		if has(p + ".conv_shortcut.conv.weight") {
			r.Short = conv(p+".conv_shortcut.conv", [3]int{1, 1, 1})
		}
		return r
	}
	lin := func(name string) *nn.Linear {
		if ferr != nil {
			return nil
		}
		w := get(name + ".weight")
		b := get(name + ".bias")
		if ferr != nil {
			return nil
		}
		var l *nn.Linear
		if l, ferr = nn.NewLinearPlaceholder(w.Dim(1), w.Dim(0), false, dev); ferr == nil {
			ferr = l.SetWeight(w)
			l.B = b
		}
		return l
	}
	mid := func(p string) hvMid {
		m := hvMid{Res: []*hvRes{res(p + ".resnets.0"), res(p + ".resnets.1")}}
		if has(p + ".attentions.0.to_q.weight") {
			a := p + ".attentions.0"
			m.Attn = &hvAttn{NG: get(a + ".group_norm.weight"), NB: get(a + ".group_norm.bias"),
				Q: lin(a + ".to_q"), K: lin(a + ".to_k"), V: lin(a + ".to_v"), O: lin(a + ".to_out.0")}
		}
		return m
	}
	v := &HunyuanVideoVAE{Cfg: c}
	one := [3]int{1, 1, 1}
	v.PostQuant = conv("post_quant_conv", one)
	v.DecIn = conv("decoder.conv_in.conv", one)
	v.DecMid = mid("decoder.mid_block")
	nSpatial := nb - 1 // log2(spatial)
	for i := range nb {
		u := &hvUp{factor: [3]int{1, 1, 1}}
		for j := range c.LayersPerBlock + 1 {
			u.Res = append(u.Res, res(fmt.Sprintf("decoder.up_blocks.%d.resnets.%d", i, j)))
		}
		if i < nSpatial {
			u.factor[1], u.factor[2] = 2, 2
		}
		if i >= nb-1-2 && i != nb-1 {
			u.factor[0] = 2
		}
		if u.factor != one {
			u.Up = conv(fmt.Sprintf("decoder.up_blocks.%d.upsamplers.0.conv.conv", i), one)
		}
		v.Ups = append(v.Ups, u)
	}
	v.DecNormG, v.DecNormB = get("decoder.conv_norm_out.weight"), get("decoder.conv_norm_out.bias")
	v.DecOut = conv("decoder.conv_out.conv", one)
	if has("encoder.conv_in.conv.weight") {
		v.EncIn = conv("encoder.conv_in.conv", one)
		for i := range nb {
			d := &hvDown{}
			for j := range c.LayersPerBlock {
				d.Res = append(d.Res, res(fmt.Sprintf("encoder.down_blocks.%d.resnets.%d", i, j)))
			}
			st := [3]int{1, 1, 1}
			if i < nSpatial {
				st[1], st[2] = 2, 2
			}
			if i >= nb-1-2 && i != nb-1 {
				st[0] = 2
			}
			if st != one {
				d.Down = conv(fmt.Sprintf("encoder.down_blocks.%d.downsamplers.0.conv.conv", i), st)
			}
			v.Downs = append(v.Downs, d)
		}
		v.EncMid = mid("encoder.mid_block")
		v.EncNormG, v.EncNormB = get("encoder.conv_norm_out.weight"), get("encoder.conv_norm_out.bias")
		v.EncOut = conv("encoder.conv_out.conv", one)
		v.Quant = conv("quant_conv", one)
	}
	if ferr != nil {
		return nil, ferr
	}
	for k := range hf {
		return nil, fmt.Errorf("hunyuanvideo vae: unused tensor %s", k)
	}
	return v, nil
}

// replicatePadDim pads x along dim with left / right copies of its edge
// slices.
func replicatePadDim(x *tensor.Tensor, dim, left, right int) (*tensor.Tensor, error) {
	if left == 0 && right == 0 {
		return x, nil
	}
	parts := make([]*tensor.Tensor, 0, left+right+1)
	if left > 0 {
		f, err := x.Narrow(dim, 0, 1)
		if err != nil {
			return nil, err
		}
		for range left {
			parts = append(parts, f)
		}
	}
	parts = append(parts, x)
	if right > 0 {
		l, err := x.Narrow(dim, x.Dim(dim)-1, 1)
		if err != nil {
			return nil, err
		}
		for range right {
			parts = append(parts, l)
		}
	}
	return ops.Concat(parts, dim)
}

// forward is HunyuanVideoCausalConv3d: replicate padding (time: k−1 in
// front; space: k/2 each side), then the convolution.
func (c *hvConv) forward(x *tensor.Tensor) (*tensor.Tensor, error) {
	kt, kh, kw := c.W.Dim(2), c.W.Dim(3), c.W.Dim(4)
	var err error
	if x, err = replicatePadDim(x, 2, kt-1, 0); err != nil {
		return nil, err
	}
	if x, err = replicatePadDim(x, 3, kh/2, kh/2); err != nil {
		return nil, err
	}
	if x, err = replicatePadDim(x, 4, kw/2, kw/2); err != nil {
		return nil, err
	}
	return ops.Conv3d(x, c.W, c.B, c.stride, [3]int{})
}

// groupNorm is GroupNorm of a 5D (1, C, T, H, W) tensor: time folded into
// the spatial axes, which leaves the per-group statistics unchanged.
func (v *HunyuanVideoVAE) groupNorm(x, g, b *tensor.Tensor) (*tensor.Tensor, error) {
	C, T, H, W := x.Dim(1), x.Dim(2), x.Dim(3), x.Dim(4)
	x4, err := x.Reshape(1, C, T*H, W)
	if err != nil {
		return nil, err
	}
	y, err := ops.GroupNorm(x4, g, b, v.Cfg.NormGroups, 1e-6)
	if err != nil {
		return nil, err
	}
	return y.Reshape(1, C, T, H, W)
}

func (v *HunyuanVideoVAE) normAct(x, g, b *tensor.Tensor) (*tensor.Tensor, error) {
	y, err := v.groupNorm(x, g, b)
	if err != nil {
		return nil, err
	}
	return ops.SiLU(y)
}

func (v *HunyuanVideoVAE) res(r *hvRes, x *tensor.Tensor) (*tensor.Tensor, error) {
	h, err := v.normAct(x, r.N1G, r.N1B)
	if err != nil {
		return nil, err
	}
	if h, err = r.C1.forward(h); err != nil {
		return nil, err
	}
	if h, err = v.normAct(h, r.N2G, r.N2B); err != nil {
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

// attn is the mid block's attention: GroupNorm, one head over all channels,
// causal over frames (frame f's tokens see frames 0..f), residual.
func (v *HunyuanVideoVAE) attn(a *hvAttn, x *tensor.Tensor) (*tensor.Tensor, error) {
	C, T, H, W := x.Dim(1), x.Dim(2), x.Dim(3), x.Dim(4)
	n, err := v.groupNorm(x, a.NG, a.NB)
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
	o, err := ops.Concat(outs, 2) // (1, 1, THW, C)
	if err != nil {
		return nil, err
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

func (v *HunyuanVideoVAE) mid(m *hvMid, x *tensor.Tensor) (*tensor.Tensor, error) {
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

// upsample is HunyuanVideoUpsampleCausal3D's nearest interpolation: the
// first frame only in space, the others by the full factor.
func upsampleCausal(x *tensor.Tensor, f [3]int) (*tensor.Tensor, error) {
	C, T, H, W := x.Dim(1), x.Dim(2), x.Dim(3), x.Dim(4)
	sp := func(y *tensor.Tensor) (*tensor.Tensor, error) { // (1, C, t, H, W) → (1, C, t, fH, fW)
		t := y.Dim(2)
		r, err := y.Reshape(1, C*t, H, W)
		if err != nil {
			return nil, err
		}
		if f[1] != 1 || f[2] != 1 {
			if r, err = ops.UpsampleNearest(r, [2]int{f[1], f[2]}); err != nil {
				return nil, err
			}
		}
		return r.Reshape(1, C, t, H*f[1], W*f[2])
	}
	first, err := narrowContig(x, 2, 0, 1)
	if err != nil {
		return nil, err
	}
	if first, err = sp(first); err != nil {
		return nil, err
	}
	if T == 1 {
		return first, nil
	}
	rest, err := narrowContig(x, 2, 1, T-1)
	if err != nil {
		return nil, err
	}
	if rest, err = sp(rest); err != nil {
		return nil, err
	}
	if f[0] == 2 {
		H2, W2 := H*f[1], W*f[2]
		r, err := rest.Reshape(C, T-1, 1, H2*W2)
		if err != nil {
			return nil, err
		}
		if r, err = ops.Concat([]*tensor.Tensor{r, r}, 2); err != nil {
			return nil, err
		}
		if rest, err = r.Reshape(1, C, 2*(T-1), H2, W2); err != nil {
			return nil, err
		}
	}
	return ops.Concat([]*tensor.Tensor{first, rest}, 2)
}

// decodeChunk decodes latents (1, C, t, h, w) (unscaled) in one pass.
func (v *HunyuanVideoVAE) decodeChunk(z *tensor.Tensor) (*tensor.Tensor, error) {
	x, err := v.PostQuant.forward(z)
	if err != nil {
		return nil, err
	}
	if x, err = v.DecIn.forward(x); err != nil {
		return nil, err
	}
	if x, err = v.mid(&v.DecMid, x); err != nil {
		return nil, err
	}
	for _, u := range v.Ups {
		for _, r := range u.Res {
			if x, err = v.res(r, x); err != nil {
				return nil, err
			}
		}
		if u.Up != nil {
			if x, err = upsampleCausal(x, u.factor); err != nil {
				return nil, err
			}
			if x, err = u.Up.forward(x); err != nil {
				return nil, err
			}
		}
	}
	if x, err = v.normAct(x, v.DecNormG, v.DecNormB); err != nil {
		return nil, err
	}
	return v.DecOut.forward(x)
}

// Decode turns latents (1, C, T, h, w), already divided by the scaling
// factor, into frames (1, 3, 4(T−1)+1, 8h, 8w) in [−1, 1]: framewise
// chunks of 5 latent frames, stride 3, the 4 overlapping pixel frames
// blended linearly (diffusers' _temporal_tiled_decode).
func (v *HunyuanVideoVAE) Decode(z *tensor.Tensor) (*tensor.Tensor, error) {
	const minT, strideT = 4, 3 // latent frames: 16 / 4, 12 / 4
	const sampleStride, blend = 12, 4
	T := z.Dim(2)
	if T <= minT {
		return v.decodeChunk(z)
	}
	nOut := (T-1)*v.Cfg.Temporal + 1
	var row []*tensor.Tensor
	for i := 0; i < T; i += strideT {
		tile, err := narrowContig(z, 2, i, min(minT+1, T-i))
		if err != nil {
			return nil, err
		}
		d, err := v.decodeChunk(tile)
		if err != nil {
			return nil, err
		}
		if i > 0 {
			if d.Dim(2) <= 1 { // a last single-frame chunk: nothing after the trim (121-frame videos)
				break
			}
			if d, err = narrowContig(d, 2, 1, d.Dim(2)-1); err != nil {
				return nil, err
			}
		}
		row = append(row, d)
	}
	var out []*tensor.Tensor
	for i, tile := range row {
		if i > 0 {
			var err error
			if tile, err = blendT(row[i-1], tile, blend); err != nil {
				return nil, err
			}
			n := min(sampleStride, tile.Dim(2))
			if tile, err = narrowContig(tile, 2, 0, n); err != nil {
				return nil, err
			}
		} else {
			var err error
			if tile, err = narrowContig(tile, 2, 0, min(sampleStride+1, tile.Dim(2))); err != nil {
				return nil, err
			}
		}
		out = append(out, tile)
	}
	all, err := ops.Concat(out, 2)
	if err != nil {
		return nil, err
	}
	return narrowContig(all, 2, 0, min(nOut, all.Dim(2)))
}

// blendT replaces b's first frames with a linear blend from a's last ones:
// b[x] = a[−e+x]·(1 − x/e) + b[x]·x/e, e = min(len a, len b, extent).
func blendT(a, b *tensor.Tensor, extent int) (*tensor.Tensor, error) {
	e := min(a.Dim(2), b.Dim(2), extent)
	parts := make([]*tensor.Tensor, 0, e+1)
	for x := range e {
		af, err := narrowContig(a, 2, a.Dim(2)-e+x, 1)
		if err != nil {
			return nil, err
		}
		bf, err := narrowContig(b, 2, x, 1)
		if err != nil {
			return nil, err
		}
		w := float64(x) / float64(e)
		if af, err = ops.Affine(af, 1-w, 0); err != nil {
			return nil, err
		}
		if bf, err = ops.Affine(bf, w, 0); err != nil {
			return nil, err
		}
		s, err := ops.Add(af, bf)
		if err != nil {
			return nil, err
		}
		parts = append(parts, s)
	}
	if rest := b.Dim(2) - e; rest > 0 {
		r, err := narrowContig(b, 2, e, rest)
		if err != nil {
			return nil, err
		}
		parts = append(parts, r)
	}
	return ops.Concat(parts, 2)
}

// EncodeMean encodes a short clip x (1, 3, F, H, W) in [−1, 1] (F ≤ 17, one
// chunk) to the latent distribution's mean (1, C, 1+(F−1)/4, H/8, W/8),
// unscaled.
func (v *HunyuanVideoVAE) EncodeMean(x *tensor.Tensor) (*tensor.Tensor, error) {
	if v.EncIn == nil {
		return nil, fmt.Errorf("hunyuanvideo vae: no encoder weights")
	}
	if x.Dim(2) > 17 {
		return nil, fmt.Errorf("hunyuanvideo vae: encoding more than 17 frames is not supported")
	}
	h, err := v.EncIn.forward(x)
	if err != nil {
		return nil, err
	}
	for _, d := range v.Downs {
		for _, r := range d.Res {
			if h, err = v.res(r, h); err != nil {
				return nil, err
			}
		}
		if d.Down != nil {
			if h, err = d.Down.forward(h); err != nil {
				return nil, err
			}
		}
	}
	if h, err = v.mid(&v.EncMid, h); err != nil {
		return nil, err
	}
	if h, err = v.normAct(h, v.EncNormG, v.EncNormB); err != nil {
		return nil, err
	}
	if h, err = v.EncOut.forward(h); err != nil {
		return nil, err
	}
	if h, err = v.Quant.forward(h); err != nil {
		return nil, err
	}
	return narrowContig(h, 1, 0, v.Cfg.LatentChannels)
}
