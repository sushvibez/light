package models

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// MiniMaxH3VAEConfig is diffusers' AutoencoderKLMiniMaxH3 config, or
// AutoencoderKLMiniMaxH3Image's.
type MiniMaxH3VAEConfig struct {
	Class           string    `json:"_class_name"`
	InChannels      int       `json:"in_channels"`
	OutChannels     int       `json:"out_channels"`
	LatentChannels  int       `json:"latent_channels"`
	BlockOut        []int     `json:"block_out_channels"`
	LayersPerBlock  int       `json:"layers_per_block"`
	SpatialDown     []int     `json:"spatial_downsample_factors"`
	TemporalDown    []int     `json:"temporal_downsample_factors"`
	Groups          int       `json:"norm_num_groups"`
	NormEps         float64   `json:"norm_eps"`
	PaddingMode     string    `json:"spatial_padding_mode"`
	DecLayers       int       `json:"decoder_num_layers"`
	DecHeads        int       `json:"decoder_num_attention_heads"`
	DecHeadDim      int       `json:"decoder_attention_head_dim"`
	DecRegisters    int       `json:"decoder_num_register_tokens"`
	DecFFNMult      int       `json:"decoder_ffn_mult"`
	DecRopeTheta    float64   `json:"decoder_rope_theta"`
	DecRopeDimRatio float64   `json:"decoder_rope_dim_ratio"`
	DecNormEps      float64   `json:"decoder_norm_eps"`
	ClipLength      int       `json:"clip_length"`
	TokenDrop       int       `json:"token_drop"`
	LatentsMean     []float32 `json:"latents_mean"`
	LatentsStd      []float32 `json:"latents_std"`
}

// Image reports MiniMax-H3-Image's autoencoder: the video model's encoder
// over one frame, and a ViT decoder that makes one image.
func (c MiniMaxH3VAEConfig) Image() bool { return c.Class == "AutoencoderKLMiniMaxH3Image" }

type h3Conv3d struct {
	W, B       *tensor.Tensor // (Cout, Cin, kt, kh, kw), (Cout)
	stride     [3]int
	spad, tpad int  // symmetric reflect spatial pad, causal (front) zero temporal pad
	downPad    bool // the downsampler's bottom / right reflect pad of 1
}

type h3Res struct {
	N1W, N1B, N2W, N2B *tensor.Tensor
	C1, C2, Short      *h3Conv3d
}

type h3ViTBlock struct {
	Norm1, Norm2   *tensor.Tensor // RMSNorm weights
	Q, K, V, Out   *nn.Linear
	Up, Gate, Down *nn.Linear
	Scale1, Scale2 *tensor.Tensor
}

// MiniMaxH3VAE is MiniMax-H3's video autoencoder (diffusers'
// AutoencoderKLMiniMaxH3, f16 t4, 24 channels): a causal 3D CNN encoder
// (reflect-padded convolutions, per-frame GroupNorm) over 17-frame clips,
// and a non-causal ViT decoder (every latent voxel a token, 4 register
// tokens and a zero token, 3-axis rotate-half RoPE on 3/4 of each head,
// RMS q / k norms, scaled residuals, SwiGLU) whose head expands each token
// into a 4 x 16 x 16 pixel block. Both run spatially tiled (256-pixel
// tiles, ≥ 64 overlap, linear blends); decoding re-derives the clips'
// overlap and cross-fades them. MiniMax-H3-Image's (Cfg.Image) has the same
// encoder, over one frame, and a smaller decoder with 2-axis RoPE whose head
// makes 16 x 16 pixel blocks: DecodeImage.
type MiniMaxH3VAE struct {
	Cfg                    MiniMaxH3VAEConfig
	ConvIn, ConvOut        *h3Conv3d
	Down                   [][]*h3Res
	DownConv               []*h3Conv3d // nil where a level does not downsample
	NormOutW, NormOutB     *tensor.Tensor
	QuantW, QuantB         *tensor.Tensor // 1x1x1 convs as (Cout, Cin) matmuls
	PostQuantW, PostQuantB *tensor.Tensor
	DecProjIn              *nn.Linear
	Registers              *tensor.Tensor // (R, dim)
	DecBlocks              []*h3ViTBlock
	DecNormW, DecNormB     *tensor.Tensor
	DecProjOut             *nn.Linear
	ones                   *tensor.Tensor // (head_dim) for the unweighted q / k norms
	noFused                bool           // the fused block's flash attention refused the shapes once
	// Tile is the pixel tile size and overlap (256, 64; 0 disables tiling).
	Tile, TileOverlap int
}

// SpatialRatio and TemporalRatio are the compression factors (16, 4).
func (v *MiniMaxH3VAE) SpatialRatio() int  { return prodInts(v.Cfg.SpatialDown) }
func (v *MiniMaxH3VAE) TemporalRatio() int { return prodInts(v.Cfg.TemporalDown) }

// decFrames is how many frames the decoder makes of one latent frame.
func (v *MiniMaxH3VAE) decFrames() int {
	if v.Cfg.Image() {
		return 1
	}
	return v.TemporalRatio()
}

// TokensPerChunk is the latent frames one encoded clip keeps (5).
func (v *MiniMaxH3VAE) TokensPerChunk() int {
	return (v.Cfg.ClipLength + v.TemporalRatio() - 1) / v.TemporalRatio()
}

func prodInts(a []int) int {
	p := 1
	for _, x := range a {
		p *= x
	}
	return p
}

// ReadMiniMaxH3VAEConfig reads a vae folder's config.json over the released
// defaults.
func ReadMiniMaxH3VAEConfig(dir string) (MiniMaxH3VAEConfig, error) {
	cfg := MiniMaxH3VAEConfig{InChannels: 3, OutChannels: 3, LatentChannels: 24, BlockOut: []int{128, 256, 256, 512, 512, 1024},
		LayersPerBlock: 2, SpatialDown: []int{2, 2, 2, 2, 1, 1}, TemporalDown: []int{1, 2, 2, 1, 1, 1}, Groups: 32,
		NormEps: 1e-6, PaddingMode: "reflect", DecLayers: 36, DecHeads: 32, DecHeadDim: 64, DecRegisters: 4,
		DecFFNMult: 4, DecRopeTheta: 100, DecRopeDimRatio: 0.75, DecNormEps: 1e-5, ClipLength: 17, TokenDrop: 3}
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return cfg, err
	}
	var class struct {
		Class string `json:"_class_name"`
	}
	if json.Unmarshal(raw, &class) == nil && (MiniMaxH3VAEConfig{Class: class.Class}).Image() {
		cfg.DecLayers, cfg.DecHeads, cfg.DecRopeDimRatio = 24, 16, 0.5
	}
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return cfg, fmt.Errorf("minimax-h3 vae config: %w", err)
	}
	if cfg.PaddingMode != "reflect" {
		return cfg, fmt.Errorf("minimax-h3 vae: spatial_padding_mode %q not supported (reflect)", cfg.PaddingMode)
	}
	return cfg, nil
}

// LoadMiniMaxH3VAE loads a diffusers AutoencoderKLMiniMaxH3 folder on dev
// (F32; under nn.WithWeightStorage16 the decoder's linears keep 16-bit
// storage).
func LoadMiniMaxH3VAE(dir string, dev device.Device) (*MiniMaxH3VAE, error) {
	cfg, err := ReadMiniMaxH3VAEConfig(dir)
	if err != nil {
		return nil, err
	}
	hf, err := loadCheckpointTensors(dir)
	if err != nil {
		return nil, err
	}
	v := &MiniMaxH3VAE{Cfg: cfg, Tile: 256, TileOverlap: 64}
	var lerr error
	get := func(name string) *tensor.Tensor {
		if lerr != nil {
			return nil
		}
		t, ok := hf[name]
		if !ok {
			lerr = fmt.Errorf("minimax-h3 vae: missing %s", name)
			return nil
		}
		if t.DType() != dtype.F32 {
			if t, err = ops.Cast(t, dtype.F32); err != nil {
				lerr = err
				return nil
			}
		}
		if t, err = t.To(dev); err != nil {
			lerr = err
		}
		return t
	}
	conv := func(p string, stride [3]int, spad, tpad int) *h3Conv3d {
		return &h3Conv3d{W: get(p + ".weight"), B: get(p + ".bias"), stride: stride, spad: spad, tpad: tpad}
	}
	mat := func(p string) (*tensor.Tensor, *tensor.Tensor) {
		w, b := get(p+".weight"), get(p+".bias")
		if lerr == nil {
			w, lerr = w.Reshape(w.Dim(0), w.Dim(1))
		}
		return w, b
	}
	wdt, mixed := nn.WeightStorage(cfg.DecHeads * cfg.DecHeadDim)
	lin := func(name string, in, out int, f32 bool) *nn.Linear {
		if lerr != nil {
			return nil
		}
		l, err := nn.NewLinearPlaceholder(in, out, true, dev)
		if err != nil {
			lerr = err
			return nil
		}
		w, mx := wdt, mixed
		if f32 {
			w, mx = dtype.F32, false
		}
		if err := wanLinear(l, hf, name, dev, w, mx, false, true); err != nil {
			lerr = fmt.Errorf("minimax-h3 vae %s: %w", name, err)
		}
		return l
	}
	v.ConvIn = conv("encoder.conv_in", [3]int{1, 1, 1}, 1, 2)
	cin := cfg.BlockOut[0]
	for i, cout := range cfg.BlockOut {
		var level []*h3Res
		for j := range cfg.LayersPerBlock {
			p := fmt.Sprintf("encoder.down_blocks.%d.resnets.%d", i, j)
			r := &h3Res{N1W: get(p + ".norm1.weight"), N1B: get(p + ".norm1.bias"), N2W: get(p + ".norm2.weight"),
				N2B: get(p + ".norm2.bias"), C1: conv(p+".conv1", [3]int{1, 1, 1}, 1, 2), C2: conv(p+".conv2", [3]int{1, 1, 1}, 1, 2)}
			if (j == 0 && cin != cout) && lerr == nil {
				r.Short = conv(p+".conv_shortcut", [3]int{1, 1, 1}, 0, 0)
			}
			level = append(level, r)
		}
		v.Down = append(v.Down, level)
		var dc *h3Conv3d
		ts, ss := cfg.TemporalDown[i], cfg.SpatialDown[i]
		if ts*ss > 1 {
			dc = conv(fmt.Sprintf("encoder.down_blocks.%d.downsamplers.0.conv", i), [3]int{ts, ss, ss}, 0, 2)
			dc.downPad = ss == 2
		}
		v.DownConv = append(v.DownConv, dc)
		cin = cout
	}
	v.NormOutW, v.NormOutB = get("encoder.norm_out.weight"), get("encoder.norm_out.bias")
	v.ConvOut = conv("encoder.conv_out", [3]int{1, 1, 1}, 1, 2)
	v.QuantW, v.QuantB = mat("quant_conv")
	v.PostQuantW, v.PostQuantB = mat("post_quant_conv")
	dim := cfg.DecHeads * cfg.DecHeadDim
	inner := dim * cfg.DecFFNMult
	pt, ps := v.decFrames(), v.SpatialRatio()
	v.DecProjIn = lin("decoder.proj_in", cfg.LatentChannels, dim, true)
	if reg := get("decoder.register_tokens"); lerr == nil {
		v.Registers, lerr = reg.Reshape(reg.Dim(1), reg.Dim(2))
	}
	for i := range cfg.DecLayers {
		p := fmt.Sprintf("decoder.transformer_blocks.%d", i)
		if w, ok := hf[p+".ff.net.0.proj.weight"]; ok {
			b := hf[p+".ff.net.0.proj.bias"]
			for k, n := range []string{".ff.up", ".ff.gate"} {
				hw, e1 := w.Narrow(0, k*inner, inner)
				hb, e2 := b.Narrow(0, k*inner, inner)
				if e1 != nil || e2 != nil {
					return nil, fmt.Errorf("minimax-h3 vae: %s ff split", p)
				}
				hf[p+n+".weight"], _ = hw.Contiguous()
				hf[p+n+".bias"], _ = hb.Contiguous()
			}
		}
		v.DecBlocks = append(v.DecBlocks, &h3ViTBlock{
			Norm1: get(p + ".norm1.weight"), Norm2: get(p + ".norm2.weight"),
			Q: lin(p+".attn.to_q", dim, dim, false), K: lin(p+".attn.to_k", dim, dim, false),
			V: lin(p+".attn.to_v", dim, dim, false), Out: lin(p+".attn.to_out.0", dim, dim, false),
			Up: lin(p+".ff.up", dim, inner, false), Gate: lin(p+".ff.gate", dim, inner, false),
			Down:   lin(p+".ff.net.2", inner, dim, false),
			Scale1: get(p + ".scale1"), Scale2: get(p + ".scale2"),
		})
	}
	v.DecNormW, v.DecNormB = get("decoder.norm_out.weight"), get("decoder.norm_out.bias")
	v.DecProjOut = lin("decoder.proj_out", dim, cfg.OutChannels*pt*ps*ps, false)
	if lerr != nil {
		return nil, lerr
	}
	if v.ones, err = tensor.Ones(dtype.F32, []int{cfg.DecHeadDim}, dev); err != nil {
		return nil, err
	}
	return v, nil
}

// reflectPad1 pads x by one reflected element at the front (when front)
// and back of dim.
func reflectPad1(x *tensor.Tensor, dim int, front bool) (*tensor.Tensor, error) {
	L := x.Dim(dim)
	parts := []*tensor.Tensor{}
	if front {
		f, err := x.Narrow(dim, 1, 1)
		if err != nil {
			return nil, err
		}
		parts = append(parts, f)
	}
	parts = append(parts, x)
	b, err := x.Narrow(dim, L-2, 1)
	if err != nil {
		return nil, err
	}
	return ops.Concat(append(parts, b), dim)
}

func (c *h3Conv3d) forward(x *tensor.Tensor) (*tensor.Tensor, error) {
	var err error
	if c.downPad {
		if x, err = reflectPad1(x, 3, false); err != nil {
			return nil, err
		}
		if x, err = reflectPad1(x, 4, false); err != nil {
			return nil, err
		}
	}
	if c.spad > 1 {
		return nil, fmt.Errorf("minimax-h3 vae: spatial padding %d not supported (1)", c.spad)
	}
	for range c.spad {
		if x.Dim(3) < 2 || x.Dim(4) < 2 {
			return nil, fmt.Errorf("minimax-h3 vae: %v too small to reflect-pad", x.Shape())
		}
		if x, err = reflectPad1(x, 3, true); err != nil {
			return nil, err
		}
		if x, err = reflectPad1(x, 4, true); err != nil {
			return nil, err
		}
	}
	if c.tpad > 0 {
		if x, err = ops.Pad(x, 2, c.tpad, 0); err != nil {
			return nil, err
		}
	}
	if x, err = x.Contiguous(); err != nil {
		return nil, err
	}
	return ops.Conv3d(x, c.W, c.B, c.stride, [3]int{0, 0, 0})
}

// frameGroupNorm is GroupNorm over each frame of x (1, C, T, H, W) alone,
// optionally followed by SiLU.
func (v *MiniMaxH3VAE) frameGroupNorm(x, w, b *tensor.Tensor, silu bool) (*tensor.Tensor, error) {
	C, T, H, W := x.Dim(1), x.Dim(2), x.Dim(3), x.Dim(4)
	y, err := permuteContig(x, 0, 2, 1, 3, 4)
	if err != nil {
		return nil, err
	}
	if y, err = y.Reshape(T, C, H, W); err != nil {
		return nil, err
	}
	if y, err = ops.GroupNorm(y, w, b, v.Cfg.Groups, v.Cfg.NormEps); err != nil {
		return nil, err
	}
	if silu {
		if y, err = ops.SiLU(y); err != nil {
			return nil, err
		}
	}
	if y, err = y.Reshape(1, T, C, H, W); err != nil {
		return nil, err
	}
	return permuteContig(y, 0, 2, 1, 3, 4)
}

func (v *MiniMaxH3VAE) res(r *h3Res, x *tensor.Tensor) (*tensor.Tensor, error) {
	h, err := v.frameGroupNorm(x, r.N1W, r.N1B, true)
	if err != nil {
		return nil, err
	}
	if h, err = r.C1.forward(h); err != nil {
		return nil, err
	}
	if h, err = v.frameGroupNorm(h, r.N2W, r.N2B, true); err != nil {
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
	return ops.Add(x, h)
}

// channelMatmul applies a 1x1x1 convolution (Cout, Cin) to x (1, Cin, T, H, W).
func channelMatmul(w, b, x *tensor.Tensor) (*tensor.Tensor, error) {
	T, H, W := x.Dim(2), x.Dim(3), x.Dim(4)
	xc, err := x.Contiguous()
	if err != nil {
		return nil, err
	}
	if xc, err = xc.Reshape(x.Dim(1), T*H*W); err != nil {
		return nil, err
	}
	y, err := ops.MatMul(w, xc)
	if err != nil {
		return nil, err
	}
	bc, err := b.Reshape(b.Dim(0), 1)
	if err != nil {
		return nil, err
	}
	if y, err = ops.Add(y, bc); err != nil {
		return nil, err
	}
	return y.Reshape(1, w.Dim(0), T, H, W)
}

// encodeTile runs the CNN encoder and quant_conv over one tile clip
// (1, 3, T, H, W) → moments (1, 2·latent, t, h, w).
func (v *MiniMaxH3VAE) encodeTile(x *tensor.Tensor) (*tensor.Tensor, error) {
	h, err := v.ConvIn.forward(x)
	if err != nil {
		return nil, err
	}
	for i, level := range v.Down {
		for _, r := range level {
			if h, err = v.res(r, h); err != nil {
				return nil, err
			}
		}
		if v.DownConv[i] != nil {
			if h, err = v.DownConv[i].forward(h); err != nil {
				return nil, err
			}
		}
	}
	if h, err = v.frameGroupNorm(h, v.NormOutW, v.NormOutB, true); err != nil {
		return nil, err
	}
	if h, err = v.ConvOut.forward(h); err != nil {
		return nil, err
	}
	return channelMatmul(v.QuantW, v.QuantB, h)
}

// splitTiles is AutoencoderKLMiniMaxH3._split_tiles: tile starts, and the
// overlaps between consecutive tiles.
func (v *MiniMaxH3VAE) splitTiles(length int) (starts []int, size int, overlaps []int) {
	tile, minOv := v.Tile, v.TileOverlap
	if tile <= 0 || tile >= length {
		return []int{0}, length, nil
	}
	n := (length + tile - 1) / tile
	for tile*n-minOv*(n-1)-length < 0 {
		n++
	}
	overlaps = make([]int, n-1)
	sum := 0
	for i := range overlaps {
		overlaps[i] = minOv
		sum += minOv
	}
	rem := tile*n - sum - length
	r := v.SpatialRatio()
	for i := 0; i < rem/r; i++ {
		overlaps[i%(n-1)] += r
	}
	starts = []int{0}
	for i := 0; i < n-1; i++ {
		starts = append(starts, starts[i]+tile-overlaps[i])
	}
	return starts, tile, overlaps
}

// blend is AutoencoderKLMiniMaxH3._blend: the last e of a's dim fade into
// b's first e, then the rest of b.
func blendDim(a, b *tensor.Tensor, e, dim int) (*tensor.Tensor, error) {
	e = min(a.Dim(dim), b.Dim(dim), e)
	if e <= 0 {
		return b, nil
	}
	wa, wb := make([]float32, e), make([]float32, e)
	for i := range e {
		p := float32(i) / float32(e)
		wa[i], wb[i] = 1-p, p
	}
	shape := make([]int, a.Rank())
	for i := range shape {
		shape[i] = 1
	}
	shape[dim] = e
	ta, err := tensor.New(wa, shape, a.Device())
	if err != nil {
		return nil, err
	}
	tb, err := tensor.New(wb, shape, a.Device())
	if err != nil {
		return nil, err
	}
	sa, err := a.Narrow(dim, a.Dim(dim)-e, e)
	if err != nil {
		return nil, err
	}
	sb, err := b.Narrow(dim, 0, e)
	if err != nil {
		return nil, err
	}
	if sa, err = ops.Mul(sa, ta); err != nil {
		return nil, err
	}
	if sb, err = ops.Mul(sb, tb); err != nil {
		return nil, err
	}
	m, err := ops.Add(sa, sb)
	if err != nil {
		return nil, err
	}
	if e == b.Dim(dim) {
		return m, nil
	}
	rest, err := b.Narrow(dim, e, b.Dim(dim)-e)
	if err != nil {
		return nil, err
	}
	return ops.Concat([]*tensor.Tensor{m, rest}, dim)
}

// stitch is _stitch_tiles over (…, H, W) tiles.
func stitchTiles(tiles [][]*tensor.Tensor, hOv, wOv []int) (*tensor.Tensor, error) {
	var rows []*tensor.Tensor
	for i, row := range tiles {
		var parts []*tensor.Tensor
		for j, tile := range row {
			var err error
			r := tile.Rank()
			if i > 0 {
				if tile, err = blendDim(tiles[i-1][j], tile, hOv[i-1], r-2); err != nil {
					return nil, err
				}
			}
			if j > 0 {
				if tile, err = blendDim(row[j-1], tile, wOv[j-1], r-1); err != nil {
					return nil, err
				}
			}
			if i < len(tiles)-1 {
				if tile, err = tile.Narrow(r-2, 0, tile.Dim(r-2)-hOv[i]); err != nil {
					return nil, err
				}
			}
			if j < len(row)-1 {
				if tile, err = tile.Narrow(r-1, 0, tile.Dim(r-1)-wOv[j]); err != nil {
					return nil, err
				}
			}
			parts = append(parts, tile)
		}
		rr, err := ops.Concat(parts, parts[0].Rank()-1)
		if err != nil {
			return nil, err
		}
		rows = append(rows, rr)
	}
	return ops.Concat(rows, rows[0].Rank()-2)
}

// tiled runs f over the spatial tiles of a clip x (…, H, W) laid out in
// pixel space (scale: pixels per x element) and stitches the results
// (outScale: result elements per pixel / scale).
func (v *MiniMaxH3VAE) tiled(x *tensor.Tensor, scale int, f func(*tensor.Tensor) (*tensor.Tensor, error), outPerPixel func(int) int) (*tensor.Tensor, error) {
	r := x.Rank()
	ys, th, yo := v.splitTiles(x.Dim(r-2) * scale)
	xs, tw, xo := v.splitTiles(x.Dim(r-1) * scale)
	tiles := make([][]*tensor.Tensor, len(ys))
	for i, y0 := range ys {
		for _, x0 := range xs {
			t, err := x.Narrow(r-2, y0/scale, th/scale)
			if err != nil {
				return nil, err
			}
			if t, err = t.Narrow(r-1, x0/scale, tw/scale); err != nil {
				return nil, err
			}
			if t, err = t.Contiguous(); err != nil {
				return nil, err
			}
			o, err := f(t)
			if err != nil {
				return nil, err
			}
			tiles[i] = append(tiles[i], o)
		}
	}
	if len(ys) == 1 && len(xs) == 1 {
		return tiles[0][0], nil
	}
	conv := func(ov []int) []int {
		out := make([]int, len(ov))
		for i, o := range ov {
			out[i] = outPerPixel(o)
		}
		return out
	}
	return stitchTiles(tiles, conv(yo), conv(xo))
}

// EncodeMoments encodes pixels (1, 3, F, H, W) (ImageNet-normalised) into
// the posterior moments (1, 2·latent, f, h, w): mean, then log-variance.
// One frame takes the spatial path alone; longer inputs are padded with
// their last frame to whole 17-frame clips, encoded clip by clip, and the
// trailing token_drop latent frames dropped.
func (v *MiniMaxH3VAE) EncodeMoments(x *tensor.Tensor) (*tensor.Tensor, error) {
	clip := func(c *tensor.Tensor) (*tensor.Tensor, error) {
		r := v.SpatialRatio()
		return v.tiled(c, 1, v.encodeTile, func(o int) int { return o / r })
	}
	F := x.Dim(2)
	if F == 1 {
		return clip(x)
	}
	L := v.Cfg.ClipLength
	var err error
	if pad := (L - F%L) % L; pad > 0 {
		last, err := x.Narrow(2, F-1, 1)
		if err != nil {
			return nil, err
		}
		parts := []*tensor.Tensor{x}
		for range pad {
			parts = append(parts, last)
		}
		if x, err = ops.Concat(parts, 2); err != nil {
			return nil, err
		}
	}
	var outs []*tensor.Tensor
	for i := 0; i < x.Dim(2)/L; i++ {
		c, err := x.Narrow(2, i*L, L)
		if err != nil {
			return nil, err
		}
		if c, err = c.Contiguous(); err != nil {
			return nil, err
		}
		o, err := clip(c)
		if err != nil {
			return nil, err
		}
		outs = append(outs, o)
	}
	m, err := ops.Concat(outs, 2)
	if err != nil {
		return nil, err
	}
	if d := v.Cfg.TokenDrop; d > 0 {
		if m, err = m.Narrow(2, 0, m.Dim(2)-d); err != nil {
			return nil, err
		}
		return m.Contiguous()
	}
	return m, nil
}

// vitRoPE is MiniMaxH3VideoRotaryPosEmbed for an f x h x w grid plus
// extra tokens at position 0: (1, N, 1, R) cos / sin. The image decoder's
// has the h and w axes only.
func (v *MiniMaxH3VAE) vitRoPE(f, h, w, extra int, dev device.Device) (*tensor.Tensor, *tensor.Tensor, error) {
	R := int(float64(v.Cfg.DecHeadDim) * v.Cfg.DecRopeDimRatio)
	axes := []int{0, 1, 2}
	if v.Cfg.Image() {
		axes = axes[1:]
	}
	A := len(axes)
	nf := R / (2 * A)
	inv := make([]float32, nf)
	for j := range nf {
		e := float32(j) * float32(2*A) / float32(R) // torch.arange(0, 1, 2A / R)
		inv[j] = 1 / float32(math.Pow(v.Cfg.DecRopeTheta, float64(e)))
	}
	grid := func(n int) []float32 {
		g := make([]float32, n)
		for i := range n {
			g[i] = 2*((float32(i)+0.5)/float32(n)) - 1
		}
		return g
	}
	gt, gh, gw := grid(f), grid(h), grid(w)
	N := f*h*w + extra
	cs, sn := make([]float32, N*R), make([]float32, N*R)
	twoPi := float32(2 * math.Pi)
	for s := range N {
		var p [3]float32
		if s < f*h*w {
			p = [3]float32{gt[s/(h*w)], gh[s/w%h], gw[s%w]}
		}
		for a, ax := range axes {
			for j := range nf {
				ang := float64(twoPi * p[ax] * inv[j])
				c, si := float32(math.Cos(ang)), float32(math.Sin(ang))
				for _, o := range []int{a*nf + j, A*nf + a*nf + j} {
					cs[s*R+o], sn[s*R+o] = c, si
				}
			}
		}
	}
	c, err := tensor.New(cs, []int{1, N, 1, R}, dev)
	if err != nil {
		return nil, nil, err
	}
	s, err := tensor.New(sn, []int{1, N, 1, R}, dev)
	return c, s, err
}

func (v *MiniMaxH3VAE) vitBlock(b *h3ViTBlock, x, cos, sin *tensor.Tensor) (*tensor.Tensor, error) {
	if v.vitFusedOK(b, x) {
		if y, ok, err := v.vitBlockFused(b, x, cos, sin); err != nil || ok {
			return y, err
		}
	}
	H, Dh := v.Cfg.DecHeads, v.Cfg.DecHeadDim
	N := x.Dim(0)
	n, err := ops.RMSNorm(x, b.Norm1, v.Cfg.DecNormEps)
	if err != nil {
		return nil, err
	}
	head := func(l *nn.Linear, norm bool) (*tensor.Tensor, error) {
		y, err := l.Forward(n)
		if err != nil {
			return nil, err
		}
		if y, err = y.Reshape(1, N, H, Dh); err != nil {
			return nil, err
		}
		if !norm {
			return y, nil
		}
		if y, err = ops.RMSNorm(y, v.ones, v.Cfg.DecNormEps); err != nil {
			return nil, err
		}
		return h3RoPE(y, cos, sin)
	}
	q, err := head(b.Q, true)
	if err != nil {
		return nil, err
	}
	k, err := head(b.K, true)
	if err != nil {
		return nil, err
	}
	vv, err := head(b.V, false)
	if err != nil {
		return nil, err
	}
	o, err := h3Attend(q, k, vv, b.Q.Mixed16)
	if err != nil {
		return nil, err
	}
	if o, err = o.Reshape(N, H*Dh); err != nil {
		return nil, err
	}
	if o, err = b.Out.Forward(o); err != nil {
		return nil, err
	}
	if o, err = ops.Mul(o, b.Scale1); err != nil {
		return nil, err
	}
	if x, err = ops.Add(x, o); err != nil {
		return nil, err
	}
	if n, err = ops.RMSNorm(x, b.Norm2, v.Cfg.DecNormEps); err != nil {
		return nil, err
	}
	u, err := b.Up.Forward(n)
	if err != nil {
		return nil, err
	}
	g, err := b.Gate.Forward(n)
	if err != nil {
		return nil, err
	}
	if g, err = ops.SiLU(g); err != nil {
		return nil, err
	}
	if u, err = ops.Mul(u, g); err != nil {
		return nil, err
	}
	if u, err = b.Down.Forward(u); err != nil {
		return nil, err
	}
	if u, err = ops.Mul(u, b.Scale2); err != nil {
		return nil, err
	}
	return ops.Add(x, u)
}

// decodeTile runs post_quant_conv and the ViT decoder on one latent tile
// clip (1, latent, f, h, w) → pixels (1, 3, 4f, 16h, 16w), or (1, 3, f,
// 16h, 16w) for the image decoder.
func (v *MiniMaxH3VAE) decodeTile(z *tensor.Tensor) (*tensor.Tensor, error) {
	f, h, w := z.Dim(2), z.Dim(3), z.Dim(4)
	C := v.Cfg.LatentChannels
	x, err := channelMatmul(v.PostQuantW, v.PostQuantB, z)
	if err != nil {
		return nil, err
	}
	if x, err = x.Reshape(C, f*h*w); err != nil {
		return nil, err
	}
	if x, err = transposeC(x); err != nil { // (f·h·w, C)
		return nil, err
	}
	if x, err = v.DecProjIn.Forward(x); err != nil {
		return nil, err
	}
	np := f * h * w
	zero, err := tensor.Zeros(x.DType(), []int{1, x.Dim(1)}, x.Device())
	if err != nil {
		return nil, err
	}
	reg := v.Registers
	if reg.DType() != x.DType() {
		if reg, err = ops.Cast(reg, x.DType()); err != nil {
			return nil, err
		}
	}
	if x, err = ops.Concat([]*tensor.Tensor{x, reg, zero}, 0); err != nil {
		return nil, err
	}
	cos, sin, err := v.vitRoPE(f, h, w, v.Registers.Dim(0)+1, x.Device())
	if err != nil {
		return nil, err
	}
	for i, b := range v.DecBlocks {
		if x, err = v.vitBlock(b, x, cos, sin); err != nil {
			return nil, fmt.Errorf("minimax-h3 vae decoder block %d: %w", i, err)
		}
	}
	if x, err = x.Narrow(0, 0, np); err != nil {
		return nil, err
	}
	if x, err = ops.LayerNorm(x, v.DecNormW, v.DecNormB, v.Cfg.DecNormEps); err != nil {
		return nil, err
	}
	if x, err = v.DecProjOut.Forward(x); err != nil {
		return nil, err
	}
	pt, ps, oc := v.decFrames(), v.SpatialRatio(), v.Cfg.OutChannels
	if x, err = x.Reshape(f, h, w, oc, pt, ps, ps); err != nil {
		return nil, err
	}
	if x, err = permuteContig(x, 3, 0, 4, 1, 5, 2, 6); err != nil {
		return nil, err
	}
	return x.Reshape(1, oc, f*pt, h*ps, w*ps)
}

func (v *MiniMaxH3VAE) decodeClip(z *tensor.Tensor) (*tensor.Tensor, error) {
	r := v.SpatialRatio()
	// Tiles are laid out in pixel space over the latent grid.
	return v.tiled(z, r, v.decodeTile, func(o int) int { return o })
}

// DecodeImage decodes MiniMax-H3-Image's latents (1, latent, h, w)
// (denormalised) into pixels (1, 3, 16h, 16w) in the encoder's
// ImageNet-normalised space, tile by tile. Each tile goes to the host and
// they are blended there, so the device holds one tile at a time whatever
// the image's size; the result is on the CPU.
func (v *MiniMaxH3VAE) DecodeImage(z *tensor.Tensor) (*tensor.Tensor, error) {
	if !v.Cfg.Image() {
		return nil, fmt.Errorf("minimax-h3 vae: DecodeImage needs MiniMax-H3-Image's autoencoder")
	}
	h, w := z.Dim(2), z.Dim(3)
	z, err := z.Contiguous()
	if err != nil {
		return nil, err
	}
	if z, err = z.Reshape(1, z.Dim(1), 1, h, w); err != nil {
		return nil, err
	}
	out, err := v.tiled(z, v.SpatialRatio(), func(t *tensor.Tensor) (*tensor.Tensor, error) {
		y, err := v.decodeTile(t)
		if err != nil {
			return nil, err
		}
		return y.To(device.CPU())
	}, func(o int) int { return o })
	if err != nil {
		return nil, err
	}
	if out, err = out.Contiguous(); err != nil {
		return nil, err
	}
	return out.Reshape(1, out.Dim(1), out.Dim(3), out.Dim(4))
}

// Decode decodes latents (1, latent, f, h, w) (denormalised) into pixels
// (1, 3, F, 16h, 16w) in the encoder's ImageNet-normalised space:
// AutoencoderKLMiniMaxH3._decode's overlapping clips (token_drop's tail
// cross-faded into the next clip) and spatial tiles.
func (v *MiniMaxH3VAE) Decode(z *tensor.Tensor) (*tensor.Tensor, error) {
	tpc, drop, pt := v.TokensPerChunk(), v.Cfg.TokenDrop, v.TemporalRatio()
	prePad := (pt - v.Cfg.ClipLength%pt) % pt
	tokOverlap := (tpc - drop%tpc) % tpc
	frameOverlap := max(tokOverlap*pt-prePad, 0)
	chunkFrames := tpc * pt
	nz := z.Dim(2)
	nTok := nz + drop
	padTok := (tpc - nTok%tpc) % tpc
	dropped := 0
	if drop > 0 {
		dropped = 1
	}
	nChunks := (nTok+padTok)/tpc - dropped
	var err error
	if padTok > 0 {
		last, err := z.Narrow(2, nz-1, 1)
		if err != nil {
			return nil, err
		}
		parts := []*tensor.Tensor{z}
		for range padTok {
			parts = append(parts, last)
		}
		if z, err = ops.Concat(parts, 2); err != nil {
			return nil, err
		}
	}
	if nChunks <= 0 {
		return nil, fmt.Errorf("minimax-h3 vae: %d latent frames are too few to decode", nz)
	}
	var chunks []*tensor.Tensor
	var overlap *tensor.Tensor
	for i := range nChunks {
		start := i * tpc
		n := min(tpc+tokOverlap, z.Dim(2)-start)
		c, err := z.Narrow(2, start, n)
		if err != nil {
			return nil, err
		}
		if c, err = c.Contiguous(); err != nil {
			return nil, err
		}
		clip, err := v.decodeClip(c)
		if err != nil {
			return nil, err
		}
		for j := 0; j <= dropped; j++ {
			fs := j * chunkFrames
			fn := min(chunkFrames, clip.Dim(2)-fs)
			if fn <= prePad { // an empty tail: nothing to cross-fade
				if j > 0 {
					overlap = nil
				}
				continue
			}
			ch, err := clip.Narrow(2, fs+prePad, fn-prePad)
			if err != nil {
				return nil, err
			}
			if j == 0 {
				if overlap != nil {
					if ch, err = blendDim(overlap, ch, frameOverlap, 2); err != nil {
						return nil, err
					}
				}
				chunks = append(chunks, ch)
			} else {
				overlap = ch
			}
		}
	}
	if overlap != nil {
		chunks = append(chunks, overlap)
	}
	dec, err := ops.Concat(chunks, 2)
	if err != nil {
		return nil, err
	}
	if padTok > 0 {
		tail := v.Cfg.ClipLength % pt
		before := z.Dim(2) - padTok
		padFrames := 0
		for k := range padTok {
			if tail != 0 && (before+k)%tpc == 0 {
				padFrames += tail
			} else {
				padFrames += pt
			}
		}
		if dec, err = dec.Narrow(2, 0, dec.Dim(2)-padFrames); err != nil {
			return nil, err
		}
	}
	return dec.Contiguous()
}
