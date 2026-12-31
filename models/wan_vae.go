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

// WanVAEConfig is diffusers' AutoencoderKLWan config: Wan2.1's 16-channel
// 4 x 8 x 8 VAE (is_residual false) and Wan2.2-TI2V-5B's 48-channel
// 4 x 16 x 16 one (is_residual true, patch_size 2, decoder_base_dim).
type WanVAEConfig struct {
	BaseDim            int       `json:"base_dim"`
	DecoderBaseDim     *int      `json:"decoder_base_dim"`
	ZDim               int       `json:"z_dim"`
	DimMult            []int     `json:"dim_mult"`
	NumResBlocks       int       `json:"num_res_blocks"`
	AttnScales         []float64 `json:"attn_scales"`
	TemperalDownsample []bool    `json:"temperal_downsample"`
	IsResidual         bool      `json:"is_residual"`
	InChannels         int       `json:"in_channels"`
	OutChannels        int       `json:"out_channels"`
	PatchSize          *int      `json:"patch_size"`
	LatentsMean        []float32 `json:"latents_mean"`
	LatentsStd         []float32 `json:"latents_std"`
}

func (c *WanVAEConfig) patch() int {
	if c.PatchSize == nil || *c.PatchSize < 1 {
		return 1
	}
	return *c.PatchSize
}

// WanVAE is AutoencoderKLWan with diffusers' chunked, feature-cached
// processing: the encoder sees the first frame, then chunks of 4; the
// decoder one latent frame at a time. Every causal 3-D convolution keeps
// the last two frames of its input between chunks (diffusers' feat_cache,
// CACHE_T = 2), so activations scale with one chunk, not the clip.
// Tensors are (1, C, T, H, W) F32 throughout.
//
// Qwen-Image 2.1's VAE is the same network with 2-D "causal" convolutions
// (kT = 1); LoadQwenImageVAE builds its decoder here.
type WanVAE struct {
	Cfg WanVAEConfig

	// Encoder (nil when only the decoder was loaded).
	EncConvIn  *wanConv
	EncDown    []wanBlock
	EncMid     *wanMid
	EncNormOut *tensor.Tensor
	EncConvOut *wanConv
	QuantConv  *wanConv

	PostQuantConv *wanConv
	DecConvIn     *wanConv
	DecMid        *wanMid
	DecUp         []*wanUpBlock
	DecNormOut    *tensor.Tensor
	DecConvOut    *wanConv

	convs []*wanConv // every convolution, for SetConv16
}

// SetConv16 runs every convolution at 16 bits (dt BF16 or F16: input and
// weights rounded, F32 accumulation in cuDNN, output widened back to F32),
// leaving the rest of the network in F32. On CUDA a 480 x 832 decode's
// convolutions are ~6x faster; the video moves by ~1e-2 (BF16) of its
// [-1, 1] range. Any other dt switches back to F32 convolutions.
func (v *WanVAE) SetConv16(dt dtype.DType) {
	use := dt == dtype.BF16 || dt == dtype.F16
	for _, c := range v.convs {
		if c.use16 && c.dt16 != dt {
			c.w16, c.b16 = nil, nil
		}
		c.use16, c.dt16 = use, dt
	}
}

// wanConv is WanCausalConv3d (and the per-frame Conv2d layers, as kT = 1):
// padT zero frames in front (2·p_t, none behind) or, between chunks, the
// cached last frames of the previous chunk in their place.
type wanConv struct {
	W, B   *tensor.Tensor // (Cout, Cin, kT, kH, kW), (Cout,)
	stride [3]int
	padHW  [2]int
	padT   int

	use16    bool // WanVAE.SetConv16
	dt16     dtype.DType
	w16, b16 *tensor.Tensor // W and B at dt16, made on first use
}

// wanStream is one encode or decode pass's state: each causal convolution's
// cached input frames, and which resamplers have seen their first chunk
// (diffusers' "Rep" marker / the first downsample3d call).
type wanStream struct {
	cache   map[*wanConv]*tensor.Tensor
	started map[*wanResample]bool
}

func newWanStream() *wanStream {
	return &wanStream{cache: map[*wanConv]*tensor.Tensor{}, started: map[*wanResample]bool{}}
}

type wanBlock interface {
	forward(x *tensor.Tensor, s *wanStream, first bool) (*tensor.Tensor, error)
}

type wanRes struct {
	Norm1, Norm2 *tensor.Tensor
	Conv1, Conv2 *wanConv
	Shortcut     *wanConv // nil when in == out
}

type wanAttn struct {
	Norm      *tensor.Tensor
	QKV, Proj *wanConv
}

type wanMid struct {
	Res0, Res1 *wanRes
	Attn       *wanAttn
}

const (
	wanUp2D = iota
	wanUp3D
	wanDown2D
	wanDown3D
)

// wanResample is WanResample: nearest x2 + 3 x 3 conv per frame (up), or
// right/bottom zero pad + 3 x 3 stride-2 conv (down), with a temporal
// (3, 1, 1) conv doubling (up3d) or halving (down3d) the frames.
type wanResample struct {
	mode int
	Conv *wanConv
	Time *wanConv
}

// wanUpBlock is WanUpBlock (Wan2.1) or WanResidualUpBlock (Wan2.2, with
// the DupUp3D shortcut of its input when it upsamples).
type wanUpBlock struct {
	Res           []*wanRes
	Up            *wanResample
	dupIn, dupOut int // 0: no DupUp3D shortcut
	dupT          int
}

// wanDownBlock is WanResidualDownBlock (Wan2.2): residual blocks, an
// optional downsampler, plus the AvgDown3D shortcut of its input.
type wanDownBlock struct {
	Res           []*wanRes
	Down          *wanResample
	avgIn, avgOut int
	avgT, avgS    int
}

func permuteContig(x *tensor.Tensor, perm ...int) (*tensor.Tensor, error) {
	p, err := x.Permute(perm...)
	if err != nil {
		return nil, err
	}
	return p.Contiguous()
}

// lastFrames is a contiguous copy of the last n frames of (1, C, T, H, W).
func lastFrames(x *tensor.Tensor, n int) (*tensor.Tensor, error) {
	T := x.Dim(2)
	n = min(n, T)
	return narrowContig(x, 2, T-n, n)
}

// inDType is the dtype conv computes at, which a producer of its input
// may write directly (chanRMSAct).
func (c *wanConv) inDType() dtype.DType {
	if c.use16 {
		return c.dt16
	}
	return dtype.F32
}

func (c *wanConv) conv(x *tensor.Tensor) (*tensor.Tensor, error) { return c.convAdd(x, nil) }

// convAdd is conv(x) + res (res nil: none); at F32 one fused kernel on CUDA.
func (c *wanConv) convAdd(x, res *tensor.Tensor) (*tensor.Tensor, error) {
	pad := [3]int{0, c.padHW[0], c.padHW[1]}
	if !c.use16 {
		if res != nil {
			return ops.Conv3dFused(x, c.W, c.B, c.stride, pad, ops.ConvFusion{Residual: res})
		}
		return ops.Conv3d(x, c.W, c.B, c.stride, pad)
	}
	y, err := c.conv16(x, pad)
	if err != nil || res == nil {
		return y, err
	}
	return ops.Add(y, res)
}

func (c *wanConv) conv16(x *tensor.Tensor, pad [3]int) (*tensor.Tensor, error) {
	var err error
	if c.w16 == nil {
		if c.w16, err = ops.Cast(c.W, c.dt16); err != nil {
			return nil, err
		}
		if c.B != nil {
			if c.b16, err = ops.Cast(c.B, c.dt16); err != nil {
				return nil, err
			}
		}
	}
	xh := x
	if x.DType() != c.dt16 {
		if xh, err = ops.Cast(x, c.dt16); err != nil {
			return nil, err
		}
	}
	y, err := ops.Conv3d(xh, c.w16, c.b16, c.stride, pad)
	if err != nil {
		return nil, err
	}
	return ops.Cast(y, dtype.F32)
}

// forward is WanCausalConv3d.forward with the feature cache: the input is
// prefixed with the cached frames of the stream (or zeros at its start) and
// the last two frames of the stream so far are kept for the next chunk.
func (c *wanConv) forward(x *tensor.Tensor, s *wanStream) (*tensor.Tensor, error) {
	return c.forwardAdd(x, s, nil)
}

// forwardAdd is forward(x, s) + res (res nil: none).
func (c *wanConv) forwardAdd(x *tensor.Tensor, s *wanStream, res *tensor.Tensor) (*tensor.Tensor, error) {
	if c.padT == 0 {
		return c.convAdd(x, res)
	}
	prev := s.cache[c]
	var next *tensor.Tensor
	var err error
	if x.Dim(2) >= 2 || prev == nil {
		next, err = lastFrames(x, 2)
	} else {
		var p *tensor.Tensor
		if p, err = lastFrames(prev, 1); err == nil {
			next, err = ops.Concat([]*tensor.Tensor{p, x}, 2)
		}
	}
	if err != nil {
		return nil, err
	}
	in, pad := x, c.padT
	if prev != nil {
		if in, err = ops.Concat([]*tensor.Tensor{prev, x}, 2); err != nil {
			return nil, err
		}
		pad -= prev.Dim(2)
	}
	if pad > 0 && in.DType() == dtype.F32 && !c.use16 {
		// The zero frames in front inside the convolution (CUDA: read as
		// zeros by the kernel; elsewhere Pad).
		s.cache[c] = next
		return ops.Conv3dFused(in, c.W, c.B, c.stride, [3]int{0, c.padHW[0], c.padHW[1]},
			ops.ConvFusion{CausalPad: pad, Residual: res})
	}
	if pad > 0 && in.DType() == dtype.F32 {
		if in, err = ops.Pad(in, 2, pad, 0); err != nil {
			return nil, err
		}
	} else if pad > 0 { // 16-bit input (chanRMSAct): zero frames in front by concatenation
		sh := in.Shape().Dims()
		sh[2] = pad
		z, err := tensor.Zeros(in.DType(), sh, in.Device())
		if err != nil {
			return nil, err
		}
		if in, err = ops.Concat([]*tensor.Tensor{z, in}, 2); err != nil {
			return nil, err
		}
	}
	s.cache[c] = next
	return c.convAdd(in, res)
}

// chanRMS is WanRMS_norm over the channels (dim 1) of an (N, C, ...)
// tensor: F.normalize(x, dim=1) · √C · γ, i.e. x / rms(x) · γ.
func chanRMS(x, gamma *tensor.Tensor) (*tensor.Tensor, error) {
	if ops.WanChanRMSOK(x) && x.DType() == dtype.F32 {
		return ops.WanChanRMS(x, gamma, 1e-24, false, dtype.F32)
	}
	r := x.Rank()
	fwd, back := make([]int, r), make([]int, r)
	fwd[0], back[0] = 0, 0
	for i := 1; i < r-1; i++ {
		fwd[i] = i + 1
	}
	fwd[r-1] = 1
	back[1] = r - 1
	for i := 2; i < r; i++ {
		back[i] = i - 1
	}
	p, err := permuteContig(x, fwd...)
	if err != nil {
		return nil, err
	}
	if p, err = ops.RMSNorm(p, gamma, 1e-24); err != nil {
		return nil, err
	}
	return permuteContig(p, back...)
}

// chanRMSAct is chanRMS then SiLU, written at out (the next convolution's
// dtype). On CUDA one kernel without the permutes (ops.WanChanRMS: they
// were half of a BF16 decode's GPU time); elsewhere chanRMS and SiLU at F32
// (the convolution casts).
func chanRMSAct(x, gamma *tensor.Tensor, out dtype.DType) (*tensor.Tensor, error) {
	if ops.WanChanRMSOK(x) && x.DType() == dtype.F32 && (out == dtype.F32 || out == dtype.BF16) {
		return ops.WanChanRMS(x, gamma, 1e-24, true, out)
	}
	y, err := chanRMS(x, gamma)
	if err != nil {
		return nil, err
	}
	return ops.SiLU(y)
}

func (b *wanRes) forward(x *tensor.Tensor, s *wanStream, _ bool) (*tensor.Tensor, error) {
	h := x
	var err error
	if b.Shortcut != nil {
		if h, err = b.Shortcut.conv(x); err != nil {
			return nil, err
		}
	}
	y, err := chanRMSAct(x, b.Norm1, b.Conv1.inDType())
	if err != nil {
		return nil, err
	}
	if y, err = b.Conv1.forward(y, s); err != nil {
		return nil, err
	}
	if y, err = chanRMSAct(y, b.Norm2, b.Conv2.inDType()); err != nil {
		return nil, err
	}
	return b.Conv2.forwardAdd(y, s, h)
}

// forward is WanAttentionBlock: single-head attention over each frame's
// pixels with 1 x 1 projections.
func (a *wanAttn) forward(x *tensor.Tensor) (*tensor.Tensor, error) {
	C, T, H, W := x.Dim(1), x.Dim(2), x.Dim(3), x.Dim(4)
	n, err := chanRMS(x, a.Norm)
	if err != nil {
		return nil, err
	}
	qkv, err := a.QKV.conv(n) // (1, 3C, T, H, W)
	if err != nil {
		return nil, err
	}
	if qkv, err = permuteContig(qkv, 0, 2, 3, 4, 1); err != nil { // (1, T, H, W, 3C)
		return nil, err
	}
	if qkv, err = qkv.Reshape(T, 1, H*W, 3*C); err != nil {
		return nil, err
	}
	var qkvs [3]*tensor.Tensor
	for i := range qkvs {
		if qkvs[i], err = narrowContig(qkv, 3, i*C, C); err != nil {
			return nil, err
		}
	}
	o, err := nn.SDPA(qkvs[0], qkvs[1], qkvs[2], nil) // (T, 1, HW, C)
	if err != nil {
		return nil, err
	}
	if o, err = o.Reshape(1, T, H, W, C); err != nil {
		return nil, err
	}
	if o, err = permuteContig(o, 0, 4, 1, 2, 3); err != nil {
		return nil, err
	}
	if o, err = a.Proj.conv(o); err != nil {
		return nil, err
	}
	return ops.Add(o, x)
}

func (m *wanMid) forward(x *tensor.Tensor, s *wanStream) (*tensor.Tensor, error) {
	x, err := m.Res0.forward(x, s, false)
	if err != nil {
		return nil, err
	}
	if x, err = m.Attn.forward(x); err != nil {
		return nil, err
	}
	return m.Res1.forward(x, s, false)
}

func (r *wanResample) forward(x *tensor.Tensor, s *wanStream, _ bool) (*tensor.Tensor, error) {
	var err error
	if r.mode == wanUp3D {
		if !s.started[r] {
			s.started[r] = true // the first chunk keeps its frame count
		} else {
			C, T, H, W := x.Dim(1), x.Dim(2), x.Dim(3), x.Dim(4)
			y, err := r.Time.forward(x, s) // (1, 2C, T, H, W)
			if err != nil {
				return nil, err
			}
			if y, err = y.Reshape(2, C, T, H, W); err != nil {
				return nil, err
			}
			if y, err = permuteContig(y, 1, 2, 0, 3, 4); err != nil { // (C, T, 2, H, W)
				return nil, err
			}
			if x, err = y.Reshape(1, C, 2*T, H, W); err != nil {
				return nil, err
			}
		}
	}
	C, T, H, W := x.Dim(1), x.Dim(2), x.Dim(3), x.Dim(4)
	switch r.mode {
	case wanUp2D, wanUp3D:
		if x, err = x.Reshape(1, C*T, H, W); err != nil {
			return nil, err
		}
		if x, err = ops.UpsampleNearest(x, [2]int{2, 2}); err != nil {
			return nil, err
		}
		if x, err = x.Reshape(1, C, T, 2*H, 2*W); err != nil {
			return nil, err
		}
	default:
		if x, err = ops.Pad(x, 3, 0, 1); err != nil {
			return nil, err
		}
		if x, err = ops.Pad(x, 4, 0, 1); err != nil {
			return nil, err
		}
	}
	if x, err = r.Conv.conv(x); err != nil {
		return nil, err
	}
	if r.mode == wanDown3D {
		last, err := lastFrames(x, 1)
		if err != nil {
			return nil, err
		}
		if !s.started[r] {
			s.started[r] = true // the first chunk passes through untouched
		} else {
			if x, err = ops.Concat([]*tensor.Tensor{s.cache[r.Time], x}, 2); err != nil {
				return nil, err
			}
			if x, err = r.Time.conv(x); err != nil {
				return nil, err
			}
		}
		s.cache[r.Time] = last
	}
	return x, nil
}

// dupUp is DupUp3D: channels repeated and folded into an (fT, 2, 2)
// upscale; the first chunk drops the fT − 1 leading frames.
func dupUp(x *tensor.Tensor, in, out, fT int, first bool) (*tensor.Tensor, error) {
	T, H, W := x.Dim(2), x.Dim(3), x.Dim(4)
	r := out * fT * 4 / in
	y, err := x.Reshape(in, 1, T*H*W)
	if err != nil {
		return nil, err
	}
	if y, err = y.Expand(in, r, T*H*W); err != nil {
		return nil, err
	}
	if y, err = y.Contiguous(); err != nil {
		return nil, err
	}
	if y, err = y.Reshape(out, fT, 2, 2, T, H, W); err != nil {
		return nil, err
	}
	if y, err = permuteContig(y, 0, 4, 1, 5, 2, 6, 3); err != nil { // (out, T, fT, H, 2, W, 2)
		return nil, err
	}
	if y, err = y.Reshape(1, out, T*fT, 2*H, 2*W); err != nil {
		return nil, err
	}
	if first && fT > 1 {
		return narrowContig(y, 2, fT-1, T*fT-(fT-1))
	}
	return y, nil
}

// avgDown is AvgDown3D: zero frames in front up to a multiple of fT, then
// (fT, fS, fS) cells folded into channels and averaged in groups.
func avgDown(x *tensor.Tensor, in, out, fT, fS int) (*tensor.Tensor, error) {
	var err error
	if p := (fT - x.Dim(2)%fT) % fT; p > 0 {
		if x, err = ops.Pad(x, 2, p, 0); err != nil {
			return nil, err
		}
	}
	T, H, W := x.Dim(2)/fT, x.Dim(3)/fS, x.Dim(4)/fS
	g := in * fT * fS * fS / out
	if x, err = x.Reshape(in, T, fT, H, fS, W, fS); err != nil {
		return nil, err
	}
	if x, err = permuteContig(x, 0, 2, 4, 6, 1, 3, 5); err != nil { // (in, fT, fS, fS, T, H, W)
		return nil, err
	}
	if x, err = x.Reshape(out, g, T*H*W); err != nil {
		return nil, err
	}
	if g > 1 {
		if x, err = permuteContig(x, 0, 2, 1); err != nil {
			return nil, err
		}
		if x, err = ops.Mean(x, ops.ReduceOptions{Axes: []int{2}}); err != nil {
			return nil, err
		}
	}
	return x.Reshape(1, out, T, H, W)
}

func (u *wanUpBlock) forward(x *tensor.Tensor, s *wanStream, first bool) (*tensor.Tensor, error) {
	y := x
	var err error
	for _, r := range u.Res {
		if y, err = r.forward(y, s, first); err != nil {
			return nil, err
		}
	}
	if u.Up != nil {
		if y, err = u.Up.forward(y, s, first); err != nil {
			return nil, err
		}
	}
	if u.dupOut == 0 {
		return y, nil
	}
	sc, err := dupUp(x, u.dupIn, u.dupOut, u.dupT, first)
	if err != nil {
		return nil, err
	}
	return ops.Add(y, sc)
}

func (d *wanDownBlock) forward(x *tensor.Tensor, s *wanStream, first bool) (*tensor.Tensor, error) {
	y := x
	var err error
	for _, r := range d.Res {
		if y, err = r.forward(y, s, first); err != nil {
			return nil, err
		}
	}
	if d.Down != nil {
		if y, err = d.Down.forward(y, s, first); err != nil {
			return nil, err
		}
	}
	sc, err := avgDown(x, d.avgIn, d.avgOut, d.avgT, d.avgS)
	if err != nil {
		return nil, err
	}
	return ops.Add(y, sc)
}

// patchify is diffusers' patchify: (1, C, F, H, W) → (1, C·p², F, H/p,
// W/p), channel c·p² + pw·p + ph.
func wanPatchify(x *tensor.Tensor, p int) (*tensor.Tensor, error) {
	if p == 1 {
		return x, nil
	}
	C, F, H, W := x.Dim(1), x.Dim(2), x.Dim(3), x.Dim(4)
	if H%p != 0 || W%p != 0 {
		return nil, fmt.Errorf("wan vae: %d x %d not divisible by patch size %d", H, W, p)
	}
	y, err := x.Reshape(C, F, H/p, p, W/p, p)
	if err != nil {
		return nil, err
	}
	if y, err = permuteContig(y, 0, 5, 3, 1, 2, 4); err != nil {
		return nil, err
	}
	return y.Reshape(1, C*p*p, F, H/p, W/p)
}

// wanUnpatchify inverts wanPatchify.
func wanUnpatchify(x *tensor.Tensor, p int) (*tensor.Tensor, error) {
	if p == 1 {
		return x, nil
	}
	C, F, H, W := x.Dim(1)/(p*p), x.Dim(2), x.Dim(3), x.Dim(4)
	y, err := x.Reshape(C, p, p, F, H, W)
	if err != nil {
		return nil, err
	}
	if y, err = permuteContig(y, 0, 3, 4, 2, 5, 1); err != nil {
		return nil, err
	}
	return y.Reshape(1, C, F, H*p, W*p)
}

// encodeChunk is WanEncoder3d.forward + quant_conv on one chunk.
func (v *WanVAE) encodeChunk(x *tensor.Tensor, s *wanStream) (*tensor.Tensor, error) {
	x, err := v.EncConvIn.forward(x, s)
	if err != nil {
		return nil, err
	}
	for i, b := range v.EncDown {
		if x, err = b.forward(x, s, false); err != nil {
			return nil, fmt.Errorf("wan vae down block %d: %w", i, err)
		}
	}
	if x, err = v.EncMid.forward(x, s); err != nil {
		return nil, err
	}
	if x, err = chanRMSAct(x, v.EncNormOut, v.EncConvOut.inDType()); err != nil {
		return nil, err
	}
	if x, err = v.EncConvOut.forward(x, s); err != nil {
		return nil, err
	}
	return v.QuantConv.conv(x)
}

// Encode is AutoencoderKLWan._encode: a clip (1, 3, F, H, W) in [-1, 1]
// to the posterior moments (1, 2·z, 1 + (F−1)/4, H/s, W/s), mean then
// log-variance, chunked as diffusers does (first frame, then 4 at a time;
// trailing frames past 1 + 4k are dropped, as there).
func (v *WanVAE) Encode(x *tensor.Tensor) (*tensor.Tensor, error) {
	return v.EncodeChunked(x, 4)
}

// EncodeChunked is Encode with chunk frames (a multiple of 4) per step
// after the first frame; every multiple of 4 gives the same result,
// larger chunks trading memory for fewer, bigger convolutions.
func (v *WanVAE) EncodeChunked(x *tensor.Tensor, chunk int) (*tensor.Tensor, error) {
	if v.EncConvIn == nil {
		return nil, fmt.Errorf("wan vae: encoder not loaded")
	}
	if chunk < 4 || chunk%4 != 0 {
		return nil, fmt.Errorf("wan vae: encode chunk %d is not a multiple of 4", chunk)
	}
	if x.Rank() != 5 || x.Dim(0) != 1 {
		return nil, fmt.Errorf("wan vae: encode wants (1, C, F, H, W), got %v", x.Shape())
	}
	x, err := wanPatchify(x, v.Cfg.patch())
	if err != nil {
		return nil, err
	}
	F := 1 + (x.Dim(2)-1)/4*4
	s := newWanStream()
	var outs []*tensor.Tensor
	for t0 := 0; t0 < F; {
		n := 1
		if t0 > 0 {
			n = min(chunk, F-t0)
		}
		c, err := narrowContig(x, 2, t0, n)
		if err != nil {
			return nil, err
		}
		o, err := v.encodeChunk(c, s)
		if err != nil {
			return nil, err
		}
		outs = append(outs, o)
		t0 += n
	}
	if len(outs) == 1 {
		return outs[0], nil
	}
	return ops.Concat(outs, 2)
}

// EncodeMean is the posterior mean (the first z channels of Encode), what
// Wan's image-to-video conditioning uses (latent_dist.mode()).
func (v *WanVAE) EncodeMean(x *tensor.Tensor) (*tensor.Tensor, error) {
	m, err := v.Encode(x)
	if err != nil {
		return nil, err
	}
	return narrowContig(m, 1, 0, v.Cfg.ZDim)
}

// decodeChunk is post_quant_conv + WanDecoder3d.forward + unpatchify +
// clamp on one chunk of latent frames.
func (v *WanVAE) decodeChunk(z *tensor.Tensor, s *wanStream, first bool) (*tensor.Tensor, error) {
	x, err := v.PostQuantConv.conv(z)
	if err != nil {
		return nil, err
	}
	if x, err = v.DecConvIn.forward(x, s); err != nil {
		return nil, err
	}
	if x, err = v.DecMid.forward(x, s); err != nil {
		return nil, err
	}
	for i, u := range v.DecUp {
		if x, err = u.forward(x, s, first); err != nil {
			return nil, fmt.Errorf("wan vae up block %d: %w", i, err)
		}
	}
	if x, err = chanRMSAct(x, v.DecNormOut, v.DecConvOut.inDType()); err != nil {
		return nil, err
	}
	if x, err = v.DecConvOut.forward(x, s); err != nil {
		return nil, err
	}
	if x, err = wanUnpatchify(x, v.Cfg.patch()); err != nil {
		return nil, err
	}
	return ops.Clamp(x, -1, 1)
}

// DecodeStream decodes latents (1, z, T, h, w) — already de-normalised —
// chunk latent frames at a time after the first (diffusers: 1), handing
// each chunk's frames (1, C, f, H, W) in [-1, 1] to emit as they are
// made: 1 frame for the first latent frame, 4 for each one after it.
// Only one chunk's activations and the two-frame caches are alive at once.
func (v *WanVAE) DecodeStream(z *tensor.Tensor, chunk int, emit func(*tensor.Tensor) error) error {
	if chunk < 1 {
		return fmt.Errorf("wan vae: decode chunk %d", chunk)
	}
	if z.Rank() != 5 || z.Dim(0) != 1 || z.Dim(1) != v.Cfg.ZDim {
		return fmt.Errorf("wan vae: decode wants (1, %d, T, h, w), got %v", v.Cfg.ZDim, z.Shape())
	}
	s := newWanStream()
	T := z.Dim(2)
	for t0 := 0; t0 < T; {
		n := 1
		if t0 > 0 {
			n = min(chunk, T-t0)
		}
		c, err := narrowContig(z, 2, t0, n)
		if err != nil {
			return err
		}
		o, err := v.decodeChunk(c, s, t0 == 0)
		if err != nil {
			return err
		}
		if err := emit(o); err != nil {
			return err
		}
		t0 += n
	}
	return nil
}

// Decode is AutoencoderKLWan.decode: latents (1, z, T, h, w) to frames
// (1, C, 1 + 4(T−1), h·s, w·s) in [-1, 1], frame by frame with the cache.
func (v *WanVAE) Decode(z *tensor.Tensor) (*tensor.Tensor, error) {
	var outs []*tensor.Tensor
	if err := v.DecodeStream(z, 1, func(o *tensor.Tensor) error {
		outs = append(outs, o)
		return nil
	}); err != nil {
		return nil, err
	}
	if len(outs) == 1 {
		return outs[0], nil
	}
	return ops.Concat(outs, 2)
}

func (v *WanVAE) latentStats(dev device.Device) (mean, std *tensor.Tensor, err error) {
	C := v.Cfg.ZDim
	if len(v.Cfg.LatentsMean) != C || len(v.Cfg.LatentsStd) != C {
		return nil, nil, fmt.Errorf("wan vae: latents_mean / latents_std want %d values", C)
	}
	if mean, err = tensor.New(v.Cfg.LatentsMean, []int{1, C, 1, 1, 1}, dev); err != nil {
		return nil, nil, err
	}
	std, err = tensor.New(v.Cfg.LatentsStd, []int{1, C, 1, 1, 1}, dev)
	return mean, std, err
}

// NormalizeLatents maps encoder means to the DiT's latent space, as the
// Wan pipelines do: (z − latents_mean) / latents_std.
func (v *WanVAE) NormalizeLatents(z *tensor.Tensor) (*tensor.Tensor, error) {
	mean, std, err := v.latentStats(z.Device())
	if err != nil {
		return nil, err
	}
	d, err := ops.Sub(z, mean)
	if err != nil {
		return nil, err
	}
	return ops.Div(d, std)
}

// DenormalizeLatents inverts NormalizeLatents before Decode: z · std + mean.
func (v *WanVAE) DenormalizeLatents(z *tensor.Tensor) (*tensor.Tensor, error) {
	mean, std, err := v.latentStats(z.Device())
	if err != nil {
		return nil, err
	}
	m, err := ops.Mul(z, std)
	if err != nil {
		return nil, err
	}
	return ops.Add(m, mean)
}

// SpatialScale is the pixel size of one latent (patching included);
// TemporalScale the frames per latent frame after the first.
func (v *WanVAE) SpatialScale() int { return (1 << (len(v.Cfg.DimMult) - 1)) * v.Cfg.patch() }

func (v *WanVAE) TemporalScale() int {
	s := 1
	for _, t := range v.Cfg.TemperalDownsample {
		if t {
			s *= 2
		}
	}
	return s
}

// LoadWanVAE loads an AutoencoderKLWan folder (config.json + safetensors),
// encoder and decoder, as F32 on dev.
func LoadWanVAE(dir string, dev device.Device) (*WanVAE, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, err
	}
	cfg := WanVAEConfig{BaseDim: 96, ZDim: 16, DimMult: []int{1, 2, 4, 4}, NumResBlocks: 2,
		TemperalDownsample: []bool{false, true, true}, InChannels: 3, OutChannels: 3}
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return nil, fmt.Errorf("wan vae config: %w", err)
	}
	w, err := loadCheckpointTensors(dir)
	if err != nil {
		return nil, err
	}
	return buildWanVAE(cfg, w, dev, true)
}

// buildWanVAE assembles the VAE from checkpoint tensors. Conv weights may
// be 5-D (Wan) or 4-D (Qwen-Image 2.1's 2-D specialisation: kT = 1).
func buildWanVAE(cfg WanVAEConfig, w map[string]*tensor.Tensor, dev device.Device, encoder bool) (*WanVAE, error) {
	if len(cfg.AttnScales) > 0 {
		return nil, fmt.Errorf("wan vae: attn_scales %v not supported", cfg.AttnScales)
	}
	if len(cfg.TemperalDownsample) != len(cfg.DimMult)-1 {
		return nil, fmt.Errorf("wan vae: temperal_downsample wants %d entries", len(cfg.DimMult)-1)
	}
	var lerr error
	var convs []*wanConv
	get := func(name string) *tensor.Tensor {
		if lerr != nil {
			return nil
		}
		src, ok := w[name]
		if !ok {
			lerr = fmt.Errorf("missing %s", name)
			return nil
		}
		var t *tensor.Tensor
		if t, lerr = ops.Cast(src, dtype.F32); lerr != nil {
			return nil
		}
		t, lerr = t.To(dev)
		return t
	}
	// conv loads <name>.weight / .bias as an (out, in, kT, kH, kW) conv;
	// causal convs pad kT − 1 frames in front.
	conv := func(name string, in, out int, causal bool, stride [3]int, padHW int) *wanConv {
		wt, b := get(name+".weight"), get(name+".bias")
		if lerr != nil {
			return nil
		}
		d := wt.Shape().Dims()
		if len(d) == 4 {
			d = []int{d[0], d[1], 1, d[2], d[3]}
		}
		if len(d) != 5 || d[0] != out || d[1] != in {
			lerr = fmt.Errorf("%s: weight %v, want (%d, %d, ...)", name, wt.Shape(), out, in)
			return nil
		}
		if wt, lerr = wt.Reshape(d...); lerr != nil {
			return nil
		}
		c := &wanConv{W: wt, B: b, stride: stride, padHW: [2]int{padHW, padHW}}
		convs = append(convs, c)
		if causal {
			c.padT = d[2] - 1
		}
		return c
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
	res := func(p string, in, out int) *wanRes {
		b := &wanRes{Norm1: gamma(p+"norm1.gamma", in), Conv1: conv(p+"conv1", in, out, true, one, 1),
			Norm2: gamma(p+"norm2.gamma", out), Conv2: conv(p+"conv2", out, out, true, one, 1)}
		if in != out {
			b.Shortcut = conv(p+"conv_shortcut", in, out, false, one, 0)
		}
		return b
	}
	mid := func(p string, dim int) *wanMid {
		return &wanMid{Res0: res(p+"resnets.0.", dim, dim), Res1: res(p+"resnets.1.", dim, dim),
			Attn: &wanAttn{Norm: gamma(p+"attentions.0.norm.gamma", dim),
				QKV:  conv(p+"attentions.0.to_qkv", dim, 3*dim, false, one, 0),
				Proj: conv(p+"attentions.0.proj", dim, dim, false, one, 0)}}
	}
	resample := func(p string, dim, outDim, mode int) *wanResample {
		r := &wanResample{mode: mode}
		switch mode {
		case wanUp2D, wanUp3D:
			r.Conv = conv(p+"resample.1", dim, outDim, false, one, 1)
		default:
			r.Conv = conv(p+"resample.1", dim, dim, false, [3]int{1, 2, 2}, 0)
		}
		switch mode {
		case wanUp3D:
			r.Time = conv(p+"time_conv", dim, 2*dim, true, one, 0)
		case wanDown3D:
			r.Time = conv(p+"time_conv", dim, dim, false, [3]int{2, 1, 1}, 0)
		}
		return r
	}
	v := &WanVAE{Cfg: cfg}
	mult, nres, z := cfg.DimMult, cfg.NumResBlocks, cfg.ZDim
	last := len(mult) - 1
	if encoder {
		dims := []int{cfg.BaseDim}
		for _, m := range mult {
			dims = append(dims, cfg.BaseDim*m)
		}
		v.EncConvIn = conv("encoder.conv_in", cfg.InChannels, dims[0], true, one, 1)
		k := 0
		for i := range len(mult) {
			in, out := dims[i], dims[i+1]
			tDown := i != last && cfg.TemperalDownsample[i]
			mode := wanDown2D
			if tDown {
				mode = wanDown3D
			}
			if cfg.IsResidual {
				p := fmt.Sprintf("encoder.down_blocks.%d.", i)
				d := &wanDownBlock{avgIn: in, avgOut: out, avgT: 1, avgS: 1}
				if tDown {
					d.avgT = 2
				}
				cur := in
				for j := range nres {
					d.Res = append(d.Res, res(fmt.Sprintf("%sresnets.%d.", p, j), cur, out))
					cur = out
				}
				if i != last {
					d.avgS = 2
					d.Down = resample(p+"downsampler.", out, out, mode)
				}
				v.EncDown = append(v.EncDown, d)
				continue
			}
			cur := in
			for range nres {
				v.EncDown = append(v.EncDown, res(fmt.Sprintf("encoder.down_blocks.%d.", k), cur, out))
				cur = out
				k++
			}
			if i != last {
				v.EncDown = append(v.EncDown, resample(fmt.Sprintf("encoder.down_blocks.%d.", k), out, out, mode))
				k++
			}
		}
		top := dims[len(dims)-1]
		v.EncMid = mid("encoder.mid_block.", top)
		v.EncNormOut = gamma("encoder.norm_out.gamma", top)
		v.EncConvOut = conv("encoder.conv_out", top, 2*z, true, one, 1)
		v.QuantConv = conv("quant_conv", 2*z, 2*z, false, one, 0)
	}
	base := cfg.BaseDim
	if cfg.DecoderBaseDim != nil {
		base = *cfg.DecoderBaseDim
	}
	dims := []int{base * mult[last]}
	for i := last; i >= 0; i-- {
		dims = append(dims, base*mult[i])
	}
	v.PostQuantConv = conv("post_quant_conv", z, z, false, one, 0)
	v.DecConvIn = conv("decoder.conv_in", z, dims[0], true, one, 1)
	v.DecMid = mid("decoder.mid_block.", dims[0])
	for i := range len(mult) {
		in, out := dims[i], dims[i+1]
		if i > 0 && !cfg.IsResidual {
			in /= 2
		}
		up := i != last
		tUp := up && cfg.TemperalDownsample[last-1-i]
		mode := wanUp2D
		if tUp {
			mode = wanUp3D
		}
		p := fmt.Sprintf("decoder.up_blocks.%d.", i)
		u := &wanUpBlock{}
		cur := in
		for j := range nres + 1 {
			u.Res = append(u.Res, res(fmt.Sprintf("%sresnets.%d.", p, j), cur, out))
			cur = out
		}
		if up {
			if cfg.IsResidual {
				u.Up = resample(p+"upsampler.", out, out, mode)
				u.dupIn, u.dupOut, u.dupT = in, out, 1
				if tUp {
					u.dupT = 2
				}
			} else {
				u.Up = resample(p+"upsamplers.0.", out, out/2, mode)
			}
		}
		v.DecUp = append(v.DecUp, u)
	}
	top := dims[len(dims)-1]
	v.DecNormOut = gamma("decoder.norm_out.gamma", top)
	v.DecConvOut = conv("decoder.conv_out", top, cfg.OutChannels, true, one, 1)
	if lerr != nil {
		return nil, fmt.Errorf("wan vae: %w", lerr)
	}
	v.convs = convs
	return v, nil
}
