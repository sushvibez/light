package models

import (
	"fmt"
	"image"
	"math"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// Temporal upscaler (ROADMAP 1.4): the frame-recurrent generator FRNet of
// FRVSR and TecoGAN (skycrapers/TecoGAN-PyTorch, Apache 2.0). Each frame
// it estimates the motion from the new low-resolution frame to the last
// one (FNet), upsamples that motion, warps its own last high-resolution
// output onto the new frame (ops.WarpBilinear), folds the warped frame
// to low resolution (space to depth) and feeds it with the new frame
// through SRNet, whose result is added to a plain upsample of the frame.
// A renderer can pass its own motion vectors instead of FNet's (StepFlow),
// which is the DLSS-style setup: reproject the last output, blend in the
// new frame.

// TemporalUpscalerModels are the released checkpoints LoadTemporalUpscaler
// knows (Google Drive links in TecoGAN-PyTorch's README).
var TemporalUpscalerModels = []struct{ Name, Weights string }{
	{"tecogan-bd", "TecoGAN_BD_iter500000.pth (4x, Gaussian-blur degradation, Vimeo)"},
	{"tecogan-bi", "TecoGAN_BI_iter500000.pth (4x, bicubic degradation, Vimeo)"},
	{"frvsr-bd", "FRVSR_BD_iter400000.pth (4x, no GAN loss)"},
	{"frvsr-bi", "FRVSR_BI_iter400000.pth (4x, no GAN loss)"},
}

// TemporalUpscaler is a loaded FRNet with its stream state.
type TemporalUpscaler struct {
	Name string
	// Degradation is "BD" (the TecoGAN-style bicubic of
	// BicubicUpsampler) or "BI" (bilinear) for the base upsample.
	Degradation string
	Scale       int
	Dev         device.Device

	fnet           []tvConvW // 7 pairs of 3x3 convs, the last without activation
	convIn         tvConvW
	res            [][2]tvConvW
	up             []tvConvW // transposed 3x3 stride 2 as a 2x2 conv to 4·C channels (tecoSubpixel)
	convOut        tvConvW
	cubicH, cubicW *tensor.Tensor // BD: (f, 1, 4, 1) and (f, 1, 1, 4)
	prevLR, prevHR *tensor.Tensor

	use16 bool        // SetConv16: 16-bit convolutions
	dt16  dtype.DType // their dtype, BF16 or F16
}

// tvConvW is a conv's weight and bias, and with SetConv16 both at 16 bits.
type tvConvW struct{ w, b, w16, b16 *tensor.Tensor }

// SetConv16 runs every convolution at 16 bits on CUDA (dt F16 or BF16:
// Light's tensor-core kernels on compute capability 8.0 and newer, F32
// accumulation and epilogue): the features between convolutions are
// stored at dt, the network's inputs, FNet's motion, the warp and the
// output image stay F32 (the last conv adds the base upsample in F32).
// Any other dt switches back to F32 convolutions, the default.
func (u *TemporalUpscaler) SetConv16(dt dtype.DType) error {
	if dt != dtype.F16 && dt != dtype.BF16 {
		u.use16 = false
		return nil
	}
	if !device.IsCUDA(u.Dev) {
		return fmt.Errorf("temporal upscaler: 16-bit convolutions run on CUDA only, not %v", u.Dev)
	}
	all := []*tvConvW{&u.convIn, &u.convOut}
	for i := range u.fnet {
		all = append(all, &u.fnet[i])
	}
	for i := range u.res {
		all = append(all, &u.res[i][0], &u.res[i][1])
	}
	for i := range u.up {
		all = append(all, &u.up[i])
	}
	for _, c := range all {
		var err error
		if c.w16, err = ops.Cast(c.w, dt); err != nil {
			return err
		}
		if c.b16, err = ops.Cast(c.b, dt); err != nil {
			return err
		}
	}
	u.use16, u.dt16 = true, dt
	return nil
}

// cv16 is conv c of x (F32 or dt16) at dt16 with the fusion f and the
// given padding: a dt16 output (the residual dt16 too), or with out32 an
// F32 one (bias and residual F32).
func (u *TemporalUpscaler) cv16(o *iop, c tvConvW, x *tensor.Tensor, pad [2]int, f ops.ConvFusion, out32 bool) *tensor.Tensor {
	return o.do(func() (*tensor.Tensor, error) {
		xh := x
		if x.DType() != u.dt16 {
			var err error
			if xh, err = ops.Cast(x, u.dt16); err != nil {
				return nil, err
			}
		}
		if out32 {
			f.OutF32 = true
			return ops.Conv2dFused(xh, c.w16, c.b, [2]int{1, 1}, pad, f)
		}
		return ops.Conv2dFused(xh, c.w16, c.b16, [2]int{1, 1}, pad, f)
	})
}

// LoadTemporalUpscaler loads an FRNet state dict (.pth or .safetensors).
// The degradation comes from the name ("-bi" for bilinear, else BD), the
// scale from conv_in (3·(s²+1) channels) and the block count from the
// keys.
func LoadTemporalUpscaler(name, weights string, dev device.Device) (*TemporalUpscaler, error) {
	sd, err := loadStateDictF32(weights)
	if err != nil {
		return nil, err
	}
	return newTemporalUpscaler(name, unwrapPrefix(sd, "module.", "generator.", "net_G."), dev)
}

func newTemporalUpscaler(name string, sd map[string]*tensor.Tensor, dev device.Device) (*TemporalUpscaler, error) {
	var err error
	u := &TemporalUpscaler{Name: name, Degradation: "BD", Dev: dev}
	if strings.HasSuffix(strings.ToLower(name), "-bi") {
		u.Degradation = "BI"
	}
	get := func(key string, rank int) (tvConvW, error) {
		w, err := sdGet(sd, key+".weight", rank)
		if err != nil {
			return tvConvW{}, fmt.Errorf("temporal upscaler: %w", err)
		}
		b, err := sdGet(sd, key+".bias", 1)
		if err != nil {
			return tvConvW{}, fmt.Errorf("temporal upscaler: %w", err)
		}
		if w, err = w.To(dev); err != nil {
			return tvConvW{}, err
		}
		if b, err = b.To(dev); err != nil {
			return tvConvW{}, err
		}
		return tvConvW{w: w, b: b}, nil
	}
	for _, blk := range []string{"encoder1", "encoder2", "encoder3", "decoder1", "decoder2", "decoder3", "flow"} {
		for _, i := range []int{0, 2} {
			c, err := get(fmt.Sprintf("fnet.%s.%d", blk, i), 4)
			if err != nil {
				return nil, err
			}
			u.fnet = append(u.fnet, c)
		}
	}
	if u.convIn, err = get("srnet.conv_in.0", 4); err != nil {
		return nil, err
	}
	in := u.convIn.w.Dim(1)
	if in%3 != 0 || (in/3-1) != 4 && (in/3-1) != 16 {
		return nil, fmt.Errorf("temporal upscaler: conv_in takes %d channels, want 3·(s²+1) for scale 2 or 4", in)
	}
	u.Scale = 2
	if in/3-1 == 16 {
		u.Scale = 4
	}
	for i := 0; ; i++ {
		if _, ok := sd[fmt.Sprintf("srnet.resblocks.%d.conv.0.weight", i)]; !ok {
			break
		}
		a, err := get(fmt.Sprintf("srnet.resblocks.%d.conv.0", i), 4)
		if err != nil {
			return nil, err
		}
		b, err := get(fmt.Sprintf("srnet.resblocks.%d.conv.2", i), 4)
		if err != nil {
			return nil, err
		}
		u.res = append(u.res, [2]tvConvW{a, b})
	}
	for i := 0; i < 2 && (i == 0 || u.Scale == 4); i++ {
		key := fmt.Sprintf("srnet.conv_up.%d", 2*i)
		w, err := sdGet(sd, key+".weight", 4)
		if err != nil {
			return nil, fmt.Errorf("temporal upscaler: %w", err)
		}
		b, err := sdGet(sd, key+".bias", 1)
		if err != nil {
			return nil, fmt.Errorf("temporal upscaler: %w", err)
		}
		c, err := tecoSubpixel(w, b, dev)
		if err != nil {
			return nil, fmt.Errorf("temporal upscaler: %s: %w", key, err)
		}
		u.up = append(u.up, c)
	}
	if u.convOut, err = get("srnet.conv_out", 4); err != nil {
		return nil, err
	}
	if u.Degradation == "BD" {
		k := tecoCubicKernels(u.Scale)
		if u.cubicH, err = tensor.New(k, []int{u.Scale, 1, 4, 1}, device.CPU()); err != nil {
			return nil, err
		}
		if u.cubicW, err = tensor.New(append([]float32(nil), k...), []int{u.Scale, 1, 1, 4}, device.CPU()); err != nil {
			return nil, err
		}
		if u.cubicH, err = u.cubicH.To(dev); err != nil {
			return nil, err
		}
		if u.cubicW, err = u.cubicW.To(dev); err != nil {
			return nil, err
		}
	}
	return u, nil
}

// tecoCubicKernels are BicubicUpsampler's (f, 4) taps: the cubic
// convolution matrix (a = -0.75) times (1, s, s², s³) for s = d / f, in
// float32 as torch computes them.
func tecoCubicKernels(f int) []float32 {
	const a = float32(-0.75)
	cubic := [4][4]float32{
		{0, a, -2 * a, a},
		{1, 0, -(a + 3), a + 2},
		{0, -a, 2*a + 3, -(a + 2)},
		{0, 0, a, -a},
	}
	out := make([]float32, 0, 4*f)
	for d := range f {
		s := float32(1.0 * float64(d) / float64(f))
		p := [4]float32{1, s, s * s, s * s * s}
		for r := range 4 {
			var v float32
			for j := range 4 {
				v += cubic[r][j] * p[j]
			}
			out = append(out, v)
		}
	}
	return out
}

func (o *iop) conv(c tvConvW, x *tensor.Tensor) *tensor.Tensor {
	return o.do(func() (*tensor.Tensor, error) {
		return ops.Conv2d(x, c.w, c.b, [2]int{1, 1}, [2]int{c.w.Dim(2) / 2, c.w.Dim(3) / 2})
	})
}

// convF is conv with its epilogue fused (one kernel on WebGPU's tiled
// conv): the activation, a pixel shuffle, then a residual.
func (o *iop) convF(c tvConvW, x *tensor.Tensor, f ops.ConvFusion) *tensor.Tensor {
	return o.do(func() (*tensor.Tensor, error) {
		return ops.Conv2dFused(x, c.w, c.b, [2]int{1, 1}, [2]int{c.w.Dim(2) / 2, c.w.Dim(3) / 2}, f)
	})
}

var tecoLeaky = ops.ConvFusion{Act: "leaky", Alpha: 0.2}

// replicatePad pads the last two axes by repeating the edges.
func (o *iop) replicatePad(x *tensor.Tensor, left, right, top, bottom int) *tensor.Tensor {
	edge := func(x *tensor.Tensor, dim, before, after int) *tensor.Tensor {
		n := x.Dim(dim)
		parts := []*tensor.Tensor{}
		for range before {
			parts = append(parts, o.narrow(x, dim, 0, 1))
		}
		parts = append(parts, x)
		for range after {
			parts = append(parts, o.narrow(x, dim, n-1, 1))
		}
		return o.cat(dim, parts...)
	}
	if o.err != nil {
		return nil
	}
	x = edge(x, 3, left, right)
	if o.err != nil {
		return nil
	}
	return edge(x, 2, top, bottom)
}

// upsample is the base upsample: BicubicUpsampler for BD, bilinear
// (align_corners false) for BI.
func (u *TemporalUpscaler) upsample(o *iop, x *tensor.Tensor) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	n, c, h, w := x.Dim(0), x.Dim(1), x.Dim(2), x.Dim(3)
	f := u.Scale
	if u.Degradation == "BI" {
		return o.do(func() (*tensor.Tensor, error) { return ops.UpsampleBilinear2d(x, h*f, w*f, false) })
	}
	y := o.replicatePad(o.reshape(o.cont(x), n*c, 1, h, w), 1, 2, 1, 2)
	y = o.do(func() (*tensor.Tensor, error) { return ops.Conv2d(y, u.cubicH, nil, [2]int{1, 1}, [2]int{0, 0}) })
	y = o.reshape(o.cont(o.perm(y, 0, 2, 1, 3)), n*c, 1, f*h, w+3)
	y = o.do(func() (*tensor.Tensor, error) { return ops.Conv2d(y, u.cubicW, nil, [2]int{1, 1}, [2]int{0, 0}) })
	return o.reshape(o.cont(o.perm(y, 0, 2, 3, 1)), n, c, f*h, f*w)
}

// Flow is FNet: the motion (N, 2, H/8·8, W/8·8) in low-resolution pixels
// from cur back to prev, both (N, 3, H, W) in [0, 1].
func (u *TemporalUpscaler) Flow(cur, prev *tensor.Tensor) (*tensor.Tensor, error) {
	o := &iop{}
	x := o.cat(1, cur, prev)
	if u.use16 {
		return u.flow16(o, x)
	}
	for i := range 7 {
		x = o.convF(u.fnet[2*i], x, tecoLeaky)
		if i == 6 {
			x = o.conv(u.fnet[2*i+1], x)
			break
		}
		x = o.convF(u.fnet[2*i+1], x, tecoLeaky)
		if i < 3 {
			x = o.do(func() (*tensor.Tensor, error) { return ops.MaxPool2d(x, [2]int{2, 2}, [2]int{2, 2}, [2]int{0, 0}) })
		} else {
			if o.err != nil {
				return nil, o.err
			}
			x = o.do(func() (*tensor.Tensor, error) { return ops.UpsampleBilinear2d(x, 2*x.Dim(2), 2*x.Dim(3), false) })
		}
	}
	x = o.un(ops.Tanh, x)
	x = o.affine(x, 24, 0)
	return x, o.err
}

// flow16 is Flow's network with SetConv16's convolutions: 16-bit features,
// each encoder's second conv F32 for the max pool (cast back at a quarter
// of the pixels), the decoders' bilinear upsamples at 16 bits and the
// motion conv F32.
func (u *TemporalUpscaler) flow16(o *iop, x *tensor.Tensor) (*tensor.Tensor, error) {
	one := [2]int{1, 1}
	for i := range 7 {
		x = u.cv16(o, u.fnet[2*i], x, one, tecoLeaky, false)
		if i == 6 {
			x = u.cv16(o, u.fnet[2*i+1], x, one, ops.ConvFusion{}, true)
			break
		}
		x = u.cv16(o, u.fnet[2*i+1], x, one, tecoLeaky, i < 3)
		if i < 3 {
			x = o.do(func() (*tensor.Tensor, error) { return ops.MaxPool2d(x, [2]int{2, 2}, [2]int{2, 2}, [2]int{0, 0}) })
		} else {
			if o.err != nil {
				return nil, o.err
			}
			x = o.do(func() (*tensor.Tensor, error) { return ops.UpsampleBilinear2d(x, 2*x.Dim(2), 2*x.Dim(3), false) })
		}
	}
	x = o.un(ops.Tanh, x)
	x = o.affine(x, 24, 0)
	return x, o.err
}

// HRFlow is the step's high-resolution motion: Flow reflect-padded to the
// frame size, upsampled and scaled to output pixels.
func (u *TemporalUpscaler) HRFlow(lrFlow *tensor.Tensor, h, w int) (*tensor.Tensor, error) {
	o := &iop{}
	f := o.do(func() (*tensor.Tensor, error) {
		return ops.ReflectionPad2d(lrFlow, 0, w-lrFlow.Dim(3), 0, h-lrFlow.Dim(2))
	})
	f = o.affine(u.upsample(o, f), float64(u.Scale), 0)
	return f, o.err
}

// spaceToDepth is tf.space_to_depth on NCHW as TecoGAN orders it:
// (N, C, H·s, W·s) to (N, s·s·C, H, W), channel (sy·s + sx)·C + c.
func (o *iop) spaceToDepth(x *tensor.Tensor, s int) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	n, c, h, w := x.Dim(0), x.Dim(1), x.Dim(2)/s, x.Dim(3)/s
	y := o.reshape(o.cont(x), n, c, h, s, w, s)
	return o.reshape(o.cont(o.perm(y, 0, 3, 5, 1, 2, 4)), n, s*s*c, h, w)
}

// SR is SRNet: the new frame (N, 3, H, W) and the warped last output
// folded to (N, 3·s², H, W), to (N, 3, H·s, W·s).
func (u *TemporalUpscaler) SR(cur, prevWarpS2D *tensor.Tensor) (*tensor.Tensor, error) {
	o := &iop{}
	relu := ops.ConvFusion{Act: "relu"}
	if u.use16 {
		// 16-bit features (the residual stream too: each block's sum is
		// rounded once, in the conv's epilogue), the image F32.
		one := [2]int{1, 1}
		x := u.cv16(o, u.convIn, o.cat(1, cur, prevWarpS2D), one, relu, false)
		for _, r := range u.res {
			x = u.cv16(o, r[1], u.cv16(o, r[0], x, one, relu, false), one, ops.ConvFusion{Residual: x}, false)
		}
		for _, c := range u.up {
			x = u.cv16(o, c, x, [2]int{0, 0}, ops.ConvFusion{PadEnd: [2]int{1, 1}, Act: "relu", Shuffle: 2}, false)
		}
		x = u.cv16(o, u.convOut, x, one, ops.ConvFusion{Residual: u.upsample(o, cur)}, true)
		return x, o.err
	}
	x := o.convF(u.convIn, o.cat(1, cur, prevWarpS2D), relu)
	for _, r := range u.res {
		x = o.convF(r[1], o.convF(r[0], x, relu), ops.ConvFusion{Residual: x})
	}
	for _, c := range u.up {
		// ConvTranspose2d(3, stride 2, padding 1, output_padding 1): a 2x2
		// conv over the input padded by one zero row and column at the end,
		// then a pixel shuffle.
		x = o.do(func() (*tensor.Tensor, error) {
			return ops.Conv2dFused(x, c.w, c.b, [2]int{1, 1}, [2]int{0, 0},
				ops.ConvFusion{PadEnd: [2]int{1, 1}, Act: "relu", Shuffle: 2})
		})
	}
	x = o.convF(u.convOut, x, ops.ConvFusion{Residual: u.upsample(o, cur)})
	return x, o.err
}

// tecoSubpixel rewrites a ConvTranspose2d(k 3, stride 2, padding 1,
// output_padding 1) weight (Cin, Cout, 3, 3) as a 2x2 conv (4·Cout, Cin,
// 2, 2) whose channel 4c + 2a + b is output phase (a, b) of channel c:
// even outputs take tap 1 at offset 0, odd ones tap 2 at offset 0 and tap
// 0 at offset 1. Light's transposed conv scatters and is slow; this is a
// plain conv plus a pixel shuffle.
func tecoSubpixel(w, b *tensor.Tensor, dev device.Device) (tvConvW, error) {
	if w.Dim(2) != 3 || w.Dim(3) != 3 {
		return tvConvW{}, fmt.Errorf("want a 3x3 transposed conv, got %v", w.Shape())
	}
	ci, co := w.Dim(0), w.Dim(1)
	src, bs := tensor.MustSlice[float32](w), tensor.MustSlice[float32](b)
	tap := [2][2]int{{1, -1}, {2, 0}} // [phase][offset] -> kernel index
	wc := make([]float32, 4*co*ci*4)
	bc := make([]float32, 4*co)
	for c := range co {
		for a := range 2 {
			for bb := range 2 {
				oc := c*4 + a*2 + bb
				bc[oc] = bs[c]
				for i := range ci {
					for dy := range 2 {
						for dx := range 2 {
							ky, kx := tap[a][dy], tap[bb][dx]
							if ky < 0 || kx < 0 {
								continue
							}
							wc[((oc*ci+i)*2+dy)*2+dx] = src[((i*co+c)*3+ky)*3+kx]
						}
					}
				}
			}
		}
	}
	wt, err := tensor.New(wc, []int{4 * co, ci, 2, 2}, device.CPU())
	if err != nil {
		return tvConvW{}, err
	}
	bt, err := tensor.New(bc, []int{4 * co}, device.CPU())
	if err != nil {
		return tvConvW{}, err
	}
	if wt, err = wt.To(dev); err != nil {
		return tvConvW{}, err
	}
	if bt, err = bt.To(dev); err != nil {
		return tvConvW{}, err
	}
	return tvConvW{w: wt, b: bt}, nil
}

// StepFlow is one frame with given motion: hrFlow (N, 2, H·s, W·s) in
// output pixels points from each new pixel to where it was in hrPrev
// (the renderer's motion vectors, or HRFlow of FNet's).
func (u *TemporalUpscaler) StepFlow(cur, hrFlow, hrPrev *tensor.Tensor) (*tensor.Tensor, error) {
	warped, err := ops.WarpBilinear(hrPrev, hrFlow)
	if err != nil {
		return nil, err
	}
	o := &iop{}
	s2d := o.spaceToDepth(warped, u.Scale)
	if o.err != nil {
		return nil, o.err
	}
	return u.SR(cur, s2d)
}

// Step is FRNet.step: FNet's motion from cur to prev, then StepFlow.
func (u *TemporalUpscaler) Step(cur, prev, hrPrev *tensor.Tensor) (*tensor.Tensor, error) {
	if cur.Rank() != 4 || cur.Dim(1) != 3 || cur.Dim(2) < 8 || cur.Dim(3) < 8 {
		return nil, fmt.Errorf("temporal upscaler: want (N, 3, H, W) with H, W >= 8, got %v", cur.Shape())
	}
	lf, err := u.Flow(cur, prev)
	if err != nil {
		return nil, err
	}
	hf, err := u.HRFlow(lf, cur.Dim(2), cur.Dim(3))
	if err != nil {
		return nil, err
	}
	return u.StepFlow(cur, hf, hrPrev)
}

// TemporalReflectPad is the frame order of TecoGAN-PyTorch's test
// (pad_sequence, reflect): frames n..1, then 0..frames-1. The first warm
// outputs settle the recurrence and are dropped; n is capped at frames-1.
func TemporalReflectPad(n, frames int) (order []int, warm int) {
	warm = max(0, min(n, frames-1))
	for i := warm; i >= 1; i-- {
		order = append(order, i)
	}
	for i := range frames {
		order = append(order, i)
	}
	return order, warm
}

// Reset starts a new sequence: the next frame is warped from zeros, as
// infer_sequence does for the first frame.
func (u *TemporalUpscaler) Reset() { u.prevLR, u.prevHR = nil, nil }

// Next upscales the next frame of the stream, (1, 3, H, W) RGB in [0, 1]
// on u.Dev, and returns (1, 3, H·s, W·s), unclamped.
func (u *TemporalUpscaler) Next(cur *tensor.Tensor) (*tensor.Tensor, error) {
	if u.prevLR == nil || !u.prevLR.Shape().Equal(cur.Shape()) {
		var err error
		if u.prevLR, err = tensor.Zeros(cur.DType(), cur.Shape().Dims(), cur.Device()); err != nil {
			return nil, err
		}
		if u.prevHR, err = tensor.Zeros(cur.DType(), []int{cur.Dim(0), 3, cur.Dim(2) * u.Scale, cur.Dim(3) * u.Scale}, cur.Device()); err != nil {
			return nil, err
		}
	}
	hr, err := u.Step(cur, u.prevLR, u.prevHR)
	if err != nil {
		return nil, err
	}
	u.prevLR, u.prevHR = cur, hr
	return hr, nil
}

// NextImage upscales the next frame of an image stream: RGB / 255 in,
// the output clipped and rounded to uint8 (float32_to_uint8).
func (u *TemporalUpscaler) NextImage(img image.Image) (*image.RGBA, error) {
	rgb, w, h := rgbBytes(img)
	planes := make([]float32, 3*h*w)
	for i := range h * w {
		for c := range 3 {
			planes[c*h*w+i] = float32(rgb[i*3+c]) / 255
		}
	}
	x, err := tensor.New(planes, []int{1, 3, h, w}, device.CPU())
	if err != nil {
		return nil, err
	}
	if x, err = x.To(u.Dev); err != nil {
		return nil, err
	}
	y, err := u.Next(x)
	if err != nil {
		return nil, err
	}
	o := &iop{}
	v := o.toHost(y)
	if o.err != nil {
		return nil, o.err
	}
	H, W := h*u.Scale, w*u.Scale
	out := image.NewRGBA(image.Rect(0, 0, W, H))
	for i := range H * W {
		for c := range 3 {
			out.Pix[i*4+c] = tecoU8(v[c*H*W+i])
		}
		out.Pix[i*4+3] = 255
	}
	return out, nil
}

// tecoU8 is float32_to_uint8: round(v·255) half to even, clipped.
func tecoU8(v float32) uint8 {
	return uint8(min(max(math.RoundToEven(float64(v*255)), 0), 255))
}
