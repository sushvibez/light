package models

import (
	"fmt"
	"image"
	"math"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/pth"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// Per-frame super-resolution networks (ROADMAP 1.4 #2): FSRCNN and ESPCN
// on the luma channel (yjn870/FSRCNN-pytorch, yjn870/ESPCN-pytorch) and
// Real-ESRGAN's SRVGGNetCompact on RGB (realesr-animevideov3,
// realesr-general-x4v3). Every layer is a plain op: Conv2d, PReLU / Tanh /
// ReLU, ConvTranspose2d (FSRCNN), PixelShuffle (ESPCN, SRVGG) and a nearest
// upsample of the input added back (SRVGG).

// UpscalerModels are the names LoadUpscaler knows, with the architecture
// and scale each implies.
var UpscalerModels = []struct{ Name, Arch, Weights string }{
	{"fsrcnn-x2", "fsrcnn", "fsrcnn_x2.pth (yjn870/FSRCNN-pytorch, Dropbox link in its README)"},
	{"fsrcnn-x3", "fsrcnn", "fsrcnn_x3.pth (yjn870/FSRCNN-pytorch)"},
	{"fsrcnn-x4", "fsrcnn", "fsrcnn_x4.pth (yjn870/FSRCNN-pytorch)"},
	{"espcn-x2", "espcn", "an ESPCN state dict with 4 output channels (yjn870 releases x3 only)"},
	{"espcn-x3", "espcn", "espcn_x3.pth (yjn870/ESPCN-pytorch)"},
	{"espcn-x4", "espcn", "an ESPCN state dict with 16 output channels"},
	{"realesr-animevideov3", "srvgg", "realesr-animevideov3.pth (xinntao/Real-ESRGAN release v0.2.5.0)"},
	{"realesr-general-x4v3", "srvgg", "realesr-general-x4v3.pth (xinntao/Real-ESRGAN release v0.2.5.0)"},
	{"srvgg", "srvgg", "any SRVGGNetCompact state dict (scale from its last conv)"},
}

// Upscaler is one loaded super-resolution network.
type Upscaler struct {
	Name  string
	Arch  string // fsrcnn, espcn or srvgg
	Scale int
	// Channels is the network's input channel count: 1 (luma) for FSRCNN
	// and ESPCN, 3 (RGB) for SRVGG.
	Channels int
	Dev      device.Device
	steps    []srStep
}

type srStep struct {
	kind  string // conv, prelu, tanh, relu, deconv, shuffle
	w, b  *tensor.Tensor
	pad   int
	scale int // deconv stride / shuffle factor
}

var upscaleNameScale = regexp.MustCompile(`x(\d)`)

// LoadUpscaler loads a network by name (see UpscalerModels; fsrcnn-xN,
// espcn-xN, realesr-*, srvgg) from a .pth or .safetensors state dict.
// Real-ESRGAN's {"params": ...} / {"params_ema": ...} checkpoints are
// unwrapped (params_ema first, as its inference script does).
func LoadUpscaler(name, weights string, dev device.Device) (*Upscaler, error) {
	arch := ""
	for _, m := range UpscalerModels {
		if m.Name == name {
			arch = m.Arch
		}
	}
	if arch == "" {
		switch {
		case strings.HasPrefix(name, "fsrcnn"):
			arch = "fsrcnn"
		case strings.HasPrefix(name, "espcn"):
			arch = "espcn"
		case strings.HasPrefix(name, "realesr"), strings.HasPrefix(name, "srvgg"):
			arch = "srvgg"
		default:
			return nil, fmt.Errorf("upscale: unknown model %q (want fsrcnn-x2/x3/x4, espcn-x2/x3/x4, realesr-animevideov3, realesr-general-x4v3 or srvgg)", name)
		}
	}
	scale := 0
	if m := upscaleNameScale.FindStringSubmatch(strings.TrimPrefix(name, arch)); m != nil && arch != "srvgg" {
		scale, _ = strconv.Atoi(m[1])
	}
	sd, err := loadStateDictF32(weights)
	if err != nil {
		return nil, err
	}
	sd = unwrapPrefix(sd, "params_ema.", "params.")
	u := &Upscaler{Name: name, Arch: arch, Dev: dev}
	switch arch {
	case "fsrcnn":
		err = u.buildFSRCNN(sd, scale)
	case "espcn":
		err = u.buildESPCN(sd, scale)
	default:
		err = u.buildSRVGG(sd)
	}
	if err != nil {
		return nil, fmt.Errorf("upscale %s: %w", name, err)
	}
	for i := range u.steps {
		if u.steps[i].w != nil {
			if u.steps[i].w, err = u.steps[i].w.To(dev); err != nil {
				return nil, err
			}
		}
		if u.steps[i].b != nil {
			if u.steps[i].b, err = u.steps[i].b.To(dev); err != nil {
				return nil, err
			}
		}
	}
	return u, nil
}

// loadStateDictF32 reads a .pth / .safetensors state dict onto the CPU as
// F32.
func loadStateDictF32(path string) (map[string]*tensor.Tensor, error) {
	var sd map[string]*tensor.Tensor
	var err error
	if strings.EqualFold(filepath.Ext(path), ".safetensors") {
		sd, _, err = safetensors.LoadFiles([]string{path}, device.CPU())
	} else {
		sd, err = pth.Load(path, "", device.CPU())
	}
	if err != nil {
		return nil, err
	}
	for k, t := range sd {
		if t.DType() != dtype.F32 && t.DType().IsFloat() {
			if sd[k], err = ops.Cast(t, dtype.F32); err != nil {
				return nil, err
			}
		}
	}
	return sd, nil
}

// unwrapPrefix returns the entries under the first prefix any key has,
// with the prefix removed; sd itself when none matches.
func unwrapPrefix(sd map[string]*tensor.Tensor, prefixes ...string) map[string]*tensor.Tensor {
	for _, p := range prefixes {
		out := map[string]*tensor.Tensor{}
		for k, t := range sd {
			if s, ok := strings.CutPrefix(k, p); ok {
				out[s] = t
			}
		}
		if len(out) > 0 {
			return out
		}
	}
	return sd
}

func sdGet(sd map[string]*tensor.Tensor, key string, rank int) (*tensor.Tensor, error) {
	t, ok := sd[key]
	if !ok {
		return nil, fmt.Errorf("missing %s", key)
	}
	if t.Rank() != rank {
		return nil, fmt.Errorf("%s has shape %v, want rank %d", key, t.Shape(), rank)
	}
	return t, nil
}

// seqIndices lists the integer i of every "<prefix>.<i>.weight" key, sorted.
func seqIndices(sd map[string]*tensor.Tensor, prefix string) []int {
	var idx []int
	for k := range sd {
		rest, ok := strings.CutPrefix(k, prefix+".")
		if !ok {
			continue
		}
		n, field, ok := strings.Cut(rest, ".")
		if !ok || field != "weight" {
			continue
		}
		if i, err := strconv.Atoi(n); err == nil {
			idx = append(idx, i)
		}
	}
	slices.Sort(idx)
	return idx
}

func (u *Upscaler) conv(sd map[string]*tensor.Tensor, key string) error {
	w, err := sdGet(sd, key+".weight", 4)
	if err != nil {
		return err
	}
	b, err := sdGet(sd, key+".bias", 1)
	if err != nil {
		return err
	}
	if w.Dim(2) != w.Dim(3) || w.Dim(2)%2 == 0 {
		return fmt.Errorf("%s: kernel %dx%d, want odd and square", key, w.Dim(2), w.Dim(3))
	}
	u.steps = append(u.steps, srStep{kind: "conv", w: w, b: b, pad: w.Dim(2) / 2})
	return nil
}

func (u *Upscaler) prelu(sd map[string]*tensor.Tensor, key string) error {
	w, err := sdGet(sd, key+".weight", 1)
	if err != nil {
		return err
	}
	u.steps = append(u.steps, srStep{kind: "prelu", w: w})
	return nil
}

// buildFSRCNN: first_part (conv 5x5, PReLU), mid_part (1x1 shrink, m 3x3
// maps, 1x1 expand, each with a PReLU), last_part ConvTranspose2d(9,
// stride = scale, padding 4, output_padding = scale - 1).
func (u *Upscaler) buildFSRCNN(sd map[string]*tensor.Tensor, scale int) error {
	if scale < 1 {
		return fmt.Errorf("FSRCNN's scale is not in its weights: name the model fsrcnn-x2, -x3 or -x4")
	}
	u.Scale = scale
	if err := u.conv(sd, "first_part.0"); err != nil {
		return err
	}
	u.Channels = u.steps[0].w.Dim(1)
	if err := u.prelu(sd, "first_part.1"); err != nil {
		return err
	}
	mid := seqIndices(sd, "mid_part")
	if len(mid) == 0 {
		return fmt.Errorf("no mid_part layers")
	}
	for _, i := range mid {
		key := fmt.Sprintf("mid_part.%d", i)
		var err error
		if sd[key+".weight"].Rank() == 4 {
			err = u.conv(sd, key)
		} else {
			err = u.prelu(sd, key)
		}
		if err != nil {
			return err
		}
	}
	w, err := sdGet(sd, "last_part.weight", 4)
	if err != nil {
		return err
	}
	b, err := sdGet(sd, "last_part.bias", 1)
	if err != nil {
		return err
	}
	u.steps = append(u.steps, srStep{kind: "deconv", w: w, b: b, pad: w.Dim(2) / 2, scale: scale})
	return nil
}

// buildESPCN: conv 5x5, tanh, conv 3x3, tanh, conv 3x3 to C·r² channels,
// PixelShuffle(r).
func (u *Upscaler) buildESPCN(sd map[string]*tensor.Tensor, scale int) error {
	for _, k := range []string{"first_part.0", "first_part.2", "last_part.0"} {
		if err := u.conv(sd, k); err != nil {
			return err
		}
		if k != "last_part.0" {
			u.steps = append(u.steps, srStep{kind: "tanh"})
		}
	}
	u.Channels = u.steps[0].w.Dim(1)
	out := u.steps[4].w.Dim(0)
	r := int(math.Round(math.Sqrt(float64(out / u.Channels))))
	if r*r*u.Channels != out {
		return fmt.Errorf("last conv has %d channels, not %d·r²", out, u.Channels)
	}
	if scale > 0 && scale != r {
		return fmt.Errorf("the weights are for x%d, not x%d", r, scale)
	}
	u.Scale = r
	u.steps = append(u.steps, srStep{kind: "shuffle", scale: r})
	return nil
}

// buildSRVGG: body = conv, act, (conv, act) × num_conv, conv to 3·r²;
// PixelShuffle(r); plus the nearest-upsampled input. PReLU when the body
// stores slopes, else ReLU (act_type="relu"; "leakyrelu" checkpoints are
// not told apart from their weights and are not supported).
func (u *Upscaler) buildSRVGG(sd map[string]*tensor.Tensor) error {
	idx := seqIndices(sd, "body")
	var convs []int
	for _, i := range idx {
		if sd[fmt.Sprintf("body.%d.weight", i)].Rank() == 4 {
			convs = append(convs, i)
		}
	}
	if len(convs) < 2 {
		return fmt.Errorf("want body.<i> convolutions, found %d", len(convs))
	}
	for n, i := range convs {
		if err := u.conv(sd, fmt.Sprintf("body.%d", i)); err != nil {
			return err
		}
		if n == len(convs)-1 {
			break
		}
		act := fmt.Sprintf("body.%d", i+1)
		if _, ok := sd[act+".weight"]; ok {
			if err := u.prelu(sd, act); err != nil {
				return err
			}
		} else {
			u.steps = append(u.steps, srStep{kind: "relu"})
		}
	}
	u.Channels = u.steps[0].w.Dim(1)
	out := u.steps[len(u.steps)-1].w.Dim(0)
	r := int(math.Round(math.Sqrt(float64(out / u.Channels))))
	if r*r*u.Channels != out {
		return fmt.Errorf("last conv has %d channels, not %d·r²", out, u.Channels)
	}
	u.Scale = r
	u.steps = append(u.steps, srStep{kind: "shuffle", scale: r})
	return nil
}

// Forward runs the network on (N, Channels, H, W) F32 on u.Dev (luma or
// RGB in [0, 1]) and returns (N, Channels, H·Scale, W·Scale), unclamped.
func (u *Upscaler) Forward(x *tensor.Tensor) (*tensor.Tensor, error) {
	if x.Rank() != 4 || x.Dim(1) != u.Channels {
		return nil, fmt.Errorf("upscale: want (N, %d, H, W), got %v", u.Channels, x.Shape())
	}
	h := x
	var err error
	added := false
	for i := 0; i < len(u.steps); i++ {
		s := u.steps[i]
		switch s.kind {
		case "conv":
			// The activation or pixel shuffle right after a conv goes into
			// its epilogue (one kernel on WebGPU, the separate ops elsewhere).
			var ep ops.ConvFusion
			if i+1 < len(u.steps) {
				switch nx := u.steps[i+1]; nx.kind {
				case "prelu":
					ep.Act, ep.Slope = "prelu", nx.w
				case "relu":
					ep.Act = "relu"
				case "shuffle":
					ep.Shuffle = nx.scale
				}
				if ep.Act != "" || ep.Shuffle != 0 {
					i++
				}
			}
			if u.Arch == "srvgg" && i == len(u.steps)-1 {
				ep.Residual, added = x, true // SRVGG's nearest-upsampled input
			}
			h, err = ops.Conv2dFused(h, s.w, s.b, [2]int{1, 1}, [2]int{s.pad, s.pad}, ep)
		case "prelu":
			h, err = ops.PReLU(h, s.w)
		case "tanh":
			h, err = ops.Tanh(h)
		case "relu":
			h, err = ops.Relu(h)
		case "deconv":
			h, err = ops.ConvTranspose2d(h, s.w, s.b, ops.ConvTranspose2dOpts{
				Stride: [2]int{s.scale, s.scale}, Padding: [2]int{s.pad, s.pad},
				OutputPadding: [2]int{s.scale - 1, s.scale - 1},
			})
		case "shuffle":
			h, err = ops.PixelShuffle(h, s.scale)
		}
		if err != nil {
			return nil, fmt.Errorf("upscale %s: %s: %w", u.Name, s.kind, err)
		}
	}
	if u.Arch == "srvgg" && !added {
		base, err := ops.UpsampleNearest(x, [2]int{u.Scale, u.Scale})
		if err != nil {
			return nil, err
		}
		return ops.Add(h, base)
	}
	return h, nil
}

// UpscaleImage upscales an image as the reference scripts do. FSRCNN and
// ESPCN (yjn870's test.py): the luma of the image's YCbCr (BT.601, studio
// range) through the network, clamped to [0, 1]; the chroma from Pillow's
// bicubic resize of the image; back to RGB, clipped and truncated to
// uint8. SRVGG (Real-ESRGAN): RGB / 255 through the network, clamped,
// rounded to uint8.
func (u *Upscaler) UpscaleImage(img image.Image) (*image.RGBA, error) {
	rgb, w, h := rgbBytes(img)
	W, H := w*u.Scale, h*u.Scale
	dst := image.NewRGBA(image.Rect(0, 0, W, H))
	if u.Channels == 3 {
		planes := make([]float32, 3*w*h)
		for i := range w * h {
			for c := range 3 {
				planes[c*w*h+i] = float32(rgb[i*3+c]) / 255
			}
		}
		out, err := u.run(planes, h, w)
		if err != nil {
			return nil, err
		}
		for i := range W * H {
			for c := range 3 {
				v := min(max(out[c*W*H+i], 0), 1)
				dst.Pix[i*4+c] = uint8(math.Round(float64(v * 255)))
			}
			dst.Pix[i*4+3] = 255
		}
		return dst, nil
	}
	if u.Channels != 1 {
		return nil, fmt.Errorf("upscale: %d-channel network", u.Channels)
	}
	luma := make([]float32, w*h)
	for i := range w * h {
		y, _, _ := yjnYCbCr(rgb[i*3], rgb[i*3+1], rgb[i*3+2])
		luma[i] = y / 255
	}
	out, err := u.run(luma, h, w)
	if err != nil {
		return nil, err
	}
	bic := pilResizeRGB(rgb, w, h, W, H)
	for i := range W * H {
		_, cb, cr := yjnYCbCr(bic[i*3], bic[i*3+1], bic[i*3+2])
		y := min(max(out[i], 0), 1) * 255
		r, g, b := yjnRGB(y, cb, cr)
		dst.Pix[i*4], dst.Pix[i*4+1], dst.Pix[i*4+2], dst.Pix[i*4+3] = clipU8(r), clipU8(g), clipU8(b), 255
	}
	return dst, nil
}

// run uploads (C, h, w) planes, runs Forward and returns the output planes.
func (u *Upscaler) run(planes []float32, h, w int) ([]float32, error) {
	x, err := tensor.New(planes, []int{1, u.Channels, h, w}, device.CPU())
	if err != nil {
		return nil, err
	}
	if x, err = x.To(u.Dev); err != nil {
		return nil, err
	}
	y, err := u.Forward(x)
	if err != nil {
		return nil, err
	}
	if y, err = y.To(device.CPU()); err != nil {
		return nil, err
	}
	if y, err = y.Contiguous(); err != nil {
		return nil, err
	}
	return tensor.MustSlice[float32](y), nil
}

// yjnYCbCr is yjn870's convert_rgb_to_ycbcr on a float32 pixel (numpy
// keeps float32 throughout: the constants are weak Python scalars).
func yjnYCbCr(r8, g8, b8 uint8) (y, cb, cr float32) {
	r, g, b := float32(r8), float32(g8), float32(b8)
	y = 16 + (float32(64.738)*r+float32(129.057)*g+float32(25.064)*b)/256
	cb = 128 + (float32(-37.945)*r-float32(74.494)*g+float32(112.439)*b)/256
	cr = 128 + (float32(112.439)*r-float32(94.154)*g-float32(18.285)*b)/256
	return
}

// yjnRGB is yjn870's convert_ycbcr_to_rgb in float32.
func yjnRGB(y, cb, cr float32) (r, g, b float32) {
	r = float32(298.082)*y/256 + float32(408.583)*cr/256 - float32(222.921)
	g = float32(298.082)*y/256 - float32(100.291)*cb/256 - float32(208.120)*cr/256 + float32(135.576)
	b = float32(298.082)*y/256 + float32(516.412)*cb/256 - float32(276.836)
	return
}

// clipU8 is np.clip(v, 0, 255).astype(np.uint8): clip, then truncate.
func clipU8(v float32) uint8 { return uint8(min(max(v, 0), 255)) }
