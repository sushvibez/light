package models

import (
	"encoding/json"
	"fmt"
	"image"
	"math"
	"os"
	"path/filepath"
)

// Image preprocessing as transformers 5's default (torchvision-backend)
// image processors run it on a PIL / uint8 image: an antialiased uint8
// resize (torch's native fixed-point kernel), an optional center crop,
// rescale + normalise fused in F32, and an optional bottom-right zero pad.
// CLIPImageProcessor, SiglipImageProcessor, DPTImageProcessor (Depth
// Anything) and SamImageProcessor are all this pipeline with different
// settings (ImageProcessorConfig).

// ImageProcessorConfig is the subset of preprocessor_config.json the
// vision processors use. Size and CropSize hold the dict forms
// ({"shortest_edge"}, {"height", "width"}, {"longest_edge"}).
type ImageProcessorConfig struct {
	Type             string         `json:"image_processor_type"`
	DoResize         *bool          `json:"do_resize"`
	Size             map[string]int `json:"size"`
	Resample         *int           `json:"resample"` // PIL: 2 bilinear, 3 bicubic
	DoCenterCrop     *bool          `json:"do_center_crop"`
	CropSize         map[string]int `json:"crop_size"`
	DoRescale        *bool          `json:"do_rescale"`
	RescaleFactor    float64        `json:"rescale_factor"`
	DoNormalize      *bool          `json:"do_normalize"`
	ImageMean        []float64      `json:"image_mean"`
	ImageStd         []float64      `json:"image_std"`
	KeepAspectRatio  bool           `json:"keep_aspect_ratio"`
	EnsureMultipleOf int            `json:"ensure_multiple_of"`
	DoPad            *bool          `json:"do_pad"`
	PadSize          map[string]int `json:"pad_size"`
}

// Processor defaults (the class attributes preprocessor_config.json
// overrides).
var (
	openAICLIPMean   = []float64{0.48145466, 0.4578275, 0.40821073}
	openAICLIPStd    = []float64{0.26862954, 0.26130258, 0.27577711}
	imagenetStdMean  = []float64{0.5, 0.5, 0.5}
	imagenetDefMean  = []float64{0.485, 0.456, 0.406}
	imagenetDefStd   = []float64{0.229, 0.224, 0.225}
	pilBilinearIndex = 2
	pilBicubicIndex  = 3
)

func boolp(b bool) *bool { return &b }

// DefaultImageProcessor returns a processor family's defaults: "clip",
// "siglip", "dpt" or "sam".
func DefaultImageProcessor(family string) ImageProcessorConfig {
	bic, bil := pilBicubicIndex, pilBilinearIndex
	c := ImageProcessorConfig{DoResize: boolp(true), DoRescale: boolp(true), RescaleFactor: 1.0 / 255, DoNormalize: boolp(true),
		DoCenterCrop: boolp(false), DoPad: boolp(false), Resample: &bic, EnsureMultipleOf: 1}
	switch family {
	case "clip":
		c.Type = "CLIPImageProcessor"
		c.Size, c.CropSize = map[string]int{"shortest_edge": 224}, map[string]int{"height": 224, "width": 224}
		c.DoCenterCrop = boolp(true)
		c.ImageMean, c.ImageStd = openAICLIPMean, openAICLIPStd
	case "siglip":
		c.Type = "SiglipImageProcessor"
		c.Size = map[string]int{"height": 224, "width": 224}
		c.ImageMean, c.ImageStd = imagenetStdMean, imagenetStdMean
	case "dpt":
		c.Type = "DPTImageProcessor"
		c.Size = map[string]int{"height": 384, "width": 384}
		c.ImageMean, c.ImageStd = imagenetStdMean, imagenetStdMean
	case "segformer":
		c.Type = "SegformerImageProcessor"
		c.Size = map[string]int{"height": 512, "width": 512}
		c.Resample = &bil
		c.ImageMean, c.ImageStd = imagenetDefMean, imagenetDefStd
	case "sam":
		c.Type = "SamImageProcessor"
		c.Size, c.PadSize = map[string]int{"longest_edge": 1024}, map[string]int{"height": 1024, "width": 1024}
		c.Resample = &bil
		c.DoPad = boolp(true)
		c.ImageMean, c.ImageStd = imagenetDefMean, imagenetDefStd
	}
	return c
}

// LoadImageProcessor reads dir/preprocessor_config.json over family's
// defaults (DefaultImageProcessor); a missing file gives the defaults.
func LoadImageProcessor(dir, family string) (ImageProcessorConfig, error) {
	c := DefaultImageProcessor(family)
	raw, err := os.ReadFile(filepath.Join(dir, "preprocessor_config.json"))
	if os.IsNotExist(err) {
		return c, nil
	}
	if err != nil {
		return c, err
	}
	// Older configs give size / crop_size as one number: the shortest
	// edge for CLIP's size (get_size_dict, default_to_square=False), else a
	// square.
	var ints struct {
		Size     json.RawMessage `json:"size"`
		CropSize json.RawMessage `json:"crop_size"`
	}
	if err := json.Unmarshal(raw, &ints); err != nil {
		return c, fmt.Errorf("preprocessor_config.json: %w", err)
	}
	var m map[string]json.RawMessage
	if err := json.Unmarshal(raw, &m); err != nil {
		return c, fmt.Errorf("preprocessor_config.json: %w", err)
	}
	square := func(key string, shortest bool) error {
		var n int
		if json.Unmarshal(m[key], &n) != nil {
			return nil
		}
		v := map[string]int{"height": n, "width": n}
		if shortest {
			v = map[string]int{"shortest_edge": n}
		}
		b, err := json.Marshal(v)
		m[key] = b
		return err
	}
	if err := square("size", family == "clip"); err != nil {
		return c, err
	}
	if err := square("crop_size", false); err != nil {
		return c, err
	}
	if raw, err = json.Marshal(m); err != nil {
		return c, err
	}
	var o ImageProcessorConfig
	if err := json.Unmarshal(raw, &o); err != nil {
		return c, fmt.Errorf("preprocessor_config.json: %w", err)
	}
	if o.DoResize != nil {
		c.DoResize = o.DoResize
	}
	if o.Size != nil {
		c.Size = o.Size
	}
	if o.Resample != nil {
		c.Resample = o.Resample
	}
	if o.DoCenterCrop != nil {
		c.DoCenterCrop = o.DoCenterCrop
	}
	if o.CropSize != nil {
		c.CropSize = o.CropSize
	}
	if o.DoRescale != nil {
		c.DoRescale = o.DoRescale
	}
	if o.RescaleFactor != 0 {
		c.RescaleFactor = o.RescaleFactor
	}
	if o.DoNormalize != nil {
		c.DoNormalize = o.DoNormalize
	}
	if o.ImageMean != nil {
		c.ImageMean = o.ImageMean
	}
	if o.ImageStd != nil {
		c.ImageStd = o.ImageStd
	}
	if o.KeepAspectRatio {
		c.KeepAspectRatio = true
	}
	if o.EnsureMultipleOf > 0 {
		c.EnsureMultipleOf = o.EnsureMultipleOf
	}
	if o.DoPad != nil {
		c.DoPad = o.DoPad
	}
	if o.PadSize != nil {
		c.PadSize = o.PadSize
	}
	if o.Type != "" {
		c.Type = o.Type
	}
	return c, nil
}

// ProcessedImage is a preprocessed image: CHW F32 pixels (H x W after any
// pad), the original size and the size after resize / crop (before
// padding; SAM's reshaped_input_sizes).
type ProcessedImage struct {
	Pixels             []float32
	H, W               int
	OrigH, OrigW       int
	ResizedH, ResizedW int
}

// PreprocessImage runs the processor pipeline on img (alpha is dropped as
// PIL's convert("RGB") does).
func PreprocessImage(img image.Image, c ImageProcessorConfig) (*ProcessedImage, error) {
	rgb, w, h := rgbBytes(img)
	return PreprocessRGB(rgb, w, h, c)
}

// PreprocessRGB is PreprocessImage on row-major RGB bytes.
func PreprocessRGB(rgb []uint8, w, h int, c ImageProcessorConfig) (*ProcessedImage, error) {
	p := &ProcessedImage{OrigH: h, OrigW: w}
	if c.DoResize == nil || *c.DoResize {
		oh, ow, err := c.resizeShape(h, w)
		if err != nil {
			return nil, err
		}
		if oh != h || ow != w {
			bicubic := c.Resample == nil || *c.Resample == pilBicubicIndex
			if c.Resample != nil && *c.Resample != pilBicubicIndex && *c.Resample != pilBilinearIndex {
				return nil, fmt.Errorf("image processor: resample %d not supported (2 bilinear, 3 bicubic)", *c.Resample)
			}
			rgb = TorchResizeRGB(rgb, w, h, ow, oh, bicubic)
			w, h = ow, oh
		}
	}
	if c.DoCenterCrop != nil && *c.DoCenterCrop {
		ch, cw := c.CropSize["height"], c.CropSize["width"]
		if ch == 0 || cw == 0 {
			return nil, fmt.Errorf("image processor: crop_size %v needs height and width", c.CropSize)
		}
		rgb, w, h = centerCropRGB(rgb, w, h, cw, ch)
	}
	p.ResizedH, p.ResizedW = h, w
	p.Pixels = normalizeRGB(rgb, w, h, c)
	p.H, p.W = h, w
	if c.DoPad != nil && *c.DoPad && c.PadSize != nil {
		ph, pw := c.PadSize["height"], c.PadSize["width"]
		if ph < h || pw < w {
			return nil, fmt.Errorf("image processor: pad size %dx%d below the image's %dx%d", pw, ph, w, h)
		}
		out := make([]float32, 3*ph*pw)
		for ch := range 3 {
			for y := range h {
				copy(out[(ch*ph+y)*pw:(ch*ph+y)*pw+w], p.Pixels[(ch*h+y)*w:(ch*h+y+1)*w])
			}
		}
		p.Pixels, p.H, p.W = out, ph, pw
	}
	return p, nil
}

// resizeShape is the processors' output size for an h x w input.
func (c ImageProcessorConfig) resizeShape(h, w int) (int, int, error) {
	s := c.Size
	switch {
	case s["shortest_edge"] > 0 && s["longest_edge"] == 0:
		// get_resize_output_image_size(default_to_square=False)
		short, long := min(h, w), max(h, w)
		ns, nl := s["shortest_edge"], int(float64(s["shortest_edge"])*float64(long)/float64(short))
		if w <= h {
			return nl, ns, nil
		}
		return ns, nl, nil
	case s["longest_edge"] > 0 && s["shortest_edge"] == 0:
		// SamImageProcessor._get_preprocess_shape
		scale := float64(s["longest_edge"]) / float64(max(h, w))
		return int(float64(h)*scale + 0.5), int(float64(w)*scale + 0.5), nil
	case s["height"] > 0 && s["width"] > 0:
		if !c.KeepAspectRatio && c.EnsureMultipleOf <= 1 {
			return s["height"], s["width"], nil
		}
		// DPT's get_resize_output_image_size
		sh, sw := float64(s["height"])/float64(h), float64(s["width"])/float64(w)
		if c.KeepAspectRatio {
			if math.Abs(1-sw) < math.Abs(1-sh) {
				sh = sw
			} else {
				sw = sh
			}
		}
		m := float64(max(c.EnsureMultipleOf, 1))
		multiple := func(v float64) int { return int(math.RoundToEven(v/m) * m) }
		return multiple(sh * float64(h)), multiple(sw * float64(w)), nil
	}
	return 0, 0, fmt.Errorf("image processor: size %v not supported", s)
}

func centerCropRGB(rgb []uint8, w, h, cw, ch int) ([]uint8, int, int) {
	if cw > w || ch > h {
		// torchvision pads with zeros first (left/top get the floor half)
		pw, ph := max(w, cw), max(h, ch)
		l, t := 0, 0
		if cw > w {
			l = (cw - w) / 2
		}
		if ch > h {
			t = (ch - h) / 2
		}
		out := make([]uint8, pw*ph*3)
		for y := range h {
			copy(out[((y+t)*pw+l)*3:((y+t)*pw+l+w)*3], rgb[y*w*3:(y+1)*w*3])
		}
		rgb, w, h = out, pw, ph
		if w == cw && h == ch {
			return rgb, w, h
		}
	}
	top, left := int(float64(h-ch)/2), int(float64(w-cw)/2)
	out := make([]uint8, cw*ch*3)
	for y := range ch {
		copy(out[y*cw*3:(y+1)*cw*3], rgb[((top+y)*w+left)*3:((top+y)*w+left+cw)*3])
	}
	return out, cw, ch
}

// normalizeRGB is rescale_and_normalize: with both enabled transformers
// fuses them into (x − mean/f) / (std/f) in F32, f the rescale factor.
func normalizeRGB(rgb []uint8, w, h int, c ImageProcessorConfig) []float32 {
	rescale := c.DoRescale == nil || *c.DoRescale
	norm := c.DoNormalize == nil || *c.DoNormalize
	f := c.RescaleFactor
	if f == 0 {
		f = 1.0 / 255
	}
	var mean, std [3]float32
	for i := range 3 {
		mean[i], std[i] = 0, 1
		if norm {
			mean[i], std[i] = float32(c.ImageMean[min(i, len(c.ImageMean)-1)]), float32(c.ImageStd[min(i, len(c.ImageStd)-1)])
			if rescale {
				inv := float32(1.0 / f)
				mean[i], std[i] = mean[i]*inv, std[i]*inv
			}
		}
	}
	out := make([]float32, 3*h*w)
	for ch := range 3 {
		for i := range h * w {
			v := float32(rgb[i*3+ch])
			switch {
			case norm:
				v = (v - mean[ch]) / std[ch]
			case rescale:
				v *= float32(f)
			}
			out[ch*h*w+i] = v
		}
	}
	return out
}

// TorchResizeRGB resizes row-major RGB bytes from (w, h) to (ow, oh) as
// torch's native antialiased uint8 interpolate does (what torchvision's
// resize runs on uint8 CPU images, bilinear or bicubic): Pillow's
// separable filters (bicubic a = −0.5, support scaled when downsampling),
// horizontal pass then vertical, each rounded to uint8, but with int16
// weights whose precision is fitted to the largest weight per pass
// (Pillow uses a fixed 22 bits), which moves some pixels by one level.
func TorchResizeRGB(src []uint8, w, h, ow, oh int, bicubic bool) []uint8 {
	return pilResizeRGBPrec(src, w, h, ow, oh, func(in, out int) ([]int, [][]int32, uint) {
		return torchAACoeffs(in, out, bicubic)
	})
}

func pilTriangle(x float64) float64 {
	x = math.Abs(x)
	if x < 1 {
		return 1 - x
	}
	return 0
}

// torchAACoeffs is _compute_index_ranges_int16_weights for the
// antialiased bilinear (support 1) or bicubic (support 2) filter.
func torchAACoeffs(inSize, outSize int, bicubic bool) ([]int, [][]int32, uint) {
	f, support := pilTriangle, 1.0
	if bicubic {
		f, support = pilBicubic, 2.0
	}
	scale := float64(inSize) / float64(outSize)
	if scale >= 1 {
		support *= scale
	}
	maxInterp := int(math.Ceil(support))*2 + 1
	invscale := 1.0
	if scale >= 1 {
		invscale = 1 / scale
	}
	starts := make([]int, outSize)
	ws := make([][]float64, outSize)
	wtMax := 0.0
	for i := range outSize {
		center := scale * (float64(i) + 0.5)
		xmin := max(int(center-support+0.5), 0)
		xsize := min(int(center+support+0.5), inSize) - xmin
		xsize = max(0, min(xsize, maxInterp))
		w := make([]float64, xsize)
		total := 0.0
		for j := range xsize {
			w[j] = f((float64(j+xmin) - center + 0.5) * invscale)
			total += w[j]
		}
		if total != 0 {
			for j := range w {
				w[j] /= total
				wtMax = max(wtMax, w[j])
			}
		}
		starts[i], ws[i] = xmin, w
	}
	var prec uint
	for prec = 0; prec < 22; prec++ {
		if int(0.5+wtMax*float64(int(1)<<(prec+1))) >= 1<<15 {
			break
		}
	}
	ks := make([][]int32, outSize)
	for i, w := range ws {
		k := make([]int32, len(w))
		for j, v := range w {
			v *= float64(int(1) << prec)
			if v < 0 {
				k[j] = int32(int(-0.5 + v))
			} else {
				k[j] = int32(int(0.5 + v))
			}
		}
		ks[i] = k
	}
	return starts, ks, prec
}

func pilResizeRGBPrec(src []uint8, w, h, ow, oh int, coeffs func(in, out int) ([]int, [][]int32, uint)) []uint8 {
	clip := func(v int32, prec uint) uint8 {
		v >>= prec
		if v < 0 {
			return 0
		}
		if v > 255 {
			return 255
		}
		return uint8(v)
	}
	cur, cw := src, w
	if ow != w {
		starts, ks, prec := coeffs(w, ow)
		out := make([]uint8, ow*h*3)
		for y := range h {
			for x := range ow {
				for c := range 3 {
					ss := int32(1) << (prec - 1)
					for i, k := range ks[x] {
						ss += int32(cur[(y*cw+starts[x]+i)*3+c]) * k
					}
					out[(y*ow+x)*3+c] = clip(ss, prec)
				}
			}
		}
		cur, cw = out, ow
	}
	if oh != h {
		starts, ks, prec := coeffs(h, oh)
		out := make([]uint8, cw*oh*3)
		for y := range oh {
			for x := range cw {
				for c := range 3 {
					ss := int32(1) << (prec - 1)
					for i, k := range ks[y] {
						ss += int32(cur[((starts[y]+i)*cw+x)*3+c]) * k
					}
					out[(y*cw+x)*3+c] = clip(ss, prec)
				}
			}
		}
		cur = out
	}
	return cur
}

// --- float resampling (host) -------------------------------------------------

// cubicWeights are torch's upsample_bicubic2d coefficients (A = −0.75)
// for fractional offset t.
func cubicWeights(t float32) [4]float32 {
	const A = -0.75
	c1 := func(x float32) float32 { return ((A+2)*x-(A+3))*x*x + 1 }
	c2 := func(x float32) float32 { return ((A*x-5*A)*x+8*A)*x - 4*A }
	x2 := 1 - t
	return [4]float32{c2(t + 1), c1(t), c1(x2), c2(x2 + 1)}
}

// BicubicResize is F.interpolate(mode="bicubic", align_corners=False,
// antialias=False) of C planes (C, h, w) to (C, oh, ow), row-major F32.
func BicubicResize(src []float32, C, h, w, oh, ow int) []float32 {
	type tap struct {
		idx [4]int
		w   [4]float32
	}
	taps := func(in, out int) []tap {
		scale := float32(float64(in) / float64(out))
		ts := make([]tap, out)
		for o := range out {
			real := scale*(float32(o)+0.5) - 0.5
			i0 := int(math.Floor(float64(real)))
			t := real - float32(i0)
			var tp tap
			tp.w = cubicWeights(t)
			for k := range 4 {
				tp.idx[k] = min(max(i0-1+k, 0), in-1)
			}
			ts[o] = tp
		}
		return ts
	}
	ty, tx := taps(h, oh), taps(w, ow)
	out := make([]float32, C*oh*ow)
	for c := range C {
		p := src[c*h*w : (c+1)*h*w]
		for y := range oh {
			for x := range ow {
				var acc float32
				for i := range 4 {
					var row float32
					for j := range 4 {
						row += p[ty[y].idx[i]*w+tx[x].idx[j]] * tx[x].w[j]
					}
					acc += row * ty[y].w[i]
				}
				out[(c*oh+y)*ow+x] = acc
			}
		}
	}
	return out
}
