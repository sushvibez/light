package cpu

import (
	"math"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/parallel"
	"github.com/sushvibez/light/internal/registry"
)

func init() {
	registry.Register(registry.Key{Op: "roi_align", Dev: device.KindCPU, DType: dtype.F32}, roiAlignF32)
}

// roiAlignF32 is ops.RoIAlign, torchvision's roi_align_forward_kernel_impl
// step for step in F32: per RoI the sample positions and their bilinear
// corner weights, then per channel and bin the average of the samples.
func roiAlignF32(ctx *registry.Context) error {
	x, rois, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Output
	scale := ctx.Attrs["spatial_scale"].(float32)
	sampling := ctx.Attrs["sampling_ratio"].(int)
	aligned := ctx.Attrs["aligned"].(bool)
	C, H, W := x.Dim(1), x.Dim(2), x.Dim(3)
	K, PH, PW := out.Dim(0), out.Dim(2), out.Dim(3)
	xs, rs, os := asSlice[float32](x), asSlice[float32](rois), asSlice[float32](out)
	parallel.For(K, 1, func(lo, hi int) {
		for n := lo; n < hi; n++ {
			roiAlignOne(xs, rs[5*n:5*n+5], os[n*C*PH*PW:(n+1)*C*PH*PW], C, H, W, PH, PW, scale, sampling, aligned)
		}
	})
	return nil
}

type roiSample struct {
	pos [4]int
	w   [4]float32
}

func roiAlignOne(xs, roi, dst []float32, C, H, W, PH, PW int, scale float32, sampling int, aligned bool) {
	b := int(roi[0])
	var offset float32
	if aligned {
		offset = 0.5
	}
	sw, sh := roi[1]*scale-offset, roi[2]*scale-offset
	ew, eh := roi[3]*scale-offset, roi[4]*scale-offset
	rw, rh := ew-sw, eh-sh
	if !aligned {
		rw, rh = max(rw, 1), max(rh, 1)
	}
	bh, bw := rh/float32(PH), rw/float32(PW)
	gh, gw := sampling, sampling
	if sampling <= 0 {
		gh = int(math.Ceil(float64(rh / float32(PH))))
		gw = int(math.Ceil(float64(rw / float32(PW))))
	}
	count := float32(max(gh*gw, 1))
	pre := make([]roiSample, 0, PH*PW*gh*gw)
	for ph := range PH {
		for pw := range PW {
			for iy := range gh {
				y := sh + float32(ph)*bh + float32(float32(iy)+0.5)*bh/float32(gh)
				for ix := range gw {
					xx := sw + float32(pw)*bw + float32(float32(ix)+0.5)*bw/float32(gw)
					pre = append(pre, roiBilinear(H, W, y, xx))
				}
			}
		}
	}
	plane := xs[(b*C)*H*W:]
	for c := range C {
		in := plane[c*H*W : (c+1)*H*W]
		o := dst[c*PH*PW : (c+1)*PH*PW]
		i := 0
		for p := range PH * PW {
			var v float32
			for range gh * gw {
				s := &pre[i]
				v += s.w[0]*in[s.pos[0]] + s.w[1]*in[s.pos[1]] + s.w[2]*in[s.pos[2]] + s.w[3]*in[s.pos[3]]
				i++
			}
			o[p] = v / count
		}
	}
}

// roiBilinear is torchvision's pre_calc for one sample point: zero weights
// outside [-1, H] x [-1, W], the point clamped into the image otherwise.
func roiBilinear(H, W int, y, x float32) roiSample {
	if y < -1 || y > float32(H) || x < -1 || x > float32(W) {
		return roiSample{}
	}
	y, x = max(y, 0), max(x, 0)
	yl, xl := int(y), int(x)
	var yh, xh int
	if yl >= H-1 {
		yl, yh = H-1, H-1
		y = float32(yl)
	} else {
		yh = yl + 1
	}
	if xl >= W-1 {
		xl, xh = W-1, W-1
		x = float32(xl)
	} else {
		xh = xl + 1
	}
	ly, lx := y-float32(yl), x-float32(xl)
	hy, hx := 1-ly, 1-lx
	return roiSample{
		pos: [4]int{yl*W + xl, yl*W + xh, yh*W + xl, yh*W + xh},
		w:   [4]float32{hy * hx, hy * lx, ly * hx, ly * lx},
	}
}
