package diffusion

import (
	"fmt"
	"os"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/cudart"
	"github.com/sushvibez/light/storage"
	"github.com/sushvibez/light/tensor"
)

// VAE decoding under memory pressure. A session keeping its text encoder and
// transformer resident leaves the decode what is left of the card (16 GB
// RTX 5060 Ti, FP8 FLUX.2 klein transformer + BF16 Qwen3 encoder: out of
// memory decoding 1024²). decodeVAE frees the step intermediates first,
// decodes in overlapping tiles (diffusers' AutoencoderKL.tiled_decode
// scheme) when the free memory is still below the estimated need, and on
// an out-of-memory error retries tiled, then exact after offload frees the
// resident models.
//
// LIGHT_VAE_TILED=1 always tiles, 0 never does (an out-of-memory error then
// only retries after offload).

// Tiles: 512-pixel tiles, a quarter overlapping, blended linearly over the
// overlap (diffusers' tile_sample_min_size 512, tile_overlap_factor 0.25).
const (
	vaeTilePx       = 512
	vaeTileOverlap  = 0.25
	vaeDecodeFactor = 6 // estimated decode need: factor x one 128-channel F32 activation at full size
)

// vaeDecodeNeed estimates the device memory an untiled decode of a w x h
// pixel image needs.
func vaeDecodeNeed(w, h int) int64 {
	return vaeDecodeFactor * 128 * 4 * int64(w) * int64(h)
}

// deviceFree is the device memory an allocation can get: the driver's free
// memory plus the caching pool's free blocks.
var deviceFree = func() int64 {
	f, _, err := cudart.MemInfo()
	if err != nil {
		return 1 << 62
	}
	return int64(f) + storage.CUDAPoolCachedBytes()
}

func isOOMError(err error) bool {
	return err != nil && strings.Contains(strings.ToLower(err.Error()), "out of memory")
}

// freeForDecode frees a pipeline's resident models (offload) before a VAE
// decode of latents z (1, C, h, w) that would otherwise tile for want of
// device memory, for an image after which they are not needed (a one-shot
// run): the exact decode, which loading in turn gives, instead of tiles
// (with the transformer kept for the streamed encoder, a 1024² Z-Image-Turbo
// decode tiled on a 16 GB card). It reports whether it freed them; never
// with LIGHT_VAE_TILED set, off CUDA or for a VAE tiledDecode does not fit
// (scale 0).
func freeForDecode(z *tensor.Tensor, scale int, offload func() bool) bool {
	if offload == nil || scale <= 0 || !device.IsCUDA(z.Device()) || os.Getenv("LIGHT_VAE_TILED") != "" {
		return false
	}
	need := vaeDecodeNeed(z.Dim(3)*scale, z.Dim(2)*scale)
	if deviceFree() >= need {
		return false
	}
	releaseMemory()
	if deviceFree() >= need || !offload() {
		return false
	}
	releaseMemory()
	return true
}

// decodeVAE decodes latents z (1, C, h, w) with decode, whose output is
// scale times larger (0: never tile, for a VAE tiledDecode does not fit).
// offload, when set, frees resident models and reports
// whether it freed anything (the last resort after an out-of-memory error).
func decodeVAE(decode func(*tensor.Tensor) (*tensor.Tensor, error), z *tensor.Tensor, scale int, offload func() bool) (img *tensor.Tensor, err error) {
	mode := os.Getenv("LIGHT_VAE_TILED")
	tiled := mode == "1" && scale > 0
	cuda := device.IsCUDA(z.Device())
	if cuda && mode == "" && scale > 0 {
		need := vaeDecodeNeed(z.Dim(3)*scale, z.Dim(2)*scale)
		if deviceFree() < need {
			releaseMemory() // the steps' dead intermediates and the pool's cache
			tiled = deviceFree() < need
		}
	}
	run := func(tiled bool) (*tensor.Tensor, error) {
		if tiled {
			return tiledDecode(decode, z, scale)
		}
		return decode(z)
	}
	img, err = run(tiled)
	if !cuda || !isOOMError(err) {
		return img, err
	}
	releaseMemory()
	if !tiled && mode != "0" && scale > 0 {
		fmt.Fprintln(os.Stderr, "decode: out of memory, retrying in tiles")
		if img, err = run(true); !isOOMError(err) {
			return img, err
		}
		releaseMemory()
	}
	if offload != nil && offload() {
		fmt.Fprintln(os.Stderr, "decode: out of memory, freed the text encoder / transformer for it (reloaded for the next image)")
		releaseMemory()
		return run(false)
	}
	return img, err
}

// tiledDecode decodes z in overlapping tiles and blends them on the host, as
// diffusers' AutoencoderKL.tiled_decode: tiles of tl latents every
// tl·(1-overlap), each blended with its upper and left neighbours over
// the overlap's pixels and cut to the stride. Group normalisation sees one
// tile at a time, so the result differs slightly from the whole decode.
// The image is returned on the CPU.
func tiledDecode(decode func(*tensor.Tensor) (*tensor.Tensor, error), z *tensor.Tensor, scale int) (*tensor.Tensor, error) {
	tl := vaeTilePx / scale // latent tile
	stride := int(float64(tl) * (1 - vaeTileOverlap))
	blend := int(float64(vaeTilePx) * vaeTileOverlap)
	limit := vaeTilePx - blend
	H, W := z.Dim(2), z.Dim(3)
	if H <= tl && W <= tl {
		return decode(z)
	}
	type tile struct {
		c, h, w int
		px      []float32
	}
	var rows [][]*tile
	for i := 0; i < H; i += stride {
		var row []*tile
		for j := 0; j < W; j += stride {
			t, err := z.Narrow(2, i, min(tl, H-i))
			if err != nil {
				return nil, err
			}
			if t, err = t.Narrow(3, j, min(tl, W-j)); err != nil {
				return nil, err
			}
			if t, err = t.Contiguous(); err != nil {
				return nil, err
			}
			o, err := decode(t)
			if err != nil {
				return nil, err
			}
			if o, err = o.To(device.CPU()); err != nil {
				return nil, err
			}
			if o.DType() != dtype.F32 {
				return nil, fmt.Errorf("tiled decode: %v output", o.DType())
			}
			if o, err = o.Contiguous(); err != nil {
				return nil, err
			}
			px, err := tensor.ToSlice[float32](o)
			if err != nil {
				return nil, err
			}
			row = append(row, &tile{o.Dim(1), o.Dim(2), o.Dim(3), px})
			releaseMemory()
		}
		rows = append(rows, row)
	}
	C := rows[0][0].c
	outH, outW := H*scale, W*scale
	out := make([]float32, C*outH*outW)
	y0 := 0
	for i, row := range rows {
		x0 := 0
		rh := 0
		for j, t := range row {
			if i > 0 { // blend_v with the tile above
				a := rows[i-1][j]
				e := min(a.h, t.h, blend)
				for c := range C {
					for y := range e {
						f := float32(y) / float32(e)
						for x := range min(a.w, t.w) {
							t.px[(c*t.h+y)*t.w+x] = a.px[(c*a.h+a.h-e+y)*a.w+x]*(1-f) + t.px[(c*t.h+y)*t.w+x]*f
						}
					}
				}
			}
			if j > 0 { // blend_h with the tile to the left
				a := row[j-1]
				e := min(a.w, t.w, blend)
				for c := range C {
					for y := range min(a.h, t.h) {
						for x := range e {
							f := float32(x) / float32(e)
							t.px[(c*t.h+y)*t.w+x] = a.px[(c*a.h+y)*a.w+a.w-e+x]*(1-f) + t.px[(c*t.h+y)*t.w+x]*f
						}
					}
				}
			}
			ch, cw := min(t.h, limit), min(t.w, limit)
			for c := range C {
				for y := range ch {
					if y0+y >= outH {
						break
					}
					for x := range cw {
						if x0+x >= outW {
							break
						}
						out[(c*outH+y0+y)*outW+x0+x] = t.px[(c*t.h+y)*t.w+x]
					}
				}
			}
			x0 += cw
			rh = ch
		}
		y0 += rh
	}
	return tensor.New(out, []int{1, C, outH, outW}, device.CPU())
}
