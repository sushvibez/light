package models

import (
	"encoding/json"
	"fmt"
	"image"
	"math"
	"os"
	"path/filepath"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// DiMOOVQ is Lumina-DiMOO's image tokenizer: diffusers' VQModel in aMUSEd's
// geometry (the release's vqvae/ folder: blocks 128 / 256 / 256 / 512 / 768,
// one stride-16 grid, 64 latent channels, 8192 codes, no mid-block
// attention, codes looked up from the codebook). Images are in [0, 1] both
// ways (the release's VaeImageProcessor has do_normalize False).
type DiMOOVQ struct {
	Encoder  *VAEEncoder // with quant_conv; nil when the checkpoint has no encoder
	Decoder  *VAEDecoder // with post_quant_conv
	Codebook []float32   // (N, C)
	N, C     int
	Scale    int // 2^(blocks-1): pixels per code
}

type dimooVQConfig struct {
	BlockOut       []int  `json:"block_out_channels"`
	Latent         int    `json:"latent_channels"`
	LayersPerBlock int    `json:"layers_per_block"`
	NumCodes       int    `json:"num_vq_embeddings"`
	EmbedDim       *int   `json:"vq_embed_dim"`
	NormGroups     int    `json:"norm_num_groups"`
	NormType       string `json:"norm_type"`
	MidAttention   *bool  `json:"mid_block_add_attention"`
	Lookup         bool   `json:"lookup_from_codebook"`
	InChannels     int    `json:"in_channels"`
	OutChannels    int    `json:"out_channels"`
}

// dimooVQDir returns a local folder with the VQ model: repo/vqvae for a
// local pipeline folder (or repo itself when it holds the VQModel config),
// else the Hub repo's vqvae/ files.
func dimooVQDir(repo string) (string, error) {
	if st, err := os.Stat(repo); err == nil && st.IsDir() {
		if _, err := os.Stat(filepath.Join(repo, "vqvae", "config.json")); err == nil {
			return filepath.Join(repo, "vqvae"), nil
		}
		return repo, nil
	}
	cfg, err := hub.Download(repo, "main", "vqvae/config.json")
	if err != nil {
		return "", err
	}
	if _, err := hub.Download(repo, "main", "vqvae/diffusion_pytorch_model.safetensors"); err != nil {
		return "", err
	}
	return filepath.Dir(cfg), nil
}

// LoadDiMOOVQ loads the VQ tokenizer of a Lumina-DiMOO pipeline (a local
// folder or Hub repo with vqvae/, or a VQModel folder) at F32.
func LoadDiMOOVQ(repo string, dev device.Device) (*DiMOOVQ, error) {
	dir, err := dimooVQDir(repo)
	if err != nil {
		return nil, err
	}
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, err
	}
	var c dimooVQConfig
	if err := json.Unmarshal(raw, &c); err != nil {
		return nil, fmt.Errorf("vqvae config: %w", err)
	}
	if c.NormType != "" && c.NormType != "group" {
		return nil, fmt.Errorf("vqvae: norm_type %q not supported (group)", c.NormType)
	}
	if c.NormGroups != 0 && c.NormGroups != 32 {
		return nil, fmt.Errorf("vqvae: norm_num_groups %d not supported (32)", c.NormGroups)
	}
	if !c.Lookup {
		return nil, fmt.Errorf("vqvae: lookup_from_codebook false not supported")
	}
	if (c.InChannels != 0 && c.InChannels != 3) || (c.OutChannels != 0 && c.OutChannels != 3) {
		return nil, fmt.Errorf("vqvae: in / out channels must be 3")
	}
	if c.EmbedDim != nil && *c.EmbedDim != c.Latent {
		return nil, fmt.Errorf("vqvae: vq_embed_dim %d differs from latent_channels %d", *c.EmbedDim, c.Latent)
	}
	cfg := VAEDecoderConfig{LatentChannels: c.Latent, BlockOut: c.BlockOut, LayersPerBlock: c.LayersPerBlock,
		PostQuantConv: true, NoMidAttention: c.MidAttention != nil && !*c.MidAttention, SingleZ: true}
	w, err := loadCheckpointTensors(dir)
	if err != nil {
		return nil, err
	}
	v := &DiMOOVQ{N: c.NumCodes, C: c.Latent, Scale: 1 << (len(c.BlockOut) - 1)}
	if v.Decoder, err = loadVAEDecoder(w, cfg, dtype.F32, dev); err != nil {
		return nil, fmt.Errorf("vqvae decoder: %w", err)
	}
	if _, ok := w["encoder.conv_in.weight"]; ok {
		if v.Encoder, err = loadVAEEncoder(w, cfg, true, dtype.F32, dev); err != nil {
			return nil, err
		}
	}
	cb, ok := w["quantize.embedding.weight"]
	if !ok {
		return nil, fmt.Errorf("vqvae: no quantize.embedding.weight")
	}
	if cb.Rank() != 2 || cb.Dim(0) != c.NumCodes || cb.Dim(1) != c.Latent {
		return nil, fmt.Errorf("vqvae: codebook %v, want (%d, %d)", cb.Shape(), c.NumCodes, c.Latent)
	}
	if cb, err = ops.Cast(cb, dtype.F32); err != nil {
		return nil, err
	}
	if cb, err = cb.Contiguous(); err != nil {
		return nil, err
	}
	v.Codebook = append([]float32(nil), tensor.MustSlice[float32](cb)...)
	return v, nil
}

// Decode is VQModel.decode(codes, force_not_quantize=True, shape) clipped
// to [0, 1], as the release's decode_vq_to_image: codes (h·w, row-major,
// 0..N-1) to a (1, 3, h·Scale, w·Scale) image.
func (v *DiMOOVQ) Decode(codes []int64, h, w int) (*tensor.Tensor, error) {
	if len(codes) != h*w {
		return nil, fmt.Errorf("DiMOOVQ.Decode: %d codes for a %d x %d grid", len(codes), h, w)
	}
	C := v.C
	z := make([]float32, C*h*w)
	for i, k := range codes {
		if k < 0 || int(k) >= v.N {
			return nil, fmt.Errorf("DiMOOVQ.Decode: code %d out of range", k)
		}
		row := v.Codebook[int(k)*C : (int(k)+1)*C]
		for c := range C {
			z[c*h*w+i] = row[c]
		}
	}
	dev := v.Decoder.ConvIn.Weight.Device()
	zt, err := tensor.New(z, []int{1, C, h, w}, dev)
	if err != nil {
		return nil, err
	}
	out, err := v.Decoder.Decode(zt)
	if err != nil {
		return nil, err
	}
	return ops.Clamp(out, 0, 1)
}

// Latents is VQModel.encode(x).latents for x (1, 3, H, W) in [0, 1]: the
// encoder and quant_conv, (1, C, H/Scale, W/Scale).
func (v *DiMOOVQ) Latents(x *tensor.Tensor) (*tensor.Tensor, error) {
	if v.Encoder == nil {
		return nil, fmt.Errorf("DiMOOVQ: the checkpoint has no encoder")
	}
	return v.Encoder.Mode(x)
}

// Encode returns the nearest codebook entry (Euclidean, as the
// VectorQuantizer's cdist + argmin) of every latent of x (1, 3, H, W) in
// [0, 1], row-major, with the grid size.
func (v *DiMOOVQ) Encode(x *tensor.Tensor) ([]int64, int, int, error) {
	lat, err := v.Latents(x)
	if err != nil {
		return nil, 0, 0, err
	}
	if lat, err = lat.To(device.CPU()); err != nil {
		return nil, 0, 0, err
	}
	if lat, err = lat.Contiguous(); err != nil {
		return nil, 0, 0, err
	}
	C, h, w := lat.Dim(1), lat.Dim(2), lat.Dim(3)
	l := tensor.MustSlice[float32](lat)
	codes := make([]int64, h*w)
	z := make([]float64, C)
	for i := range codes {
		for c := range C {
			z[c] = float64(l[c*h*w+i])
		}
		best, bd := 0, math.Inf(1)
		for k := range v.N {
			e := v.Codebook[k*C : (k+1)*C]
			d := 0.0
			for c, zc := range z {
				t := zc - float64(e[c])
				d += t * t
			}
			if d < bd {
				best, bd = k, d
			}
		}
		codes[i] = int64(best)
	}
	return codes, h, w, nil
}

// dimooPixels turns row-major RGB bytes into (1, 3, H, W) in [0, 1].
func dimooPixels(rgb []uint8, w, h int, dev device.Device) (*tensor.Tensor, error) {
	px := make([]float32, 3*h*w)
	for i := range h * w {
		for c := range 3 {
			px[c*h*w+i] = float32(rgb[3*i+c]) / 255
		}
	}
	return tensor.New(px, []int{1, 3, h, w}, dev)
}

// dimooPreprocess is VaeImageProcessor(vae_scale_factor=Scale,
// do_normalize=False).preprocess: sizes rounded down to multiples of Scale
// (Pillow's LANCZOS when that changes them), bytes / 255.
func (v *DiMOOVQ) dimooPreprocess(rgb []uint8, w, h int, dev device.Device) (*tensor.Tensor, int, int, error) {
	ow, oh := w-w%v.Scale, h-h%v.Scale
	if ow == 0 || oh == 0 {
		return nil, 0, 0, fmt.Errorf("DiMOO: image %d x %d is smaller than one %d-pixel code", w, h, v.Scale)
	}
	if ow != w || oh != h {
		rgb = ResizeRGBLanczos(rgb, w, h, ow, oh)
	}
	x, err := dimooPixels(rgb, ow, oh, dev)
	return x, ow, oh, err
}

// EncodeImage is the release's encode_img_with_breaks without the
// <IMAGE> / </IMAGE> wrap: the image's codes (plus the image offset) with a
// newline token after every row, and the grid size.
func (v *DiMOOVQ) EncodeImage(img image.Image, tok DiMOOTokens) ([]int64, int, int, error) {
	rgb, w, h := rgbBytes(img)
	x, _, _, err := v.dimooPreprocess(rgb, w, h, v.Decoder.ConvIn.Weight.Device())
	if err != nil {
		return nil, 0, 0, err
	}
	codes, gh, gw, err := v.Encode(x)
	if err != nil {
		return nil, 0, 0, err
	}
	for i := range codes {
		codes[i] += tok.ImageOffset
	}
	return DiMOOAddBreakLine(codes, gh, gw, tok.Newline), gh, gw, nil
}

// PaintTokens is the release's encode_img_with_paint: the image's tokens
// with a centred rectangle (h·hRatio x w·wRatio pixels; inpainting) or
// everything outside it (outpainting) replaced by mask tokens, a newline
// after every row. A code is masked when more than half of its pixels are.
func (v *DiMOOVQ) PaintTokens(img image.Image, hRatio, wRatio float64, outpaint bool, tok DiMOOTokens) ([]int64, int, int, error) {
	rgb, W, H := rgbBytes(img)
	pyRound := func(x float64) int { return int(math.RoundToEven(x)) } // Python round()
	mh, mw := pyRound(float64(H)*hRatio), pyRound(float64(W)*wRatio)
	top, left := floorDiv(H-mh, 2), floorDiv(W-mw, 2)
	x, Wp, Hp, err := v.dimooPreprocess(rgb, W, H, v.Decoder.ConvIn.Weight.Device())
	if err != nil {
		return nil, 0, 0, err
	}
	codes, gh, gw, err := v.Encode(x)
	if err != nil {
		return nil, 0, 0, err
	}
	topP := pyRound(float64(top) * float64(Hp) / float64(H))
	leftP := pyRound(float64(left) * float64(Wp) / float64(W))
	bhP := pyRound(float64(mh) * float64(Hp) / float64(H))
	bwP := pyRound(float64(mw) * float64(Wp) / float64(W))
	// mask_px[top:top+bh, left:left+bw] = 1 with Python's slice clamping.
	in := func(y, x int) bool {
		y0, y1 := pySliceBounds(topP, topP+bhP, Hp)
		x0, x1 := pySliceBounds(leftP, leftP+bwP, Wp)
		return y >= y0 && y < y1 && x >= x0 && x < x1
	}
	s := v.Scale
	out := make([]int64, gh*gw)
	for gy := range gh {
		for gx := range gw {
			// F.interpolate(mode="area") onto the grid: the mean over the
			// code's s x s pixels (Hp = gh·s, Wp = gw·s).
			n := 0
			for y := gy * s; y < (gy+1)*s; y++ {
				for xx := gx * s; xx < (gx+1)*s; xx++ {
					if in(y, xx) != outpaint {
						n++
					}
				}
			}
			i := gy*gw + gx
			if float32(n)/float32(s*s) > 0.5 {
				out[i] = tok.Mask
			} else {
				out[i] = codes[i] + tok.ImageOffset
			}
		}
	}
	return DiMOOAddBreakLine(out, gh, gw, tok.Newline), gh, gw, nil
}

func floorDiv(a, b int) int {
	q := a / b
	if (a%b != 0) && ((a < 0) != (b < 0)) {
		q--
	}
	return q
}

// pySliceBounds clamps a Python slice [a:b] of a length-n axis.
func pySliceBounds(a, b, n int) (int, int) {
	fix := func(i int) int {
		if i < 0 {
			i += n
		}
		return min(max(i, 0), n)
	}
	a, b = fix(a), fix(b)
	if b < a {
		b = a
	}
	return a, b
}
