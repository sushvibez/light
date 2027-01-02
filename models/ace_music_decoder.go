package models

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"

	"github.com/sushvibez/light/audio"
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// AceMusicDecoderConfig is ACE Music V1 Flash's decoder/config.json.
type AceMusicDecoderConfig struct {
	Width            int `json:"width"`
	LatentChannels   int `json:"latent_channels"`
	FFTSize          int `json:"fft_size"`
	HopSize          int `json:"hop_size"`
	SamplesPerLatent int `json:"samples_per_latent"`
	ChunkFrames      int `json:"chunk_frames"`
	ChunkOverlap     int `json:"chunk_overlap"`
}

func (c *AceMusicDecoderConfig) fill() {
	if c.FFTSize == 0 {
		c.FFTSize = 4096
	}
	if c.HopSize == 0 {
		c.HopSize = 480
	}
	if c.SamplesPerLatent == 0 {
		c.SamplesPerLatent = 1920
	}
	if c.ChunkFrames == 0 {
		c.ChunkFrames = 128
	}
	if c.ChunkOverlap == 0 {
		c.ChunkOverlap = 32
	}
	if c.LatentChannels == 0 {
		c.LatentChannels = 128
	}
}

// AceMusicDecoder turns ACE Music's 25 Hz, 128-channel audio latents into
// 48 kHz stereo. It is EAR_VAE2's spectral decoder (Apache-2.0): a 1-D
// SnakeBeta bottleneck, a reshape into 8 frequency bins, a residual 2-D
// block, then for each stereo channel seven upsampling blocks and a 7x7
// head that predict the real and imaginary STFT (2048 bins, no Nyquist),
// inverted with a 4096-point centred iSTFT, hop 480.
//
// The release stores the weights folded: weight norm applied, 3x3 and 7x7
// kernels as (out, kH, kW, in), transposed-conv kernels as (out, kH, kW,
// in), 1x1 kernels as (out, in), and the snakes as alpha = exp(log alpha)
// and inverse_beta = 1/(exp(log beta) + 1e-9).
type AceMusicDecoder struct {
	Cfg AceMusicDecoderConfig
	dev device.Device

	bnAct, bnAct2    aceSnake
	bnConv1, bnConv2 aceConv // 1x1, Conv1d
	bnShort          *aceConv
	preSplit         *aceBlock
	stream           []*aceBlock
	outConv          aceConv
	traced           int // decoded chunks, for LIGHT_PROFILE_GPU
}

type aceSnake struct{ a, inv *tensor.Tensor }

type aceConv struct {
	w, b *tensor.Tensor
	pad  [2]int
}

type aceBlock struct {
	act     aceSnake
	conv1   aceConv
	tconv   aceConv
	tstride [2]int
	proj    *aceConv // 1x1 shortcut projection
	stride  [2]int
}

// aceDecoderSpecs are SpecDecoder's seven stages: input and output channel
// multipliers of the width and the (time, frequency) stride.
var aceDecoderSpecs = []struct {
	in, out int
	stride  [2]int
}{
	{8, 8, [2]int{2, 2}},
	{8, 4, [2]int{2, 2}},
	{4, 4, [2]int{1, 2}},
	{4, 4, [2]int{1, 2}},
	{4, 2, [2]int{1, 4}},
	{2, 2, [2]int{1, 2}},
	{2, 1, [2]int{1, 2}},
}

// LoadAceMusicDecoder reads config.json and weights.safetensors from dir.
func LoadAceMusicDecoder(dir string, dev device.Device) (*AceMusicDecoder, error) {
	var cfg AceMusicDecoderConfig
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, err
	}
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return nil, fmt.Errorf("ace music decoder config: %w", err)
	}
	cfg.fill()
	hf, _, err := safetensors.LoadFiles([]string{filepath.Join(dir, "weights.safetensors")}, device.CPU())
	if err != nil {
		return nil, err
	}
	return newAceMusicDecoder(cfg, hf, dev)
}

func newAceMusicDecoder(cfg AceMusicDecoderConfig, hf map[string]*tensor.Tensor, dev device.Device) (*AceMusicDecoder, error) {
	if cfg.Width <= 0 {
		return nil, fmt.Errorf("ace music decoder: width %d", cfg.Width)
	}
	m := &AceMusicDecoder{Cfg: cfg, dev: dev}
	get := func(name string) (*tensor.Tensor, error) {
		t, ok := hf[name]
		if !ok {
			return nil, fmt.Errorf("ace music decoder: missing %s", name)
		}
		return t, nil
	}
	// place makes a host tensor F32, contiguous and resident on dev.
	place := func(t *tensor.Tensor, dims ...int) (*tensor.Tensor, error) {
		var err error
		if len(dims) > 0 {
			if t, err = t.Reshape(dims...); err != nil {
				return nil, err
			}
		}
		if t, err = t.Contiguous(); err != nil {
			return nil, err
		}
		if t.DType() != dtype.F32 {
			if t, err = ops.Cast(t, dtype.F32); err != nil {
				return nil, err
			}
		}
		return t.To(dev)
	}
	snake := func(p string, spatial bool) (aceSnake, error) {
		var s aceSnake
		a, err := get(p + ".alpha")
		if err != nil {
			return s, err
		}
		inv, err := get(p + ".inverse_beta")
		if err != nil {
			return s, err
		}
		n := a.Dim(0)
		dims := []int{1, n, 1}
		if spatial {
			dims = []int{1, 1, 1, n}
		}
		if s.a, err = place(a, dims...); err != nil {
			return s, err
		}
		s.inv, err = place(inv, dims...)
		return s, err
	}
	bias := func(p string) (*tensor.Tensor, error) {
		b, err := get(p + ".bias")
		if err != nil {
			return nil, err
		}
		return place(b)
	}
	// conv1x1 reads an (out, in) kernel as Conv1d (out, in, 1) or Conv2d (out, in, 1, 1).
	conv1x1 := func(p string, rank int) (aceConv, error) {
		var c aceConv
		w, err := get(p + ".weight")
		if err != nil {
			return c, err
		}
		dims := []int{w.Dim(0), w.Dim(1), 1}
		if rank == 4 {
			dims = append(dims, 1)
		}
		if c.w, err = place(w, dims...); err != nil {
			return c, err
		}
		c.b, err = bias(p)
		return c, err
	}
	// convKxK reads an (out, kH, kW, in) kernel as Conv2d (out, in, kH, kW).
	convKxK := func(p string) (aceConv, error) {
		var c aceConv
		w, err := get(p + ".weight")
		if err != nil {
			return c, err
		}
		if w.Rank() != 4 {
			return c, fmt.Errorf("ace music decoder: %s.weight has shape %v", p, w.Shape())
		}
		if w, err = w.Permute(0, 3, 1, 2); err != nil {
			return c, err
		}
		if c.w, err = place(w); err != nil {
			return c, err
		}
		c.pad = [2]int{(c.w.Dim(2) - 1) / 2, (c.w.Dim(3) - 1) / 2}
		c.b, err = bias(p)
		return c, err
	}
	block := func(p string, stride [2]int, shortcut bool) (*aceBlock, error) {
		b := &aceBlock{stride: stride}
		var err error
		if b.act, err = snake(p+".act", true); err != nil {
			return nil, err
		}
		if b.conv1, err = convKxK(p + ".conv1"); err != nil {
			return nil, err
		}
		// ConvTranspose2d: stored (out, kH, kW, in) → (in, out, kH, kW).
		w, err := get(p + ".transposed_conv.weight")
		if err != nil {
			return nil, err
		}
		if w, err = w.Permute(3, 0, 1, 2); err != nil {
			return nil, err
		}
		if b.tconv.w, err = place(w); err != nil {
			return nil, err
		}
		if b.tconv.b, err = bias(p + ".transposed_conv"); err != nil {
			return nil, err
		}
		for i, s := range stride {
			k := max(3, 2*s)
			if b.tconv.w.Dim(2+i) != k {
				return nil, fmt.Errorf("ace music decoder: %s.transposed_conv kernel %v for stride %v", p, b.tconv.w.Shape(), stride)
			}
			b.tconv.pad[i] = (k - s) / 2
		}
		b.tstride = stride
		if shortcut {
			c, err := conv1x1(p+".projection", 4)
			if err != nil {
				return nil, err
			}
			b.proj = &c
		}
		return b, nil
	}

	var err error
	if m.bnAct, err = snake("bottleneck_block.act", false); err != nil {
		return nil, err
	}
	if m.bnAct2, err = snake("bottleneck_block.act2", false); err != nil {
		return nil, err
	}
	if m.bnConv1, err = conv1x1("bottleneck_block.conv1", 3); err != nil {
		return nil, err
	}
	if m.bnConv2, err = conv1x1("bottleneck_block.conv2", 3); err != nil {
		return nil, err
	}
	if _, ok := hf["bottleneck_block.shortcut.weight"]; ok {
		c, err := conv1x1("bottleneck_block.shortcut", 3)
		if err != nil {
			return nil, err
		}
		m.bnShort = &c
	}
	if m.preSplit, err = block("pre_split_block", [2]int{1, 1}, true); err != nil {
		return nil, err
	}
	for i, s := range aceDecoderSpecs {
		shortcut := s.in != s.out || s.stride != [2]int{1, 1}
		b, err := block(fmt.Sprintf("decoder_stream.%d", i), s.stride, shortcut)
		if err != nil {
			return nil, err
		}
		m.stream = append(m.stream, b)
	}
	if m.outConv, err = convKxK("output_conv"); err != nil {
		return nil, err
	}
	return m, nil
}

func (c aceConv) conv1d(x *tensor.Tensor) (*tensor.Tensor, error) {
	return ops.Conv1d(x, c.w, c.b, 1, 0)
}

func (c aceConv) conv2d(x *tensor.Tensor) (*tensor.Tensor, error) {
	return ops.Conv2d(x, c.w, c.b, [2]int{1, 1}, c.pad)
}

func (b *aceBlock) forward(x *tensor.Tensor) (*tensor.Tensor, error) {
	short := x
	var err error
	if b.proj != nil {
		if short, err = b.proj.conv2d(x); err != nil {
			return nil, err
		}
	}
	if b.stride != [2]int{1, 1} {
		if short, err = ops.UpsampleNearest(short, b.stride); err != nil {
			return nil, err
		}
	}
	h, err := snake(x, b.act.a, b.act.inv)
	if err != nil {
		return nil, err
	}
	if h, err = b.conv1.conv2d(h); err != nil {
		return nil, err
	}
	if h, err = snake(h, b.act.a, b.act.inv); err != nil {
		return nil, err
	}
	if h, err = ops.ConvTranspose2d(h, b.tconv.w, b.tconv.b, ops.ConvTranspose2dOpts{Stride: b.tstride, Padding: b.tconv.pad}); err != nil {
		return nil, err
	}
	// The kernel sizes give exactly stride × the input, so no crop is needed;
	// keep the reference's centre crop for safety.
	if h.Dim(2) != short.Dim(2) || h.Dim(3) != short.Dim(3) {
		t0, f0 := (h.Dim(2)-short.Dim(2))/2, (h.Dim(3)-short.Dim(3))/2
		if h, err = h.Narrow(2, t0, short.Dim(2)); err != nil {
			return nil, err
		}
		if h, err = h.Narrow(3, f0, short.Dim(3)); err != nil {
			return nil, err
		}
		if h, err = h.Contiguous(); err != nil {
			return nil, err
		}
	}
	return ops.Add(h, short)
}

// Spectra runs the network on latents (1, 128, T) and returns the left and
// right channels' (1, 2, 4T, 2048) real and imaginary spectra.
func (m *AceMusicDecoder) Spectra(x *tensor.Tensor) (left, right *tensor.Tensor, err error) {
	short := x
	if m.bnShort != nil {
		if short, err = m.bnShort.conv1d(x); err != nil {
			return nil, nil, err
		}
	}
	h, err := snake(x, m.bnAct.a, m.bnAct.inv)
	if err != nil {
		return nil, nil, err
	}
	if h, err = m.bnConv1.conv1d(h); err != nil {
		return nil, nil, err
	}
	if h, err = snake(h, m.bnAct2.a, m.bnAct2.inv); err != nil {
		return nil, nil, err
	}
	if h, err = m.bnConv2.conv1d(h); err != nil {
		return nil, nil, err
	}
	if h, err = ops.Add(h, short); err != nil {
		return nil, nil, err
	}
	// (1, 64·C0, T) → (1, 8·C0, 8, T) → (1, 8·C0, T, 8).
	B, C, T := h.Dim(0), h.Dim(1), h.Dim(2)
	if h, err = h.Reshape(B, C/8, 8, T); err != nil {
		return nil, nil, err
	}
	if h, err = h.Permute(0, 1, 3, 2); err != nil {
		return nil, nil, err
	}
	if h, err = h.Contiguous(); err != nil {
		return nil, nil, err
	}
	if h, err = m.preSplit.forward(h); err != nil {
		return nil, nil, err
	}
	halves, err := ops.Chunk(h, 2, 1)
	if err != nil {
		return nil, nil, err
	}
	out := make([]*tensor.Tensor, 2)
	for i, z := range halves {
		if z, err = z.Contiguous(); err != nil {
			return nil, nil, err
		}
		for _, b := range m.stream {
			if z, err = b.forward(z); err != nil {
				return nil, nil, err
			}
		}
		if out[i], err = m.outConv.conv2d(z); err != nil {
			return nil, nil, err
		}
	}
	return out[0], out[1], nil
}

// decodeChunk decodes latents (frames × 128, frame-major) into
// frames × samples_per_latent stereo samples, interleaved L, R.
func (m *AceMusicDecoder) decodeChunk(latent []float32, frames int) ([]float32, error) {
	defer aceGPUTrace(fmt.Sprintf("decoder chunk (%d frames)", frames), &m.traced, m.dev)()
	D := m.Cfg.LatentChannels
	// (frames, 128) → (1, 128, frames).
	feat := make([]float32, D*frames)
	for t := range frames {
		for c := range D {
			feat[c*frames+t] = latent[t*D+c]
		}
	}
	x, err := tensor.New(feat, []int{1, D, frames}, m.dev)
	if err != nil {
		return nil, err
	}
	left, right, err := m.Spectra(x)
	if err != nil {
		return nil, err
	}
	n := frames * m.Cfg.SamplesPerLatent
	pcm := make([]float32, 2*n)
	for ch, s := range []*tensor.Tensor{left, right} {
		if s, err = s.To(device.CPU()); err != nil {
			return nil, err
		}
		if s, err = s.Contiguous(); err != nil {
			return nil, err
		}
		v, err := tensor.ToSlice[float32](s)
		if err != nil {
			return nil, err
		}
		nf, bins := s.Dim(2), s.Dim(3)
		wav, err := audio.ISTFTCenter(v[:nf*bins], v[nf*bins:], nf, bins, m.Cfg.FFTSize, m.Cfg.HopSize, n)
		if err != nil {
			return nil, err
		}
		for i, w := range wav {
			pcm[2*i+ch] = w
		}
	}
	return pcm, nil
}

// Decode renders latents (frames × 128, frame-major) as 48 kHz stereo,
// interleaved L, R, in the streaming player's chunks: chunk_frames latents
// at a time, chunk_overlap apart, each chunk owning its samples up to half
// the overlap before its end (the last chunk to the end).
func (m *AceMusicDecoder) Decode(latent []float32, frames int) ([]float32, error) {
	D, spl := m.Cfg.LatentChannels, m.Cfg.SamplesPerLatent
	if len(latent) < frames*D {
		return nil, fmt.Errorf("ace music decoder: %d frames need %d values, got %d", frames, frames*D, len(latent))
	}
	if frames == 0 {
		return nil, nil
	}
	chunk, overlap := m.Cfg.ChunkFrames, m.Cfg.ChunkOverlap
	last := max(0, frames-chunk)
	var starts []int
	for s := 0; s < last; s += chunk - overlap {
		starts = append(starts, s)
	}
	starts = append(starts, last)
	out := make([]float32, 0, 2*frames*spl)
	pos := 0
	for _, start := range starts {
		end := min(frames, start+chunk)
		stable := end - overlap/2
		if start == last {
			stable = end
		}
		if stable*spl <= pos {
			continue
		}
		pcm, err := m.decodeChunk(latent[start*D:end*D], end-start)
		if err != nil {
			return nil, err
		}
		out = append(out, pcm[2*(pos-start*spl):2*(stable-start)*spl]...)
		pos = stable * spl
	}
	return out, nil
}
