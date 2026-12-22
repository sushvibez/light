package models

import (
	"fmt"
	"math"
	"strconv"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// DACConfig is the part of a transformers DacConfig (model_type "dac") the
// decoder needs: descript's 44.1 kHz codec in Parler-TTS has 9 codebooks of
// 1024 entries (dimension 8) over a 1024-wide latent, decoded by a 1536-wide
// stack upsampling 8, 8, 4, 2 (hop 512).
type DACConfig struct {
	NCodebooks        int   `json:"n_codebooks"`
	CodebookSize      int   `json:"codebook_size"`
	CodebookDim       int   `json:"codebook_dim"`
	HiddenSize        int   `json:"hidden_size"`
	EncoderHidden     int   `json:"encoder_hidden_size"`
	DecoderHidden     int   `json:"decoder_hidden_size"`
	DownsamplingRatio []int `json:"downsampling_ratios"`
	UpsamplingRatios  []int `json:"upsampling_ratios"`
	SamplingRate      int   `json:"sampling_rate"`
}

func (c *DACConfig) fill() {
	if c.HiddenSize == 0 && c.EncoderHidden > 0 {
		c.HiddenSize = c.EncoderHidden << len(c.DownsamplingRatio)
	}
	if len(c.UpsamplingRatios) == 0 {
		for i := len(c.DownsamplingRatio) - 1; i >= 0; i-- {
			c.UpsamplingRatios = append(c.UpsamplingRatios, c.DownsamplingRatio[i])
		}
	}
}

// HopLength is the number of samples per code frame.
func (c DACConfig) HopLength() int {
	h := 1
	for _, r := range c.UpsamplingRatios {
		h *= r
	}
	return h
}

// DAC is the decoder half of the Descript Audio Codec (transformers'
// DacModel.decode): codes → the sum of each codebook's entry through its
// 1x1 out_proj → conv, upsampling blocks (Snake, transposed conv, three
// dilated residual units) → Snake, conv, tanh.
type DAC struct {
	Cfg       DACConfig
	codebooks [][]float32 // per codebook (CodebookSize, CodebookDim), host
	outProj   []*kConv    // CodebookDim → HiddenSize, 1x1
	conv1     *kConv
	blocks    []*dacBlock
	snake     *dacSnake
	conv2     *kConv
	dev       device.Device
}

type dacSnake struct{ a, inv *tensor.Tensor }

func (s *dacSnake) forward(x *tensor.Tensor) (*tensor.Tensor, error) { return snake(x, s.a, s.inv) }

type dacResUnit struct {
	s1, s2       *dacSnake
	conv1, conv2 *kConv
}

type dacBlock struct {
	snake *dacSnake
	up    *kConvT
	res   [3]*dacResUnit
}

func (l *kokoroLoader) dacSnake(name string) (*dacSnake, error) {
	a, d, err := l.host(name)
	if err != nil {
		return nil, err
	}
	inv := make([]float32, len(a))
	for i, v := range a {
		inv[i] = 1 / (v + float32(1e-9))
	}
	s := &dacSnake{}
	if s.a, err = l.up(a, d...); err != nil {
		return nil, err
	}
	if s.inv, err = l.up(inv, d...); err != nil {
		return nil, err
	}
	return s, nil
}

// LoadDACTensors builds the decoder from DacModel weights (weight norm
// already folded, as transformers saves them) named prefix + "quantizer…" /
// prefix + "decoder…".
func LoadDACTensors(cfg DACConfig, hf map[string]*tensor.Tensor, prefix string, dev device.Device) (*DAC, error) {
	cfg.fill()
	if cfg.NCodebooks <= 0 || len(cfg.UpsamplingRatios) == 0 || cfg.DecoderHidden <= 0 {
		return nil, fmt.Errorf("dac: incomplete config %+v", cfg)
	}
	l := &kokoroLoader{hf: hf, dev: dev}
	m := &DAC{Cfg: cfg, dev: dev}
	for i := range cfg.NCodebooks {
		q := prefix + "quantizer.quantizers." + strconv.Itoa(i) + "."
		cb, d, err := l.host(q + "codebook.weight")
		if err != nil {
			return nil, err
		}
		if len(d) != 2 || d[0] != cfg.CodebookSize {
			return nil, fmt.Errorf("dac: codebook %d is %v, want (%d, dim)", i, d, cfg.CodebookSize)
		}
		m.codebooks = append(m.codebooks, cb)
		c, err := l.conv(q+"out_proj.", 1, 0, 1)
		if err != nil {
			return nil, err
		}
		m.outProj = append(m.outProj, c)
	}
	p := prefix + "decoder."
	var err error
	if m.conv1, err = l.conv(p+"conv1.", 1, 3, 1); err != nil {
		return nil, err
	}
	for i, s := range cfg.UpsamplingRatios {
		bp := p + "block." + strconv.Itoa(i) + "."
		b := &dacBlock{}
		if b.snake, err = l.dacSnake(bp + "snake1.alpha"); err != nil {
			return nil, err
		}
		if b.up, err = l.convT(bp+"conv_t1.", s, (s+1)/2, 0); err != nil {
			return nil, err
		}
		for j, dil := range []int{1, 3, 9} {
			rp := bp + "res_unit" + strconv.Itoa(j+1) + "."
			r := &dacResUnit{}
			if r.s1, err = l.dacSnake(rp + "snake1.alpha"); err != nil {
				return nil, err
			}
			if r.conv1, err = l.conv(rp+"conv1.", 1, 3*dil, dil); err != nil {
				return nil, err
			}
			if r.s2, err = l.dacSnake(rp + "snake2.alpha"); err != nil {
				return nil, err
			}
			if r.conv2, err = l.conv(rp+"conv2.", 1, 0, 1); err != nil {
				return nil, err
			}
			b.res[j] = r
		}
		m.blocks = append(m.blocks, b)
	}
	if m.snake, err = l.dacSnake(p + "snake1.alpha"); err != nil {
		return nil, err
	}
	if m.conv2, err = l.conv(p+"conv2.", 1, 3, 1); err != nil {
		return nil, err
	}
	return m, nil
}

// Decode turns codes (NCodebooks rows of T frames, each below
// CodebookSize) into T·HopLength samples in [-1, 1].
func (m *DAC) Decode(codes [][]int) ([]float32, error) {
	if len(codes) != m.Cfg.NCodebooks {
		return nil, fmt.Errorf("dac: %d codebooks, want %d", len(codes), m.Cfg.NCodebooks)
	}
	T := len(codes[0])
	if T == 0 {
		return nil, nil
	}
	var z *tensor.Tensor
	for k, row := range codes {
		if len(row) != T {
			return nil, fmt.Errorf("dac: codebook %d has %d frames, want %d", k, len(row), T)
		}
		D := m.Cfg.CodebookDim
		e := make([]float32, D*T) // (D, T)
		for t, c := range row {
			if c < 0 || c >= m.Cfg.CodebookSize {
				return nil, fmt.Errorf("dac: code %d outside the codebook (%d)", c, m.Cfg.CodebookSize)
			}
			for d := range D {
				e[d*T+t] = m.codebooks[k][c*D+d]
			}
		}
		x, err := tensor.New(e, []int{1, D, T}, m.dev)
		if err != nil {
			return nil, err
		}
		y, err := m.outProj[k].forward(x)
		if err != nil {
			return nil, err
		}
		if z == nil {
			z = y
		} else if z, err = ops.Add(z, y); err != nil {
			return nil, err
		}
	}
	x, err := m.conv1.forward(z)
	if err != nil {
		return nil, err
	}
	for _, b := range m.blocks {
		if x, err = b.snake.forward(x); err != nil {
			return nil, err
		}
		if x, err = b.up.forward(x); err != nil {
			return nil, err
		}
		for _, r := range b.res {
			y, err := r.s1.forward(x)
			if err != nil {
				return nil, err
			}
			if y, err = r.conv1.forward(y); err != nil {
				return nil, err
			}
			if y, err = r.s2.forward(y); err != nil {
				return nil, err
			}
			if y, err = r.conv2.forward(y); err != nil {
				return nil, err
			}
			if pad := (x.Dim(2) - y.Dim(2)) / 2; pad > 0 {
				if x, err = x.Narrow(2, pad, y.Dim(2)); err != nil {
					return nil, err
				}
			}
			if x, err = ops.Add(x, y); err != nil {
				return nil, err
			}
		}
	}
	if x, err = m.snake.forward(x); err != nil {
		return nil, err
	}
	if x, err = m.conv2.forward(x); err != nil {
		return nil, err
	}
	if x, err = ops.Tanh(x); err != nil {
		return nil, err
	}
	out, err := kHost(x)
	if err != nil {
		return nil, err
	}
	for i, v := range out {
		if math.IsNaN(float64(v)) {
			return nil, fmt.Errorf("dac: NaN at sample %d", i)
		}
	}
	return out, nil
}
