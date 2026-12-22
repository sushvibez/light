package models

import (
	"fmt"
	"math"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// h3EncRes is the DAC residual unit: Snake, dilated conv (k 7), Snake,
// 1x1 conv, plus the input (same length: the padding keeps it).
type h3EncRes struct {
	s1, s2 *dacSnake
	c1, c2 *kConv
}

// h3EncBlock is three residual units (dilations 1, 3, 9), Snake, and the
// strided channel-doubling conv.
type h3EncBlock struct {
	res   [3]*h3EncRes
	snake *dacSnake
	down  *kConv
}

// MiniMaxH3AudioEncoder is the encoder half of MiniMax-H3's audio
// autoencoder (AutoencoderKLMiniMaxH3Audio.encode, used for ref2va audio
// references): the DAC waveform encoder (hop 800), the causal-attention
// projection pre_block (latent_dim → latent_channels: heads mean-pooled,
// the head width adaptively average-pooled) and the mean head. Mono 32 kHz
// in, one latent row per 800 samples out.
type MiniMaxH3AudioEncoder struct {
	Cfg    MiniMaxH3AudioConfig
	in     *kConv
	blocks []*h3EncBlock
	snake  *dacSnake
	out    *kConv
	// pre_block
	norm1, norm2, norm3 *kLN
	qkv, proj, attnOut  *kLinear
	mlpNorm             *kLN
	w0, w1, w2          *kLinear
	pool                *tensor.Tensor // (head_dim, latent_channels) adaptive average pool
	heads               int
	mean                *kConv
	hop                 int
	dev                 device.Device
}

// LoadMiniMaxH3AudioEncoder loads the encoder of a diffusers
// AutoencoderKLMiniMaxH3Audio folder on dev (F32).
func LoadMiniMaxH3AudioEncoder(dir string, dev device.Device) (*MiniMaxH3AudioEncoder, error) {
	cfg, err := ReadMiniMaxH3AudioConfig(dir)
	if err != nil {
		return nil, err
	}
	hf, err := loadCheckpointTensors(dir)
	if err != nil {
		return nil, err
	}
	l := &kokoroLoader{hf: hf, dev: dev}
	if !l.has("encoder.block.0.weight_v") && !l.has("encoder.block.0.weight") {
		return nil, fmt.Errorf("minimax-h3 audio vae: %s has no encoder weights", dir)
	}
	e := &MiniMaxH3AudioEncoder{Cfg: cfg, heads: cfg.NumAttentionHeads, hop: 1, dev: dev}
	if e.in, err = l.conv("encoder.block.0.", 1, 3, 1); err != nil {
		return nil, err
	}
	for i, s := range cfg.EncoderRates {
		e.hop *= s
		p := fmt.Sprintf("encoder.block.%d.block.", i+1)
		b := &h3EncBlock{}
		for j, d := range []int{1, 3, 9} {
			q := fmt.Sprintf("%s%d.block.", p, j)
			r := &h3EncRes{}
			if r.s1, err = l.dacSnake(q + "0.alpha"); err != nil {
				return nil, err
			}
			if r.c1, err = l.conv(q+"1.", 1, 3*d, d); err != nil {
				return nil, err
			}
			if r.s2, err = l.dacSnake(q + "2.alpha"); err != nil {
				return nil, err
			}
			if r.c2, err = l.conv(q+"3.", 1, 0, 1); err != nil {
				return nil, err
			}
			b.res[j] = r
		}
		if b.snake, err = l.dacSnake(p + "3.alpha"); err != nil {
			return nil, err
		}
		if b.down, err = l.conv(p+"4.", s, (s+1)/2, 1); err != nil {
			return nil, err
		}
		e.blocks = append(e.blocks, b)
	}
	n := len(cfg.EncoderRates)
	if e.snake, err = l.dacSnake(fmt.Sprintf("encoder.block.%d.alpha", n+1)); err != nil {
		return nil, err
	}
	if e.out, err = l.conv(fmt.Sprintf("encoder.block.%d.", n+2), 1, 1, 1); err != nil {
		return nil, err
	}
	ln := func(p string) (*kLN, error) { return l.ln(p, "weight", "bias", 1e-5) }
	if e.norm1, err = ln("pre_block.norm1."); err != nil {
		return nil, err
	}
	if e.norm2, err = ln("pre_block.norm2."); err != nil {
		return nil, err
	}
	if e.norm3, err = ln("pre_block.norm3."); err != nil {
		return nil, err
	}
	if e.mlpNorm, err = ln("pre_block.mlp.norm."); err != nil {
		return nil, err
	}
	for _, x := range []struct {
		dst **kLinear
		p   string
	}{{&e.proj, "pre_block.proj."}, {&e.attnOut, "pre_block.attn.proj."}, {&e.w0, "pre_block.mlp.w0."},
		{&e.w1, "pre_block.mlp.w1."}, {&e.w2, "pre_block.mlp.w2."}, {&e.qkv, "pre_block.attn.qkv."}} {
		if *x.dst, err = l.linear(x.p); err != nil {
			return nil, err
		}
	}
	// The fused QKV bias: q_bias, zeros (the frozen key bias), v_bias.
	qb, _, err := l.host("pre_block.attn.q_bias")
	if err != nil {
		return nil, err
	}
	vb, _, err := l.host("pre_block.attn.v_bias")
	if err != nil {
		return nil, err
	}
	D := len(qb)
	bias := make([]float32, 3*D)
	copy(bias, qb)
	copy(bias[2*D:], vb)
	if e.qkv.b, err = l.up(bias, 3*D); err != nil {
		return nil, err
	}
	if e.heads <= 0 || D%e.heads != 0 {
		return nil, fmt.Errorf("minimax-h3 audio encoder: %d heads for width %d", e.heads, D)
	}
	hd, C := D/e.heads, cfg.LatentChannels
	pool := make([]float32, hd*C) // adaptive_avg_pool1d bins [⌊i·hd/C⌋, ⌈(i+1)·hd/C⌉)
	for i := range C {
		a, b := i*hd/C, ((i+1)*hd+C-1)/C
		for j := a; j < b; j++ {
			pool[j*C+i] = 1 / float32(b-a)
		}
	}
	if e.pool, err = l.up(pool, hd, C); err != nil {
		return nil, err
	}
	if e.mean, err = l.conv("mean_proj.", 1, 0, 1); err != nil {
		return nil, err
	}
	return e, nil
}

// HopLength is the samples per latent (the product of the encoder rates).
func (e *MiniMaxH3AudioEncoder) HopLength() int { return e.hop }

func (r *h3EncRes) forward(x *tensor.Tensor) (*tensor.Tensor, error) {
	y, err := r.s1.forward(x)
	if err != nil {
		return nil, err
	}
	if y, err = r.c1.forward(y); err != nil {
		return nil, err
	}
	if y, err = r.s2.forward(y); err != nil {
		return nil, err
	}
	if y, err = r.c2.forward(y); err != nil {
		return nil, err
	}
	if y.Dim(2) != x.Dim(2) { // centre-crop the shortcut
		p := (x.Dim(2) - y.Dim(2)) / 2
		if x, err = x.Narrow(2, p, y.Dim(2)); err != nil {
			return nil, err
		}
	}
	return ops.Add(x, y)
}

// attention is the pre_block's causal attention on (L, D) rows: heads of
// width D / heads, their outputs averaged, the width pooled to the latent
// channels, then the output projection.
func (e *MiniMaxH3AudioEncoder) attention(x *tensor.Tensor) (*tensor.Tensor, error) {
	L, D := x.Dim(0), x.Dim(1)
	hd := D / e.heads
	qkv, err := e.qkv.forward(x)
	if err != nil {
		return nil, err
	}
	mask := make([]float32, L*L)
	for i := range L {
		for j := i + 1; j < L; j++ {
			mask[i*L+j] = -1e30
		}
	}
	m, err := tensor.New(mask, []int{L, L}, e.dev)
	if err != nil {
		return nil, err
	}
	part := func(i, h int) (*tensor.Tensor, error) {
		t, err := qkv.Narrow(1, i*D+h*hd, hd)
		if err != nil {
			return nil, err
		}
		return t.Contiguous()
	}
	var sum *tensor.Tensor
	for h := range e.heads {
		q, err := part(0, h)
		if err != nil {
			return nil, err
		}
		k, err := part(1, h)
		if err != nil {
			return nil, err
		}
		v, err := part(2, h)
		if err != nil {
			return nil, err
		}
		kt, err := permuteContig(k, 1, 0)
		if err != nil {
			return nil, err
		}
		s, err := ops.MatMul(q, kt)
		if err != nil {
			return nil, err
		}
		if s, err = ops.Affine(s, 1/math.Sqrt(float64(hd)), 0); err != nil {
			return nil, err
		}
		if s, err = ops.Add(s, m); err != nil {
			return nil, err
		}
		if s, err = ops.Softmax(s, 1); err != nil {
			return nil, err
		}
		o, err := ops.MatMul(s, v)
		if err != nil {
			return nil, err
		}
		if sum == nil {
			sum = o
		} else if sum, err = ops.Add(sum, o); err != nil {
			return nil, err
		}
	}
	if sum, err = ops.Affine(sum, 1/float64(e.heads), 0); err != nil {
		return nil, err
	}
	p, err := ops.MatMul(sum, e.pool)
	if err != nil {
		return nil, err
	}
	return e.attnOut.forward(p)
}

// preBlock is MiniMaxH3AudioAttnProjection on (L, latent_dim) rows.
func (e *MiniMaxH3AudioEncoder) preBlock(x *tensor.Tensor) (*tensor.Tensor, error) {
	n3, err := e.norm3.forward(x)
	if err != nil {
		return nil, err
	}
	a, err := e.proj.forward(n3)
	if err != nil {
		return nil, err
	}
	n1, err := e.norm1.forward(x)
	if err != nil {
		return nil, err
	}
	b, err := e.attention(n1)
	if err != nil {
		return nil, err
	}
	h, err := ops.Add(a, b)
	if err != nil {
		return nil, err
	}
	n2, err := e.norm2.forward(h)
	if err != nil {
		return nil, err
	}
	m, err := e.mlpNorm.forward(n2)
	if err != nil {
		return nil, err
	}
	g, err := e.w0.forward(m)
	if err != nil {
		return nil, err
	}
	if g, err = ops.Gelu(g); err != nil {
		return nil, err
	}
	u, err := e.w1.forward(m)
	if err != nil {
		return nil, err
	}
	if g, err = ops.Mul(g, u); err != nil {
		return nil, err
	}
	if g, err = e.w2.forward(g); err != nil {
		return nil, err
	}
	return ops.Add(h, g)
}

// EncodeMean is encode(...).latent_dist.mode() for waveforms (B, 1, N)
// (MiniMax-H3 passes a reference's two stereo channels as B = 2): right
// padded to a multiple of the hop, → (B, latent_channels, ⌈N / hop⌉).
func (e *MiniMaxH3AudioEncoder) EncodeMean(wav *tensor.Tensor) (*tensor.Tensor, error) {
	if wav.Rank() != 3 || wav.Dim(1) != 1 {
		return nil, fmt.Errorf("minimax-h3 audio encoder: waveform %v, want (B, 1, N)", wav.Shape())
	}
	B, N := wav.Dim(0), wav.Dim(2)
	n := (N + e.hop - 1) / e.hop
	w, err := kHost(wav)
	if err != nil {
		return nil, err
	}
	var outs []*tensor.Tensor
	for b := range B {
		pad := make([]float32, n*e.hop)
		copy(pad, w[b*N:(b+1)*N])
		x, err := tensor.New(pad, []int{1, 1, n * e.hop}, e.dev)
		if err != nil {
			return nil, err
		}
		if x, err = e.in.forward(x); err != nil {
			return nil, err
		}
		for _, blk := range e.blocks {
			for _, r := range blk.res {
				if x, err = r.forward(x); err != nil {
					return nil, err
				}
			}
			if x, err = blk.snake.forward(x); err != nil {
				return nil, err
			}
			if x, err = blk.down.forward(x); err != nil {
				return nil, err
			}
		}
		if x, err = e.snake.forward(x); err != nil {
			return nil, err
		}
		if x, err = e.out.forward(x); err != nil {
			return nil, err
		}
		// (1, D, n) → rows (n, D) through the pre_block → (1, C, n).
		rows, err := permuteContig(x, 0, 2, 1)
		if err != nil {
			return nil, err
		}
		if rows, err = rows.Reshape(x.Dim(2), x.Dim(1)); err != nil {
			return nil, err
		}
		if rows, err = e.preBlock(rows); err != nil {
			return nil, err
		}
		c, err := permuteContig(rows, 1, 0)
		if err != nil {
			return nil, err
		}
		if c, err = c.Reshape(1, c.Dim(0), c.Dim(1)); err != nil {
			return nil, err
		}
		if c, err = e.mean.forward(c); err != nil {
			return nil, err
		}
		outs = append(outs, c)
	}
	if len(outs) == 1 {
		return outs[0], nil
	}
	return ops.Concat(outs, 0)
}
