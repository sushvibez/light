package models

import (
	"fmt"
	"math"
	"path/filepath"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// CaramelVocoder is Caramel-2's causal convolution vocoder: 64-dim latent
// frames to 48 kHz samples. It runs channels-last, (T, C), as the release's
// MLX code does: 1x1 convolutions are matmuls, the depthwise dilated ones
// shifted multiply-adds, each ×s upsampling (kernel 2s) one matmul and an
// overlap-add. F32.
type CaramelVocoder struct {
	in0, in1 caramelConv
	blocks   []caramelUpBlock
	outA     caramelSnake
	out      caramelConv
	dev      device.Device
}

type caramelSnake struct{ a, inv *tensor.Tensor } // (1, C)

// caramelConv is a causal conv: K taps of dilation dil, depthwise (w (K, C))
// or full (w (K·Cin, Cout) for the im2col matmul), with a (1, Cout) bias.
type caramelConv struct {
	w, b      *tensor.Tensor
	k, dil    int
	depthwise bool
}

type caramelUpBlock struct {
	srScale, srBias *tensor.Tensor // (1, C)
	upA             caramelSnake
	upW             *tensor.Tensor // (Cin, 2s·Cout)
	upB             *tensor.Tensor // (1, Cout)
	stride, out     int
	res             [3]struct {
		a0, a2 caramelSnake
		w1, w3 caramelConv
	}
}

// LoadCaramelVocoder reads vocoder.safetensors with the config's rates.
func LoadCaramelVocoder(dir string, rates []int, dev device.Device) (*CaramelVocoder, error) {
	sd, _, err := safetensors.LoadFiles([]string{filepath.Join(dir, "vocoder.safetensors")}, device.CPU())
	if err != nil {
		return nil, err
	}
	return newCaramelVocoder(sd, rates, dev)
}

func newCaramelVocoder(sd map[string]*tensor.Tensor, rates []int, dev device.Device) (*CaramelVocoder, error) {
	get := func(name string) ([]float32, []int, error) {
		t, ok := sd[name]
		if !ok {
			return nil, nil, fmt.Errorf("caramel vocoder: no %s", name)
		}
		c, err := caramelF32(t, t.Shape().Dims(), device.CPU())
		if err != nil {
			return nil, nil, err
		}
		return tensor.MustSlice[float32](c), t.Shape().Dims(), nil
	}
	vec := func(name string) (*tensor.Tensor, error) {
		v, _, err := get(name)
		if err != nil {
			return nil, err
		}
		return tensor.New(v, []int{1, len(v)}, dev)
	}
	snake := func(name string) (caramelSnake, error) {
		v, _, err := get(name)
		if err != nil {
			return caramelSnake{}, err
		}
		inv := make([]float32, len(v))
		for i, a := range v {
			inv[i] = 1 / (a + 1e-9)
		}
		var s caramelSnake
		if s.a, err = tensor.New(v, []int{1, len(v)}, dev); err != nil {
			return s, err
		}
		s.inv, err = tensor.New(inv, []int{1, len(inv)}, dev)
		return s, err
	}
	// conv reads an MLX (out, K, in/groups) kernel.
	conv := func(w, b string, dil int) (caramelConv, error) {
		v, sh, err := get(w)
		if err != nil {
			return caramelConv{}, err
		}
		O, K, I := sh[0], sh[1], sh[2]
		c := caramelConv{k: K, dil: dil, depthwise: I == 1 && O > 1}
		var data []float32
		var shape []int
		if c.depthwise { // (K, C)
			data, shape = make([]float32, K*O), []int{K, O}
			for o := range O {
				for k := range K {
					data[k*O+o] = v[o*K+k]
				}
			}
		} else { // (K·I, O): row k·I + i
			data, shape = make([]float32, K*I*O), []int{K * I, O}
			for o := range O {
				for k := range K {
					for i := range I {
						data[(k*I+i)*O+o] = v[(o*K+k)*I+i]
					}
				}
			}
		}
		if c.w, err = tensor.New(data, shape, dev); err != nil {
			return c, err
		}
		c.b, err = vec(b)
		return c, err
	}
	m := &CaramelVocoder{dev: dev}
	var err error
	if m.in0, err = conv("in0.w", "in0.b", 1); err != nil {
		return nil, err
	}
	if m.in1, err = conv("in1.w", "in1.b", 1); err != nil {
		return nil, err
	}
	for bi, s := range rates {
		p := fmt.Sprintf("b%d.", bi)
		var b caramelUpBlock
		b.stride = s
		if b.srScale, err = vec(p + "sr_scale"); err != nil {
			return nil, err
		}
		if b.srBias, err = vec(p + "sr_bias"); err != nil {
			return nil, err
		}
		if b.upA, err = snake(p + "up_a"); err != nil {
			return nil, err
		}
		v, sh, err := get(p + "up_w") // (out, 2s, in)
		if err != nil {
			return nil, err
		}
		O, K, I := sh[0], sh[1], sh[2]
		if K != 2*s {
			return nil, fmt.Errorf("caramel vocoder %sup_w: kernel %d, want %d", p, K, 2*s)
		}
		w := make([]float32, I*K*O) // (I, K·O)
		for o := range O {
			for k := range K {
				for i := range I {
					w[i*K*O+k*O+o] = v[(o*K+k)*I+i]
				}
			}
		}
		if b.upW, err = tensor.New(w, []int{I, K * O}, dev); err != nil {
			return nil, err
		}
		b.out = O
		if b.upB, err = vec(p + "up_b"); err != nil {
			return nil, err
		}
		for ri, dil := range []int{1, 3, 9} {
			r := fmt.Sprintf("%sr%d.", p, ri)
			if b.res[ri].a0, err = snake(r + "a0"); err != nil {
				return nil, err
			}
			if b.res[ri].a2, err = snake(r + "a2"); err != nil {
				return nil, err
			}
			if b.res[ri].w1, err = conv(r+"w1", r+"b1", dil); err != nil {
				return nil, err
			}
			if b.res[ri].w3, err = conv(r+"w3", r+"b3", 1); err != nil {
				return nil, err
			}
		}
		m.blocks = append(m.blocks, b)
	}
	if m.outA, err = snake("out.a"); err != nil {
		return nil, err
	}
	if m.out, err = conv("out.w", "out.b", 1); err != nil {
		return nil, err
	}
	return m, nil
}

// apply runs the causal conv on x (T, C) after its left context hist
// ((K-1)·dil rows; nil is zeros, the start of the utterance). It returns
// the next chunk's context: the last (K-1)·dil rows of hist and x.
func (c caramelConv) apply(x, hist *tensor.Tensor) (*tensor.Tensor, *tensor.Tensor, error) {
	T := x.Dim(0)
	pad := (c.k - 1) * c.dil
	if pad > 0 {
		var err error
		if hist == nil {
			if hist, err = tensor.Zeros(dtype.F32, []int{pad, x.Dim(1)}, x.Device()); err != nil {
				return nil, nil, err
			}
		}
		if x, err = ops.Concat([]*tensor.Tensor{hist, x}, 0); err != nil {
			return nil, nil, err
		}
		if hist, err = x.Narrow(0, T, pad); err != nil {
			return nil, nil, err
		}
		if hist, err = hist.Contiguous(); err != nil {
			return nil, nil, err
		}
	}
	y, err := c.run(x, T)
	return y, hist, err
}

// run is the conv over x, already holding its (K-1)·dil rows of context,
// for T outputs.
func (c caramelConv) run(x *tensor.Tensor, T int) (*tensor.Tensor, error) {
	if c.depthwise {
		var acc *tensor.Tensor
		for k := range c.k {
			s, err := x.Narrow(0, k*c.dil, T)
			if err != nil {
				return nil, err
			}
			wk, err := c.w.Narrow(0, k, 1)
			if err != nil {
				return nil, err
			}
			t, err := ops.Mul(s, wk)
			if err != nil {
				return nil, err
			}
			if acc == nil {
				acc = t
			} else if acc, err = ops.Add(acc, t); err != nil {
				return nil, err
			}
		}
		return ops.Add(acc, c.b)
	}
	cols := x
	if c.k > 1 {
		parts := make([]*tensor.Tensor, c.k)
		for k := range c.k {
			s, err := x.Narrow(0, k*c.dil, T)
			if err != nil {
				return nil, err
			}
			parts[k] = s
		}
		var err error
		if cols, err = ops.Concat(parts, 1); err != nil {
			return nil, err
		}
	}
	y, err := ops.MatMul(cols, c.w)
	if err != nil {
		return nil, err
	}
	return ops.Add(y, c.b)
}

// Decode turns latent frames (T, F) into samples (T · prod(rates)).
func (m *CaramelVocoder) Decode(latent []float32, T int) ([]float32, error) {
	return m.Stream().Decode(latent, T)
}

// CaramelVocoderStream decodes an utterance in chunks, as the release's
// decode does with its state: every causal conv keeps the inputs its left
// padding covers and every upsampling the overlap of its last frame, so the
// chunks' samples joined are the whole utterance's.
type CaramelVocoderStream struct {
	m     *CaramelVocoder
	hist  map[int]*tensor.Tensor // conv index -> its context rows
	tails []*tensor.Tensor       // per block: the last frame's overlap (1, s·O)
}

// Stream starts a chunked decode.
func (m *CaramelVocoder) Stream() *CaramelVocoderStream {
	return &CaramelVocoderStream{m: m, hist: map[int]*tensor.Tensor{}, tails: make([]*tensor.Tensor, len(m.blocks))}
}

// conv runs conv number id on x with its history.
func (s *CaramelVocoderStream) conv(id int, c caramelConv, x *tensor.Tensor) (*tensor.Tensor, error) {
	y, h, err := c.apply(x, s.hist[id])
	if err != nil {
		return nil, err
	}
	if h != nil {
		s.hist[id] = h
	}
	return y, nil
}

// Decode turns the next T latent frames (T, F) into T · prod(rates)
// samples.
func (s *CaramelVocoderStream) Decode(latent []float32, T int) ([]float32, error) {
	m := s.m
	x, err := tensor.New(latent, []int{T, len(latent) / T}, m.dev)
	if err != nil {
		return nil, err
	}
	if x, err = s.conv(0, m.in0, x); err != nil {
		return nil, err
	}
	if x, err = s.conv(1, m.in1, x); err != nil {
		return nil, err
	}
	for bi, b := range m.blocks {
		if x, err = ops.Mul(x, b.srScale); err != nil {
			return nil, err
		}
		if x, err = ops.Add(x, b.srBias); err != nil {
			return nil, err
		}
		if x, err = snake(x, b.upA.a, b.upA.inv); err != nil {
			return nil, err
		}
		L, st, O := x.Dim(0), b.stride, b.out
		y, err := ops.MatMul(x, b.upW) // (L, 2s·O)
		if err != nil {
			return nil, err
		}
		if y, err = y.Reshape(L, 2, st*O); err != nil {
			return nil, err
		}
		head, err := y.Narrow(1, 0, 1)
		if err != nil {
			return nil, err
		}
		tail, err := y.Narrow(1, 1, 1)
		if err != nil {
			return nil, err
		}
		if head, err = head.Contiguous(); err != nil {
			return nil, err
		}
		if head, err = head.Reshape(L, st*O); err != nil {
			return nil, err
		}
		if tail, err = tail.Contiguous(); err != nil {
			return nil, err
		}
		if tail, err = tail.Reshape(L, st*O); err != nil {
			return nil, err
		}
		// Frame t gets head[t] and tail[t-1]; the first frame the previous
		// chunk's last tail (zeros at the start); this chunk's last tail
		// waits for the next chunk (and is trimmed at the end).
		prev := s.tails[bi]
		if prev == nil {
			if prev, err = tensor.Zeros(dtype.F32, []int{1, st * O}, x.Device()); err != nil {
				return nil, err
			}
		}
		if L > 1 {
			rest, err := tail.Narrow(0, 0, L-1)
			if err != nil {
				return nil, err
			}
			if prev, err = ops.Concat([]*tensor.Tensor{prev, rest}, 0); err != nil {
				return nil, err
			}
		}
		if head, err = ops.Add(head, prev); err != nil {
			return nil, err
		}
		if s.tails[bi], err = tail.Narrow(0, L-1, 1); err != nil {
			return nil, err
		}
		if s.tails[bi], err = s.tails[bi].Contiguous(); err != nil {
			return nil, err
		}
		if x, err = head.Reshape(L*st, O); err != nil {
			return nil, err
		}
		if x, err = ops.Add(x, b.upB); err != nil {
			return nil, err
		}
		for ri, r := range b.res {
			h, err := snake(x, r.a0.a, r.a0.inv)
			if err != nil {
				return nil, err
			}
			id := 2 + 2*(3*bi+ri)
			if h, err = s.conv(id, r.w1, h); err != nil {
				return nil, err
			}
			if h, err = snake(h, r.a2.a, r.a2.inv); err != nil {
				return nil, err
			}
			if h, err = s.conv(id+1, r.w3, h); err != nil {
				return nil, err
			}
			if x, err = ops.Add(x, h); err != nil {
				return nil, err
			}
		}
	}
	if x, err = snake(x, m.outA.a, m.outA.inv); err != nil {
		return nil, err
	}
	if x, err = s.conv(-1, m.out, x); err != nil {
		return nil, err
	}
	if x, err = ops.Tanh(x); err != nil {
		return nil, err
	}
	c, err := x.To(device.CPU())
	if err != nil {
		return nil, err
	}
	out := tensor.MustSlice[float32](c)
	for i, v := range out {
		if math.IsNaN(float64(v)) {
			return nil, fmt.Errorf("caramel vocoder: NaN at sample %d", i)
		}
	}
	return out, nil
}
