package models

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// MiniMaxH3AudioConfig is diffusers' AutoencoderKLMiniMaxH3Audio config.
type MiniMaxH3AudioConfig struct {
	EncoderDim        int       `json:"encoder_dim"`
	EncoderRates      []int     `json:"encoder_rates"`
	NumAttentionHeads int       `json:"num_attention_heads"`
	LatentDim         int       `json:"latent_dim"`
	LatentChannels    int       `json:"latent_channels"`
	DecoderDim        int       `json:"decoder_dim"`
	DecoderRates      []int     `json:"decoder_rates"`
	DecoderKernels    []int     `json:"decoder_kernel_sizes"`
	ResKernels        []int     `json:"resblock_kernel_sizes"`
	ResDilations      [][]int   `json:"resblock_dilation_sizes"`
	SamplingRate      int       `json:"sampling_rate"`
	LatentsMean       []float32 `json:"latents_mean"`
	LatentsStd        []float32 `json:"latents_std"`
}

// h3AAAct is BigVGAN's alias-free activation: 2x Kaiser-sinc upsampling,
// SnakeBeta, 2x Kaiser-sinc downsampling (replicate padding).
type h3AAAct struct {
	a, inv *tensor.Tensor // (1, C, 1): exp(alpha), 1 / (exp(beta) + 1e-9)
}

type h3AMP struct {
	convs1, convs2 []*kConv
	acts           []*h3AAAct // act1, act2 per pair
}

// MiniMaxH3AudioVAE is the decoder half of MiniMax-H3's audio autoencoder
// (diffusers' AutoencoderKLMiniMaxH3Audio): a 1x1 projection of the
// 32-channel latents to the BigVGAN decoder (weight-normed convolutions,
// transposed-convolution upsampling by 800, AMP residual blocks with
// alias-free SnakeBeta activations) giving a mono 32 kHz waveform per
// latent channel stack (40 latents a second). MiniMax-H3 decodes the two
// stereo channels separately. The encoder (audio references) is
// MiniMaxH3AudioEncoder.
type MiniMaxH3AudioVAE struct {
	Cfg     MiniMaxH3AudioConfig
	inProj  *kConv
	pre     *kConv
	ups     []*kConvT
	res     []*h3AMP
	post    *h3AAAct
	postCnv *kConv
	up, dn  []float32 // the 12-tap Kaiser-sinc filters (upsample, downsample)
}

// LoadMiniMaxH3AudioVAE loads the decoder of a diffusers
// AutoencoderKLMiniMaxH3Audio folder on dev (F32).
func LoadMiniMaxH3AudioVAE(dir string, dev device.Device) (*MiniMaxH3AudioVAE, error) {
	cfg, err := ReadMiniMaxH3AudioConfig(dir)
	if err != nil {
		return nil, err
	}
	hf, err := loadCheckpointTensors(dir)
	if err != nil {
		return nil, err
	}
	return loadBigVGANDecoder(cfg, hf, "decoder.", "dec_in_proj.", dev)
}

// ReadMiniMaxH3AudioConfig reads an audio_vae folder's config.json over
// the released defaults.
func ReadMiniMaxH3AudioConfig(dir string) (MiniMaxH3AudioConfig, error) {
	cfg := MiniMaxH3AudioConfig{EncoderDim: 64, EncoderRates: []int{2, 4, 4, 5, 5}, NumAttentionHeads: 8, LatentDim: 2048, LatentChannels: 32, DecoderDim: 1024, DecoderRates: []int{5, 5, 2, 2, 2, 2, 2},
		DecoderKernels: []int{9, 9, 4, 4, 4, 4, 4}, ResKernels: []int{3, 7, 11}, ResDilations: [][]int{{1, 3, 5}, {1, 3, 5}, {1, 3, 5}},
		SamplingRate: 32000}
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return cfg, err
	}
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return cfg, fmt.Errorf("minimax-h3 audio vae config: %w", err)
	}
	return cfg, nil
}

// loadBigVGANDecoder loads a BigVGAN-v2 generator whose tensors are named
// prefix+conv_pre..., with an optional 1x1 input projection (inProj+, ""
// for none). Shared by MiniMax-H3's audio VAE and MMAudio's vocoder.
func loadBigVGANDecoder(cfg MiniMaxH3AudioConfig, hf map[string]*tensor.Tensor, prefix, inProj string, dev device.Device) (*MiniMaxH3AudioVAE, error) {
	var err error
	kl := &kokoroLoader{dev: dev}
	host := func(name string) ([]float32, []int, error) {
		t, ok := hf[name]
		if !ok {
			return nil, nil, fmt.Errorf("minimax-h3 audio vae: missing %s", name)
		}
		if t.DType() != dtype.F32 {
			if t, err = ops.Cast(t, dtype.F32); err != nil {
				return nil, nil, err
			}
		}
		v, err := kHost(t)
		return v, t.Shape().Dims(), err
	}
	// weight folds a weight_norm (g · v / ‖v‖ over every axis but the first).
	weight := func(p string) ([]float32, []int, error) {
		if _, ok := hf[p+"weight_v"]; !ok {
			return host(p + "weight")
		}
		v, d, err := host(p + "weight_v")
		if err != nil {
			return nil, nil, err
		}
		g, _, err := host(p + "weight_g")
		if err != nil {
			return nil, nil, err
		}
		per := len(v) / d[0]
		w := make([]float32, len(v))
		for o := range d[0] {
			var ss float64
			for _, x := range v[o*per : (o+1)*per] {
				ss += float64(x) * float64(x)
			}
			s := float64(g[o]) / math.Sqrt(ss)
			for i := o * per; i < (o+1)*per; i++ {
				w[i] = float32(float64(v[i]) * s)
			}
		}
		return w, d, nil
	}
	bias := func(p string) ([]float32, error) {
		if _, ok := hf[p+"bias"]; !ok {
			return nil, nil
		}
		b, _, err := host(p + "bias")
		return b, err
	}
	conv := func(p string, pad, dil int) (*kConv, error) {
		w, d, err := weight(p)
		if err != nil {
			return nil, err
		}
		b, err := bias(p)
		if err != nil {
			return nil, err
		}
		return kl.newConv(w, b, d[0], d[1], d[2], 1, pad, dil)
	}
	// convT re-lays a ConvTranspose1d (Cin, Cout, k) into its polyphase
	// convolution (s·Cout, Cin, 1, T) (as kokoroLoader.convT).
	convT := func(p string, s, pad int) (*kConvT, error) {
		w, d, err := weight(p)
		if err != nil {
			return nil, err
		}
		cin, cout, k := d[0], d[1], d[2]
		T := (k + s - 1) / s
		w2 := make([]float32, s*cout*cin*T)
		for r := range s {
			for co := range cout {
				for ci := range cin {
					for u := range T {
						if j := r + s*(T-1-u); j < k {
							w2[((r*cout+co)*cin+ci)*T+u] = w[(ci*cout+co)*k+j]
						}
					}
				}
			}
		}
		b := make([]float32, s*cout)
		if bv, err := bias(p); err != nil {
			return nil, err
		} else if bv != nil {
			for r := range s {
				copy(b[r*cout:], bv)
			}
		}
		c := &kConvT{cout: cout, s: s, T: T, k: k, pad: pad}
		if c.conv, err = kl.newConv(w2, b, s*cout, cin, T, 1, 0, 1); err != nil {
			return nil, err
		}
		return c, nil
	}
	act := func(p string) (*h3AAAct, error) {
		al, d, err := host(p + "act.alpha")
		if err != nil {
			return nil, err
		}
		be, _, err := host(p + "act.beta")
		if err != nil {
			return nil, err
		}
		C := d[0]
		a, inv := make([]float32, C), make([]float32, C)
		for i := range C {
			a[i] = float32(math.Exp(float64(al[i])))
			inv[i] = 1 / (float32(math.Exp(float64(be[i]))) + 1e-9)
		}
		out := &h3AAAct{}
		if out.a, err = tensor.New(a, []int{1, C, 1}, dev); err != nil {
			return nil, err
		}
		out.inv, err = tensor.New(inv, []int{1, C, 1}, dev)
		return out, err
	}
	m := &MiniMaxH3AudioVAE{Cfg: cfg}
	if inProj != "" {
		if m.inProj, err = conv(inProj, 0, 1); err != nil {
			return nil, err
		}
	}
	if m.pre, err = conv(prefix+"conv_pre.", 3, 1); err != nil {
		return nil, err
	}
	nk := len(cfg.ResKernels)
	for i, r := range cfg.DecoderRates {
		k := cfg.DecoderKernels[i]
		u, err := convT(fmt.Sprintf("%sups.%d.0.", prefix, i), r, (k-r)/2)
		if err != nil {
			return nil, err
		}
		m.ups = append(m.ups, u)
		for j, rk := range cfg.ResKernels {
			p := fmt.Sprintf("%sresblocks.%d.", prefix, i*nk+j)
			b := &h3AMP{}
			for n, d := range cfg.ResDilations[j] {
				c1, err := conv(fmt.Sprintf("%sconvs1.%d.", p, n), (rk*d-d)/2, d)
				if err != nil {
					return nil, err
				}
				c2, err := conv(fmt.Sprintf("%sconvs2.%d.", p, n), (rk-1)/2, 1)
				if err != nil {
					return nil, err
				}
				b.convs1, b.convs2 = append(b.convs1, c1), append(b.convs2, c2)
				for _, a := range []int{2 * n, 2*n + 1} {
					ac, err := act(fmt.Sprintf("%sactivations.%d.", p, a))
					if err != nil {
						return nil, err
					}
					b.acts = append(b.acts, ac)
				}
			}
			m.res = append(m.res, b)
		}
	}
	if m.post, err = act(prefix + "activation_post."); err != nil {
		return nil, err
	}
	if m.postCnv, err = conv(prefix+"conv_post.", 3, 1); err != nil {
		return nil, err
	}
	if m.up, _, err = host(prefix + "activation_post.upsample.filter"); err != nil {
		return nil, err
	}
	if m.dn, _, err = host(prefix + "activation_post.downsample.lowpass.filter"); err != nil {
		return nil, err
	}
	if len(m.up) != 12 || len(m.dn) != 12 {
		return nil, fmt.Errorf("minimax-h3 audio vae: %d / %d filter taps (12)", len(m.up), len(m.dn))
	}
	return m, nil
}

// h3ReplicatePad pads x (1, C, L) with l copies of its first and r of its
// last column.
func h3ReplicatePad(x *tensor.Tensor, l, r int) (*tensor.Tensor, error) {
	L := x.Dim(2)
	parts := []*tensor.Tensor{}
	if l > 0 {
		f, err := x.Narrow(2, 0, 1)
		if err != nil {
			return nil, err
		}
		for range l {
			parts = append(parts, f)
		}
	}
	parts = append(parts, x)
	if r > 0 {
		b, err := x.Narrow(2, L-1, 1)
		if err != nil {
			return nil, err
		}
		for range r {
			parts = append(parts, b)
		}
	}
	return ops.Concat(parts, 2)
}

// taps sums w[i] · x.Narrow(2, off[i], n) over the taps.
func h3Taps(x *tensor.Tensor, w []float32, off []int, n int) (*tensor.Tensor, error) {
	var acc *tensor.Tensor
	for i, c := range w {
		s, err := x.Narrow(2, off[i], n)
		if err != nil {
			return nil, err
		}
		if s, err = ops.Affine(s, float64(c), 0); err != nil {
			return nil, err
		}
		if acc == nil {
			acc = s
		} else if acc, err = ops.Add(acc, s); err != nil {
			return nil, err
		}
	}
	return acc, nil
}

// forward is Activation1d: UpSample1d(2, 12), SnakeBeta, DownSample1d(2, 12).
func (a *h3AAAct) forward(m *MiniMaxH3AudioVAE, x *tensor.Tensor) (*tensor.Tensor, error) {
	C, L := x.Dim(1), x.Dim(2)
	// Up: replicate-pad 5, transposed depthwise conv (stride 2) ×2, crop 15 a side.
	// Phase r of the output is Σ_u 2·f[2u+r] · x[q−u] (zero outside).
	xp, err := h3ReplicatePad(x, 5, 5)
	if err != nil {
		return nil, err
	}
	if xp, err = ops.Pad(xp, 2, 5, 5); err != nil {
		return nil, err
	}
	Q := L + 15 // (L + 10) + 5
	var ph [2]*tensor.Tensor
	for r := range 2 {
		w, off := make([]float32, 6), make([]int, 6)
		for u := range 6 {
			w[u], off[u] = 2*m.up[2*u+r], 5-u
		}
		if ph[r], err = h3Taps(xp, w, off, Q); err != nil {
			return nil, err
		}
		if ph[r], err = ph[r].Reshape(1, C, Q, 1); err != nil {
			return nil, err
		}
	}
	y, err := ops.Concat(ph[:], 3)
	if err != nil {
		return nil, err
	}
	if y, err = y.Reshape(1, C, 2*Q); err != nil {
		return nil, err
	}
	if y, err = y.Narrow(2, 15, 2*L); err != nil {
		return nil, err
	}
	if y, err = y.Contiguous(); err != nil {
		return nil, err
	}
	if y, err = snake(y, a.a, a.inv); err != nil {
		return nil, err
	}
	// Down: replicate-pad (5, 6), depthwise conv (stride 2): out[o] = Σ_k f[k]·y[2o+k],
	// over the even / odd phases of the padded signal.
	if y, err = h3ReplicatePad(y, 5, 6); err != nil { // 2L + 11
		return nil, err
	}
	if y, err = ops.Pad(y, 2, 0, 1); err != nil { // 2L + 12
		return nil, err
	}
	if y, err = y.Reshape(1, C, L+6, 2); err != nil {
		return nil, err
	}
	var out *tensor.Tensor
	for r := range 2 {
		p, err := y.Narrow(3, r, 1)
		if err != nil {
			return nil, err
		}
		if p, err = p.Contiguous(); err != nil {
			return nil, err
		}
		if p, err = p.Reshape(1, C, L+6); err != nil {
			return nil, err
		}
		w, off := make([]float32, 6), make([]int, 6)
		for j := range 6 {
			w[j], off[j] = m.dn[2*j+r], j
		}
		s, err := h3Taps(p, w, off, L)
		if err != nil {
			return nil, err
		}
		if out == nil {
			out = s
		} else if out, err = ops.Add(out, s); err != nil {
			return nil, err
		}
	}
	return out, nil
}

func (b *h3AMP) forward(m *MiniMaxH3AudioVAE, x *tensor.Tensor) (*tensor.Tensor, error) {
	for i := range b.convs1 {
		r, err := b.acts[2*i].forward(m, x)
		if err != nil {
			return nil, err
		}
		if r, err = b.convs1[i].forward(r); err != nil {
			return nil, err
		}
		if r, err = b.acts[2*i+1].forward(m, r); err != nil {
			return nil, err
		}
		if r, err = b.convs2[i].forward(r); err != nil {
			return nil, err
		}
		if x, err = ops.Add(x, r); err != nil {
			return nil, err
		}
	}
	return x, nil
}

// Decode turns denormalised latents (B, latent channels, n) — one batch
// item per stereo channel — into waveforms (B, 1, 800·n) in [−1, 1].
func (m *MiniMaxH3AudioVAE) Decode(z *tensor.Tensor) (*tensor.Tensor, error) {
	if z.Rank() != 3 || z.Dim(1) != m.Cfg.LatentChannels {
		return nil, fmt.Errorf("minimax-h3 audio vae: latents %v, want (B, %d, n)", z.Shape(), m.Cfg.LatentChannels)
	}
	outs := make([]*tensor.Tensor, z.Dim(0))
	nk := len(m.Cfg.ResKernels)
	for bi := range outs {
		x, err := z.Narrow(0, bi, 1)
		if err != nil {
			return nil, err
		}
		if x, err = x.Contiguous(); err != nil {
			return nil, err
		}
		if m.inProj != nil {
			if x, err = m.inProj.forward(x); err != nil {
				return nil, err
			}
		}
		if x, err = m.pre.forward(x); err != nil {
			return nil, err
		}
		for i, u := range m.ups {
			if x, err = u.forward(x); err != nil {
				return nil, err
			}
			var sum *tensor.Tensor
			for j := range nk {
				r, err := m.res[i*nk+j].forward(m, x)
				if err != nil {
					return nil, err
				}
				if sum == nil {
					sum = r
				} else if sum, err = ops.Add(sum, r); err != nil {
					return nil, err
				}
			}
			if x, err = ops.Affine(sum, 1/float64(nk), 0); err != nil {
				return nil, err
			}
		}
		if x, err = m.post.forward(m, x); err != nil {
			return nil, err
		}
		if x, err = m.postCnv.forward(x); err != nil {
			return nil, err
		}
		if outs[bi], err = ops.Clamp(x, -1, 1); err != nil {
			return nil, err
		}
	}
	if len(outs) == 1 {
		return outs[0], nil
	}
	return ops.Concat(outs, 0)
}
