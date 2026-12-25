package models

import (
	"fmt"
	"math"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// The LiTo tokenizer's voxel decoder (point_decoder.SSLatentDecoder): FLiTo's
// latent tokens to TRELLIS's 16³ sparse-structure latent, which TRELLIS's
// own structure decoder turns into the 64³ occupancy grid the Gaussian
// decoder starts from. It is a perceiver (perceiver_encoder.PerceiverEncoder)
// whose learned 16³ queries, plus a Fourier encoding of their centres,
// cross-attend to the tokens, then attend to each other.

type flitoLN struct{ W, B *tensor.Tensor }

func (n flitoLN) forward(x *tensor.Tensor, eps float64) (*tensor.Tensor, error) {
	return ops.LayerNorm(x, n.W, n.B, eps)
}

func (l *flitoLoader) ln(name string) flitoLN {
	return flitoLN{l.raw(name + ".weight"), l.raw(name + ".bias")}
}

// flitoMLP is timm's Mlp (fc1, tanh GELU, fc2) or, Fused, the xformers
// SwiGLU with packed w12 (FC1) and output w3 (FC2): w3(silu(a) * b) for
// [a, b] = w12 x.
type flitoMLP struct {
	FC1, FC2 *nn.Linear
	Fused    bool
}

func (m flitoMLP) forward(x *tensor.Tensor) (*tensor.Tensor, error) {
	h, err := m.FC1.Forward(x)
	if err != nil {
		return nil, err
	}
	if !m.Fused {
		h, err = ops.Gelu(h)
	} else {
		F := h.Dim(h.Rank()-1) / 2
		var a, b *tensor.Tensor
		if a, err = narrowContig(h, h.Rank()-1, 0, F); err == nil {
			if b, err = narrowContig(h, h.Rank()-1, F, F); err == nil {
				if a, err = ops.SiLU(a); err == nil {
					h, err = ops.Mul(a, b)
				}
			}
		}
	}
	if err != nil {
		return nil, err
	}
	return m.FC2.Forward(h)
}

// flitoSA is layers.SelfAttentionLayer: a fused qkv projection, RMSNorm
// over all heads of q and k (eps 1e-8), attention, the output projection.
type flitoSA struct {
	QKV, Out     *nn.Linear
	NormQ, NormK *nn.RMSNorm
	Heads        int
}

func (l *flitoLoader) sa(name string, heads int, bias bool) flitoSA {
	return flitoSA{QKV: l.lin(name+".linear_qkv", bias), Out: l.lin(name+".linear_out", bias),
		NormQ: l.rms(name+".rmsnorm_q", 1e-8), NormK: l.rms(name+".rmsnorm_k", 1e-8), Heads: heads}
}

// qkv returns q, k, v (B, S, H, Dh) for x.
func (a flitoSA) qkv(x *tensor.Tensor) ([3]*tensor.Tensor, error) {
	var p [3]*tensor.Tensor
	y, err := a.QKV.Forward(x)
	if err != nil {
		return p, err
	}
	D := y.Dim(2) / 3
	for i := range p {
		if p[i], err = narrowContig(y, 2, i*D, D); err != nil {
			return p, err
		}
	}
	if p[0], err = a.NormQ.Forward(p[0]); err != nil {
		return p, err
	}
	if p[1], err = a.NormK.Forward(p[1]); err != nil {
		return p, err
	}
	for i := range p {
		if p[i], err = p[i].Reshape(x.Dim(0), x.Dim(1), a.Heads, D/a.Heads); err != nil {
			return p, err
		}
	}
	return p, nil
}

func (a flitoSA) forward(x *tensor.Tensor) (*tensor.Tensor, error) {
	p, err := a.qkv(x)
	if err != nil {
		return nil, err
	}
	o, err := attendRotated(p[0], p[1], p[2], a.QKV.Mixed16)
	if err != nil {
		return nil, err
	}
	return a.Out.Forward(o)
}

// flitoCA is layers.CrossAttentionLayer: LayerNorm (eps 1e-5) on both
// inputs, q and fused kv projections, q/k RMSNorm, attention, output.
type flitoCA struct {
	LnQ, LnKV    flitoLN
	Q, KV, Out   *nn.Linear
	NormQ, NormK *nn.RMSNorm
	Heads        int
}

func (l *flitoLoader) ca(name string, heads int, bias bool) flitoCA {
	return flitoCA{LnQ: l.ln(name + ".layernorm_q"), LnKV: l.ln(name + ".layernorm_kv"),
		Q: l.lin(name+".linear_q", bias), KV: l.lin(name+".linear_kv", bias), Out: l.lin(name+".linear_out", bias),
		NormQ: l.rms(name+".rmsnorm_q", 1e-8), NormK: l.rms(name+".rmsnorm_k", 1e-8), Heads: heads}
}

// kv projects and normalises the keys and values once (B, M, H, Dh).
func (a flitoCA) kv(tok *tensor.Tensor) (k, v *tensor.Tensor, err error) {
	t, err := a.LnKV.forward(tok, 1e-5)
	if err == nil {
		t, err = a.KV.Forward(t)
	}
	if err != nil {
		return nil, nil, err
	}
	D := t.Dim(2) / 2
	if k, err = narrowContig(t, 2, 0, D); err == nil {
		v, err = narrowContig(t, 2, D, D)
	}
	if err == nil {
		k, err = a.NormK.Forward(k)
	}
	if err == nil {
		k, err = k.Reshape(tok.Dim(0), tok.Dim(1), a.Heads, D/a.Heads)
	}
	if err == nil {
		v, err = v.Reshape(tok.Dim(0), tok.Dim(1), a.Heads, D/a.Heads)
	}
	return k, v, err
}

func (a flitoCA) forward(x, k, v *tensor.Tensor) (*tensor.Tensor, error) {
	q, err := a.LnQ.forward(x, 1e-5)
	if err == nil {
		q, err = a.Q.Forward(q)
	}
	if err == nil {
		q, err = a.NormQ.Forward(q)
	}
	if err == nil {
		q, err = q.Reshape(x.Dim(0), x.Dim(1), a.Heads, q.Dim(2)/a.Heads)
	}
	if err != nil {
		return nil, err
	}
	o, err := attendRotated(q, k, v, a.Q.Mixed16)
	if err != nil {
		return nil, err
	}
	return a.Out.Forward(o)
}

// flitoPerceiverBlock is PerceiverEncoderBlock: cross-attention and its MLP,
// then self-attention layers, each with an MLP, all pre-LayerNorm (eps
// 1e-6) and residual.
type flitoPerceiverBlock struct {
	CA       flitoCA
	CaLN     flitoLN
	CaMLP    flitoMLP
	LN1, LN2 []flitoLN
	SA       []flitoSA
	MLP      []flitoMLP
}

func (l *flitoLoader) mlp(name string, bias, swiglu bool) flitoMLP {
	if swiglu {
		return flitoMLP{FC1: l.lin(name+".w12", bias), FC2: l.lin(name+".w3", bias), Fused: true}
	}
	return flitoMLP{FC1: l.lin(name+".fc1", bias), FC2: l.lin(name+".fc2", bias)}
}

func (l *flitoLoader) perceiverBlock(name string, nSelf, crossHeads, selfHeads int, attnBias, mlpBias, swiglu bool) flitoPerceiverBlock {
	b := flitoPerceiverBlock{CA: l.ca(name+".ca_layer", crossHeads, attnBias), CaLN: l.ln(name + ".ca_ln"),
		CaMLP: l.mlp(name+".ca_mlp", mlpBias, swiglu)}
	for i := range nSelf {
		b.LN1 = append(b.LN1, l.ln(fmt.Sprintf("%s.ln1_layers.%d", name, i)))
		b.LN2 = append(b.LN2, l.ln(fmt.Sprintf("%s.ln2_layers.%d", name, i)))
		b.SA = append(b.SA, l.sa(fmt.Sprintf("%s.sa_layers.%d", name, i), selfHeads, attnBias))
		b.MLP = append(b.MLP, l.mlp(fmt.Sprintf("%s.mlp_layers.%d", name, i), mlpBias, swiglu))
	}
	return b
}

// residual returns x + f(ln(x)).
func residual(x *tensor.Tensor, ln flitoLN, f func(*tensor.Tensor) (*tensor.Tensor, error)) (*tensor.Tensor, error) {
	h, err := ln.forward(x, 1e-6)
	if err == nil {
		h, err = f(h)
	}
	if err != nil {
		return nil, err
	}
	return ops.Add(x, h)
}

// forward runs the block; selfAttn, if set, replaces the plain self-attention
// (the Gaussian decoder's voxel-local attention).
func (b *flitoPerceiverBlock) forward(x, tok *tensor.Tensor, selfAttn func(i int, a flitoSA, x *tensor.Tensor) (*tensor.Tensor, error)) (*tensor.Tensor, error) {
	k, v, err := b.CA.kv(tok)
	if err != nil {
		return nil, err
	}
	a, err := b.CA.forward(x, k, v)
	if err == nil {
		x, err = ops.Add(x, a)
	}
	if err == nil {
		x, err = residual(x, b.CaLN, b.CaMLP.forward)
	}
	for i := range b.SA {
		if err != nil {
			return nil, err
		}
		x, err = residual(x, b.LN1[i], func(h *tensor.Tensor) (*tensor.Tensor, error) {
			if selfAttn != nil {
				return selfAttn(i, b.SA[i], h)
			}
			return b.SA[i].forward(h)
		})
		if err == nil {
			x, err = residual(x, b.LN2[i], b.MLP[i].forward)
		}
	}
	return x, err
}

// FLiToVoxelDecoder is SSLatentDecoder (add_input_linear, the
// "learned_randn+poszyx" queries, no upsampling).
type FLiToVoxelDecoder struct {
	Res       int // the latent grid's side (16)
	InputLin  *nn.Linear
	Query     *tensor.Tensor // (Res³, D) the learned queries
	Freqs     []float32      // the Fourier bands
	QueryLin  *nn.Linear
	Blocks    []flitoPerceiverBlock
	FinalNorm flitoLN
	FinalLin  *nn.Linear
}

func loadFLiToVoxelDecoder(get func(string) (*tensor.Tensor, error), prefix string, nBlocks, nSelf, heads int, dev device.Device) (*FLiToVoxelDecoder, error) {
	l := &flitoLoader{get: func(n string) (*tensor.Tensor, error) { return get(prefix + n) }, dev: dev}
	m := &FLiToVoxelDecoder{InputLin: l.lin("input_linear", true), QueryLin: l.lin("net.init_query_linear", true),
		FinalNorm: l.ln("final_layer.norm_final"), FinalLin: l.lin("final_layer.linear", true)}
	q := l.raw("net.init_query")
	fb := l.raw("net.zyx_pos_encoder.freq_bands")
	for i := range nBlocks {
		m.Blocks = append(m.Blocks, l.perceiverBlock(fmt.Sprintf("net.encoder.blocks.%d", i), nSelf, heads, heads, true, true, false))
	}
	if l.err != nil {
		return nil, l.err
	}
	m.Res = q.Dim(0)
	var err error
	if m.Query, err = q.Reshape(q.Dim(0)*q.Dim(1)*q.Dim(2), q.Dim(3)); err != nil {
		return nil, err
	}
	if fb, err = fb.To(device.CPU()); err != nil {
		return nil, err
	}
	m.Freqs = append([]float32(nil), tensor.MustSlice[float32](fb)...)
	return m, nil
}

// queries returns the initial queries: the learned ones plus a linear map of
// the Fourier encoding [zyx, sin(zyx·f), cos(zyx·f)] of each cell's centre
// in [-1, 1].
func (m *FLiToVoxelDecoder) queries() (*tensor.Tensor, error) {
	R, nf := m.Res, len(m.Freqs)
	dim := 3 + 6*nf
	enc := make([]float32, R*R*R*dim)
	c := func(i int) float64 { return (float64(i)+0.5)*(2/float64(R)) - 1 }
	for q := range R {
		for h := range R {
			for w := range R {
				row := enc[((q*R+h)*R+w)*dim:][:dim]
				p := [3]float64{c(q), c(h), c(w)}
				for d := range 3 {
					row[d] = float32(p[d])
					for f, fr := range m.Freqs {
						a := float64(float32(p[d]) * fr)
						row[3+d*nf+f] = float32(math.Sin(a))
						row[3+3*nf+d*nf+f] = float32(math.Cos(a))
					}
				}
			}
		}
	}
	e, err := tensor.New(enc, []int{R * R * R, dim}, m.Query.Device())
	if err == nil {
		e, err = m.QueryLin.Forward(e)
	}
	if err != nil {
		return nil, err
	}
	return ops.Add(m.Query, e)
}

// Forward returns the sparse-structure latent (1, 8, R, R, R) (channels, z,
// y, x) for FLiTo's unnormalised latent tokens (1, N, 32).
func (m *FLiToVoxelDecoder) Forward(tokens *tensor.Tensor) (*tensor.Tensor, error) {
	tok, err := m.InputLin.Forward(tokens)
	if err != nil {
		return nil, err
	}
	x, err := m.queries()
	if err == nil {
		x, err = x.Reshape(1, x.Dim(0), x.Dim(1))
	}
	for i := range m.Blocks {
		if err != nil {
			return nil, err
		}
		x, err = m.Blocks[i].forward(x, tok, nil)
	}
	if err == nil {
		x, err = m.FinalNorm.forward(x, 1e-6)
	}
	if err == nil {
		x, err = m.FinalLin.Forward(x)
	}
	if err != nil {
		return nil, err
	}
	R := m.Res
	if x, err = x.Reshape(1, R, R, R, x.Dim(2)); err != nil {
		return nil, err
	}
	return permuteContig(x, 0, 4, 1, 2, 3)
}

// FLiToOccupied lists the cells of the occupancy logits (1, 1, G, G, G)
// (z, y, x) whose sigmoid is at least 0.5, as cell centres in [-1, 1] (x, y,
// z), in the release's order (x-major).
func FLiToOccupied(logits *tensor.Tensor) ([][3]float32, error) {
	t, err := logits.To(device.CPU())
	if err == nil && t.DType() != dtype.F32 {
		t, err = ops.Cast(t, dtype.F32)
	}
	if err == nil {
		t, err = t.Contiguous()
	}
	if err != nil {
		return nil, err
	}
	G := t.Dim(4)
	v := tensor.MustSlice[float32](t)
	cell := 2 / float32(G)
	var pts [][3]float32
	for x := range G {
		for y := range G {
			for z := range G {
				if v[(z*G+y)*G+x] >= 0 { // sigmoid >= 0.5
					pts = append(pts, [3]float32{(float32(x)+0.5)*cell - 1, (float32(y)+0.5)*cell - 1, (float32(z)+0.5)*cell - 1})
				}
			}
		}
	}
	return pts, nil
}
