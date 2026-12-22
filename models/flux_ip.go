package models

import (
	"fmt"

	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// fluxIP is a FLUX.1 IP-Adapter attached to the transformer
// (FluxTransformer.SetIPAdapter): to_k_ip / to_v_ip per double block and
// the scale.
type fluxIP struct {
	kv    [][2]*nn.Linear
	scale float32
}

// SetIPAdapter attaches a FLUX.1 IP-Adapter (XLabs-AI/flux-ip-adapter
// layout, LoadIPAdapter) at scale; nil detaches it. While one is attached,
// FluxInputs.IPTokens (the adapter's EncodeTokens) feed every double block an
// extra attention of its image queries over them, as diffusers'
// FluxIPAdapterAttnProcessor.
func (m *FluxTransformer) SetIPAdapter(a *IPAdapter, scale float32) error {
	if a == nil {
		m.ip = nil
		return nil
	}
	if a.kvBias == nil {
		return fmt.Errorf("ip-adapter: a UNet adapter (unbiased to_k_ip / to_v_ip), not one for FLUX.1")
	}
	if len(a.kv) != m.Cfg.NumLayers {
		return fmt.Errorf("ip-adapter: weights for %d double blocks, the transformer has %d", len(a.kv), m.Cfg.NumLayers)
	}
	if a.CtxDim != m.Cfg.JointDim || a.kv[0][0].Dim(1) != a.CtxDim || a.kv[0][0].Dim(0) != m.Cfg.inner() {
		return fmt.Errorf("ip-adapter: to_k_ip %v / tokens of %d do not fit the transformer (text %d, inner %d)",
			a.kv[0][0].Shape(), a.CtxDim, m.Cfg.JointDim, m.Cfg.inner())
	}
	wdt := dtype.F32
	if m.ContextEmbed.W.DType() != dtype.F32 {
		wdt = dtype.BF16 // XLabs' files are BF16: exact
	}
	ls, err := a.linears(wdt, m.ContextEmbed.W.Device())
	if err != nil {
		return err
	}
	m.ip = &fluxIP{kv: ls, scale: scale}
	return nil
}

// ipAttention is block i's image-prompt term: scale · attention(q, to_k_ip
// (tokens), to_v_ip(tokens)) with q the image stream's normed queries
// before RoPE (B, S, H, Dh); (B, S, H·Dh), added to the image stream after
// its feed-forward, ungated.
func (m *FluxTransformer) ipAttention(i int, q, tokens *tensor.Tensor) (*tensor.Tensor, error) {
	H, Dh := m.Cfg.NumHeads, m.Cfg.HeadDim
	B, n := tokens.Dim(0), tokens.Dim(1)
	if q.Dim(0) != B {
		return nil, fmt.Errorf("ip-adapter: %d token rows for batch %d", B, q.Dim(0))
	}
	k, err := m.ip.kv[i][0].Forward(tokens)
	if err != nil {
		return nil, err
	}
	v, err := m.ip.kv[i][1].Forward(tokens)
	if err != nil {
		return nil, err
	}
	// 16-bit adapter weights on a device without W16A32 matmuls give
	// 16-bit k / v: back to the queries' dtype.
	if k, err = ipCast(k, q.DType()); err != nil {
		return nil, err
	}
	if v, err = ipCast(v, q.DType()); err != nil {
		return nil, err
	}
	if k, err = k.Reshape(B, n, H, Dh); err != nil {
		return nil, err
	}
	if v, err = v.Reshape(B, n, H, Dh); err != nil {
		return nil, err
	}
	o, err := sdpa(q, k, v)
	if err != nil {
		return nil, err
	}
	return ops.Affine(o, float64(m.ip.scale), 0)
}

// HasIPAdapter reports whether an IP-Adapter is attached.
func (m *FluxTransformer) HasIPAdapter() bool { return m.ip != nil }

// ipCast is t at dt (t itself when it already is).
func ipCast(t *tensor.Tensor, dt dtype.DType) (*tensor.Tensor, error) {
	if t.DType() == dt {
		return t, nil
	}
	return ops.Cast(t, dt)
}
