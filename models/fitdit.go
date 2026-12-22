package models

import (
	"fmt"
	"os"
	"path/filepath"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/pth"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// FitDiT (BoyuanJiang/FitDiT, CC BY-NC-SA 4.0: non-commercial) is virtual
// try-on on SD3 Medium's MMDiT with the text stream taken out. Two
// SD3Transformer2DModel copies share the layout of FitDiT's
// src/transformer_sd3_garm.py and transformer_sd3_vton.py:
//
//   - transformer_garm runs once, at timestep 0, on the garment's latents
//     and keeps every block's attention keys and values (to_k, to_v of the
//     AdaLN-modulated tokens, no qk norm);
//   - transformer_vton denoises [noisy latents; masked-person latents;
//     mask] (33 channels) with each block's image tokens attending over
//     [own keys; the garment block's keys] (and values), the PoseGuider's
//     tokens added after the patch embedding.
//
// Neither has a context stream (encoder_hidden_states is None: the
// context_embedder, norm1_context and ff_context weights are unused); the
// pooled conditioning is the garment's CLIP image embeddings.
type FitDiTTransformer struct {
	*SD3Transformer
}

// LoadFitDiTTransformer loads a FitDiT transformer_garm or transformer_vton
// folder (config.json and diffusion_pytorch_model safetensors or .bin).
// Matmul weights follow nn's weight storage (WithWeightStorage16).
func LoadFitDiTTransformer(dir string, dev device.Device) (*FitDiTTransformer, error) {
	cfg, err := SD3ConfigAt(dir)
	if err != nil {
		return nil, err
	}
	if cfg.QKNorm != "" || len(cfg.DualLayers) > 0 {
		return nil, fmt.Errorf("fitdit: %s: qk_norm / dual attention layers are not part of FitDiT's transformer", dir)
	}
	hf, err := loadDiffusersTensors(dir)
	if err != nil {
		return nil, err
	}
	D, p := cfg.inner(), cfg.PatchSize
	var berr error
	lin := func(in, out int) *nn.Linear {
		if berr != nil {
			return nil
		}
		var l *nn.Linear
		l, berr = nn.NewLinearEmpty(in, out, true, dtype.F32, dev)
		return l
	}
	m := &SD3Transformer{Cfg: cfg,
		Patch: lin(cfg.InChannels*p*p, D), TimeL1: lin(256, D), TimeL2: lin(D, D),
		TextL1: lin(cfg.PooledDim, D), TextL2: lin(D, D),
		NormOut: lin(D, 2*D), ProjOut: lin(D, p*p*cfg.OutChannels)}
	for range cfg.NumLayers {
		m.Blocks = append(m.Blocks, &sd3Block{Norm1: lin(D, 6*D), Img: fluxAttn{Q: lin(D, D), K: lin(D, D), V: lin(D, D)},
			Out: lin(D, D), FF1: lin(D, 4*D), FF2: lin(4*D, D)})
	}
	if berr != nil {
		return nil, berr
	}
	if w, ok := hf["pos_embed.proj.weight"]; ok {
		if hf["pos_embed.proj.weight"], err = w.Reshape(D, cfg.InChannels*p*p); err != nil {
			return nil, err
		}
	}
	var lerr error
	ld := func(l *nn.Linear, name string) {
		if lerr == nil {
			lerr = loadFluxLinear(l, hf, name, dev, false)
		}
	}
	ld(m.Patch, "pos_embed.proj")
	ld(m.TimeL1, "time_text_embed.timestep_embedder.linear_1")
	ld(m.TimeL2, "time_text_embed.timestep_embedder.linear_2")
	ld(m.TextL1, "time_text_embed.text_embedder.linear_1")
	ld(m.TextL2, "time_text_embed.text_embedder.linear_2")
	ld(m.NormOut, "norm_out.linear")
	ld(m.ProjOut, "proj_out")
	for i, b := range m.Blocks {
		pf := fmt.Sprintf("transformer_blocks.%d.", i)
		ld(b.Norm1, pf+"norm1.linear")
		ld(b.Img.Q, pf+"attn.to_q")
		ld(b.Img.K, pf+"attn.to_k")
		ld(b.Img.V, pf+"attn.to_v")
		ld(b.Out, pf+"attn.to_out.0")
		ld(b.FF1, pf+"ff.net.0.proj")
		ld(b.FF2, pf+"ff.net.2")
	}
	if lerr != nil {
		return nil, fmt.Errorf("LoadFitDiTTransformer: %w", lerr)
	}
	pt, ok := hf["pos_embed.pos_embed"]
	if !ok {
		return nil, fmt.Errorf("LoadFitDiTTransformer: missing pos_embed.pos_embed")
	}
	if pt.NumElements() != cfg.PosEmbedMaxSize*cfg.PosEmbedMaxSize*D {
		return nil, fmt.Errorf("LoadFitDiTTransformer: pos_embed %v, want (1, %d, %d)", pt.Shape(), cfg.PosEmbedMaxSize*cfg.PosEmbedMaxSize, D)
	}
	if m.PosTable, err = pt.Reshape(cfg.PosEmbedMaxSize, cfg.PosEmbedMaxSize, D); err != nil {
		return nil, err
	}
	if m.ones, err = tensor.Ones(dtype.F32, []int{D}, dev); err != nil {
		return nil, err
	}
	if m.zeros, err = tensor.Zeros(dtype.F32, []int{D}, dev); err != nil {
		return nil, err
	}
	return &FitDiTTransformer{m}, nil
}

// loadDiffusersTensors reads a diffusers component folder: its safetensors
// (plain over variants), else diffusion_pytorch_model.bin.
func loadDiffusersTensors(dir string) (map[string]*tensor.Tensor, error) {
	if sts, _ := filepath.Glob(filepath.Join(dir, "*.safetensors")); len(sts) > 0 {
		t, _, err := safetensors.LoadFiles(dropVariantFiles(sts), device.CPU())
		return t, err
	}
	bin := filepath.Join(dir, "diffusion_pytorch_model.bin")
	if _, err := os.Stat(bin); err != nil {
		return nil, fmt.Errorf("%s: no safetensors and no diffusion_pytorch_model.bin", dir)
	}
	return pth.Load(bin, "", device.CPU())
}

// FitDiTKV is one block's garment keys and values, each (B, Ng, H, Dh).
type FitDiTKV struct{ K, V *tensor.Tensor }

// embed is the patch embedding plus the cropped position table, (B, N, D),
// and silu(temb) for the timesteps and pooled projections.
func (m *FitDiTTransformer) embed(x0, pooled *tensor.Tensor, ts []float32) (x, stemb *tensor.Tensor, hp, wp int, err error) {
	cfg := m.Cfg
	dev := x0.Device()
	B, C, h, w := x0.Dim(0), x0.Dim(1), x0.Dim(2), x0.Dim(3)
	p := cfg.PatchSize
	if C != cfg.InChannels || h%p != 0 || w%p != 0 {
		return nil, nil, 0, 0, fmt.Errorf("fitdit: latents %v, want (B, %d, h, w) with h, w multiples of %d", x0.Shape(), cfg.InChannels, p)
	}
	if len(ts) != B || pooled.Dim(0) != B {
		return nil, nil, 0, 0, fmt.Errorf("fitdit: %d timesteps and %d pooled rows for a batch of %d", len(ts), pooled.Dim(0), B)
	}
	hp, wp = h/p, w/p
	N := hp * wp
	if x, err = x0.Reshape(B, C, hp, p, wp, p); err != nil {
		return
	}
	if x, err = x.Permute(0, 2, 4, 1, 3, 5); err != nil {
		return
	}
	if x, err = x.Contiguous(); err != nil {
		return
	}
	if x, err = x.Reshape(B, N, C*p*p); err != nil {
		return
	}
	if x, err = m.Patch.Forward(x); err != nil {
		return
	}
	pos, err := m.pos(hp, wp, dev)
	if err != nil {
		return
	}
	if x, err = ops.Add(x, pos); err != nil {
		return
	}
	te, err := timestepEmbedding(ts, dev)
	if err != nil {
		return
	}
	temb, err := mlpSiLU(m.TimeL1, m.TimeL2, te)
	if err != nil {
		return
	}
	pe, err := mlpSiLU(m.TextL1, m.TextL2, pooled)
	if err != nil {
		return
	}
	if temb, err = ops.Add(temb, pe); err != nil {
		return
	}
	stemb, err = ops.SiLU(temb)
	return
}

// fitditHeads reshapes (B, S, D) to (B, S, H, Dh).
func (m *FitDiTTransformer) heads(t *tensor.Tensor) (*tensor.Tensor, error) {
	return t.Reshape(t.Dim(0), t.Dim(1), m.Cfg.NumHeads, m.Cfg.HeadDim)
}

// block runs one image-only JointTransformerBlock. With ref set the keys
// and values are [own; ref] (the try-on DiT); keep receives the block's
// own keys and values (the garment DiT). last skips what follows the
// projections (the garment DiT's last block only feeds keys and values).
func (m *FitDiTTransformer) block(b *sd3Block, x, stemb *tensor.Tensor, ref *FitDiTKV, keep *FitDiTKV, last bool) (*tensor.Tensor, error) {
	mi, err := modulation(b.Norm1, stemb, 6) // shift, scale, gate (attn); shift, scale, gate (mlp)
	if err != nil {
		return nil, err
	}
	nx, err := m.modulate(x, mi[0], mi[1])
	if err != nil {
		return nil, err
	}
	k, err := b.Img.K.Forward(nx)
	if err != nil {
		return nil, err
	}
	v, err := b.Img.V.Forward(nx)
	if err != nil {
		return nil, err
	}
	if k, err = m.heads(k); err != nil {
		return nil, err
	}
	if v, err = m.heads(v); err != nil {
		return nil, err
	}
	if keep != nil {
		keep.K, keep.V = k, v
		if last {
			return x, nil
		}
	}
	q, err := b.Img.Q.Forward(nx)
	if err != nil {
		return nil, err
	}
	if q, err = m.heads(q); err != nil {
		return nil, err
	}
	if ref != nil {
		if ref.K.Dim(0) != x.Dim(0) {
			return nil, fmt.Errorf("fitdit: garment keys for a batch of %d, latents %d", ref.K.Dim(0), x.Dim(0))
		}
		if k, err = ops.Concat([]*tensor.Tensor{k, ref.K}, 1); err != nil {
			return nil, err
		}
		if v, err = ops.Concat([]*tensor.Tensor{v, ref.V}, 1); err != nil {
			return nil, err
		}
	}
	o, err := sdpa(q, k, v)
	if err != nil {
		return nil, err
	}
	if o, err = b.Out.Forward(o); err != nil {
		return nil, err
	}
	if x, err = gateAdd(x, mi[2], o); err != nil {
		return nil, err
	}
	n, err := m.modulate(x, mi[3], mi[4])
	if err != nil {
		return nil, err
	}
	f, err := mlp(b.FF1, b.FF2, n)
	if err != nil {
		return nil, err
	}
	return gateAdd(x, mi[5], f)
}

// GarmentKV is transformer_garm's forward as FitDiT calls it: the garment
// latents (B, 16, h, w), the pooled image embeddings (B, P) and timesteps
// (FitDiT passes 0); returns every block's keys and values.
func (m *FitDiTTransformer) GarmentKV(latents, pooled *tensor.Tensor, ts []float32) ([]FitDiTKV, error) {
	x, stemb, _, _, err := m.embed(latents, pooled, ts)
	if err != nil {
		return nil, err
	}
	out := make([]FitDiTKV, len(m.Blocks))
	for i, b := range m.Blocks {
		if x, err = m.block(b, x, stemb, nil, &out[i], i == len(m.Blocks)-1); err != nil {
			return nil, fmt.Errorf("fitdit garment block %d: %w", i, err)
		}
	}
	return out, nil
}

// Forward is transformer_vton's: the flow velocity (B, out, h, w) for the
// 33-channel input, with pose (B, N, D) added to the patch tokens (nil:
// none) and ref the garment DiT's keys and values per block.
func (m *FitDiTTransformer) Forward(latents, pooled *tensor.Tensor, ts []float32, pose *tensor.Tensor, ref []FitDiTKV) (*tensor.Tensor, error) {
	if len(ref) != len(m.Blocks) {
		return nil, fmt.Errorf("fitdit: %d garment key sets for %d blocks", len(ref), len(m.Blocks))
	}
	x, stemb, hp, wp, err := m.embed(latents, pooled, ts)
	if err != nil {
		return nil, err
	}
	if pose != nil {
		if x, err = ops.Add(x, pose); err != nil {
			return nil, fmt.Errorf("fitdit: pose tokens %v on patches %v: %w", pose.Shape(), x.Shape(), err)
		}
	}
	for i, b := range m.Blocks {
		if x, err = m.block(b, x, stemb, &ref[i], nil, false); err != nil {
			return nil, fmt.Errorf("fitdit block %d: %w", i, err)
		}
	}
	mod, err := modulation(m.NormOut, stemb, 2) // scale, shift
	if err != nil {
		return nil, err
	}
	if x, err = m.modulate(x, mod[1], mod[0]); err != nil {
		return nil, err
	}
	if x, err = m.ProjOut.Forward(x); err != nil {
		return nil, err
	}
	B, p, oc := x.Dim(0), m.Cfg.PatchSize, m.Cfg.OutChannels
	if x, err = x.Reshape(B, hp, wp, p, p, oc); err != nil {
		return nil, err
	}
	if x, err = x.Permute(0, 5, 1, 3, 2, 4); err != nil {
		return nil, err
	}
	if x, err = x.Contiguous(); err != nil {
		return nil, err
	}
	return x.Reshape(B, oc, hp*p, wp*p)
}

// PoseGuider is FitDiT's src/pose_guider.py: a 3 x 3 conv in, then per
// level a 3 x 3 conv and a stride-2 3 x 3 conv (SiLU after each), the
// features cut into 2 x 2 patches ("b c (h ph) (w pw) -> b (h w) (c ph
// pw)") and a linear to the transformer width. FitDiT's has
// block_out_channels (32, 64, 256, 512) and width 1536: one token per
// 16 x 16 pixels, as the DiT's 2 x 2 patches of 8x latents.
type PoseGuider struct {
	ConvIn [2]*tensor.Tensor   // weight, bias
	Blocks [][2]*tensor.Tensor // blocks.<i>: odd ones stride 2
	Out    *nn.Linear
}

// LoadPoseGuider reads a pose_guider folder (diffusion_pytorch_model.bin
// or safetensors) or file; the channels come from the weights.
func LoadPoseGuider(path string, dev device.Device) (*PoseGuider, error) {
	var hf map[string]*tensor.Tensor
	var err error
	if st, serr := os.Stat(path); serr == nil && st.IsDir() {
		hf, err = loadDiffusersTensors(path)
	} else if filepath.Ext(path) == ".safetensors" {
		hf, _, err = safetensors.LoadFiles([]string{path}, device.CPU())
	} else {
		hf, err = pth.Load(path, "", device.CPU())
	}
	if err != nil {
		return nil, fmt.Errorf("pose guider: %w", err)
	}
	get := func(name string) (*tensor.Tensor, error) {
		t, ok := hf[name]
		if !ok {
			return nil, fmt.Errorf("pose guider: missing %s", name)
		}
		t, err := ops.Cast(t, dtype.F32)
		if err != nil {
			return nil, err
		}
		return t.To(dev)
	}
	conv := func(pf string) ([2]*tensor.Tensor, error) {
		w, err := get(pf + ".weight")
		if err != nil {
			return [2]*tensor.Tensor{}, err
		}
		b, err := get(pf + ".bias")
		return [2]*tensor.Tensor{w, b}, err
	}
	g := &PoseGuider{}
	if g.ConvIn, err = conv("conv_in"); err != nil {
		return nil, err
	}
	for i := 0; ; i++ {
		if _, ok := hf[fmt.Sprintf("blocks.%d.weight", i)]; !ok {
			break
		}
		c, err := conv(fmt.Sprintf("blocks.%d", i))
		if err != nil {
			return nil, err
		}
		g.Blocks = append(g.Blocks, c)
	}
	if len(g.Blocks)%2 != 0 {
		return nil, fmt.Errorf("pose guider: %d blocks, want pairs", len(g.Blocks))
	}
	ow, ok := hf["out.weight"]
	if !ok || ow.Rank() != 2 {
		return nil, fmt.Errorf("pose guider: missing out.weight")
	}
	if g.Out, err = nn.NewLinearEmpty(ow.Dim(1), ow.Dim(0), true, dtype.F32, dev); err != nil {
		return nil, err
	}
	if err := loadFluxLinear(g.Out, hf, "out", dev, false); err != nil {
		return nil, fmt.Errorf("pose guider: %w", err)
	}
	return g, nil
}

// Scale is the pixels per output token along each side.
func (g *PoseGuider) Scale() int { return 2 << (len(g.Blocks) / 2) }

// Forward maps a pose image (B, 3, H, W) in [-1, 1] to tokens (B, H·W /
// Scale², width).
func (g *PoseGuider) Forward(img *tensor.Tensor) (*tensor.Tensor, error) {
	x, err := ops.Conv2d(img, g.ConvIn[0], g.ConvIn[1], [2]int{1, 1}, [2]int{1, 1})
	if err != nil {
		return nil, err
	}
	if x, err = ops.SiLU(x); err != nil {
		return nil, err
	}
	for i, c := range g.Blocks {
		s := 1 + i%2
		if x, err = ops.Conv2d(x, c[0], c[1], [2]int{s, s}, [2]int{1, 1}); err != nil {
			return nil, err
		}
		if x, err = ops.SiLU(x); err != nil {
			return nil, err
		}
	}
	B, C, h, w := x.Dim(0), x.Dim(1), x.Dim(2), x.Dim(3)
	if h%2 != 0 || w%2 != 0 {
		return nil, fmt.Errorf("pose guider: %d x %d features are not 2 x 2 patches (image sides must be multiples of %d)", w, h, g.Scale())
	}
	if x, err = x.Reshape(B, C, h/2, 2, w/2, 2); err != nil {
		return nil, err
	}
	if x, err = x.Permute(0, 2, 4, 1, 3, 5); err != nil {
		return nil, err
	}
	if x, err = x.Contiguous(); err != nil {
		return nil, err
	}
	if x, err = x.Reshape(B, h/2*w/2, C*4); err != nil {
		return nil, err
	}
	return g.Out.Forward(x)
}
