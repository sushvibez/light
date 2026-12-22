package models

import (
	"encoding/json"
	"fmt"
	"image"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// IPAdapter is an image prompt adapter for SD 1.5 / SDXL UNets
// (h94/IP-Adapter's ip-adapter_sd15 / ip-adapter_sdxl / *_vit-h files, as
// diffusers' load_ip_adapter reads them): a CLIP vision encoder's projected
// image embedding becomes Tokens context tokens (ImageProjection: linear,
// reshape, LayerNorm), and each UNet cross-attention gains a second
// attention over them (to_k_ip / to_v_ip) added at a scale.
type IPAdapter struct {
	Encoder      *ImageText
	Proc         ImageProcessorConfig
	Proj         *nn.Linear // image_proj.proj (clip dim → Tokens · CtxDim)
	NormW, NormB *tensor.Tensor
	Tokens       int
	CtxDim       int
	kv           [][2]*tensor.Tensor // per cross-attention (attn_processors order): to_k_ip, to_v_ip (host)
	kvBias       [][2]*tensor.Tensor // their biases (FLUX.1 adapters; SD's have none)
	cast         map[dtype.DType][][2]*nn.Linear
	dev          device.Device
}

// LoadIPAdapter reads an IP-Adapter safetensors file (keys image_proj.* and
// ip_adapter.<n>.to_k_ip / to_v_ip) and its CLIPVisionModelWithProjection
// folder (h94/IP-Adapter's models/image_encoder for SD 1.5 and the *_vit-h
// SDXL files, sdxl_models/image_encoder for ip-adapter_sdxl). IP-Adapter
// Plus / FaceID files (a Resampler or extra projections) are refused.
func LoadIPAdapter(file, encoderDir string, dev device.Device) (*IPAdapter, error) {
	raw, _, err := safetensors.LoadFiles([]string{file}, device.CPU())
	if err != nil {
		return nil, fmt.Errorf("ip-adapter: %w", err)
	}
	hf := ipAdapterKeys(raw)
	for k := range hf {
		if strings.HasPrefix(k, "image_proj.") && !strings.HasPrefix(k, "image_proj.proj.") && !strings.HasPrefix(k, "image_proj.norm.") {
			return nil, fmt.Errorf("ip-adapter: %s: only the plain ImageProjection adapters are supported (not Plus / FaceID)", k)
		}
	}
	nw, ok := hf["image_proj.norm.weight"]
	if !ok {
		return nil, fmt.Errorf("ip-adapter: %s has no image_proj.norm.weight (want the diffusers / h94 safetensors layout)", file)
	}
	pw, ok := hf["image_proj.proj.weight"]
	if !ok || pw.Rank() != 2 {
		return nil, fmt.Errorf("ip-adapter: missing image_proj.proj.weight")
	}
	a := &IPAdapter{CtxDim: nw.NumElements(), dev: dev, cast: map[dtype.DType][][2]*nn.Linear{}}
	if pw.Dim(0)%a.CtxDim != 0 {
		return nil, fmt.Errorf("ip-adapter: projection %v does not split into %d-wide tokens", pw.Shape(), a.CtxDim)
	}
	a.Tokens = pw.Dim(0) / a.CtxDim
	if a.Proj, err = nn.NewLinearEmpty(pw.Dim(1), pw.Dim(0), true, dtype.F32, dev); err != nil {
		return nil, err
	}
	if err := loadFluxLinear(a.Proj, hf, "image_proj.proj", dev, false); err != nil {
		return nil, fmt.Errorf("ip-adapter: %w", err)
	}
	f32 := func(name string) (*tensor.Tensor, error) {
		t, ok := hf[name]
		if !ok {
			return nil, fmt.Errorf("ip-adapter: missing %s", name)
		}
		if t, err = ops.Cast(t, dtype.F32); err != nil {
			return nil, err
		}
		return t.To(dev)
	}
	if a.NormW, err = f32("image_proj.norm.weight"); err != nil {
		return nil, err
	}
	if a.NormB, err = f32("image_proj.norm.bias"); err != nil {
		return nil, err
	}
	var ids []int
	for k := range hf {
		if rest, ok := strings.CutPrefix(k, "ip_adapter."); ok && strings.HasSuffix(rest, ".to_k_ip.weight") {
			n, err := strconv.Atoi(strings.TrimSuffix(rest, ".to_k_ip.weight"))
			if err != nil {
				return nil, fmt.Errorf("ip-adapter: key %s", k)
			}
			ids = append(ids, n)
		}
	}
	if len(ids) == 0 {
		return nil, fmt.Errorf("ip-adapter: no ip_adapter.<n>.to_k_ip weights")
	}
	sort.Ints(ids)
	for _, n := range ids {
		k, v := hf[fmt.Sprintf("ip_adapter.%d.to_k_ip.weight", n)], hf[fmt.Sprintf("ip_adapter.%d.to_v_ip.weight", n)]
		if v == nil {
			return nil, fmt.Errorf("ip-adapter: ip_adapter.%d has no to_v_ip", n)
		}
		a.kv = append(a.kv, [2]*tensor.Tensor{k, v})
		kb, vb := hf[fmt.Sprintf("ip_adapter.%d.to_k_ip.bias", n)], hf[fmt.Sprintf("ip_adapter.%d.to_v_ip.bias", n)]
		if (kb == nil) != (vb == nil) {
			return nil, fmt.Errorf("ip-adapter: ip_adapter.%d: a bias on to_k_ip or to_v_ip only", n)
		}
		if kb != nil {
			a.kvBias = append(a.kvBias, [2]*tensor.Tensor{kb, vb})
		}
	}
	if len(a.kvBias) != 0 && len(a.kvBias) != len(a.kv) {
		return nil, fmt.Errorf("ip-adapter: biases on %d of %d to_k_ip / to_v_ip pairs", len(a.kvBias), len(a.kv))
	}
	if a.Encoder, err = LoadImageText(encoderDir, dev); err != nil {
		return nil, fmt.Errorf("ip-adapter image encoder: %w", err)
	}
	if a.Encoder.Vision == nil || a.Encoder.Vision.Proj == nil {
		return nil, fmt.Errorf("ip-adapter: %s is not a CLIPVisionModelWithProjection", encoderDir)
	}
	// diffusers' load_ip_adapter: CLIPImageProcessor(size=crop_size=the
	// encoder's image_size) unless the encoder folder has its own config.
	if a.Proc, err = LoadImageProcessor(encoderDir, "clip"); err != nil {
		return nil, err
	}
	if _, err := os.Stat(filepath.Join(encoderDir, "preprocessor_config.json")); err != nil {
		var c struct {
			ImageSize    int `json:"image_size"`
			VisionConfig struct {
				ImageSize int `json:"image_size"`
			} `json:"vision_config"` // a whole CLIPModel (openai/clip-vit-large-patch14 for XLabs' FLUX.1 adapters)
		}
		if raw, err := os.ReadFile(filepath.Join(encoderDir, "config.json")); err == nil && json.Unmarshal(raw, &c) == nil && c.ImageSize == 0 {
			c.ImageSize = c.VisionConfig.ImageSize
		}
		if c.ImageSize > 0 {
			a.Proc.Size = map[string]int{"shortest_edge": c.ImageSize}
			a.Proc.CropSize = map[string]int{"height": c.ImageSize, "width": c.ImageSize}
		}
	}
	return a, nil
}

// ipAdapterKeys renames XLabs' FLUX.1 IP-Adapter keys
// (ip_adapter_proj_model.*, double_blocks.<n>.processor.
// ip_adapter_double_stream_k_proj / _v_proj) to the diffusers layout
// (image_proj.*, ip_adapter.<n>.to_k_ip / to_v_ip), as
// FluxIPAdapterMixin.load_ip_adapter does; other keys stay.
func ipAdapterKeys(hf map[string]*tensor.Tensor) map[string]*tensor.Tensor {
	out := make(map[string]*tensor.Tensor, len(hf))
	for k, v := range hf {
		if rest, ok := strings.CutPrefix(k, "ip_adapter_proj_model."); ok {
			k = "image_proj." + rest
		} else if rest, ok := strings.CutPrefix(k, "double_blocks."); ok {
			rest = strings.Replace(rest, "processor.", "", 1)
			rest = strings.Replace(rest, "ip_adapter_double_stream_k_proj", "to_k_ip", 1)
			rest = strings.Replace(rest, "ip_adapter_double_stream_v_proj", "to_v_ip", 1)
			k = "ip_adapter." + rest
		}
		out[k] = v
	}
	return out
}

// CrossAttentions is the number of UNet cross-attentions the adapter has
// weights for.
func (a *IPAdapter) CrossAttentions() int { return len(a.kv) }

// project is ImageProjection: (1, clip) embeds → (1, Tokens, CtxDim).
func (a *IPAdapter) project(emb *tensor.Tensor) (*tensor.Tensor, error) {
	t, err := a.Proj.Forward(emb)
	if err != nil {
		return nil, err
	}
	if t, err = t.Reshape(emb.Dim(0), a.Tokens, a.CtxDim); err != nil {
		return nil, err
	}
	return ops.LayerNorm(t, a.NormW, a.NormB, 1e-5)
}

// embed is the CLIP image embedding (1, clip) of img after the adapter's
// CLIPImageProcessor.
func (a *IPAdapter) embed(img image.Image) (*tensor.Tensor, error) {
	px, err := PreprocessImage(img, a.Proc)
	if err != nil {
		return nil, err
	}
	pt, err := tensor.New(px.Pixels, []int{1, 3, px.H, px.W}, a.dev)
	if err != nil {
		return nil, err
	}
	return a.Encoder.ImageEmbeds(pt)
}

// EncodeTokens encodes img into the adapter's context tokens (1, Tokens, CtxDim).
func (a *IPAdapter) EncodeTokens(img image.Image) (*tensor.Tensor, error) {
	emb, err := a.embed(img)
	if err != nil {
		return nil, err
	}
	return a.project(emb)
}

// ImageTokens encodes img into the adapter's context tokens (1, Tokens,
// CtxDim) and the classifier-free-guidance negative: the tokens of an
// all-zero image embedding, as diffusers' prepare_ip_adapter_image_embeds
// for the UNets. (FluxPipeline's negative is a black image's tokens
// instead: EncodeTokens of one.)
func (a *IPAdapter) ImageTokens(img image.Image) (pos, neg *tensor.Tensor, err error) {
	emb, err := a.embed(img)
	if err != nil {
		return nil, nil, err
	}
	if pos, err = a.project(emb); err != nil {
		return nil, nil, err
	}
	z, err := tensor.Zeros(dtype.F32, emb.Shape().Dims(), a.dev)
	if err != nil {
		return nil, nil, err
	}
	neg, err = a.project(z)
	return pos, neg, err
}

// linears are the to_k_ip / to_v_ip projections at weight dtype dt.
func (a *IPAdapter) linears(dt dtype.DType, dev device.Device) ([][2]*nn.Linear, error) {
	if l, ok := a.cast[dt]; ok {
		return l, nil
	}
	out := make([][2]*nn.Linear, len(a.kv))
	for i, kv := range a.kv {
		for j, w := range kv {
			l, err := nn.NewLinearEmpty(w.Dim(1), w.Dim(0), a.kvBias != nil, dt, dev)
			if err != nil {
				return nil, err
			}
			if err := copyExactCastKeep(l.W, map[string]*tensor.Tensor{"w": w}, "w"); err != nil {
				return nil, err
			}
			if a.kvBias != nil {
				// An F32 bias: added to the F32 output of a 16-bit-weight
				// (W16A32) matmul.
				if l.B, err = tensor.Zeros(dtype.F32, []int{w.Dim(0)}, dev); err != nil {
					return nil, err
				}
				if err := copyExactCastKeep(l.B, map[string]*tensor.Tensor{"b": a.kvBias[i][j]}, "b"); err != nil {
					return nil, err
				}
			}
			out[i][j] = l
		}
	}
	a.cast[dt] = out
	return out, nil
}

// sdIPState is the attached adapter's scale and, during a UNet forward,
// the image tokens (B, Tokens, CtxDim) at the UNet's dtype.
type sdIPState struct {
	tokens *tensor.Tensor
	scale  float32
}

// sdIPBlock is one cross-attention's IP-Adapter branch.
type sdIPBlock struct {
	K, V  *nn.Linear
	out   *nn.Linear // attn2's to_out without its bias
	state *sdIPState
}

func (b *sdIPBlock) active() bool { return b != nil && b.state.tokens != nil && b.state.scale != 0 }

// add is h + scale · to_out(attention(to_q(x), to_k_ip(tokens),
// to_v_ip(tokens))) without to_out's bias (which h already has):
// IPAdapterAttnProcessor2_0's sum before to_out.
func (b *sdIPBlock) add(a *nn.CrossAttention, heads int, x, h *tensor.Tensor) (*tensor.Tensor, error) {
	tok := b.state.tokens
	B, T, C := x.Dim(0), x.Dim(1), a.QProj.OutFeatures()
	if tok.Dim(0) != B {
		return nil, fmt.Errorf("ip-adapter: %d token rows for batch %d", tok.Dim(0), B)
	}
	q, err := a.QProj.Forward(x)
	if err != nil {
		return nil, err
	}
	k, err := b.K.Forward(tok)
	if err != nil {
		return nil, err
	}
	v, err := b.V.Forward(tok)
	if err != nil {
		return nil, err
	}
	n := tok.Dim(1)
	if q, err = q.Reshape(B, T, heads, C/heads); err != nil {
		return nil, err
	}
	if k, err = k.Reshape(B, n, heads, C/heads); err != nil {
		return nil, err
	}
	if v, err = v.Reshape(B, n, heads, C/heads); err != nil {
		return nil, err
	}
	o, err := sdpa(q, k, v)
	if err != nil {
		return nil, err
	}
	if b.out == nil {
		if b.out, err = nn.NewLinearEmpty(C, a.OProj.OutFeatures(), false, a.OProj.W.DType(), a.OProj.W.Device()); err != nil {
			return nil, err
		}
		b.out.W = a.OProj.W
	}
	if o, err = b.out.Forward(o); err != nil {
		return nil, err
	}
	if o, err = ops.Affine(o, float64(b.state.scale), 0); err != nil {
		return nil, err
	}
	return ops.Add(h, o)
}

// crossBlocks lists the UNet's cross-attention blocks in diffusers'
// attn_processors order: down blocks, up blocks, then the mid block.
func (m *SDUNet) crossBlocks() []*basicTransformerBlock {
	var out []*basicTransformerBlock
	add := func(ts []*transformer2DModel) {
		for _, t := range ts {
			out = append(out, t.Blocks...)
		}
	}
	for _, d := range m.DownBlocks {
		if d.CA != nil {
			add(d.CA.Attns)
		}
	}
	for _, u := range m.UpBlocks {
		if u.CA != nil {
			add(u.CA.Attns)
		}
	}
	if m.Mid != nil && m.Mid.Attn != nil {
		add([]*transformer2DModel{m.Mid.Attn})
	}
	return out
}

// SetIPAdapter attaches a (nil: detaches the current one) at scale.
func (m *SDUNet) SetIPAdapter(a *IPAdapter, scale float32) error {
	blocks := m.crossBlocks()
	if a == nil {
		for _, b := range blocks {
			b.ip = nil
		}
		m.ip = nil
		return nil
	}
	if a.kvBias != nil {
		return fmt.Errorf("ip-adapter: a FLUX.1 adapter (biased to_k_ip / to_v_ip), not one for a UNet")
	}
	if len(blocks) != len(a.kv) {
		return fmt.Errorf("ip-adapter: weights for %d cross-attentions, the UNet has %d (an adapter for another model?)", len(a.kv), len(blocks))
	}
	ls, err := a.linears(m.ConvIn.Weight.DType(), m.ConvIn.Weight.Device())
	if err != nil {
		return err
	}
	for i, b := range blocks {
		if ls[i][0].W.Dim(1) != b.Attn2.KProj.W.Dim(1) || ls[i][0].OutFeatures() != b.Attn2.QProj.OutFeatures() {
			return fmt.Errorf("ip-adapter: cross-attention %d: to_k_ip %v does not fit the UNet (context %d, inner %d)",
				i, ls[i][0].W.Shape(), b.Attn2.KProj.W.Dim(1), b.Attn2.QProj.OutFeatures())
		}
	}
	m.ip = &sdIPState{scale: scale}
	for i, b := range blocks {
		b.ip = &sdIPBlock{K: ls[i][0], V: ls[i][1], state: m.ip}
	}
	return nil
}

// ipConds attaches opts' IP-Adapter to unet and adds its image tokens to
// the (uncond, cond) pair; the returned func detaches it.
func ipConds(opts SDGenerateOpts, unet *SDUNet, conds *[2]sdCond, dt dtype.DType) (func(), error) {
	if opts.IPAdapter == nil {
		return func() {}, nil
	}
	if opts.IPImage == nil {
		return nil, fmt.Errorf("ip-adapter: no image prompt")
	}
	scale := opts.IPScale
	if scale == 0 {
		scale = 1
	}
	if err := unet.SetIPAdapter(opts.IPAdapter, scale); err != nil {
		return nil, err
	}
	detach := func() { _ = unet.SetIPAdapter(nil, 0) }
	pos, neg, err := opts.IPAdapter.ImageTokens(opts.IPImage)
	if err != nil {
		detach()
		return nil, err
	}
	for i, t := range []*tensor.Tensor{neg, pos} {
		if t, err = t.To(unet.ConvIn.Weight.Device()); err != nil {
			detach()
			return nil, err
		}
		if conds[i].IP, err = castNil(t, dt); err != nil {
			detach()
			return nil, err
		}
	}
	return detach, nil
}
