package models

import (
	"fmt"
	"image"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/sushvibez/light/autograd"
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/pth"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// StableVITON is rlawjdghek/StableVITON's virtual try-on (CVPR 2024; code and
// weights CC BY-NC-SA 4.0: non-commercial). It is SD 1.5 with
//   - a 13-channel UNet input: the noisy latent, the agnostic person's
//     latent (the clothes greyed out), the agnostic mask at latent size and
//     the DensePose map's latent;
//   - a spatial encoder (NoZeroConvControlNet): a copy of the UNet's encoder
//     half on the same input, plus the garment's latent through a 3 x 3
//     convolution added after conv_in; its 13 features (conv_in, each down
//     block layer, mid) are not projected or added to the UNet;
//   - nine zero cross-attention blocks in the UNet decoder: before each of
//     the output blocks 3 to 11 the decoder features attend to the encoder
//     feature of the matching skip (a Transformer2D with the garment
//     features as context) and add it through a 1 x 1 convolution;
//   - for the text context, a CLIP ViT-L/14 image embedding of the garment
//     through Paint-by-Example's mapper (five single-token transformer
//     layers), a LayerNorm and a 1024 -> 768 projection.
//
// Sampling is inference.py's: PLMS (cldm/plms_hacked.py) from q_sample of
// the person's latent at t = 999, guidance 1 by default (above 1 the
// unconditional context is the learned vector).
type StableVITON struct {
	UNet      *SDUNet
	Warp      []*transformer2DModel // warp_flow_blks, in decoder order
	WarpZero  []*nn.Conv2d          // warp_zero_convs
	Control   *SDUNet               // the spatial encoder (encoder half)
	CondFirst *nn.Conv2d            // control_model.cond_first_block
	Vision    *VisionTower          // CLIPVisionModel
	Mapper    []svMapperLayer
	FinalW    *tensor.Tensor // final_ln
	FinalB    *tensor.Tensor
	ProjOut   *nn.Linear     // 1024 -> 768
	Uncond    *tensor.Tensor // learnable_vector (1, 1, 768)
	Encoder   *VAEEncoder
	Decoder   *VAEDecoder
	Scale     float32 // the VAE's scale_factor (0.18215)
	dev       device.Device
}

// svMapperLayer is one of the mapper's ResidualAttentionBlocks; with a
// single token the attention is its value projection (V) then c_proj.
type svMapperLayer struct {
	LN1W, LN1B, LN2W, LN2B *tensor.Tensor
	V, Proj, FC, Out       *nn.Linear
}

// StableVITONRepo and StableVITONFile are the released checkpoint (a 10 GB
// PyTorch Lightning .ckpt holding the UNet, the spatial encoder, the VAE and
// the CLIP image encoder).
const (
	StableVITONRepo = "rlawjdghek/StableVITON"
	StableVITONFile = "ckpts/VITONHD.ckpt"
)

// StableVITONLoadOptions name the checkpoint.
type StableVITONLoadOptions struct {
	// Path is a .ckpt (torch.save with a state_dict) or .safetensors with
	// ControlLDM's key names; "" downloads StableVITONFile.
	Path string
	// VAE optionally replaces the checkpoint's AutoencoderKL with another in
	// ldm naming (first_stage_model.* or bare keys), such as
	// VITONHD_VAE_finetuning.ckpt.
	VAE string
	// DType stores the UNet, the spatial encoder and the warp blocks (F32
	// default; BF16 halves their memory).
	DType dtype.DType
}

// svSource reads tensors by prefix from a safetensors file or a PyTorch
// checkpoint.
type svSource struct {
	st map[string]*tensor.Tensor
	pf *pth.File
}

func openSVSource(path string) (*svSource, error) {
	if strings.HasSuffix(strings.ToLower(path), ".safetensors") {
		st, _, err := safetensors.LoadFiles([]string{path}, device.CPU())
		if err != nil {
			return nil, err
		}
		return &svSource{st: st}, nil
	}
	pf, err := pth.Open(path, "state_dict")
	if err != nil {
		if pf, err = pth.Open(path, ""); err != nil {
			return nil, err
		}
	}
	return &svSource{pf: pf}, nil
}

func (s *svSource) close() {
	if s.pf != nil {
		s.pf.Close()
	}
}

// take returns the tensors under prefix, the prefix cut off.
func (s *svSource) take(prefix string) (map[string]*tensor.Tensor, error) {
	out := map[string]*tensor.Tensor{}
	if s.st != nil {
		for k, v := range s.st {
			if strings.HasPrefix(k, prefix) {
				out[k[len(prefix):]] = v
			}
		}
		return out, nil
	}
	for _, k := range s.pf.Names() {
		if !strings.HasPrefix(k, prefix) {
			continue
		}
		t, err := s.pf.Get(k, device.CPU())
		if err != nil {
			return nil, err
		}
		out[k[len(prefix):]] = t
	}
	return out, nil
}

// LoadStableVITON loads the try-on model.
func LoadStableVITON(o StableVITONLoadOptions, dev device.Device) (*StableVITON, error) {
	if o.Path == "" {
		p, err := hub.Download(StableVITONRepo, "main", StableVITONFile)
		if err != nil {
			return nil, fmt.Errorf("stableviton: %w", err)
		}
		o.Path = p
	}
	o.Path = stableVITONFile(o.Path)
	wdt := o.DType
	if wdt == 0 {
		wdt = dtype.F32
	}
	if wdt != dtype.F32 && wdt != dtype.BF16 {
		return nil, fmt.Errorf("stableviton: weights in %v: want F32 or BF16", wdt)
	}
	// Where the UNet and the encoder are sdMixed's (F32 streams around BF16
	// convolutions and GEMMs), the warp blocks and their zero convolutions
	// are too, and cond_first_block, added to conv_in's output, is F32 as
	// conv_in is. Each is converted before its weights are read.
	var mix *sdToF32
	if sdMixed(wdt, dev) {
		mix = &sdToF32{wdt: wdt, dev: dev}
	}
	src, err := openSVSource(o.Path)
	if err != nil {
		return nil, fmt.Errorf("stableviton: %w", err)
	}
	defer src.close()
	m := &StableVITON{Scale: 0.18215, dev: dev}

	// The UNet with its warp blocks.
	w, err := src.take("model.diffusion_model.")
	if err != nil {
		return nil, err
	}
	if len(w) == 0 {
		return nil, fmt.Errorf("stableviton: %s has no model.diffusion_model.* tensors", o.Path)
	}
	uw, err := ldmUNetToDiffusers(w)
	if err != nil {
		return nil, fmt.Errorf("stableviton unet: %w", err)
	}
	ucfg, err := svUNetConfig(uw, wdt)
	if err != nil {
		return nil, fmt.Errorf("stableviton unet: %w", err)
	}
	if m.UNet, err = loadSDUNetWeights(ucfg, uw, dev); err != nil {
		return nil, fmt.Errorf("stableviton unet: %w", err)
	}
	for i := 0; ; i++ {
		p := "warp_flow_blks." + strconv.Itoa(i) + "."
		pw, ok := uw[p+"proj_in.weight"]
		if !ok {
			break
		}
		ch := pw.Dim(0)
		if pw.Dim(1) != ch {
			return nil, fmt.Errorf("stableviton: warp block %d projects %d channels to %d (dim_head_denorm != 1)", i, pw.Dim(1), ch)
		}
		k, ok := uw[p+"transformer_blocks.0.attn2.to_k.weight"]
		if !ok {
			return nil, fmt.Errorf("stableviton: warp block %d has no cross-attention", i)
		}
		depth := 0
		for {
			if _, ok := uw[p+"transformer_blocks."+strconv.Itoa(depth)+".norm1.weight"]; !ok {
				break
			}
			depth++
		}
		t, err := newTransformer2DModel(ch, ucfg.NumHeads, k.Dim(1), depth, wdt, dev)
		if err != nil {
			return nil, err
		}
		if mix != nil {
			if mix.transformers(t); mix.err != nil {
				return nil, mix.err
			}
		}
		if err := loadTransformer2D(t, uw, p); err != nil {
			return nil, fmt.Errorf("stableviton warp block %d: %w", i, err)
		}
		z, err := svConv(uw, "warp_zero_convs."+strconv.Itoa(i), 0, wdt, dev, mix, false)
		if err != nil {
			return nil, fmt.Errorf("stableviton warp block %d: %w", i, err)
		}
		m.Warp, m.WarpZero = append(m.Warp, t), append(m.WarpZero, z)
	}
	if blocks := len(m.UNet.UpBlocks) * (ucfg.LayersPerBlock + 1); len(m.Warp) != blocks-3 {
		return nil, fmt.Errorf("stableviton: %d warp blocks for %d output blocks (want all but the first 3)", len(m.Warp), blocks)
	}

	// The spatial encoder.
	if w, err = src.take("control_model."); err != nil {
		return nil, err
	}
	cw, err := ldmUNetToDiffusers(w)
	if err != nil {
		return nil, fmt.Errorf("stableviton control: %w", err)
	}
	ccfg, err := svUNetConfig(cw, wdt)
	if err != nil {
		return nil, fmt.Errorf("stableviton control: %w", err)
	}
	ccfg.noUp = true
	if m.Control, err = loadSDUNetWeights(ccfg, cw, dev); err != nil {
		return nil, fmt.Errorf("stableviton control: %w", err)
	}
	if m.CondFirst, err = svConv(cw, "cond_first_block.0", 1, wdt, dev, mix, true); err != nil {
		return nil, fmt.Errorf("stableviton control: %w", err)
	}

	// The VAE.
	vaeSrc := src
	vaePrefix := "first_stage_model."
	if o.VAE != "" {
		if vaeSrc, err = openSVSource(o.VAE); err != nil {
			return nil, fmt.Errorf("stableviton vae: %w", err)
		}
		defer vaeSrc.close()
	}
	if w, err = vaeSrc.take(vaePrefix); err != nil {
		return nil, err
	}
	if len(w) == 0 && o.VAE != "" {
		if w, err = vaeSrc.take(""); err != nil {
			return nil, err
		}
	}
	vw := ldmVAEToDiffusers(w)
	vcfg, err := svVAEConfig(vw)
	if err != nil {
		return nil, fmt.Errorf("stableviton vae: %w", err)
	}
	if m.Decoder, err = loadVAEDecoder(vw, vcfg, dtype.F32, dev); err != nil {
		return nil, fmt.Errorf("stableviton vae: %w", err)
	}
	if m.Encoder, err = loadVAEEncoder(vw, vcfg, true, dtype.F32, dev); err != nil {
		return nil, fmt.Errorf("stableviton vae: %w", err)
	}

	// The garment's CLIP image embedding.
	if w, err = src.take("cond_stage_model."); err != nil {
		return nil, err
	}
	for _, k := range []string{"proj_out.weight", "proj_out.bias", "learnable_vector"} {
		t, err := src.take(k)
		if err != nil {
			return nil, err
		}
		if t[""] == nil {
			return nil, fmt.Errorf("stableviton: missing %s", k)
		}
		w["top."+k] = t[""]
	}
	if err := m.loadImageEncoder(w, dev); err != nil {
		return nil, fmt.Errorf("stableviton image encoder: %w", err)
	}
	return m, nil
}

// svConv loads a convolution (k x k from the weight, padding pad). With mix
// (sdMixed) its bias is F32 and its weight BF16, or all of it F32 with f32.
func svConv(w map[string]*tensor.Tensor, name string, pad int, wdt dtype.DType, dev device.Device, mix *sdToF32, f32 bool) (*nn.Conv2d, error) {
	wt, ok := w[name+".weight"]
	if !ok || wt.Rank() != 4 {
		return nil, fmt.Errorf("missing %s.weight", name)
	}
	c, err := nn.NewConv2dUninit(wt.Dim(1), wt.Dim(0), wt.Dim(2), wt.Dim(3), [2]int{1, 1}, [2]int{pad, pad}, true, wdt, dev)
	if err != nil {
		return nil, err
	}
	if mix != nil {
		if f32 {
			mix.conv(c)
		} else {
			mix.conv16(c)
		}
		if mix.err != nil {
			return nil, mix.err
		}
	}
	if err := copyExactCast(c.Weight, w, name+".weight"); err != nil {
		return nil, err
	}
	return c, copyExactCast(c.Bias, w, name+".bias")
}

// loadImageEncoder builds FrozenCLIPImageEmbedder (transformer.vision_model,
// mapper, final_ln) and the projection; w holds cond_stage_model.* and
// top.proj_out.*, top.learnable_vector.
func (m *StableVITON) loadImageEncoder(w map[string]*tensor.Tensor, dev device.Device) error {
	l := &idolLoader{hf: map[string]*tensor.Tensor{}, dev: dev}
	for k, v := range w {
		if strings.HasPrefix(k, "transformer.") {
			k = strings.TrimPrefix(k[len("transformer."):], "vision_model.")
			l.hf["vision_model."+k] = v
		} else {
			l.hf[k] = v
		}
	}
	ce, ok := l.hf["vision_model.embeddings.class_embedding"]
	pe := l.hf["vision_model.embeddings.patch_embedding.weight"]
	if !ok || pe == nil {
		return fmt.Errorf("missing the CLIP vision embeddings")
	}
	D := ce.NumElements()
	cfg := vtTowerConfig{ModelType: "clip_vision_model", HiddenSize: D, NumHeads: max(1, D/64), LayerNormEps: 1e-5,
		HiddenAct: "quick_gelu", PatchSize: pe.Dim(2), NumChannels: 3, ImageSize: 224}
	for {
		if _, ok := l.hf["vision_model.encoder.layers."+strconv.Itoa(cfg.NumLayers)+".layer_norm1.weight"]; !ok {
			break
		}
		cfg.NumLayers++
	}
	vt, err := loadVisionTower(l, cfg, false, "vision_model.", dev)
	if err != nil {
		return err
	}
	m.Vision = vt
	for i := 0; ; i++ {
		p := "mapper.resblocks." + strconv.Itoa(i) + "."
		qkvW, ok := l.hf[p+"attn.c_qkv.weight"]
		if !ok {
			break
		}
		qkvB := l.hf[p+"attn.c_qkv.bias"]
		W := qkvW.Dim(1)
		// heads = 1: the rows are q, k, v.
		for _, s := range []struct {
			t    *tensor.Tensor
			name string
		}{{qkvW, "weight"}, {qkvB, "bias"}} {
			if s.t == nil {
				return fmt.Errorf("missing %sattn.c_qkv.%s", p, s.name)
			}
			v, err := s.t.Narrow(0, 2*W, W)
			if err != nil {
				return err
			}
			if l.hf[p+"attn.v."+s.name], err = v.Contiguous(); err != nil {
				return err
			}
		}
		m.Mapper = append(m.Mapper, svMapperLayer{
			LN1W: l.param(p + "ln_1.weight"), LN1B: l.param(p + "ln_1.bias"),
			LN2W: l.param(p + "ln_2.weight"), LN2B: l.param(p + "ln_2.bias"),
			V: l.linear(p + "attn.v"), Proj: l.linear(p + "attn.c_proj"),
			FC: l.linear(p + "mlp.c_fc"), Out: l.linear(p + "mlp.c_proj"),
		})
	}
	if len(m.Mapper) == 0 {
		return fmt.Errorf("missing the mapper")
	}
	m.FinalW, m.FinalB = l.param("final_ln.weight"), l.param("final_ln.bias")
	m.ProjOut = l.linear("top.proj_out")
	m.Uncond = l.param("top.learnable_vector")
	return l.err
}

// svUNetConfig is the SD 1.5 UNet config with the channels, levels, input
// channels and context width of a converted checkpoint.
func svUNetConfig(w map[string]*tensor.Tensor, wdt dtype.DType) (SDUNetConfig, error) {
	cfg := SDUNetSD15()
	cfg.WeightDType = wdt
	ci, ok := w["conv_in.weight"]
	if !ok {
		return cfg, fmt.Errorf("missing conv_in.weight")
	}
	cfg.InChannels = ci.Dim(1)
	if t, ok := w["time_embedding.linear_1.weight"]; ok {
		cfg.TimeEmbDim = t.Dim(0)
	}
	if t, ok := w["conv_out.weight"]; ok {
		cfg.OutChannels = t.Dim(0)
	}
	cfg.BlockOutChannels, cfg.CrossAttn = nil, nil
	for i := 0; ; i++ {
		r, ok := w["down_blocks."+strconv.Itoa(i)+".resnets.0.conv1.weight"]
		if !ok {
			break
		}
		cfg.BlockOutChannels = append(cfg.BlockOutChannels, r.Dim(0))
		_, ca := w["down_blocks."+strconv.Itoa(i)+".attentions.0.norm.weight"]
		cfg.CrossAttn = append(cfg.CrossAttn, ca)
		if k, ok := w["down_blocks."+strconv.Itoa(i)+".attentions.0.transformer_blocks.0.attn2.to_k.weight"]; ok {
			cfg.CrossAttentionDim = k.Dim(1)
		}
	}
	if len(cfg.BlockOutChannels) < 2 {
		return cfg, fmt.Errorf("found %d levels", len(cfg.BlockOutChannels))
	}
	n := 0
	for {
		if _, ok := w["down_blocks.0.resnets."+strconv.Itoa(n)+".conv1.weight"]; !ok {
			break
		}
		n++
	}
	cfg.LayersPerBlock = n
	return cfg, nil
}

// svVAEConfig reads an AutoencoderKL's geometry from its (diffusers-named)
// weights.
func svVAEConfig(w map[string]*tensor.Tensor) (VAEDecoderConfig, error) {
	cfg := VAEDecoderConfig{PostQuantConv: true}
	for i := 0; ; i++ {
		r, ok := w["encoder.down_blocks."+strconv.Itoa(i)+".resnets.0.conv1.weight"]
		if !ok {
			break
		}
		cfg.BlockOut = append(cfg.BlockOut, r.Dim(0))
	}
	for {
		if _, ok := w["encoder.down_blocks.0.resnets."+strconv.Itoa(cfg.LayersPerBlock)+".conv1.weight"]; !ok {
			break
		}
		cfg.LayersPerBlock++
	}
	pq, ok := w["post_quant_conv.weight"]
	if len(cfg.BlockOut) == 0 || !ok {
		return cfg, fmt.Errorf("not an AutoencoderKL checkpoint")
	}
	cfg.LatentChannels = pq.Dim(0)
	return cfg, nil
}

// ldmResnet maps an ldm ResBlock's names to diffusers' ResnetBlock2D.
var ldmResnet = strings.NewReplacer("in_layers.0.", "norm1.", "in_layers.2.", "conv1.", "emb_layers.1.", "time_emb_proj.",
	"out_layers.0.", "norm2.", "out_layers.3.", "conv2.", "skip_connection.", "conv_shortcut.")

// ldmUNetToDiffusers renames an ldm UNetModel's weights (input_blocks,
// middle_block, output_blocks, time_embed, out) to diffusers'
// UNet2DConditionModel; other keys are kept as they are.
func ldmUNetToDiffusers(w map[string]*tensor.Tensor) (map[string]*tensor.Tensor, error) {
	// num_res_blocks: the first input block holding a downsampler is n + 1.
	n := 0
	for k := 1; k < 64; k++ {
		if _, ok := w["input_blocks."+strconv.Itoa(k)+".0.op.weight"]; ok {
			n = k - 1
			break
		}
	}
	if n == 0 {
		return nil, fmt.Errorf("no downsampler in input_blocks")
	}
	out := make(map[string]*tensor.Tensor, len(w))
	split := func(rest string) (int, int, string, bool) { // "<k>.<m>.<rest>"
		a, r, ok := strings.Cut(rest, ".")
		if !ok {
			return 0, 0, "", false
		}
		b, r, ok := strings.Cut(r, ".")
		if !ok {
			return 0, 0, "", false
		}
		k, err1 := strconv.Atoi(a)
		m, err2 := strconv.Atoi(b)
		return k, m, r, err1 == nil && err2 == nil
	}
	for key, t := range w {
		name := key
		switch {
		case strings.HasPrefix(key, "time_embed.0."):
			name = "time_embedding.linear_1." + key[len("time_embed.0."):]
		case strings.HasPrefix(key, "time_embed.2."):
			name = "time_embedding.linear_2." + key[len("time_embed.2."):]
		case strings.HasPrefix(key, "out.0."):
			name = "conv_norm_out." + key[len("out.0."):]
		case strings.HasPrefix(key, "out.2."):
			name = "conv_out." + key[len("out.2."):]
		case strings.HasPrefix(key, "input_blocks."):
			k, m, r, ok := split(key[len("input_blocks."):])
			if !ok {
				return nil, fmt.Errorf("unexpected key %s", key)
			}
			if k == 0 {
				name = "conv_in." + r
				break
			}
			i, j := (k-1)/(n+1), (k-1)%(n+1)
			switch {
			case j == n:
				name = fmt.Sprintf("down_blocks.%d.downsamplers.0.conv.%s", i, strings.TrimPrefix(r, "op."))
			case m == 0:
				name = fmt.Sprintf("down_blocks.%d.resnets.%d.%s", i, j, ldmResnet.Replace(r))
			default:
				name = fmt.Sprintf("down_blocks.%d.attentions.%d.%s", i, j, r)
			}
		case strings.HasPrefix(key, "middle_block."):
			_, m, r, ok := split("0." + key[len("middle_block."):])
			if !ok {
				return nil, fmt.Errorf("unexpected key %s", key)
			}
			switch m {
			case 0:
				name = "mid_block.resnets.0." + ldmResnet.Replace(r)
			case 1:
				name = "mid_block.attentions.0." + r
			default:
				name = "mid_block.resnets.1." + ldmResnet.Replace(r)
			}
		case strings.HasPrefix(key, "output_blocks."):
			k, m, r, ok := split(key[len("output_blocks."):])
			if !ok {
				return nil, fmt.Errorf("unexpected key %s", key)
			}
			i, j := k/(n+1), k%(n+1)
			switch {
			case m == 0:
				name = fmt.Sprintf("up_blocks.%d.resnets.%d.%s", i, j, ldmResnet.Replace(r))
			case strings.HasPrefix(r, "conv."):
				name = fmt.Sprintf("up_blocks.%d.upsamplers.0.%s", i, r)
			default:
				name = fmt.Sprintf("up_blocks.%d.attentions.%d.%s", i, j, r)
			}
		}
		out[name] = t
	}
	return out, nil
}

// ldmVAEToDiffusers renames an ldm AutoencoderKL's weights to diffusers'.
func ldmVAEToDiffusers(w map[string]*tensor.Tensor) map[string]*tensor.Tensor {
	levels := 0
	for k := range w {
		if strings.HasPrefix(k, "decoder.up.") {
			i, _, _ := strings.Cut(k[len("decoder.up."):], ".")
			if v, err := strconv.Atoi(i); err == nil && v+1 > levels {
				levels = v + 1
			}
		}
	}
	attn := strings.NewReplacer("norm.", "group_norm.", "q.", "to_q.", "k.", "to_k.", "v.", "to_v.", "proj_out.", "to_out.0.")
	res := func(r string) string { return strings.Replace(r, "nin_shortcut.", "conv_shortcut.", 1) }
	out := make(map[string]*tensor.Tensor, len(w))
	for key, t := range w {
		name := key
		for _, part := range []string{"encoder.", "decoder."} {
			if !strings.HasPrefix(key, part) {
				continue
			}
			r := key[len(part):]
			switch {
			case strings.HasPrefix(r, "mid.block_1."):
				name = part + "mid_block.resnets.0." + res(r[len("mid.block_1."):])
			case strings.HasPrefix(r, "mid.block_2."):
				name = part + "mid_block.resnets.1." + res(r[len("mid.block_2."):])
			case strings.HasPrefix(r, "mid.attn_1."):
				name = part + "mid_block.attentions.0." + attn.Replace(r[len("mid.attn_1."):])
			case strings.HasPrefix(r, "norm_out."):
				name = part + "conv_norm_out." + r[len("norm_out."):]
			case strings.HasPrefix(r, "down.") || strings.HasPrefix(r, "up."):
				dir, rest, _ := strings.Cut(r, ".")
				is, rest, _ := strings.Cut(rest, ".")
				i, _ := strconv.Atoi(is)
				blocks := "down_blocks."
				if dir == "up" {
					blocks = "up_blocks."
					i = levels - 1 - i
				}
				switch {
				case strings.HasPrefix(rest, "block."):
					js, rr, _ := strings.Cut(rest[len("block."):], ".")
					name = fmt.Sprintf("%s%s%d.resnets.%s.%s", part, blocks, i, js, res(rr))
				case strings.HasPrefix(rest, "downsample."):
					name = fmt.Sprintf("%s%s%d.downsamplers.0.%s", part, blocks, i, rest[len("downsample."):])
				case strings.HasPrefix(rest, "upsample."):
					name = fmt.Sprintf("%s%s%d.upsamplers.0.%s", part, blocks, i, rest[len("upsample."):])
				}
			}
		}
		out[name] = t
	}
	return out
}

// StableVITONOptions control one try-on. The person, agnostic and
// DensePose images and the mask share one size; every image is resized to
// Width x Height (bilinear) when it differs.
type StableVITONOptions struct {
	// Person is the photo (the start latent is noised from it, and Repaint
	// keeps its pixels outside the mask).
	Person image.Image
	// Agnostic is the person with the clothes to replace greyed out
	// (VITON-HD's agnostic-v3.2: RGB 128 over the mask).
	Agnostic image.Image
	// Mask marks the area the garment goes into (true; VITON-HD's
	// agnostic-mask), row-major at the agnostic image's size.
	Mask []bool
	// DensePose is the person's DensePose map as VITON-HD renders it
	// (image-densepose); StableVITON needs the same DensePose model.
	DensePose image.Image
	// Garment is the product photo of the garment.
	Garment       image.Image
	Width, Height int     // default 384 x 512, multiples of 64
	Steps         int     // PLMS steps, default 50 (1000 / Steps must leave the last timestep below 1000)
	Guidance      float32 // 1 (default): none, as inference.py
	Seed          uint64
	Repaint       bool // keep the person's pixels outside the mask
	// Noise replaces the q_sample noise of the start latent (1, 4, h, w).
	Noise  []float32
	OnStep func(step, n int)
	// OnEps receives the first conditional noise prediction.
	OnEps func(*tensor.Tensor)
}

// StableVITONResult is the try-on image and the conditions it was made
// from.
type StableVITONResult struct {
	Image          *tensor.Tensor // (H, W, 3) in [0, 1], F32 on the CPU
	Latent         *tensor.Tensor // the final latent (1, 4, h, w)
	Context        *tensor.Tensor // the garment's image embedding (1, 1, 768)
	FirstStageCond *tensor.Tensor // agnostic latent, mask, DensePose latent (1, 9, h, w)
	Hint           *tensor.Tensor // the garment's latent (1, 4, h, w)
	PersonLatent   *tensor.Tensor
	Start          *tensor.Tensor // x_T
}

// svBilinear resizes planar float images (c, h, w) to (c, oh, ow) as
// torch's bilinear interpolation with align_corners=False and no
// antialiasing (torchvision 0.15's resize on tensors, OpenCV's INTER_LINEAR).
func svBilinear(src []float32, c, h, w, oh, ow int) []float32 {
	if h == oh && w == ow {
		return append([]float32(nil), src...)
	}
	idx := func(in, out int) ([]int, []int, []float32) {
		i0, i1, f := make([]int, out), make([]int, out), make([]float32, out)
		s := float64(in) / float64(out)
		for o := range out {
			x := (float64(o)+0.5)*s - 0.5
			if x < 0 {
				x = 0
			}
			a := int(x)
			if a > in-1 {
				a = in - 1
			}
			i0[o], i1[o], f[o] = a, min(a+1, in-1), float32(x-float64(a))
		}
		return i0, i1, f
	}
	y0, y1, fy := idx(h, oh)
	x0, x1, fx := idx(w, ow)
	out := make([]float32, c*oh*ow)
	for ch := range c {
		p := src[ch*h*w : (ch+1)*h*w]
		for y := range oh {
			for x := range ow {
				a := p[y0[y]*w+x0[x]]*(1-fx[x]) + p[y0[y]*w+x1[x]]*fx[x]
				b := p[y1[y]*w+x0[x]]*(1-fx[x]) + p[y1[y]*w+x1[x]]*fx[x]
				out[(ch*oh+y)*ow+x] = a*(1-fy[y]) + b*fy[y]
			}
		}
	}
	return out
}

// svPlanes is an image at W x H (resized bilinear when it differs, rounded
// to bytes as OpenCV does) as planar floats in [-1, 1].
func svPlanes(img image.Image, W, H int) []float32 {
	rgb, w, h := rgbBytes(img)
	f := make([]float32, 3*w*h)
	for i := range w * h {
		for ch := range 3 {
			f[ch*w*h+i] = float32(rgb[3*i+ch])
		}
	}
	if w != W || h != H {
		f = svBilinear(f, 3, h, w, H, W)
		for i, v := range f {
			f[i] = float32(math.Round(float64(v)))
		}
	}
	for i, v := range f {
		f[i] = v/127.5 - 1
	}
	return f
}

// svSchedule is DDPM's linear schedule (0.00085 .. 0.012, 1000 steps):
// alphas_cumprod in float64.
func svSchedule() []float64 {
	ac := make([]float64, 1000)
	a, b := math.Sqrt(0.00085), math.Sqrt(0.012)
	p := 1.0
	for i := range ac {
		beta := a + (b-a)*float64(i)/999
		p *= 1 - beta*beta
		ac[i] = p
	}
	return ac
}

func svHost(t *tensor.Tensor) ([]float32, error) {
	var err error
	if t.DType() != dtype.F32 {
		if t, err = ops.Cast(t, dtype.F32); err != nil {
			return nil, err
		}
	}
	c, err := t.To(device.CPU())
	if err != nil {
		return nil, err
	}
	if c, err = c.Contiguous(); err != nil {
		return nil, err
	}
	return append([]float32(nil), tensor.MustSlice[float32](c)...), nil
}

// ImageContext is the garment's context (1, 1, 768): CLIP's pooled output
// of the garment (planar [-1, 1] at h x w) resized to 224 x 224, through
// the mapper, final_ln and proj_out.
func (m *StableVITON) ImageContext(garment []float32, h, w int) (*tensor.Tensor, error) {
	S := m.Vision.Cfg.ImageSize
	px := svBilinear(garment, 3, h, w, S, S)
	mean := [3]float32{0.48145466, 0.4578275, 0.40821073}
	std := [3]float32{0.26862954, 0.26130258, 0.27577711}
	for ch := range 3 {
		for i := range S * S {
			v := &px[ch*S*S+i]
			*v = ((*v+1)/2 - mean[ch]) / std[ch]
		}
	}
	pt, err := tensor.New(px, []int{1, 3, S, S}, m.dev)
	if err != nil {
		return nil, err
	}
	vo, err := m.Vision.Forward(pt, false)
	if err != nil {
		return nil, err
	}
	o := &iop{}
	D := m.Vision.Cfg.HiddenSize
	x := o.reshape(vo.Pooled, 1, 1, D)
	for _, ly := range m.Mapper {
		n := o.ln(x, ly.LN1W, ly.LN1B, 1e-5)
		x = o.add(x, o.lin(ly.Proj, o.lin(ly.V, n)))
		n = o.ln(x, ly.LN2W, ly.LN2B, 1e-5)
		x = o.add(x, o.lin(ly.Out, o.un(ops.GeluErf, o.lin(ly.FC, n))))
	}
	x = o.ln(x, m.FinalW, m.FinalB, 1e-5)
	x = o.lin(m.ProjOut, x)
	return x, o.err
}

// encode is the VAE's posterior mean times the scale factor.
func (m *StableVITON) encode(planes []float32, H, W int) (*tensor.Tensor, error) {
	x, err := tensor.New(planes, []int{1, 3, H, W}, m.dev)
	if err != nil {
		return nil, err
	}
	z, err := m.Encoder.Mode(x)
	if err != nil {
		return nil, err
	}
	return scaleTensor(z, m.Scale)
}

// controlFeatures runs the spatial encoder on x (B, 13, h, w) and the
// garment latent: conv_in plus the garment's convolution, each down-block
// output and the mid block's (13 for SD 1.5).
func (m *StableVITON) controlFeatures(x, temb, ctx, hint *tensor.Tensor) ([]*tensor.Tensor, error) {
	c := m.Control
	te, err := c.embed(temb, nil)
	if err != nil {
		return nil, err
	}
	h, err := c.ConvIn.Forward(x)
	if err != nil {
		return nil, err
	}
	g, err := m.CondFirst.Forward(hint)
	if err != nil {
		return nil, err
	}
	if h, err = autograd.Add(h, g); err != nil {
		return nil, err
	}
	outs := []*tensor.Tensor{h}
	for i := range c.DownBlocks {
		var bs []*tensor.Tensor
		if h, bs, err = c.DownBlocks[i].forward(h, te, ctx); err != nil {
			return nil, fmt.Errorf("stableviton control down block %d: %w", i, err)
		}
		outs = append(outs, bs...)
	}
	if h, err = c.Mid.forward(h, te, ctx); err != nil {
		return nil, err
	}
	return append(outs, h), nil
}

// warp is StableVITON.warp: x + zero_conv(transformer(x, hint tokens)).
func (m *StableVITON) warp(i int, x, hint *tensor.Tensor) (*tensor.Tensor, error) {
	B, C, h, w := hint.Dim(0), hint.Dim(1), hint.Dim(2), hint.Dim(3)
	tok, err := autograd.Reshape(hint, B, C, h*w)
	if err != nil {
		return nil, err
	}
	if tok, err = autograd.Transpose(tok, 1, 2); err != nil {
		return nil, err
	}
	if tok, err = autograd.Contiguous(tok); err != nil {
		return nil, err
	}
	y, err := m.Warp[i].forward(x, tok)
	if err != nil {
		return nil, fmt.Errorf("stableviton warp block %d: %w", i, err)
	}
	if y, err = m.WarpZero[i].Forward(y); err != nil {
		return nil, err
	}
	return autograd.Add(y, x)
}

// Eps is the noise prediction for x (B, 13, h, w) at the sinusoidal
// timestep embedding temb, with context ctx (B, T, 768) and the garment
// latent hint (B, 4, h, w).
func (m *StableVITON) Eps(x, temb, ctx, hint *tensor.Tensor) (*tensor.Tensor, error) {
	ctrl, err := m.controlFeatures(x, temb, ctx, hint)
	if err != nil {
		return nil, err
	}
	u := m.UNet
	te, err := u.embed(temb, nil)
	if err != nil {
		return nil, err
	}
	h, err := u.ConvIn.Forward(x)
	if err != nil {
		return nil, err
	}
	skips := []*tensor.Tensor{h}
	for i := range u.DownBlocks {
		var bs []*tensor.Tensor
		if h, bs, err = u.DownBlocks[i].forward(h, te, ctx); err != nil {
			return nil, fmt.Errorf("stableviton down block %d: %w", i, err)
		}
		skips = append(skips, bs...)
	}
	if len(ctrl) != len(skips)+1 {
		return nil, fmt.Errorf("stableviton: %d encoder features for %d skips", len(ctrl), len(skips))
	}
	if h, err = u.Mid.forward(h, te, ctx); err != nil {
		return nil, err
	}
	// Output block k (k >= 3) warps with the encoder feature of input
	// block 11 - k, the skip it is about to take.
	k := 0
	for i, ub := range u.UpBlocks {
		var rs []*resnetBlock2D
		var as []*transformer2DModel
		var up *upsample2D
		if ub.CA != nil {
			rs, as, up = ub.CA.Resnets, ub.CA.Attns, ub.CA.Upsample
		} else {
			rs, up = ub.Plain.Resnets, ub.Plain.Upsample
		}
		for j, r := range rs {
			if k >= 3 {
				if h, err = m.warp(k-3, h, ctrl[len(skips)-1]); err != nil {
					return nil, err
				}
			}
			s := skips[len(skips)-1]
			skips = skips[:len(skips)-1]
			if h, err = ops.Concat([]*tensor.Tensor{h, s}, 1); err != nil {
				return nil, err
			}
			if h, err = r.forward(h, te); err != nil {
				return nil, fmt.Errorf("stableviton up block %d: %w", i, err)
			}
			if as != nil {
				if h, err = as[j].forward(h, ctx); err != nil {
					return nil, fmt.Errorf("stableviton up block %d: %w", i, err)
				}
			}
			k++
		}
		if up != nil {
			if h, err = up.forward(h); err != nil {
				return nil, err
			}
		}
	}
	if h, err = u.NormOut.Forward(h); err != nil {
		return nil, err
	}
	if h, err = autograd.SiLU(h); err != nil {
		return nil, err
	}
	return u.ConvOut.Forward(h)
}

// Generate runs one try-on.
func (m *StableVITON) Generate(o StableVITONOptions) (*StableVITONResult, error) {
	if o.Width == 0 {
		o.Width = 384
	}
	if o.Height == 0 {
		o.Height = 512
	}
	if o.Steps == 0 {
		o.Steps = 50
	}
	if o.Guidance == 0 {
		o.Guidance = 1
	}
	W, H := o.Width, o.Height
	if W%64 != 0 || H%64 != 0 {
		return nil, fmt.Errorf("stableviton: %d x %d is not a multiple of 64", W, H)
	}
	if o.Person == nil || o.Agnostic == nil || o.DensePose == nil || o.Garment == nil {
		return nil, fmt.Errorf("stableviton: needs the person, the agnostic person, the DensePose map and the garment")
	}
	ab := o.Agnostic.Bounds()
	if len(o.Mask) != ab.Dx()*ab.Dy() {
		return nil, fmt.Errorf("stableviton: a mask of %d values for a %d x %d agnostic image", len(o.Mask), ab.Dx(), ab.Dy())
	}
	// The schedule and PLMS's timesteps (make_ddim_timesteps, uniform).
	ac := svSchedule()
	c := 1000 / o.Steps
	var ts []int
	for t := 0; t < 1000; t += c {
		ts = append(ts, t+1)
	}
	if ts[len(ts)-1] >= 1000 || c == 0 {
		return nil, fmt.Errorf("stableviton: %d steps: PLMS's uniform timesteps need 1000 / steps to leave the last below 1000 (try 50, 25, 20, 10)", o.Steps)
	}
	n := len(ts)
	alphas, prev := make([]float64, n), make([]float64, n)
	for i, t := range ts {
		alphas[i] = float64(float32(ac[t]))
		if i == 0 {
			prev[i] = float64(float32(ac[0]))
		} else {
			prev[i] = float64(float32(ac[ts[i-1]]))
		}
	}

	// get_input: the conditions.
	person := svPlanes(o.Person, W, H)
	agn := svPlanes(o.Agnostic, W, H)
	dp := svPlanes(o.DensePose, W, H)
	cloth := svPlanes(o.Garment, W, H)
	keep := make([]float32, ab.Dx()*ab.Dy()) // 1 outside the mask
	for i, v := range o.Mask {
		if !v {
			keep[i] = 255
		}
	}
	if ab.Dx() != W || ab.Dy() != H {
		keep = svBilinear(keep, 1, ab.Dy(), ab.Dx(), H, W)
	}
	for i, v := range keep {
		if math.Round(float64(v)) >= 128 {
			keep[i] = 1
		} else {
			keep[i] = 0
		}
	}
	h, w := H/8, W/8
	res := &StableVITONResult{}
	var err error
	if res.Context, err = m.ImageContext(cloth, H, W); err != nil {
		return nil, err
	}
	agnLat, err := m.encode(agn, H, W)
	if err != nil {
		return nil, err
	}
	dpLat, err := m.encode(dp, H, W)
	if err != nil {
		return nil, err
	}
	mk, err := tensor.New(svBilinear(keep, 1, H, W, h, w), []int{1, 1, h, w}, m.dev)
	if err != nil {
		return nil, err
	}
	if res.FirstStageCond, err = ops.Concat([]*tensor.Tensor{agnLat, mk, dpLat}, 1); err != nil {
		return nil, err
	}
	if res.Hint, err = m.encode(cloth, H, W); err != nil {
		return nil, err
	}
	if res.PersonLatent, err = m.encode(person, H, W); err != nil {
		return nil, err
	}

	// x_T = q_sample(person latent, 999).
	size := 4 * h * w
	noise := o.Noise
	if noise == nil {
		rng := rand.New(rand.NewPCG(o.Seed, o.Seed^0x9e3779b97f4a7c15))
		noise = make([]float32, size)
		for i := range noise {
			noise[i] = float32(rng.NormFloat64())
		}
	}
	if len(noise) != size {
		return nil, fmt.Errorf("stableviton: noise of %d values, want %d", len(noise), size)
	}
	z, err := svHost(res.PersonLatent)
	if err != nil {
		return nil, err
	}
	sa, sb := float32(math.Sqrt(ac[999])), float32(math.Sqrt(1-ac[999]))
	x := make([]float32, size)
	for i := range x {
		x[i] = sa*z[i] + sb*noise[i]
	}
	if res.Start, err = tensor.New(append([]float32(nil), x...), []int{1, 4, h, w}, device.CPU()); err != nil {
		return nil, err
	}

	// The model's inputs; guidance runs the unconditional context as a
	// second batch entry.
	udt := m.UNet.ConvIn.Weight.DType()
	guided := o.Guidance != 1
	ctx, hint, fsc := res.Context, res.Hint, res.FirstStageCond
	if guided {
		if ctx, err = ops.Concat([]*tensor.Tensor{ctx, m.Uncond}, 0); err != nil {
			return nil, err
		}
		if hint, err = ops.Concat([]*tensor.Tensor{hint, hint}, 0); err != nil {
			return nil, err
		}
		if fsc, err = ops.Concat([]*tensor.Tensor{fsc, fsc}, 0); err != nil {
			return nil, err
		}
	}
	if ctx, err = castNil(ctx, udt); err != nil {
		return nil, err
	}
	if hint, err = castNil(hint, udt); err != nil {
		return nil, err
	}
	B := hint.Dim(0)
	first := true
	model := func(x []float32, t int) ([]float32, error) {
		xt, err := tensor.New(x, []int{1, 4, h, w}, m.dev)
		if err != nil {
			return nil, err
		}
		if guided {
			if xt, err = ops.Concat([]*tensor.Tensor{xt, xt}, 0); err != nil {
				return nil, err
			}
		}
		in, err := ops.Concat([]*tensor.Tensor{xt, fsc}, 1)
		if err != nil {
			return nil, err
		}
		if in, err = castNil(in, udt); err != nil {
			return nil, err
		}
		tv := make([]float32, B)
		for i := range tv {
			tv[i] = float32(t)
		}
		temb, err := TimestepEmbedding(tv, m.UNet.Cfg.BlockOutChannels[0], 10000, m.dev)
		if err != nil {
			return nil, err
		}
		if temb, err = castNil(temb, udt); err != nil {
			return nil, err
		}
		e, err := m.Eps(in, temb, ctx, hint)
		if err != nil {
			return nil, err
		}
		if first && o.OnEps != nil {
			ec, err := e.Narrow(0, 0, 1)
			if err != nil {
				return nil, err
			}
			if ec, err = castNil(ec, dtype.F32); err != nil {
				return nil, err
			}
			o.OnEps(ec)
		}
		first = false
		v, err := svHost(e)
		if err != nil {
			return nil, err
		}
		if !guided {
			return v, nil
		}
		g := o.Guidance
		for i := range size {
			v[i] = v[size+i] + g*(v[i]-v[size+i])
		}
		return v[:size], nil
	}
	// p_sample_plms with eta 0.
	step := func(x, e []float32, index int) []float32 {
		at, ap := float32(alphas[index]), float32(prev[index])
		sqAt, sq1At := float32(math.Sqrt(float64(at))), float32(math.Sqrt(float64(1-at)))
		sqAp, sq1Ap := float32(math.Sqrt(float64(ap))), float32(math.Sqrt(float64(1-ap)))
		out := make([]float32, len(x))
		for i := range x {
			x0 := (x[i] - sq1At*e[i]) / sqAt
			out[i] = sqAp*x0 + sq1Ap*e[i]
		}
		return out
	}
	var old [][]float32
	for i := range n {
		index := n - 1 - i
		t := ts[index]
		tNext := ts[max(index-1, 0)]
		e, err := model(x, t)
		if err != nil {
			return nil, fmt.Errorf("stableviton step %d: %w", i, err)
		}
		ep := make([]float32, size)
		switch len(old) {
		case 0:
			xp := step(x, e, index)
			en, err := model(xp, tNext)
			if err != nil {
				return nil, fmt.Errorf("stableviton step %d: %w", i, err)
			}
			for k := range ep {
				ep[k] = (e[k] + en[k]) / 2
			}
		case 1:
			for k := range ep {
				ep[k] = (3*e[k] - old[0][k]) / 2
			}
		case 2:
			for k := range ep {
				ep[k] = (23*e[k] - 16*old[1][k] + 5*old[0][k]) / 12
			}
		default:
			l := len(old)
			for k := range ep {
				ep[k] = (55*e[k] - 59*old[l-1][k] + 37*old[l-2][k] - 9*old[l-3][k]) / 24
			}
		}
		x = step(x, ep, index)
		old = append(old, e)
		if len(old) > 3 {
			old = old[1:]
		}
		if o.OnStep != nil {
			o.OnStep(i, n)
		}
	}
	if res.Latent, err = tensor.New(x, []int{1, 4, h, w}, m.dev); err != nil {
		return nil, err
	}
	dec, err := m.Decoder.DecodeWithScaling(res.Latent, m.Scale)
	if err != nil {
		return nil, err
	}
	if res.Image, err = sdImageFromDecoded(dec); err != nil {
		return nil, err
	}
	if o.Repaint {
		pix := tensor.MustSlice[float32](res.Image)
		for i := range W * H {
			if keep[i] == 1 {
				for ch := range 3 {
					pix[3*i+ch] = (person[ch*W*H+i] + 1) * 127.5 / 255
				}
			}
		}
	}
	return res, nil
}

// stableVITONFile resolves a checkpoint argument: a file, or a folder
// holding ckpts/VITONHD.ckpt (a snapshot of the repo).
func stableVITONFile(p string) string {
	if st, err := os.Stat(p); err == nil && st.IsDir() {
		return filepath.Join(p, filepath.FromSlash(StableVITONFile))
	}
	return p
}
