package models

import (
	"fmt"
	"os"
	"strconv"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// LoadSD15FromHF downloads `runwayml/stable-diffusion-v1-5` (or a SD 1.x
// repo with the same layout) at F32. See LoadSD15FromHFWithDType for the
// half-memory BF16 variant.
func LoadSD15FromHF(repo string, dev device.Device) (*StableDiffusion, error) {
	return LoadSD15FromHFWithDType(repo, dtype.F32, dev)
}

// LoadSD15FromHFWithDType loads SD 1.x with UNet + VAE weights stored at
// `wdt`: F32, BF16 or, on CUDA, F16 (on CUDA the 16-bit ones are the
// convolutions and GEMMs, see sdMixed). CLIP stays F32 regardless (it's small — ~492 MB at F32 — and the
// CLIP context is cast to `wdt` before the UNet forward). For Stable
// Diffusion 1.5 on a 16 GB GPU, BF16 drops UNet from 3.4 GB → 1.7 GB and
// VAE from 200 MB → 100 MB, giving plenty of headroom for the per-step
// activations.
func LoadSD15FromHFWithDType(repo string, wdt dtype.DType, dev device.Device) (*StableDiffusion, error) {
	if err := sdWeightDType(wdt, dev); err != nil {
		return nil, err
	}
	// 1. Tokenizer.
	tok, err := loadCLIPTokenizerDir(repo, "tokenizer")
	if err != nil {
		return nil, fmt.Errorf("CLIP tokenizer: %w", err)
	}
	// 2. Text encoder.
	te, err := loadCLIPTextVariant(repo, "text_encoder", "", CLIPTextSD15(), dev)
	if err != nil {
		return nil, fmt.Errorf("text encoder: %w", err)
	}
	// 3. UNet (at the requested dtype; the config's shapes).
	unet, err := loadSDUNetRepo(repo, "unet", "", SDUNetSD15(), wdt, dev)
	if err != nil {
		return nil, fmt.Errorf("unet: %w", err)
	}
	// 4. VAE decoder and encoder (at the requested dtype).
	vae, enc, vs, err := loadSDVAERepo(repo, "", 0.18215, wdt, dev)
	if err != nil {
		return nil, fmt.Errorf("vae: %w", err)
	}
	sc, err := sdSamplerConfigFromRepo(repo)
	if err != nil {
		return nil, fmt.Errorf("scheduler: %w", err)
	}
	// diffusers' StableDiffusionPipeline (and its img2img / ControlNet
	// variants) rewrites an outdated steps_offset (0 or missing) to 1.
	sc.StepsOffset = 1
	// SD 2.x pads with "!" (SD 1.x with the end token).
	pad := clipPadID(repo, "tokenizer", tok, tok.EOS())
	return &StableDiffusion{
		Sampler:       sc,
		Pad:           pad,
		PadSet:        pad != tok.EOS(),
		TextEncoder:   te,
		UNet:          unet,
		VAE:           vae,
		Encoder:       enc,
		Tokenizer:     tok,
		Scheduler:     NewDDIMScheduler(50),
		ScalingFactor: vs.scale,
		LatentScale:   vs.factor,
	}, nil
}

// sdVAEInfo is what the pipelines need from the VAE config.
type sdVAEInfo struct {
	scale  float32 // scaling_factor
	factor int     // pixels per latent (2^(levels−1))
}

// loadSDUNetRepo loads a UNet2DConditionModel folder with its config
// (def when the folder has no config.json).
func loadSDUNetRepo(repo, subdir, variant string, def SDUNetConfig, wdt dtype.DType, dev device.Device) (*SDUNet, error) {
	cfg, _, err := sdUNetConfigFromRepo(repo, subdir, def)
	if err != nil {
		return nil, err
	}
	weights, err := loadComponentSafetensorsVariant(repo, subdir, variant, dev)
	if err != nil {
		return nil, err
	}
	cfg.setWeights(wdt)
	return loadSDUNetWeights(cfg, weights, dev)
}

// loadSDVAERepo loads the pipeline's AutoencoderKL (decoder, and encoder
// when present) with its config.
func loadSDVAERepo(repo, variant string, defScale float32, wdt dtype.DType, dev device.Device) (*VAEDecoder, *VAEEncoder, sdVAEInfo, error) {
	return loadSDVAEAt(repo, "vae", variant, defScale, wdt, dev)
}

// loadSDVAEAt loads an AutoencoderKL from the repo's sub folder ("": its
// root, a VAE-only repo such as stabilityai/sd-vae-ft-mse).
func loadSDVAEAt(repo, sub, variant string, defScale float32, wdt dtype.DType, dev device.Device) (*VAEDecoder, *VAEEncoder, sdVAEInfo, error) {
	cfgFile := "config.json"
	if sub != "" {
		cfgFile = sub + "/config.json"
	}
	cfg, quant, scale, err := sdVAEConfigAt(repo, cfgFile, defScale)
	if err != nil {
		return nil, nil, sdVAEInfo{}, err
	}
	weights, err := loadComponentSafetensorsVariant(repo, sub, variant, dev)
	if err != nil {
		return nil, nil, sdVAEInfo{}, err
	}
	info := sdVAEInfo{scale: scale, factor: 1 << (len(cfg.BlockOut) - 1)}
	d, err := loadVAEDecoder(weights, cfg, wdt, dev)
	if err != nil {
		return nil, nil, info, err
	}
	if _, ok := weights["encoder.conv_in.weight"]; !ok {
		return d, nil, info, nil
	}
	// F32 but for the convolutions (some backends lack 16-bit pad).
	edt := dtype.F32
	if sdMixed(wdt, dev) {
		edt = wdt
	}
	e, err := loadVAEEncoder(weights, cfg, quant, edt, dev)
	return d, e, info, err
}

func loadComponentSafetensors(repo, subdir string, dev device.Device) (map[string]*tensor.Tensor, error) {
	return loadComponentSafetensorsVariant(repo, subdir, "", dev)
}

// loadComponentSafetensorsVariant reads a diffusers component checkpoint;
// variant "fp16" picks `model.fp16.safetensors` /
// `diffusion_pytorch_model.fp16.safetensors` (SDXL ships both variants, the
// fp16 one is half the download).
func loadComponentSafetensorsVariant(repo, subdir, variant string, dev device.Device) (map[string]*tensor.Tensor, error) {
	// Try the subdir's `model.safetensors` (CLIP) or
	// `diffusion_pytorch_model.safetensors` (UNet/VAE) — whichever exists.
	suffix := ".safetensors"
	if variant != "" {
		suffix = "." + variant + ".safetensors"
	}
	dir := subdir + "/"
	if subdir == "" { // a component repo (a ControlNet)
		dir = ""
	}
	candidates := []string{
		dir + "diffusion_pytorch_model" + suffix,
		dir + "model" + suffix,
	}
	if variant != "" { // a repo without the variant (a fine-tune, a tiny test pipeline) has the plain files
		candidates = append(candidates, dir+"diffusion_pytorch_model.safetensors", dir+"model.safetensors")
	}
	var path string
	for _, c := range candidates {
		p, err := hub.Download(repo, "main", c)
		if err == nil {
			path = p
			break
		}
	}
	if path == "" {
		return nil, fmt.Errorf("loadComponentSafetensors %s: no checkpoint found", subdir)
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	tensors, _, err := safetensors.Load(f, device.CPU())
	return tensors, err
}

// loadCLIPTextSD15 loads the SD 1.5 text encoder (HF CLIPTextModel layout).
func loadCLIPTextSD15(repo string, dev device.Device) (*CLIPText, error) {
	weights, err := loadComponentSafetensors(repo, "text_encoder", dev)
	if err != nil {
		return nil, err
	}
	te, err := NewCLIPText(CLIPTextSD15(), true, dev)
	if err != nil {
		return nil, err
	}
	if err := loadCLIPTextWeights(te, weights); err != nil {
		return nil, err
	}
	return te, nil
}

// loadCLIPTextWeights fills te from an HF CLIPTextModel(WithProjection)
// checkpoint.
func loadCLIPTextWeights(te *CLIPText, weights map[string]*tensor.Tensor) error {
	// transformers before v5 saved CLIPTextModel under text_model.; v5 (and
	// some exports, as Kandinsky 6's) without it.
	prefix := "text_model."
	if _, ok := weights[prefix+"embeddings.token_embedding.weight"]; !ok {
		if _, ok := weights["embeddings.token_embedding.weight"]; ok {
			prefix = ""
		}
	}
	if err := copyExactCast(te.TokenEmb.Weight, weights, prefix+"embeddings.token_embedding.weight"); err != nil {
		return err
	}
	if err := copyExactCast(te.PosEmb.Weight, weights, prefix+"embeddings.position_embedding.weight"); err != nil {
		return err
	}
	for i, blk := range te.Blocks {
		p := fmt.Sprintf("%sencoder.layers.%d.", prefix, i)
		if err := copyExactCast(blk.N1.Gamma, weights, p+"layer_norm1.weight"); err != nil {
			return err
		}
		if err := copyExactCast(blk.N1.Beta, weights, p+"layer_norm1.bias"); err != nil {
			return err
		}
		if err := copyExactCast(blk.Attn.QProj.W, weights, p+"self_attn.q_proj.weight"); err != nil {
			return err
		}
		if err := copyExactCast(blk.Attn.QProj.B, weights, p+"self_attn.q_proj.bias"); err != nil {
			return err
		}
		if err := copyExactCast(blk.Attn.KProj.W, weights, p+"self_attn.k_proj.weight"); err != nil {
			return err
		}
		if err := copyExactCast(blk.Attn.KProj.B, weights, p+"self_attn.k_proj.bias"); err != nil {
			return err
		}
		if err := copyExactCast(blk.Attn.VProj.W, weights, p+"self_attn.v_proj.weight"); err != nil {
			return err
		}
		if err := copyExactCast(blk.Attn.VProj.B, weights, p+"self_attn.v_proj.bias"); err != nil {
			return err
		}
		if err := copyExactCast(blk.Attn.OProj.W, weights, p+"self_attn.out_proj.weight"); err != nil {
			return err
		}
		if err := copyExactCast(blk.Attn.OProj.B, weights, p+"self_attn.out_proj.bias"); err != nil {
			return err
		}
		if err := copyExactCast(blk.N2.Gamma, weights, p+"layer_norm2.weight"); err != nil {
			return err
		}
		if err := copyExactCast(blk.N2.Beta, weights, p+"layer_norm2.bias"); err != nil {
			return err
		}
		if err := copyExactCast(blk.FC1.W, weights, p+"mlp.fc1.weight"); err != nil {
			return err
		}
		if err := copyExactCast(blk.FC1.B, weights, p+"mlp.fc1.bias"); err != nil {
			return err
		}
		if err := copyExactCast(blk.FC2.W, weights, p+"mlp.fc2.weight"); err != nil {
			return err
		}
		if err := copyExactCast(blk.FC2.B, weights, p+"mlp.fc2.bias"); err != nil {
			return err
		}
	}
	if err := copyExactCast(te.FinalNorm.Gamma, weights, prefix+"final_layer_norm.weight"); err != nil {
		return err
	}
	if err := copyExactCast(te.FinalNorm.Beta, weights, prefix+"final_layer_norm.bias"); err != nil {
		return err
	}
	if te.TextProj != nil {
		if err := copyExactCast(te.TextProj.W, weights, "text_projection.weight"); err != nil {
			return err
		}
	}
	return nil
}

// resnetKeys assigns HF ResnetBlock2D keys from `prefix` into our `r`.
func loadResnetBlock2D(r *resnetBlock2D, w map[string]*tensor.Tensor, prefix string) error {
	if err := copyExactCast(r.N1.Gamma, w, prefix+"norm1.weight"); err != nil {
		return err
	}
	if err := copyExactCast(r.N1.Beta, w, prefix+"norm1.bias"); err != nil {
		return err
	}
	if err := copyExactCast(r.Conv1.Weight, w, prefix+"conv1.weight"); err != nil {
		return err
	}
	if r.Conv1.Bias != nil {
		if err := copyExactCast(r.Conv1.Bias, w, prefix+"conv1.bias"); err != nil {
			return err
		}
	}
	if r.TimeEmbProj != nil {
		if err := copyExactCast(r.TimeEmbProj.W, w, prefix+"time_emb_proj.weight"); err != nil {
			return err
		}
		if err := copyExactCast(r.TimeEmbProj.B, w, prefix+"time_emb_proj.bias"); err != nil {
			return err
		}
	}
	if err := copyExactCast(r.N2.Gamma, w, prefix+"norm2.weight"); err != nil {
		return err
	}
	if err := copyExactCast(r.N2.Beta, w, prefix+"norm2.bias"); err != nil {
		return err
	}
	if err := copyExactCast(r.Conv2.Weight, w, prefix+"conv2.weight"); err != nil {
		return err
	}
	if r.Conv2.Bias != nil {
		if err := copyExactCast(r.Conv2.Bias, w, prefix+"conv2.bias"); err != nil {
			return err
		}
	}
	if r.ConvShortcut != nil {
		if err := copyExactCast(r.ConvShortcut.Weight, w, prefix+"conv_shortcut.weight"); err != nil {
			return err
		}
		if err := copyExactCast(r.ConvShortcut.Bias, w, prefix+"conv_shortcut.bias"); err != nil {
			return err
		}
	}
	return nil
}

func loadTransformer2D(t *transformer2DModel, w map[string]*tensor.Tensor, prefix string) error {
	if err := copyExactCast(t.GN.Gamma, w, prefix+"norm.weight"); err != nil {
		return err
	}
	if err := copyExactCast(t.GN.Beta, w, prefix+"norm.bias"); err != nil {
		return err
	}
	if err := copyExactCast(t.ProjIn.W, w, prefix+"proj_in.weight"); err != nil {
		return err
	}
	if err := copyExactCast(t.ProjIn.B, w, prefix+"proj_in.bias"); err != nil {
		return err
	}
	for j, blk := range t.Blocks {
		if err := loadBasicTransformerBlock(blk, w, prefix+"transformer_blocks."+strconv.Itoa(j)+"."); err != nil {
			return err
		}
	}
	if err := copyExactCast(t.ProjOut.W, w, prefix+"proj_out.weight"); err != nil {
		return err
	}
	if err := copyExactCast(t.ProjOut.B, w, prefix+"proj_out.bias"); err != nil {
		return err
	}
	return nil
}

func loadBasicTransformerBlock(b *basicTransformerBlock, w map[string]*tensor.Tensor, prefix string) error {
	// norm1, attn1 (self), norm2, attn2 (cross), norm3, ff
	if err := copyExactCast(b.N1.Gamma, w, prefix+"norm1.weight"); err != nil {
		return err
	}
	if err := copyExactCast(b.N1.Beta, w, prefix+"norm1.bias"); err != nil {
		return err
	}
	if err := loadCrossAttention(b.Attn1, w, prefix+"attn1."); err != nil {
		return err
	}
	if err := copyExactCast(b.N2.Gamma, w, prefix+"norm2.weight"); err != nil {
		return err
	}
	if err := copyExactCast(b.N2.Beta, w, prefix+"norm2.bias"); err != nil {
		return err
	}
	if err := loadCrossAttention(b.Attn2, w, prefix+"attn2."); err != nil {
		return err
	}
	if err := copyExactCast(b.N3.Gamma, w, prefix+"norm3.weight"); err != nil {
		return err
	}
	if err := copyExactCast(b.N3.Beta, w, prefix+"norm3.bias"); err != nil {
		return err
	}
	// ff.net.0.proj is the GeGLU's Linear (in, 2*inner). ff.net.2 is the
	// final Linear (inner, in). HF's net is [GEGLU, Dropout, Linear] so
	// indices skip Dropout.
	if err := copyExactCast(b.FF.GEGLU.Proj.W, w, prefix+"ff.net.0.proj.weight"); err != nil {
		return err
	}
	if err := copyExactCast(b.FF.GEGLU.Proj.B, w, prefix+"ff.net.0.proj.bias"); err != nil {
		return err
	}
	if err := copyExactCast(b.FF.Out.W, w, prefix+"ff.net.2.weight"); err != nil {
		return err
	}
	if err := copyExactCast(b.FF.Out.B, w, prefix+"ff.net.2.bias"); err != nil {
		return err
	}
	return nil
}

// loadCrossAttention maps HF's to_q/to_k/to_v/to_out keys. Q/K/V have no
// bias; `to_out.0` carries a bias in SD 1.5 — without copying it the
// generated image quality is visibly poor.
func loadCrossAttention(a *nn.CrossAttention, w map[string]*tensor.Tensor, prefix string) error {
	if err := copyExactCast(a.QProj.W, w, prefix+"to_q.weight"); err != nil {
		return err
	}
	if err := copyExactCast(a.KProj.W, w, prefix+"to_k.weight"); err != nil {
		return err
	}
	if err := copyExactCast(a.VProj.W, w, prefix+"to_v.weight"); err != nil {
		return err
	}
	if err := copyExactCast(a.OProj.W, w, prefix+"to_out.0.weight"); err != nil {
		return err
	}
	if a.OProj.B != nil {
		if err := copyExactCast(a.OProj.B, w, prefix+"to_out.0.bias"); err != nil {
			return err
		}
	}
	return nil
}

// loadSDUNetSD15 loads the SD 1.5 UNet at the requested dtype.
func loadSDUNetSD15(repo string, wdt dtype.DType, dev device.Device) (*SDUNet, error) {
	weights, err := loadComponentSafetensors(repo, "unet", dev)
	if err != nil {
		return nil, err
	}
	cfg := SDUNetSD15()
	cfg.WeightDType = wdt
	return loadSDUNetWeights(cfg, weights, dev)
}

// loadSDUNetWeights builds a UNet for cfg and fills it from a diffusers
// UNet2DConditionModel checkpoint (SD 1.x and SDXL share the key layout).
func loadSDUNetWeights(cfg SDUNetConfig, weights map[string]*tensor.Tensor, dev device.Device) (*SDUNet, error) {
	wdt := cfg.WeightDType
	if cfg.F16Weights {
		wdt, cfg.WeightDType = dtype.F16, sdBuildDType(dtype.F16, dev)
	}
	m, err := NewSDUNet(cfg, dev)
	if err != nil {
		return nil, err
	}
	if (wdt != dtype.F16 || cfg.F16Weights) && sdMixed(wdt, dev) {
		if err := m.f32Streams(wdt, dev); err != nil {
			return nil, err
		}
	}
	// conv_in
	if err := copyExactCast(m.ConvIn.Weight, weights, "conv_in.weight"); err != nil {
		return nil, err
	}
	if err := copyExactCast(m.ConvIn.Bias, weights, "conv_in.bias"); err != nil {
		return nil, err
	}
	// time_embedding
	if err := copyExactCast(m.TimeEmbed1.W, weights, "time_embedding.linear_1.weight"); err != nil {
		return nil, err
	}
	if err := copyExactCast(m.TimeEmbed1.B, weights, "time_embedding.linear_1.bias"); err != nil {
		return nil, err
	}
	if err := copyExactCast(m.TimeEmbed2.W, weights, "time_embedding.linear_2.weight"); err != nil {
		return nil, err
	}
	if err := copyExactCast(m.TimeEmbed2.B, weights, "time_embedding.linear_2.bias"); err != nil {
		return nil, err
	}
	if m.AddEmbed1 != nil {
		for _, kv := range []struct {
			dst  *tensor.Tensor
			name string
		}{{m.AddEmbed1.W, "add_embedding.linear_1.weight"}, {m.AddEmbed1.B, "add_embedding.linear_1.bias"},
			{m.AddEmbed2.W, "add_embedding.linear_2.weight"}, {m.AddEmbed2.B, "add_embedding.linear_2.bias"}} {
			if err := copyExactCast(kv.dst, weights, kv.name); err != nil {
				return nil, err
			}
		}
	}
	// Down blocks
	for i, db := range m.DownBlocks {
		base := "down_blocks." + strconv.Itoa(i) + "."
		if db.CA != nil {
			for j, r := range db.CA.Resnets {
				if err := loadResnetBlock2D(r, weights, base+"resnets."+strconv.Itoa(j)+"."); err != nil {
					return nil, err
				}
			}
			for j, a := range db.CA.Attns {
				if err := loadTransformer2D(a, weights, base+"attentions."+strconv.Itoa(j)+"."); err != nil {
					return nil, err
				}
			}
			if db.CA.Downsample != nil {
				if err := copyExactCast(db.CA.Downsample.Conv.Weight, weights, base+"downsamplers.0.conv.weight"); err != nil {
					return nil, err
				}
				if err := copyExactCast(db.CA.Downsample.Conv.Bias, weights, base+"downsamplers.0.conv.bias"); err != nil {
					return nil, err
				}
			}
		} else {
			for j, r := range db.Plain.Resnets {
				if err := loadResnetBlock2D(r, weights, base+"resnets."+strconv.Itoa(j)+"."); err != nil {
					return nil, err
				}
			}
			if db.Plain.Downsample != nil {
				if err := copyExactCast(db.Plain.Downsample.Conv.Weight, weights, base+"downsamplers.0.conv.weight"); err != nil {
					return nil, err
				}
				if err := copyExactCast(db.Plain.Downsample.Conv.Bias, weights, base+"downsamplers.0.conv.bias"); err != nil {
					return nil, err
				}
			}
		}
	}
	// Mid block
	if err := loadResnetBlock2D(m.Mid.R0, weights, "mid_block.resnets.0."); err != nil {
		return nil, err
	}
	if err := loadTransformer2D(m.Mid.Attn, weights, "mid_block.attentions.0."); err != nil {
		return nil, err
	}
	if err := loadResnetBlock2D(m.Mid.R1, weights, "mid_block.resnets.1."); err != nil {
		return nil, err
	}
	// Up blocks
	for i, ub := range m.UpBlocks {
		base := "up_blocks." + strconv.Itoa(i) + "."
		if ub.CA != nil {
			for j, r := range ub.CA.Resnets {
				if err := loadResnetBlock2D(r, weights, base+"resnets."+strconv.Itoa(j)+"."); err != nil {
					return nil, err
				}
			}
			for j, a := range ub.CA.Attns {
				if err := loadTransformer2D(a, weights, base+"attentions."+strconv.Itoa(j)+"."); err != nil {
					return nil, err
				}
			}
			if ub.CA.Upsample != nil {
				if err := copyExactCast(ub.CA.Upsample.Conv.Weight, weights, base+"upsamplers.0.conv.weight"); err != nil {
					return nil, err
				}
				if err := copyExactCast(ub.CA.Upsample.Conv.Bias, weights, base+"upsamplers.0.conv.bias"); err != nil {
					return nil, err
				}
			}
		} else {
			for j, r := range ub.Plain.Resnets {
				if err := loadResnetBlock2D(r, weights, base+"resnets."+strconv.Itoa(j)+"."); err != nil {
					return nil, err
				}
			}
			if ub.Plain.Upsample != nil {
				if err := copyExactCast(ub.Plain.Upsample.Conv.Weight, weights, base+"upsamplers.0.conv.weight"); err != nil {
					return nil, err
				}
				if err := copyExactCast(ub.Plain.Upsample.Conv.Bias, weights, base+"upsamplers.0.conv.bias"); err != nil {
					return nil, err
				}
			}
		}
	}
	if cfg.noUp {
		return m, nil
	}
	// conv_norm_out + conv_out
	if err := copyExactCast(m.NormOut.Gamma, weights, "conv_norm_out.weight"); err != nil {
		return nil, err
	}
	if err := copyExactCast(m.NormOut.Beta, weights, "conv_norm_out.bias"); err != nil {
		return nil, err
	}
	if err := copyExactCast(m.ConvOut.Weight, weights, "conv_out.weight"); err != nil {
		return nil, err
	}
	if err := copyExactCast(m.ConvOut.Bias, weights, "conv_out.bias"); err != nil {
		return nil, err
	}
	return m, nil
}

// loadSDVAESD15 loads the SD 1.5 VAE decoder and, when the checkpoint has
// one, its encoder (for image-to-image).
func loadSDVAESD15(repo string, wdt dtype.DType, dev device.Device) (*VAEDecoder, *VAEEncoder, error) {
	return loadSDVAEVariant(repo, "", wdt, dev)
}

// loadSDVAEVariant is loadSDVAESD15 for a safetensors variant ("fp16" for
// SDXL's VAE).
func loadSDVAEVariant(repo, variant string, wdt dtype.DType, dev device.Device) (*VAEDecoder, *VAEEncoder, error) {
	weights, err := loadComponentSafetensorsVariant(repo, "vae", variant, dev)
	if err != nil {
		return nil, nil, err
	}
	d, err := loadVAEDecoder(weights, VAEDecoderSD15(), wdt, dev)
	if err != nil {
		return nil, nil, err
	}
	if _, ok := weights["encoder.conv_in.weight"]; !ok {
		return d, nil, nil
	}
	e, err := loadVAEEncoder(weights, VAEDecoderSD15(), true, wdt, dev)
	return d, e, err
}

// loadVAEDecoder builds a decoder for cfg and fills it from an
// AutoencoderKL state dict (diffusers naming).
func loadVAEDecoder(weights map[string]*tensor.Tensor, cfg VAEDecoderConfig, wdt dtype.DType, dev device.Device) (*VAEDecoder, error) {
	v, err := NewVAEDecoderWith(cfg, sdBuildDType(wdt, dev), dev)
	if err != nil {
		return nil, err
	}
	if sdMixed(wdt, dev) {
		if err := v.f32Streams(wdt, dev); err != nil {
			return nil, err
		}
	}
	if v.PostQuantConv != nil {
		if err := copyExactCast(v.PostQuantConv.Weight, weights, "post_quant_conv.weight"); err != nil {
			return nil, err
		}
		if err := copyExactCast(v.PostQuantConv.Bias, weights, "post_quant_conv.bias"); err != nil {
			return nil, err
		}
	}
	if err := copyExactCast(v.ConvIn.Weight, weights, "decoder.conv_in.weight"); err != nil {
		return nil, err
	}
	if err := copyExactCast(v.ConvIn.Bias, weights, "decoder.conv_in.bias"); err != nil {
		return nil, err
	}
	if err := loadResnetBlock2D(v.Mid.R0, weights, "decoder.mid_block.resnets.0."); err != nil {
		return nil, err
	}
	if v.Mid.Attn != nil {
		if err := loadVAEAttention(v.Mid.Attn, weights, "decoder.mid_block.attentions.0."); err != nil {
			return nil, err
		}
	}
	if err := loadResnetBlock2D(v.Mid.R1, weights, "decoder.mid_block.resnets.1."); err != nil {
		return nil, err
	}
	for i, ub := range v.Up {
		base := "decoder.up_blocks." + strconv.Itoa(i) + "."
		for j, r := range ub.Resnets {
			if err := loadResnetBlock2D(r, weights, base+"resnets."+strconv.Itoa(j)+"."); err != nil {
				return nil, err
			}
		}
		if ub.Up != nil {
			if err := copyExactCast(ub.Up.Conv.Weight, weights, base+"upsamplers.0.conv.weight"); err != nil {
				return nil, err
			}
			if err := copyExactCast(ub.Up.Conv.Bias, weights, base+"upsamplers.0.conv.bias"); err != nil {
				return nil, err
			}
		}
	}
	if err := copyExactCast(v.NormOut.Gamma, weights, "decoder.conv_norm_out.weight"); err != nil {
		return nil, err
	}
	if err := copyExactCast(v.NormOut.Beta, weights, "decoder.conv_norm_out.bias"); err != nil {
		return nil, err
	}
	if err := copyExactCast(v.ConvOut.Weight, weights, "decoder.conv_out.weight"); err != nil {
		return nil, err
	}
	if err := copyExactCast(v.ConvOut.Bias, weights, "decoder.conv_out.bias"); err != nil {
		return nil, err
	}
	return v, nil
}

// loadVAEAttention maps HF's older AutoencoderKL attention naming
// (`group_norm`, `to_q`/`to_k`/`to_v`, `to_out.0`).
func loadVAEAttention(a *vaeAttention, w map[string]*tensor.Tensor, prefix string) error {
	if err := copyExactCast(a.GN.Gamma, w, prefix+"group_norm.weight"); err != nil {
		return err
	}
	if err := copyExactCast(a.GN.Beta, w, prefix+"group_norm.bias"); err != nil {
		return err
	}
	// Newer Diffusers ships to_q/k/v + to_out.0; older repos shipped
	// `query`/`key`/`value`/`proj_attn`. Try the new names first; if a
	// tensor is missing, fall back to legacy keys.
	qWKey := prefix + "to_q.weight"
	if _, ok := w[qWKey]; !ok {
		// Legacy → translate.
		legacy := map[string]string{
			prefix + "to_q.weight":     prefix + "query.weight",
			prefix + "to_q.bias":       prefix + "query.bias",
			prefix + "to_k.weight":     prefix + "key.weight",
			prefix + "to_k.bias":       prefix + "key.bias",
			prefix + "to_v.weight":     prefix + "value.weight",
			prefix + "to_v.bias":       prefix + "value.bias",
			prefix + "to_out.0.weight": prefix + "proj_attn.weight",
			prefix + "to_out.0.bias":   prefix + "proj_attn.bias",
		}
		// Lift legacy entries under modern names so the rest of this fn
		// stays simple. Done inline since the `w` map is only used
		// transiently for this load.
		for newKey, oldKey := range legacy {
			if t, ok := w[oldKey]; ok {
				w[newKey] = t
			}
		}
	}
	if err := copyExactCast(a.ToQ.W, w, prefix+"to_q.weight"); err != nil {
		return err
	}
	if err := copyExactCast(a.ToQ.B, w, prefix+"to_q.bias"); err != nil {
		return err
	}
	if err := copyExactCast(a.ToK.W, w, prefix+"to_k.weight"); err != nil {
		return err
	}
	if err := copyExactCast(a.ToK.B, w, prefix+"to_k.bias"); err != nil {
		return err
	}
	if err := copyExactCast(a.ToV.W, w, prefix+"to_v.weight"); err != nil {
		return err
	}
	if err := copyExactCast(a.ToV.B, w, prefix+"to_v.bias"); err != nil {
		return err
	}
	if err := copyExactCast(a.ToOut.W, w, prefix+"to_out.0.weight"); err != nil {
		return err
	}
	if err := copyExactCast(a.ToOut.B, w, prefix+"to_out.0.bias"); err != nil {
		return err
	}
	return nil
}

// silence unused-imports placeholder.
var _ = dtype.F32
