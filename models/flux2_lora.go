package models

import (
	"regexp"
	"strconv"
	"strings"

	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/tensor"
)

// FLUX.2 (klein, dev) LoRAs. The formats on the Hub / Civitai, all read:
//   - diffusers / PEFT: "transformer.<module>.lora_A.weight" (or bare module
//     names, or "lora.down / lora.up"), alpha from the PEFT metadata header;
//   - ai-toolkit / ComfyUI: BFL names under "diffusion_model." or
//     "base_model.model." (double_blocks.N.img_attn.qkv, img_mlp.0,
//     single_blocks.N.linear1, img_in, double_stream_modulation_img.lin, ...),
//     lora_A/B or lora_down/up, optional ".alpha";
//   - kohya / musubi: "lora_unet_<BFL name with _>.lora_down.weight" + ".alpha"
//     (and "lora_transformer_<diffusers name with _>").
//
// Fused BFL qkv adapters split by output rows onto to_q / to_k / to_v (A
// shared); FLUX.2's single blocks keep diffusers' fused to_qkv_mlp_proj, so
// linear1 maps onto it whole.

var (
	reF2Double = regexp.MustCompile(`^double_blocks[._](\d+)[._](img|txt)_(attn[._]qkv|attn[._]proj|mlp[._]0|mlp[._]2)$`)
	reF2Single = regexp.MustCompile(`^single_blocks[._](\d+)[._](linear1|linear2)$`)
	reF2DiffU  = regexp.MustCompile(`^(transformer_blocks|single_transformer_blocks|sformer_blocks)_(\d+)_(.*)$`)
)

var flux2Arch = loraArch{"FLUX.2", flux2KohyaToDotted, flux2LoRATargets}

// LoadFlux2LoRA reads a FLUX.2 LoRA safetensors file.
func LoadFlux2LoRA(path string) (*FluxLoRA, error) { return loadFluxFamilyLoRA(path, flux2Arch) }

// ParseFlux2LoRA groups a FLUX.2 LoRA state dict by module; meta is the
// file's safetensors header metadata (nil: none).
func ParseFlux2LoRA(ts map[string]*tensor.Tensor, meta map[string]string) (*FluxLoRA, error) {
	return parseLoRA(ts, meta, flux2Arch)
}

// flux2BFLTop is BFL's name for each top-level linear.
var flux2BFLTop = map[string]string{
	"img_in": "x_embedder", "txt_in": "context_embedder",
	"time_in.in_layer": "time_guidance_embed.timestep_embedder.linear_1", "time_in.out_layer": "time_guidance_embed.timestep_embedder.linear_2",
	"guidance_in.in_layer": "time_guidance_embed.guidance_embedder.linear_1", "guidance_in.out_layer": "time_guidance_embed.guidance_embedder.linear_2",
	"double_stream_modulation_img.lin": "double_stream_modulation_img.linear", "double_stream_modulation_txt.lin": "double_stream_modulation_txt.linear",
	"single_stream_modulation.lin": "single_stream_modulation.linear",
	"final_layer.linear":           "proj_out", "final_layer.adaLN_modulation.1": "norm_out.linear",
}

var flux2TopLinears = map[string]bool{}

var flux2KohyaTop map[string]string

func init() {
	bfl := map[string]bool{}
	for k, v := range flux2BFLTop {
		bfl[k], flux2TopLinears[v] = true, true
	}
	flux2KohyaTop = kohyaTop(bfl, flux2TopLinears)
}

func flux2KohyaToDotted(m string) string {
	if reF2Double.MatchString(m) || reF2Single.MatchString(m) {
		return m // the regexes accept either separator
	}
	if sm := reF2DiffU.FindStringSubmatch(m); sm != nil {
		rest := strings.NewReplacer("attn_to_out_0", "attn.to_out.0", "attn_to_add_out", "attn.to_add_out",
			"attn_add_q_proj", "attn.add_q_proj", "attn_add_k_proj", "attn.add_k_proj", "attn_add_v_proj", "attn.add_v_proj",
			"attn_to_qkv_mlp_proj", "attn.to_qkv_mlp_proj", "attn_to_out", "attn.to_out",
			"attn_to_q", "attn.to_q", "attn_to_k", "attn.to_k", "attn_to_v", "attn.to_v",
			"ff_context_linear_in", "ff_context.linear_in", "ff_context_linear_out", "ff_context.linear_out",
			"ff_linear_in", "ff.linear_in", "ff_linear_out", "ff.linear_out").Replace(sm[3])
		return sm[1] + "." + sm[2] + "." + rest
	}
	if d, ok := flux2KohyaTop[m]; ok {
		return d
	}
	return m
}

// flux2LoRATargets maps a module name to the diffusers linears it adapts
// (see loraArch.targets).
func flux2LoRATargets(mod string) (targets []string, splits []int) {
	if sm := reF2Double.FindStringSubmatch(mod); sm != nil {
		p := "transformer_blocks." + sm[1] + "."
		img := sm[2] == "img"
		pick := func(i, t string) []string {
			if img {
				return []string{p + i}
			}
			return []string{p + t}
		}
		switch strings.ReplaceAll(sm[3], "_", ".") {
		case "attn.qkv":
			if img {
				return []string{p + "attn.to_q", p + "attn.to_k", p + "attn.to_v"}, []int{-1}
			}
			return []string{p + "attn.add_q_proj", p + "attn.add_k_proj", p + "attn.add_v_proj"}, []int{-1}
		case "attn.proj":
			return pick("attn.to_out.0", "attn.to_add_out"), nil
		case "mlp.0":
			return pick("ff.linear_in", "ff_context.linear_in"), nil
		case "mlp.2":
			return pick("ff.linear_out", "ff_context.linear_out"), nil
		}
	}
	if sm := reF2Single.FindStringSubmatch(mod); sm != nil {
		p := "single_transformer_blocks." + sm[1] + ".attn."
		if sm[2] == "linear1" {
			return []string{p + "to_qkv_mlp_proj"}, nil
		}
		return []string{p + "to_out"}, nil
	}
	if d, ok := flux2BFLTop[mod]; ok {
		if mod == "final_layer.adaLN_modulation.1" {
			return []string{d}, []int{-3} // [shift, scale] → [scale, shift]
		}
		return []string{d}, nil
	}
	if rest, ok := strings.CutPrefix(mod, "sformer_blocks."); ok {
		mod = "transformer_blocks." + rest // an alias some exports use
	}
	if strings.HasPrefix(mod, "transformer_blocks.") || strings.HasPrefix(mod, "single_transformer_blocks.") || flux2TopLinears[mod] {
		return []string{mod}, nil
	}
	return nil, nil
}

// linears names the block's linears as the checkpoint does (nil fields on
// a zero block still name them).
func (b *flux2DoubleBlock) linears(i int) map[string]*nn.Linear {
	p := "transformer_blocks." + strconv.Itoa(i) + "."
	return map[string]*nn.Linear{
		p + "attn.to_q": b.Img.Q, p + "attn.to_k": b.Img.K, p + "attn.to_v": b.Img.V,
		p + "attn.add_q_proj": b.Ctx.Q, p + "attn.add_k_proj": b.Ctx.K, p + "attn.add_v_proj": b.Ctx.V,
		p + "attn.to_out.0": b.Out, p + "attn.to_add_out": b.CtxOut,
		p + "ff.linear_in": b.FFIn, p + "ff.linear_out": b.FFOut, p + "ff_context.linear_in": b.CtxFFIn, p + "ff_context.linear_out": b.CtxFFOut,
	}
}

func (b *flux2SingleBlock) linears(i int) map[string]*nn.Linear {
	p := "single_transformer_blocks." + strconv.Itoa(i) + ".attn."
	return map[string]*nn.Linear{p + "to_qkv_mlp_proj": b.QKVMLP, p + "to_out": b.Out}
}

func (m *Flux2Transformer) topLinears() map[string]*nn.Linear {
	ls := map[string]*nn.Linear{"x_embedder": m.XEmbed, "context_embedder": m.ContextEmbed,
		"time_guidance_embed.timestep_embedder.linear_1": m.TimeL1, "time_guidance_embed.timestep_embedder.linear_2": m.TimeL2,
		"double_stream_modulation_img.linear": m.ModImg, "double_stream_modulation_txt.linear": m.ModTxt,
		"single_stream_modulation.linear": m.ModSingle, "norm_out.linear": m.NormOut, "proj_out": m.ProjOut}
	if m.GuideL1 != nil {
		ls["time_guidance_embed.guidance_embedder.linear_1"], ls["time_guidance_embed.guidance_embedder.linear_2"] = m.GuideL1, m.GuideL2
	}
	return ls
}

// ApplyLoRA adds ad at strength (1 = as trained; the file's alpha / rank
// folds in) to the transformer's linears as a side path (nn.LoRA: F32
// low-rank product added to the base output, whatever the base weight's
// format: F32, BF16 storage, Mixed16, FP8 or GGUF-quantized). A streamed
// transformer applies it to each block as the block is built. Modules the
// model lacks are an error.
func (m *Flux2Transformer) ApplyLoRA(ad *FluxLoRA, strength float32) error {
	dev := m.ones.Device()
	known := map[string]bool{}
	for name := range m.topLinears() {
		known[name] = true
	}
	for i := range m.Cfg.NumLayers {
		for name := range (&flux2DoubleBlock{}).linears(i) {
			known[name] = true
		}
	}
	for i := range m.Cfg.NumSingleLayers {
		for name := range (&flux2SingleBlock{}).linears(i) {
			known[name] = true
		}
	}
	if err := ad.missing(func(n string) bool { return known[n] }, m.Cfg.NumLayers, m.Cfg.NumSingleLayers); err != nil {
		return err
	}
	if err := applyFluxLoRA(ad, strength, m.topLinears(), dev); err != nil {
		return err
	}
	if m.stream != nil {
		m.stream.loras = append(m.stream.loras, fluxLoRAUse{ad, strength})
		return nil
	}
	for i, b := range m.Double {
		if err := applyFluxLoRA(ad, strength, b.linears(i), dev); err != nil {
			return err
		}
	}
	for i, b := range m.Single {
		if err := applyFluxLoRA(ad, strength, b.linears(i), dev); err != nil {
			return err
		}
	}
	return nil
}

func (s *flux2Stream) applyLoRAs(lins map[string]*nn.Linear) error {
	for _, u := range s.loras {
		if err := applyFluxLoRA(u.ad, u.strength, lins, s.dev); err != nil {
			return err
		}
	}
	return nil
}

// ClearLoRAs removes every adapter ApplyLoRA added (FluxTransformer.ClearLoRAs).
func (m *Flux2Transformer) ClearLoRAs() {
	clearLoRAs(m.topLinears())
	if m.stream != nil {
		m.stream.loras = nil
		m.stream.double.Clear()
		m.stream.single.Clear()
		return
	}
	for i, b := range m.Double {
		clearLoRAs(b.linears(i))
	}
	for i, b := range m.Single {
		clearLoRAs(b.linears(i))
	}
}
