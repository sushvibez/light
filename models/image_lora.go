package models

import (
	"fmt"
	"regexp"
	"strconv"
	"strings"

	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/tensor"
)

// LoRAs for Z-Image, FLUX 3 Image Klein and Qwen-Image 2.1, in the layouts
// their LoRAs ship in on the Hub (header key names checked by range
// request, 2026-12-01), all read by parseLoRA as FLUX.1 / FLUX.2 LoRAs are
// and applied as nn.LoRA side paths:
//
// Z-Image (Turbo):
//   - ai-toolkit (most Hub files): "diffusion_model.layers.N.attention.to_q
//     .lora_A.weight", feed_forward.w1/2/3, adaLN_modulation.0, also
//     noise_refiner / context_refiner;
//   - kohya: "lora_unet_layers_0_attention_to_q.lora_down.weight" + alpha;
//   - ComfyUI / original names: attention.out (= to_out.0), a fused
//     attention.qkv (split in thirds), x_embedder / final_layer.*; dotted
//     "to.q" (Anime-Z); a file with both a fused and a split form uses the
//     split one (as diffusers' converter does);
//   - diffusers / PEFT.
//
// FLUX 3 Image Klein:
//   - diffusers / PEFT (SimpleTuner): transformer.mode_blocks.image.N.attn
//     .to_q, txt_mode_blocks, single_transformer_blocks, ...;
//   - ai-toolkit / ComfyUI BFL names: diffusion_model.content_mode_blocks
//     .image.N.q_proj / k_proj / v_proj / attn_out / mlp_in / mlp_out,
//     single_blocks.N.*, txt_mode_blocks.N.*, and the top-level emb_in.*,
//     txt_in, time_in, ref_time_in, *_stream_modulations.*.lin,
//     final_layer.image.* (its modulation's B halves swap, [shift, scale] →
//     [scale, shift], as the base conversion does);
//   - kohya spellings of either.
//
// Qwen-Image 2.1:
//   - diffusers / PEFT (also "lora.down / lora.up", ".default." keys of
//     DiffSynth): transformer_blocks.N.attn.to_q ... img_mlp.proj /
//     gate_layer / out, modulation.1, time_text_embed.*;
//   - ComfyUI / ai-toolkit under diffusion_model.: the same names, with the
//     fused img_mlp.gate_up (gate rows first) split onto gate_layer / proj;
//   - kohya: lora_unet_transformer_blocks_0_attn_to_q.
//
// Distillation extracts that carry weight differences (".diff",
// ".set_weight", "delta.") and DoRA / LoKr files are refused.

// LoadZImageLoRA reads a Z-Image LoRA safetensors file.
func LoadZImageLoRA(path string) (*FluxLoRA, error) { return loadFluxFamilyLoRA(path, zImageArch) }

// ParseZImageLoRA groups a Z-Image LoRA state dict by module; meta is the
// file's safetensors header metadata (nil: none).
func ParseZImageLoRA(ts map[string]*tensor.Tensor, meta map[string]string) (*FluxLoRA, error) {
	return parseLoRA(ts, meta, zImageArch)
}

// LoadFlux3LoRA reads a FLUX 3 Image Klein LoRA safetensors file.
func LoadFlux3LoRA(path string) (*FluxLoRA, error) { return loadFluxFamilyLoRA(path, flux3Arch) }

// ParseFlux3LoRA groups a FLUX 3 LoRA state dict by module.
func ParseFlux3LoRA(ts map[string]*tensor.Tensor, meta map[string]string) (*FluxLoRA, error) {
	return parseLoRA(ts, meta, flux3Arch)
}

// LoadQwenImage21LoRA reads a Qwen-Image 2.1 LoRA safetensors file.
func LoadQwenImage21LoRA(path string) (*FluxLoRA, error) {
	return loadFluxFamilyLoRA(path, qwenImage21Arch)
}

// ParseQwenImage21LoRA groups a Qwen-Image 2.1 LoRA state dict by module.
func ParseQwenImage21LoRA(ts map[string]*tensor.Tensor, meta map[string]string) (*FluxLoRA, error) {
	return parseLoRA(ts, meta, qwenImage21Arch)
}

// ---- Z-Image ----

var (
	zImageArch = loraArch{"Z-Image", zImageKohyaToDotted, zImageLoRATargets}

	reZIBlock  = regexp.MustCompile(`^(layers|noise_refiner|context_refiner)\.(\d+)\.(.+)$`)
	reZIBlockU = regexp.MustCompile(`^(layers|noise_refiner|context_refiner)_(\d+)_(.+)$`)
	reZIDotQKV = regexp.MustCompile(`\.to\.([qkv])$`)

	// zImageTop: Z-Image's top-level linears (patch 2, frame patch 1, the
	// one size Light runs) under their diffusers and original names.
	zImageTop = map[string]string{
		"all_x_embedder.2-1": "all_x_embedder.2-1", "all_final_layer.2-1.linear": "all_final_layer.2-1.linear",
		"all_final_layer.2-1.adaLN_modulation.1": "all_final_layer.2-1.adaLN_modulation.1",
		"t_embedder.mlp.0":                       "t_embedder.mlp.0", "t_embedder.mlp.2": "t_embedder.mlp.2", "cap_embedder.1": "cap_embedder.1",
		"x_embedder": "all_x_embedder.2-1", "final_layer.linear": "all_final_layer.2-1.linear",
		"final_layer.adaLN_modulation.1": "all_final_layer.2-1.adaLN_modulation.1",
	}
	zImageKohyaTop = kohyaTop(keySet(zImageTop))
)

func keySet(m map[string]string) map[string]bool {
	s := map[string]bool{}
	for k := range m {
		s[k] = true
	}
	return s
}

func zImageKohyaToDotted(m string) string {
	if sm := reZIBlockU.FindStringSubmatch(m); sm != nil {
		rest := strings.NewReplacer("attention_to_out_0", "attention.to_out.0", "attention_to_q", "attention.to_q",
			"attention_to_k", "attention.to_k", "attention_to_v", "attention.to_v", "attention_qkv", "attention.qkv",
			"attention_out", "attention.out", "feed_forward_w1", "feed_forward.w1", "feed_forward_w2", "feed_forward.w2",
			"feed_forward_w3", "feed_forward.w3", "adaLN_modulation_0", "adaLN_modulation.0").Replace(sm[3])
		return sm[1] + "." + sm[2] + "." + rest
	}
	if d, ok := zImageKohyaTop[m]; ok {
		return d
	}
	return m
}

func zImageLoRATargets(mod string) ([]string, []int) {
	if sm := reZIBlock.FindStringSubmatch(mod); sm != nil {
		p := sm[1] + "." + sm[2] + "."
		rest := reZIDotQKV.ReplaceAllString("."+sm[3], ".to_$1")[1:]
		switch rest {
		case "attention.qkv":
			return []string{p + "attention.to_q", p + "attention.to_k", p + "attention.to_v"}, []int{-1}
		case "attention.out":
			return []string{p + "attention.to_out.0"}, nil
		case "attention.to_q", "attention.to_k", "attention.to_v", "attention.to_out.0",
			"feed_forward.w1", "feed_forward.w2", "feed_forward.w3", "adaLN_modulation.0":
			return []string{p + rest}, nil
		}
		return nil, nil
	}
	if d, ok := zImageTop[mod]; ok {
		return []string{d}, nil
	}
	return nil, nil
}

// loraLinears names every linear as the diffusers checkpoint does.
func (m *ZImageTransformer) loraLinears() map[string]*nn.Linear {
	ls := map[string]*nn.Linear{}
	key := fmt.Sprintf("%d-%d", m.Cfg.patch(), m.Cfg.FPatchSizes[0])
	ls["all_x_embedder."+key] = m.XEmbed
	ls["all_final_layer."+key+".linear"] = m.FinalLinear
	ls["all_final_layer."+key+".adaLN_modulation.1"] = m.FinalMod
	ls["t_embedder.mlp.0"], ls["t_embedder.mlp.2"], ls["cap_embedder.1"] = m.TimeL1, m.TimeL2, m.CapLinear
	for _, g := range []struct {
		p  string
		bs []*zImageBlock
	}{{"noise_refiner", m.NoiseRefiner}, {"context_refiner", m.CtxRefiner}, {"layers", m.Layers}} {
		for i, b := range g.bs {
			p := g.p + "." + strconv.Itoa(i) + "."
			ls[p+"attention.to_q"], ls[p+"attention.to_k"], ls[p+"attention.to_v"] = b.Attn.Q, b.Attn.K, b.Attn.V
			ls[p+"attention.to_out.0"] = b.Out
			ls[p+"feed_forward.w1"], ls[p+"feed_forward.w2"], ls[p+"feed_forward.w3"] = b.W1, b.W2, b.W3
			if b.Mod != nil {
				ls[p+"adaLN_modulation.0"] = b.Mod
			}
		}
	}
	return ls
}

// ApplyLoRA adds ad at strength (1 = as trained; the file's alpha / rank
// folds in) to the transformer's linears as a side path (nn.LoRA, whatever
// the base weight's format: F32, BF16 storage, Mixed16 or FP8). Modules
// the model lacks are an error.
func (m *ZImageTransformer) ApplyLoRA(ad *FluxLoRA, strength float32) error {
	return applyLoRAAll(ad, strength, m.loraLinears(), m.ones, fmt.Sprintf("%d layers, %d refiner blocks", len(m.Layers), len(m.NoiseRefiner)))
}

// ClearLoRAs removes every adapter ApplyLoRA added.
func (m *ZImageTransformer) ClearLoRAs() { clearLoRAs(m.loraLinears()) }

// applyLoRAAll applies ad to a resident model whose linears are lins; ref
// is any tensor on the model's device.
func applyLoRAAll(ad *FluxLoRA, strength float32, lins map[string]*nn.Linear, ref *tensor.Tensor, desc string) error {
	if err := ad.missingIn(func(n string) bool { return lins[n] != nil }, desc); err != nil {
		return err
	}
	return applyFluxLoRA(ad, strength, lins, ref.Device())
}

// ---- FLUX 3 ----

var (
	flux3Arch = loraArch{"FLUX 3", flux3KohyaToDotted, flux3LoRATargets}

	reF3Mode    = regexp.MustCompile(`^(?:content_mode_blocks|mode_blocks)\.(image_cond|image)\.(\d+)\.(.+)$`)
	reF3Seq     = regexp.MustCompile(`^(txt_mode_blocks|single_blocks|single_transformer_blocks)\.(\d+)\.(.+)$`)
	reF3ModeU   = regexp.MustCompile(`^(content_mode_blocks|mode_blocks)_(image_cond|image)_(\d+)_(.+)$`)
	reF3SeqU    = regexp.MustCompile(`^(txt_mode_blocks|single_blocks|single_transformer_blocks)_(\d+)_(.+)$`)
	flux3BlockR = map[string]string{"q_proj": "attn.to_q", "k_proj": "attn.to_k", "v_proj": "attn.to_v",
		"attn_out": "attn.to_out.0", "mlp_in": "ff.linear_in", "mlp_out": "ff.linear_out",
		"attn.to_q": "attn.to_q", "attn.to_k": "attn.to_k", "attn.to_v": "attn.to_v", "attn.to_out.0": "attn.to_out.0",
		"ff.linear_in": "ff.linear_in", "ff.linear_out": "ff.linear_out"}
	flux3Top = map[string]string{
		"timestep_embedder.linear_1": "timestep_embedder.linear_1", "timestep_embedder.linear_2": "timestep_embedder.linear_2",
		"target_timestep_embedder.linear_1": "target_timestep_embedder.linear_1", "target_timestep_embedder.linear_2": "target_timestep_embedder.linear_2",
		"x_embedders.image": "x_embedders.image", "x_embedders.image_cond": "x_embedders.image_cond",
		"context_embedder": "context_embedder", "norm_out.linear": "norm_out.linear", "proj_out": "proj_out",
		"time_in.in_layer": "timestep_embedder.linear_1", "time_in.out_layer": "timestep_embedder.linear_2",
		"ref_time_in.in_layer": "target_timestep_embedder.linear_1", "ref_time_in.out_layer": "target_timestep_embedder.linear_2",
		"emb_in.image": "x_embedders.image", "emb_in.image_cond": "x_embedders.image_cond", "txt_in": "context_embedder",
		"final_layer.image.linear": "proj_out", "final_layer.image.adaLN_modulation.1": "norm_out.linear",
	}
	flux3KohyaTop map[string]string
)

func init() {
	for _, mode := range []string{"image", "image_cond", "txt"} {
		for _, kind := range []string{"early", "single"} {
			d := kind + "_stream_modulations." + mode + ".linear"
			flux3Top[d], flux3Top[kind+"_stream_modulations."+mode+".lin"] = d, d
		}
	}
	flux3KohyaTop = kohyaTop(keySet(flux3Top))
}

func flux3KohyaToDotted(m string) string {
	rest := strings.NewReplacer("attn_to_out_0", "attn.to_out.0", "attn_to_q", "attn.to_q", "attn_to_k", "attn.to_k",
		"attn_to_v", "attn.to_v", "ff_linear_in", "ff.linear_in", "ff_linear_out", "ff.linear_out")
	if sm := reF3ModeU.FindStringSubmatch(m); sm != nil {
		return sm[1] + "." + sm[2] + "." + sm[3] + "." + rest.Replace(sm[4])
	}
	if sm := reF3SeqU.FindStringSubmatch(m); sm != nil {
		return sm[1] + "." + sm[2] + "." + rest.Replace(sm[3])
	}
	if d, ok := flux3KohyaTop[m]; ok {
		return d
	}
	return m
}

func flux3LoRATargets(mod string) ([]string, []int) {
	if sm := reF3Mode.FindStringSubmatch(mod); sm != nil {
		if r, ok := flux3BlockR[sm[3]]; ok {
			return []string{"mode_blocks." + sm[1] + "." + sm[2] + "." + r}, nil
		}
		return nil, nil
	}
	if sm := reF3Seq.FindStringSubmatch(mod); sm != nil {
		r, ok := flux3BlockR[sm[3]]
		if !ok {
			return nil, nil
		}
		p := sm[1]
		if p == "single_blocks" {
			p = "single_transformer_blocks"
		}
		return []string{p + "." + sm[2] + "." + r}, nil
	}
	if d, ok := flux3Top[mod]; ok {
		if mod == "final_layer.image.adaLN_modulation.1" {
			return []string{d}, []int{-3} // [shift, scale] → [scale, shift]
		}
		return []string{d}, nil
	}
	return nil, nil
}

func (b *flux3Block) loraLinears(p string, ls map[string]*nn.Linear) {
	ls[p+"attn.to_q"], ls[p+"attn.to_k"], ls[p+"attn.to_v"] = b.Attn.Q, b.Attn.K, b.Attn.V
	ls[p+"attn.to_out.0"], ls[p+"ff.linear_in"], ls[p+"ff.linear_out"] = b.Out, b.FFIn, b.FFOut
}

func (m *Flux3Transformer) loraLinears() map[string]*nn.Linear {
	ls := map[string]*nn.Linear{"timestep_embedder.linear_1": m.TimeL1, "timestep_embedder.linear_2": m.TimeL2,
		"x_embedders.image": m.XEmbed, "x_embedders.image_cond": m.CondEmbed, "context_embedder": m.ContextEmbed,
		"norm_out.linear": m.NormOut, "proj_out": m.ProjOut}
	if m.TargetL1 != nil {
		ls["target_timestep_embedder.linear_1"], ls["target_timestep_embedder.linear_2"] = m.TargetL1, m.TargetL2
	}
	for i, name := range []string{"image", "image_cond", "txt"} {
		ls["early_stream_modulations."+name+".linear"], ls["single_stream_modulations."+name+".linear"] = m.EarlyMod[i], m.SingleMod[i]
	}
	for i := range m.ModeImg {
		n := strconv.Itoa(i) + "."
		m.ModeImg[i].loraLinears("mode_blocks.image."+n, ls)
		m.ModeCond[i].loraLinears("mode_blocks.image_cond."+n, ls)
		m.ModeTxt[i].loraLinears("txt_mode_blocks."+n, ls)
	}
	for i, b := range m.Single {
		b.loraLinears("single_transformer_blocks."+strconv.Itoa(i)+".", ls)
	}
	return ls
}

// ApplyLoRA is ZImageTransformer.ApplyLoRA for FLUX 3.
func (m *Flux3Transformer) ApplyLoRA(ad *FluxLoRA, strength float32) error {
	return applyLoRAAll(ad, strength, m.loraLinears(), m.ones, fmt.Sprintf("%d per-mode, %d single blocks", len(m.ModeImg), len(m.Single)))
}

// ClearLoRAs removes every adapter ApplyLoRA added.
func (m *Flux3Transformer) ClearLoRAs() { clearLoRAs(m.loraLinears()) }

// ---- Qwen-Image 2.1 ----

var (
	qwenImage21Arch = loraArch{"Qwen-Image 2.1", qwenImage21KohyaToDotted, qwenImage21LoRATargets}

	reQIBlock  = regexp.MustCompile(`^transformer_blocks\.(\d+)\.(.+)$`)
	reQIBlockU = regexp.MustCompile(`^transformer_blocks_(\d+)_(.+)$`)
	qwenTop    = map[string]bool{"time_text_embed.timestep_embedder.linear_1": true, "time_text_embed.timestep_embedder.linear_2": true,
		"txt_in.in_layer": true, "txt_in.out_layer": true, "img_in": true, "modulation.1": true, "norm_out.linear": true, "proj_out": true}
	qwenKohyaTop = kohyaTop(qwenTop)
)

func qwenImage21KohyaToDotted(m string) string {
	if sm := reQIBlockU.FindStringSubmatch(m); sm != nil {
		rest := strings.NewReplacer("attn_to_out_0", "attn.to_out.0", "attn_to_q", "attn.to_q", "attn_to_k", "attn.to_k",
			"attn_to_v", "attn.to_v", "img_mlp_gate_layer", "img_mlp.gate_layer", "img_mlp_gate_up", "img_mlp.gate_up",
			"img_mlp_proj", "img_mlp.proj", "img_mlp_out", "img_mlp.out").Replace(sm[2])
		return "transformer_blocks." + sm[1] + "." + rest
	}
	if d, ok := qwenKohyaTop[m]; ok {
		return d
	}
	return m
}

func qwenImage21LoRATargets(mod string) ([]string, []int) {
	if sm := reQIBlock.FindStringSubmatch(mod); sm != nil {
		p := "transformer_blocks." + sm[1] + "."
		switch sm[2] {
		case "img_mlp.gate_up": // ComfyUI's fused SwiGLU input, gate rows first
			return []string{p + "img_mlp.gate_layer", p + "img_mlp.proj"}, []int{-4}
		case "attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0", "img_mlp.proj", "img_mlp.gate_layer", "img_mlp.out":
			return []string{mod}, nil
		}
		return nil, nil
	}
	if qwenTop[mod] {
		return []string{mod}, nil
	}
	return nil, nil
}

func (m *QwenImage21Transformer) loraLinears() map[string]*nn.Linear {
	ls := map[string]*nn.Linear{"time_text_embed.timestep_embedder.linear_1": m.TimeL1, "time_text_embed.timestep_embedder.linear_2": m.TimeL2,
		"txt_in.in_layer": m.TxtIn, "txt_in.out_layer": m.TxtOut, "img_in": m.ImgIn, "modulation.1": m.Modulation,
		"norm_out.linear": m.NormOut, "proj_out": m.ProjOut}
	for i, b := range m.Blocks {
		p := "transformer_blocks." + strconv.Itoa(i) + "."
		ls[p+"attn.to_q"], ls[p+"attn.to_k"], ls[p+"attn.to_v"], ls[p+"attn.to_out.0"] = b.Attn.Q, b.Attn.K, b.Attn.V, b.Out
		ls[p+"img_mlp.proj"], ls[p+"img_mlp.gate_layer"], ls[p+"img_mlp.out"] = b.Proj, b.Gate, b.Down
	}
	return ls
}

// ApplyLoRA is ZImageTransformer.ApplyLoRA for Qwen-Image 2.1.
func (m *QwenImage21Transformer) ApplyLoRA(ad *FluxLoRA, strength float32) error {
	return applyLoRAAll(ad, strength, m.loraLinears(), m.ones, fmt.Sprintf("%d blocks", len(m.Blocks)))
}

// ClearLoRAs removes every adapter ApplyLoRA added.
func (m *QwenImage21Transformer) ClearLoRAs() { clearLoRAs(m.loraLinears()) }

// ---- Qwen-Image (the Edit 2509 / 2511 transformer, run as FluxTransformer) ----

var (
	qwenImageEditArch = loraArch{"Qwen-Image-Edit", qwenEditKohyaToDotted, qwenEditLoRATargets}

	// qwenEditBlock maps a block linear's Qwen-Image (diffusers) name to the
	// FluxTransformer name its weight loads under (qwenImageFluxNames).
	qwenEditBlock = map[string]string{
		"attn.to_q": "attn.to_q", "attn.to_k": "attn.to_k", "attn.to_v": "attn.to_v", "attn.to_out.0": "attn.to_out.0",
		"attn.add_q_proj": "attn.add_q_proj", "attn.add_k_proj": "attn.add_k_proj", "attn.add_v_proj": "attn.add_v_proj",
		"attn.to_add_out":    "attn.to_add_out",
		"img_mlp.net.0.proj": "ff.net.0.proj", "img_mlp.net.2": "ff.net.2",
		"txt_mlp.net.0.proj": "ff_context.net.0.proj", "txt_mlp.net.2": "ff_context.net.2",
		"img_mod.1": "norm1.linear", "txt_mod.1": "norm1_context.linear",
	}
	qwenEditKohyaBlock = kohyaTop(keySet(qwenEditBlock))
	// qwenEditTop: the top-level linears, Qwen-Image name -> FluxTransformer's.
	qwenEditTop = map[string]string{
		"img_in": "x_embedder", "txt_in": "context_embedder", "proj_out": "proj_out", "norm_out.linear": "norm_out.linear",
		"time_text_embed.timestep_embedder.linear_1": "time_text_embed.timestep_embedder.linear_1",
		"time_text_embed.timestep_embedder.linear_2": "time_text_embed.timestep_embedder.linear_2",
	}
	qwenEditKohyaTop = kohyaTop(keySet(qwenEditTop))
)

// LoadQwenImageEditLoRA reads a Qwen-Image LoRA (diffusers / PEFT, kohya or
// ComfyUI names; e.g. lightx2v's Qwen-Image-Edit-2511-Lightning) for the
// Qwen-Image-Edit transformer, which Light runs as a FluxTransformer.
func LoadQwenImageEditLoRA(path string) (*FluxLoRA, error) {
	return loadFluxFamilyLoRA(path, qwenImageEditArch)
}

// ParseQwenImageEditLoRA groups a Qwen-Image-Edit LoRA state dict by module.
func ParseQwenImageEditLoRA(ts map[string]*tensor.Tensor, meta map[string]string) (*FluxLoRA, error) {
	return parseLoRA(ts, meta, qwenImageEditArch)
}

func qwenEditKohyaToDotted(m string) string {
	if sm := reQIBlockU.FindStringSubmatch(m); sm != nil {
		if d, ok := qwenEditKohyaBlock[sm[2]]; ok {
			return "transformer_blocks." + sm[1] + "." + d
		}
		return m
	}
	if d, ok := qwenEditKohyaTop[m]; ok {
		return d
	}
	return m
}

func qwenEditLoRATargets(mod string) ([]string, []int) {
	if sm := reQIBlock.FindStringSubmatch(mod); sm != nil {
		if d, ok := qwenEditBlock[sm[2]]; ok {
			return []string{"transformer_blocks." + sm[1] + "." + d}, nil
		}
		return nil, nil
	}
	if d, ok := qwenEditTop[mod]; ok {
		return []string{d}, nil
	}
	return nil, nil
}
