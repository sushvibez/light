package models

import (
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"os"

	"github.com/sushvibez/light/hub"
)

// Diffusers configs for the Stable Diffusion family, read from a pipeline's
// component folders so any SD 1.x / SDXL checkpoint (and the tiny random
// test pipelines) loads with its own shapes.

// intOrList is a config value diffusers accepts as one int (for every
// level) or one per level.
type intOrList []int

func (v *intOrList) UnmarshalJSON(b []byte) error {
	if string(b) == "null" {
		*v = nil
		return nil
	}
	var n int
	if err := json.Unmarshal(b, &n); err == nil {
		*v = intOrList{n}
		return nil
	}
	var l []int
	if err := json.Unmarshal(b, &l); err != nil {
		return err
	}
	*v = l
	return nil
}

// at is the value at level i of n (a single value repeats).
func (v intOrList) at(i int) int {
	if len(v) == 1 {
		return v[0]
	}
	return v[i]
}

// sdUNetJSON is UNet2DConditionModel's / ControlNetModel's config.json.
type sdUNetJSON struct {
	InChannels         int       `json:"in_channels"`
	OutChannels        int       `json:"out_channels"`
	BlockOut           []int     `json:"block_out_channels"`
	LayersPerBlock     int       `json:"layers_per_block"`
	AttentionHeadDim   intOrList `json:"attention_head_dim"`
	NumAttentionHeads  intOrList `json:"num_attention_heads"`
	CrossAttentionDim  int       `json:"cross_attention_dim"`
	DownBlockTypes     []string  `json:"down_block_types"`
	TransformerLayers  intOrList `json:"transformer_layers_per_block"`
	AdditionEmbedType  *string   `json:"addition_embed_type"`
	AdditionTimeDim    int       `json:"addition_time_embed_dim"`
	ProjClassEmbedsDim int       `json:"projection_class_embeddings_input_dim"`
	NormNumGroups      int       `json:"norm_num_groups"`
	TimeEmbeddingDim   *int      `json:"time_embedding_dim"`
	ClassEmbedType     *string   `json:"class_embed_type"`
	MidBlockType       *string   `json:"mid_block_type"`
	EncoderHidProj     *string   `json:"encoder_hid_dim_type"`
	// ControlNetModel
	CondEmbedOut     []int  `json:"conditioning_embedding_out_channels"`
	CondChannels     int    `json:"conditioning_channels"`
	CondChannelOrder string `json:"controlnet_conditioning_channel_order"`
	GlobalPool       bool   `json:"global_pool_conditions"`
}

// config maps the JSON to an SDUNetConfig.
func (j sdUNetJSON) config() (SDUNetConfig, error) {
	L := len(j.BlockOut)
	if L < 2 {
		return SDUNetConfig{}, fmt.Errorf("unet config: block_out_channels %v", j.BlockOut)
	}
	if j.NormNumGroups != 0 && j.NormNumGroups != 32 {
		return SDUNetConfig{}, fmt.Errorf("unet config: norm_num_groups %d not supported (32)", j.NormNumGroups)
	}
	if j.ClassEmbedType != nil || j.EncoderHidProj != nil {
		return SDUNetConfig{}, fmt.Errorf("unet config: class / encoder_hid embeddings not supported")
	}
	if j.MidBlockType != nil && *j.MidBlockType != "UNetMidBlock2DCrossAttn" {
		return SDUNetConfig{}, fmt.Errorf("unet config: mid_block_type %s not supported", *j.MidBlockType)
	}
	c := SDUNetConfig{InChannels: j.InChannels, OutChannels: j.OutChannels, BlockOutChannels: j.BlockOut,
		LayersPerBlock: j.LayersPerBlock, CrossAttentionDim: j.CrossAttentionDim, TimeEmbDim: 4 * j.BlockOut[0],
		NormGroups: 32}
	if c.LayersPerBlock == 0 {
		c.LayersPerBlock = 2
	}
	if j.TimeEmbeddingDim != nil {
		c.TimeEmbDim = *j.TimeEmbeddingDim
	}
	// diffusers' naming quirk: num_attention_heads falls back to
	// attention_head_dim, and either is the head count per level.
	heads := j.NumAttentionHeads
	if len(heads) == 0 {
		heads = j.AttentionHeadDim
	}
	if len(heads) == 0 {
		heads = intOrList{8}
	}
	for i := range L {
		c.Heads = append(c.Heads, heads.at(i))
		depth := 1
		if len(j.TransformerLayers) > 0 {
			depth = j.TransformerLayers.at(i)
		}
		c.TransformerDepth = append(c.TransformerDepth, depth)
		ca := i < L-1
		if len(j.DownBlockTypes) == L {
			switch j.DownBlockTypes[i] {
			case "CrossAttnDownBlock2D":
				ca = true
			case "DownBlock2D":
				ca = false
			default:
				return SDUNetConfig{}, fmt.Errorf("unet config: down block %s not supported", j.DownBlockTypes[i])
			}
		}
		c.CrossAttn = append(c.CrossAttn, ca)
	}
	if j.AdditionEmbedType != nil {
		if *j.AdditionEmbedType != "text_time" {
			return SDUNetConfig{}, fmt.Errorf("unet config: addition_embed_type %s not supported", *j.AdditionEmbedType)
		}
		c.AddEmbedDim, c.AddTimeDim = j.ProjClassEmbedsDim, j.AdditionTimeDim
	}
	return c, nil
}

// readRepoJSON reads repo's file into v.
func readRepoJSON(repo, file string, v any) error {
	p, err := hub.Download(repo, "main", file)
	if err != nil {
		return err
	}
	raw, err := os.ReadFile(p)
	if err != nil {
		return err
	}
	if err := json.Unmarshal(raw, v); err != nil {
		return fmt.Errorf("%s: %w", file, err)
	}
	return nil
}

// sdUNetConfigFromRepo reads <subdir>/config.json (fallback: def when the
// repo has none).
func sdUNetConfigFromRepo(repo, subdir string, def SDUNetConfig) (SDUNetConfig, sdUNetJSON, error) {
	var j sdUNetJSON
	if err := readRepoJSON(repo, subdir+"/config.json", &j); err != nil {
		if repoNotFound(err) {
			return def, j, nil
		}
		return SDUNetConfig{}, j, err
	}
	c, err := j.config()
	return c, j, err
}

// sdVAEJSON is AutoencoderKL's config.json.
type sdVAEJSON struct {
	LatentChannels   int      `json:"latent_channels"`
	BlockOut         []int    `json:"block_out_channels"`
	LayersPerBlock   int      `json:"layers_per_block"`
	NormNumGroups    int      `json:"norm_num_groups"`
	ScalingFactor    *float32 `json:"scaling_factor"`
	UsePostQuantConv *bool    `json:"use_post_quant_conv"`
	UseQuantConv     *bool    `json:"use_quant_conv"`
}

// sdVAEConfigFromRepo reads vae/config.json: the decoder / encoder layout,
// whether the encoder has quant_conv, and the scaling factor (def's layout
// and defScale when the repo has no config).
func sdVAEConfigFromRepo(repo string, defScale float32) (VAEDecoderConfig, bool, float32, error) {
	return sdVAEConfigAt(repo, "vae/config.json", defScale)
}

// sdVAEConfigAt is sdVAEConfigFromRepo for the config file at file.
func sdVAEConfigAt(repo, file string, defScale float32) (VAEDecoderConfig, bool, float32, error) {
	var j sdVAEJSON
	if err := readRepoJSON(repo, file, &j); err != nil {
		if repoNotFound(err) {
			return VAEDecoderSD15(), true, defScale, nil
		}
		return VAEDecoderConfig{}, false, 0, err
	}
	if j.NormNumGroups != 0 && j.NormNumGroups != 32 {
		return VAEDecoderConfig{}, false, 0, fmt.Errorf("vae config: norm_num_groups %d not supported (32)", j.NormNumGroups)
	}
	c := VAEDecoderConfig{LatentChannels: j.LatentChannels, BlockOut: j.BlockOut, LayersPerBlock: j.LayersPerBlock,
		PostQuantConv: j.UsePostQuantConv == nil || *j.UsePostQuantConv}
	if c.LatentChannels == 0 {
		c.LatentChannels = 4
	}
	if c.LayersPerBlock == 0 {
		c.LayersPerBlock = 1
	}
	scale := defScale
	if j.ScalingFactor != nil {
		scale = *j.ScalingFactor
	}
	return c, j.UseQuantConv == nil || *j.UseQuantConv, scale, nil
}

// clipTextJSON is transformers' CLIPTextConfig.
type clipTextJSON struct {
	Architectures []string `json:"architectures"`
	VocabSize     int      `json:"vocab_size"`
	MaxPosition   int      `json:"max_position_embeddings"`
	HiddenSize    int      `json:"hidden_size"`
	Intermediate  int      `json:"intermediate_size"`
	NumLayers     int      `json:"num_hidden_layers"`
	NumHeads      int      `json:"num_attention_heads"`
	ProjectionDim int      `json:"projection_dim"`
	Eps           float64  `json:"layer_norm_eps"`
	Act           string   `json:"hidden_act"`
}

func (c clipTextJSON) config() (CLIPTextConfig, error) {
	if c.Act != "quick_gelu" && c.Act != "gelu" {
		return CLIPTextConfig{}, fmt.Errorf("clip: hidden_act %q not supported (quick_gelu, gelu)", c.Act)
	}
	cfg := CLIPTextConfig{VocabSize: c.VocabSize, MaxPosition: c.MaxPosition, HiddenSize: c.HiddenSize,
		NumLayers: c.NumLayers, NumHeads: c.NumHeads, ProjectionDim: c.ProjectionDim, IntermediateSize: c.Intermediate,
		LayerNormEps: c.Eps, UseQuickGELU: c.Act == "quick_gelu"}
	for _, a := range c.Architectures {
		if a == "CLIPTextModelWithProjection" {
			cfg.WithProjection = true
		}
	}
	return cfg, nil
}

// clipTextConfigFromRepo reads <subdir>/config.json (def without one).
func clipTextConfigFromRepo(repo, subdir string, def CLIPTextConfig) (CLIPTextConfig, error) {
	var j clipTextJSON
	if err := readRepoJSON(repo, subdir+"/config.json", &j); err != nil {
		if repoNotFound(err) {
			return def, nil
		}
		return CLIPTextConfig{}, err
	}
	return j.config()
}

// sdForceZeros is the pipeline's force_zeros_for_empty_prompt (SDXL:
// default true — an empty negative prompt is all-zero embeddings, not the
// encoded "").
func sdForceZeros(repo string) bool {
	var idx struct {
		ForceZeros *bool `json:"force_zeros_for_empty_prompt"`
	}
	if err := readRepoJSON(repo, "model_index.json", &idx); err != nil || idx.ForceZeros == nil {
		return true
	}
	return *idx.ForceZeros
}

// repoNotFound reports a 404 from the Hub or a file missing from a local
// pipeline folder.
func repoNotFound(err error) bool {
	var he *hub.HTTPError
	return errors.As(err, &he) && he.Status == http.StatusNotFound
}
