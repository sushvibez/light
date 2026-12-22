package models

import (
	"encoding/json"
	"fmt"
	"image"
	"os"
	"path/filepath"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/tensor"
)

// PaliGemma 1 / 2 (model_type paligemma): a SigLIP tower without its
// pooling head, its last hidden state (post_layernorm) through one linear
// projector to the Gemma 1 / Gemma 2 width, the rows scattered unscaled
// over the "<image>" tokens of the scaled embeddings, then the Gemma
// decoder as a prefix LM: the image and the prompt attend each other both
// ways (Gemma3.ForwardEmbeds with prefix), the reply causally. The prompt
// is image_seq_length "<image>" tokens per image, <bos>, the text, "\n"
// (PaliGemmaProcessor). transformers numbers the positions from 1; RoPE
// only sees position differences, so Light's 0-based positions give the
// same attention.

// PaliGemmaVision is a PaliGemma checkpoint's vision tower and projector.
type PaliGemmaVision struct {
	Tower        *VisionTower
	Proj         *nn.Linear
	Proc         ImageProcessorConfig
	ImageTokenID int64
	NumTokens    int // image_seq_length: (image_size / patch_size)²
	dev          device.Device
}

// LoadPaliGemmaVisionFromHF loads the SigLIP tower and projector of a
// paligemma checkpoint at F32 on dev, with its image processor
// (preprocessor_config.json over SiglipImageProcessor's defaults).
func LoadPaliGemmaVisionFromHF(repo string, dev device.Device) (*PaliGemmaVision, error) {
	path, err := hub.Download(repo, "main", "config.json")
	if err != nil {
		return nil, err
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var c struct {
		ModelType    string          `json:"model_type"`
		ImageToken   *int64          `json:"image_token_index"`
		ImageTokenID *int64          `json:"image_token_id"`
		Vision       json.RawMessage `json:"vision_config"`
	}
	if err := json.Unmarshal(raw, &c); err != nil {
		return nil, fmt.Errorf("paligemma: config.json: %w", err)
	}
	if c.ModelType != "paligemma" {
		return nil, fmt.Errorf("paligemma: model_type %q", c.ModelType)
	}
	m := &PaliGemmaVision{ImageTokenID: 256000, dev: dev}
	if c.ImageTokenID != nil {
		m.ImageTokenID = *c.ImageTokenID
	} else if c.ImageToken != nil {
		m.ImageTokenID = *c.ImageToken
	}
	// SiglipVisionConfig's defaults under PaliGemmaConfig's.
	vc := vtTowerConfig{HiddenSize: 1152, IntermediateSize: 4096, NumLayers: 27, NumHeads: 16, ImageSize: 224,
		PatchSize: 14, NumChannels: 3, LayerNormEps: 1e-6, HiddenAct: "gelu_pytorch_tanh"}
	if len(c.Vision) > 0 {
		vc.HiddenSize, vc.IntermediateSize, vc.NumLayers, vc.NumHeads = 768, 3072, 12, 12
		vc.PatchSize = 16
		if err := json.Unmarshal(c.Vision, &vc); err != nil {
			return nil, fmt.Errorf("paligemma: vision_config: %w", err)
		}
	}
	no := false
	vc.VisionUseHead = &no // PaliGemma reads last_hidden_state
	all, err := loadSafetensorsAuto(repo)
	if err != nil {
		return nil, fmt.Errorf("paligemma: %w", err)
	}
	l := &idolLoader{hf: vlmVisionTensors(all), dev: dev}
	if m.Tower, err = loadVisionTower(l, vc, true, "vision_tower.", dev); err != nil {
		return nil, fmt.Errorf("paligemma: %w", err)
	}
	m.Proj = l.linear("multi_modal_projector.linear")
	if l.err != nil {
		return nil, fmt.Errorf("paligemma: %w", l.err)
	}
	g := vc.ImageSize / vc.PatchSize
	m.NumTokens = g * g
	m.Proc = DefaultImageProcessor("siglip")
	m.Proc.Size = map[string]int{"height": vc.ImageSize, "width": vc.ImageSize}
	if p, err := hub.Download(repo, "main", "preprocessor_config.json"); err == nil {
		if m.Proc, err = LoadImageProcessor(filepath.Dir(p), "siglip"); err != nil {
			return nil, err
		}
	}
	return m, nil
}

// Preprocess is SiglipImageProcessor (transformers 5's torchvision
// backend): a bicubic resize to the tower's square size, normalised.
func (m *PaliGemmaVision) Preprocess(img image.Image) (*ProcessedImage, error) {
	p, err := PreprocessImage(img, m.Proc)
	if err != nil {
		return nil, err
	}
	if s := m.Tower.Cfg.ImageSize; p.H != s || p.W != s {
		return nil, fmt.Errorf("paligemma: processed image %dx%d, the tower takes %dx%d", p.W, p.H, s, s)
	}
	return p, nil
}

// Features returns an image's NumTokens rows at the text width.
func (m *PaliGemmaVision) Features(p *ProcessedImage) (*tensor.Tensor, error) {
	px, err := tensor.New(p.Pixels, []int{1, 3, p.H, p.W}, m.dev)
	if err != nil {
		return nil, err
	}
	out, err := m.Tower.Forward(px, false)
	if err != nil {
		return nil, err
	}
	o := &iop{}
	x := o.lin(m.Proj, out.Last)
	if o.err != nil {
		return nil, o.err
	}
	return o.reshape(x, x.Dim(1), x.Dim(2)), o.err
}

// PaliGemmaPrompt is the token ids PaliGemmaProcessor makes of a prompt
// with n images: n · NumTokens image tokens, <bos>, the text's tokens
// (text already ends in "\n"), from encode (special tokens not parsed).
func (m *PaliGemmaVision) PaliGemmaPrompt(n int, bos int64, text []int64) []int64 {
	out := make([]int64, 0, n*m.NumTokens+1+len(text))
	for range n * m.NumTokens {
		out = append(out, m.ImageTokenID)
	}
	out = append(out, bos)
	return append(out, text...)
}
