package models

import (
	"encoding/json"
	"fmt"
	"os"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/tokenizer"
)

// LoadSDXLFromHF loads SDXL base from the Hub (fp16 variant files): both
// text encoders at F32, the UNet at wdt (BF16 recommended: 5.2 GB), the VAE
// decoder at F32. ~9 GB on the card at BF16 with the 1024² activations.
func LoadSDXLFromHF(repo string, wdt dtype.DType, dev device.Device) (*StableDiffusionXL, error) {
	if err := sdWeightDType(wdt, dev); err != nil {
		return nil, err
	}
	if repo == "" {
		repo = SDXLRepo
	}
	tok1, err := loadCLIPTokenizerDir(repo, "tokenizer")
	if err != nil {
		return nil, err
	}
	tok2, err := loadCLIPTokenizerDir(repo, "tokenizer_2")
	if err != nil {
		return nil, err
	}
	te1, err := loadCLIPTextVariant(repo, "text_encoder", "fp16", CLIPTextSDXL1(), dev)
	if err != nil {
		return nil, fmt.Errorf("text encoder 1: %w", err)
	}
	te2, err := loadCLIPTextVariant(repo, "text_encoder_2", "fp16", CLIPTextSDXL2(), dev)
	if err != nil {
		return nil, fmt.Errorf("text encoder 2: %w", err)
	}
	unet, err := loadSDUNetRepo(repo, "unet", "fp16", SDUNetSDXL(), wdt, dev)
	if err != nil {
		return nil, fmt.Errorf("unet: %w", err)
	}
	vae, enc, vs, err := loadSDVAERepo(repo, "fp16", SDXLScalingFactor, dtype.F32, dev)
	if err != nil {
		return nil, fmt.Errorf("vae: %w", err)
	}
	sc, err := sdSamplerConfigFromRepo(repo)
	if err != nil {
		return nil, fmt.Errorf("scheduler: %w", err)
	}
	return &StableDiffusionXL{Sampler: sc,
		TextEncoder1: te1, TextEncoder2: te2, Tokenizer1: tok1, Tokenizer2: tok2,
		Pad2: clipPadID(repo, "tokenizer_2", tok2, 0),
		UNet: unet, VAE: vae, Encoder: enc, Scheduler: NewDDIMScheduler(30),
		ScalingFactor: vs.scale, LatentScale: vs.factor, ForceZeros: sdForceZeros(repo),
	}, nil
}

// clipPadID is the tokenizer's pad token id (special_tokens_map.json, or
// tokenizer_config.json as transformers v5 writes it alone; def when
// neither says).
func clipPadID(repo, subdir string, tok *tokenizer.CLIPTokenizer, def int32) int32 {
	var m struct {
		Pad json.RawMessage `json:"pad_token"`
	}
	if err := readRepoJSON(repo, subdir+"/special_tokens_map.json", &m); err != nil || m.Pad == nil {
		m.Pad = nil
		if err := readRepoJSON(repo, subdir+"/tokenizer_config.json", &m); err != nil || m.Pad == nil {
			return def
		}
	}
	var s string
	if json.Unmarshal(m.Pad, &s) != nil {
		var o struct {
			Content string `json:"content"`
		}
		if json.Unmarshal(m.Pad, &o) != nil {
			return def
		}
		s = o.Content
	}
	if id, ok := tok.TokenID(s); ok {
		return id
	}
	return def
}

func loadCLIPTokenizerDir(repo, subdir string) (*tokenizer.CLIPTokenizer, error) {
	vocabPath, err := hub.Download(repo, "main", subdir+"/vocab.json")
	if err != nil {
		return nil, fmt.Errorf("%s/vocab.json: %w", subdir, err)
	}
	mergesPath, err := hub.Download(repo, "main", subdir+"/merges.txt")
	if err != nil {
		return nil, fmt.Errorf("%s/merges.txt: %w", subdir, err)
	}
	vocabF, err := os.Open(vocabPath)
	if err != nil {
		return nil, err
	}
	defer vocabF.Close()
	mergesF, err := os.Open(mergesPath)
	if err != nil {
		return nil, err
	}
	defer mergesF.Close()
	return tokenizer.LoadCLIPTokenizer(vocabF, mergesF)
}

// loadCLIPTextVariant loads a CLIPTextModel(WithProjection) checkpoint
// (HF layout) with its config.json (def without one).
func loadCLIPTextVariant(repo, subdir, variant string, def CLIPTextConfig, dev device.Device) (*CLIPText, error) {
	cfg, err := clipTextConfigFromRepo(repo, subdir, def)
	if err != nil {
		return nil, err
	}
	weights, err := loadComponentSafetensorsVariant(repo, subdir, variant, dev)
	if err != nil {
		return nil, err
	}
	te, err := NewCLIPText(cfg, true, dev)
	if err != nil {
		return nil, err
	}
	if err := loadCLIPTextWeights(te, weights); err != nil {
		return nil, err
	}
	return te, nil
}
