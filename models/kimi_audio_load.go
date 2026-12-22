package models

import (
	"encoding/json"
	"fmt"
	"os"
	"strconv"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// KimiAudioRepo and KimiAudioTokenizerRepo are the released model and the
// GLM-4-Voice speech tokenizer it reads its discrete audio tokens with.
const (
	KimiAudioRepo          = "moonshotai/Kimi-Audio-7B-Instruct"
	KimiAudioTokenizerRepo = "THUDM/glm-4-voice-tokenizer"
)

// KimiAudioFiles are the files LoadKimiAudio reads: the decoder (config +
// safetensors), the Whisper encoder (whisper-large-v3/ in the model repo)
// and the GLM-4-Voice tokenizer.
type KimiAudioFiles struct {
	Config         string
	Weights        []string
	WhisperConfig  string
	WhisperWeights []string
	VQConfig       string
	VQWeights      []string
}

// LoadKimiAudioFromHF downloads Kimi-Audio (repo, e.g. KimiAudioRepo) and
// its speech tokenizer (tokenizerRepo) and loads them. The decoder is built
// at weightDT (BF16: about 20 GB with both heads); the Whisper encoder,
// the tokenizer and the adaptor stay F32 (about 4 GB).
func LoadKimiAudioFromHF(repo, tokenizerRepo string, dev device.Device, weightDT dtype.DType) (*KimiAudio, error) {
	var f KimiAudioFiles
	var err error
	if f.Config, err = hub.Download(repo, "main", "config.json"); err != nil {
		return nil, err
	}
	if f.Weights, err = hub.DownloadModelSafetensors(repo, "main"); err != nil {
		return nil, err
	}
	if f.WhisperConfig, err = hub.Download(repo, "main", "whisper-large-v3/config.json"); err != nil {
		return nil, err
	}
	w, err := hub.Download(repo, "main", "whisper-large-v3/model.safetensors")
	if err != nil {
		return nil, err
	}
	f.WhisperWeights = []string{w}
	if f.VQConfig, err = hub.Download(tokenizerRepo, "main", "config.json"); err != nil {
		return nil, err
	}
	if f.VQWeights, err = hub.DownloadModelSafetensors(tokenizerRepo, "main"); err != nil {
		return nil, err
	}
	return LoadKimiAudio(f, dev, weightDT)
}

// LoadKimiAudio builds Kimi-Audio from local files.
func LoadKimiAudio(f KimiAudioFiles, dev device.Device, weightDT dtype.DType) (*KimiAudio, error) {
	read := func(p string) ([]byte, error) {
		b, err := os.ReadFile(p)
		if err != nil {
			return nil, fmt.Errorf("kimi-audio: %w", err)
		}
		return b, nil
	}
	raw, err := read(f.Config)
	if err != nil {
		return nil, err
	}
	cfg, err := ParseKimiAudioConfig(raw)
	if err != nil {
		return nil, err
	}
	if raw, err = read(f.WhisperConfig); err != nil {
		return nil, err
	}
	var wcfg kimiWhisperConfig
	if err := json.Unmarshal(raw, &wcfg); err != nil {
		return nil, fmt.Errorf("kimi-audio whisper config: %w", err)
	}
	if raw, err = read(f.VQConfig); err != nil {
		return nil, err
	}
	vqCfg, err := ParseWhisperVQConfig(raw)
	if err != nil {
		return nil, err
	}
	m, err := NewKimiAudio(cfg, wcfg, vqCfg, dev, weightDT)
	if err != nil {
		return nil, err
	}

	hf, _, err := safetensors.LoadFiles(f.Weights, device.CPU())
	if err != nil {
		return nil, fmt.Errorf("kimi-audio weights: %w", err)
	}
	if err := m.loadDecoder(hf); err != nil {
		return nil, err
	}
	hf = nil

	wt, _, err := safetensors.LoadFiles(f.WhisperWeights, device.CPU())
	if err != nil {
		return nil, fmt.Errorf("kimi-audio whisper: %w", err)
	}
	if err := loadWhisperEncoderWeights(m.Whisper, wt, "model.encoder.", true); err != nil {
		return nil, fmt.Errorf("kimi-audio whisper: %w", err)
	}
	vt, _, err := safetensors.LoadFiles(f.VQWeights, device.CPU())
	if err != nil {
		return nil, fmt.Errorf("kimi-audio tokenizer: %w", err)
	}
	if err := m.VQ.LoadWeights(vt); err != nil {
		return nil, fmt.Errorf("kimi-audio tokenizer: %w", err)
	}
	return m, nil
}

// loadDecoder copies the decoder: model.layers.* and model.mimo_layers.*
// (as Blocks[NumHiddenLayers+j]), the norms, both heads and the adaptor.
func (m *KimiAudio) loadDecoder(hf map[string]*tensor.Tensor) error {
	L := m.Cfg.NumHiddenLayers
	for k, v := range hf {
		rest, ok := strings.CutPrefix(k, "model.mimo_layers.")
		if !ok {
			continue
		}
		idx, tail, ok := strings.Cut(rest, ".")
		j, err := strconv.Atoi(idx)
		if !ok || err != nil {
			return fmt.Errorf("kimi-audio: tensor %q", k)
		}
		delete(hf, k)
		hf["model.layers."+strconv.Itoa(L+j)+"."+tail] = v
	}
	if err := mapHFToLlamaPrefix(m.LM, hf, "model."); err != nil {
		return fmt.Errorf("kimi-audio decoder: %w", err)
	}
	if err := copyExactCast(m.MimoNorm.Weight, hf, "model.mimo_norm.weight"); err != nil {
		return err
	}
	if err := copyExactCast(m.MimoHead.W, hf, "mimo_output.weight"); err != nil {
		return err
	}
	const ap = "model.vq_adaptor.layers."
	for _, p := range []struct {
		t    *tensor.Tensor
		name string
	}{{m.Adaptor1.W, "0.weight"}, {m.Adaptor1.B, "0.bias"}, {m.Adaptor2.W, "3.weight"}, {m.Adaptor2.B, "3.bias"},
		{m.AdaptorLN.Gamma, "4.weight"}, {m.AdaptorLN.Beta, "4.bias"}} {
		if err := copyExactCast(p.t, hf, ap+p.name); err != nil {
			return err
		}
	}
	return nil
}
