package models

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"strconv"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/pth"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// VocosRepo is the 24 kHz mel vocoder (MIT) that F5-TTS-style models
// decode with.
const VocosRepo = "charactr/vocos-mel-24khz"

// VocosConfig holds the sizes of a mel Vocos: the feature extractor's
// (sample_rate, n_fft, hop_length, n_mels), the ConvNeXt backbone's and
// the ISTFT head's padding ("center" or "same").
type VocosConfig struct {
	SampleRate      int    `json:"sample_rate"`
	NFFT            int    `json:"n_fft"`
	HopLength       int    `json:"hop_length"`
	NMels           int    `json:"n_mels"`
	Dim             int    `json:"dim"`
	IntermediateDim int    `json:"intermediate_dim"`
	NumLayers       int    `json:"num_layers"`
	Padding         string `json:"padding"`
}

// Vocos is the Vocos vocoder (Siuzdak 2023): a ConvNeXt backbone over log
// mel frames and an ISTFT head (magnitude exp(·) capped at 100, phase as
// cos / sin), plus the log mel feature extractor of the same checkpoint
// (torchaudio's MelSpectrogram with power 1, centred reflect padding and
// the stored filterbank, then log(max(x, 1e-5))).
type Vocos struct {
	Cfg VocosConfig
	dev device.Device

	embed  *kConv
	norm   *kLN
	blocks []*vocosBlock
	final  *kLN
	out    *kLinear
	fb     []float32 // (n_fft/2+1, n_mels), host; nil without a filterbank
}

type vocosBlock struct {
	dw       *kDWConv
	norm     *kLN
	pw1, pw2 *kLinear
	gamma    *tensor.Tensor // (dim) or nil
}

// readVocosConfig reads config.json, or the fields of a Vocos config.yaml
// (feature_extractor / backbone / head init_args; the keys that repeat
// agree).
func readVocosConfig(repo string) (VocosConfig, error) {
	var cfg VocosConfig
	if p, err := repoFile(repo, "config.json"); err == nil {
		raw, err := os.ReadFile(p)
		if err != nil {
			return cfg, err
		}
		return cfg, json.Unmarshal(raw, &cfg)
	}
	p, err := repoFile(repo, "config.yaml")
	if err != nil {
		return cfg, err
	}
	raw, err := os.ReadFile(p)
	if err != nil {
		return cfg, err
	}
	ints := map[string]*int{"sample_rate": &cfg.SampleRate, "n_fft": &cfg.NFFT, "hop_length": &cfg.HopLength,
		"n_mels": &cfg.NMels, "input_channels": &cfg.NMels, "dim": &cfg.Dim, "intermediate_dim": &cfg.IntermediateDim,
		"num_layers": &cfg.NumLayers}
	sc := bufio.NewScanner(bytes.NewReader(raw))
	for sc.Scan() {
		k, v, ok := strings.Cut(strings.TrimSpace(sc.Text()), ":")
		v = strings.TrimSpace(v)
		if !ok || v == "" {
			continue
		}
		if k == "padding" {
			cfg.Padding = v
		} else if p, ok := ints[k]; ok {
			n, err := strconv.Atoi(v)
			if err != nil {
				return cfg, fmt.Errorf("vocos config %s: %w", k, err)
			}
			*p = n
		} else if k == "class_path" && strings.HasSuffix(v, "Head") && v != "vocos.heads.ISTFTHead" {
			return cfg, fmt.Errorf("vocos: head %s is not supported (ISTFTHead)", v)
		} else if k == "class_path" && strings.Contains(v, "Backbone") && v != "vocos.models.VocosBackbone" {
			return cfg, fmt.Errorf("vocos: backbone %s is not supported (VocosBackbone)", v)
		}
	}
	return cfg, sc.Err()
}

// LoadVocos loads a mel Vocos from a Hub repo or a folder (config.yaml or
// config.json; pytorch_model.bin or model.safetensors).
func LoadVocos(repo string, dev device.Device) (*Vocos, error) {
	cfg, err := readVocosConfig(repo)
	if err != nil {
		return nil, err
	}
	var hf map[string]*tensor.Tensor
	if w, err := repoFile(repo, "model.safetensors"); err == nil {
		if hf, _, err = safetensors.LoadFiles([]string{w}, device.CPU()); err != nil {
			return nil, err
		}
	} else {
		w, err := repoFile(repo, "pytorch_model.bin")
		if err != nil {
			return nil, err
		}
		if hf, err = pth.Load(w, "", device.CPU()); err != nil {
			return nil, err
		}
	}
	return LoadVocosTensors(cfg, hf, dev)
}

// LoadVocosTensors builds the vocoder from a Vocos state dict.
func LoadVocosTensors(cfg VocosConfig, hf map[string]*tensor.Tensor, dev device.Device) (*Vocos, error) {
	if cfg.Padding == "" {
		cfg.Padding = "same"
	}
	if cfg.Padding != "center" && cfg.Padding != "same" {
		return nil, fmt.Errorf("vocos: padding %q", cfg.Padding)
	}
	if cfg.NFFT <= 0 || cfg.HopLength <= 0 || cfg.NumLayers <= 0 {
		return nil, fmt.Errorf("vocos: incomplete config %+v", cfg)
	}
	l := &kokoroLoader{hf: hf, dev: dev}
	m := &Vocos{Cfg: cfg, dev: dev}
	var err error
	if m.embed, err = l.conv("backbone.embed.", 1, 3, 1); err != nil {
		return nil, err
	}
	if m.norm, err = l.ln("backbone.norm.", "weight", "bias", 1e-6); err != nil {
		return nil, err
	}
	for i := range cfg.NumLayers {
		p := "backbone.convnext." + strconv.Itoa(i) + "."
		b := &vocosBlock{}
		if b.dw, err = l.dwConv(p+"dwconv.", 3, 1); err != nil {
			return nil, err
		}
		if b.norm, err = l.ln(p+"norm.", "weight", "bias", 1e-6); err != nil {
			return nil, err
		}
		if b.pw1, err = l.linear(p + "pwconv1."); err != nil {
			return nil, err
		}
		if b.pw2, err = l.linear(p + "pwconv2."); err != nil {
			return nil, err
		}
		if l.has(p + "gamma") {
			if b.gamma, err = l.tensor(p + "gamma"); err != nil {
				return nil, err
			}
		}
		m.blocks = append(m.blocks, b)
	}
	if m.final, err = l.ln("backbone.final_layer_norm.", "weight", "bias", 1e-6); err != nil {
		return nil, err
	}
	if m.out, err = l.linear("head.out."); err != nil {
		return nil, err
	}
	if m.out.wt.Dim(1) != cfg.NFFT+2 {
		return nil, fmt.Errorf("vocos: head width %d, want n_fft + 2 = %d", m.out.wt.Dim(1), cfg.NFFT+2)
	}
	if name := "feature_extractor.mel_spec.mel_scale.fb"; l.has(name) {
		var d []int
		if m.fb, d, err = l.host(name); err != nil {
			return nil, err
		}
		if len(d) != 2 || d[0] != cfg.NFFT/2+1 || d[1] != cfg.NMels {
			return nil, fmt.Errorf("vocos: filterbank %v, want (%d, %d)", d, cfg.NFFT/2+1, cfg.NMels)
		}
	}
	return m, nil
}

// Mel is the log mel spectrogram (n_mels, frames) of mono samples at
// Cfg.SampleRate: len/hop + 1 frames, row-major.
func (m *Vocos) Mel(samples []float32) ([]float32, int, error) {
	if m.fb == nil {
		return nil, 0, fmt.Errorf("vocos: the checkpoint has no mel filterbank")
	}
	if len(samples) <= m.Cfg.NFFT/2 {
		return nil, 0, fmt.Errorf("vocos: %d samples is too short for reflect padding", len(samples))
	}
	spec, frames := stft(samples, m.Cfg.NFFT, m.Cfg.HopLength) // magnitudes in the first bins rows
	bins, M := m.Cfg.NFFT/2+1, m.Cfg.NMels
	out := make([]float32, M*frames)
	for j := range M {
		for f := range frames {
			var acc float32
			for k := range bins {
				acc += spec[k*frames+f] * m.fb[k*M+j]
			}
			out[j*frames+f] = float32(math.Log(float64(max(acc, 1e-5))))
		}
	}
	return out, frames, nil
}

// Decode turns a log mel spectrogram (n_mels, frames), row-major, into
// samples: hop·(frames−1) with "center" padding, hop·frames with "same".
func (m *Vocos) Decode(mel []float32, frames int) ([]float32, error) {
	if frames <= 0 || len(mel) != m.Cfg.NMels*frames {
		return nil, fmt.Errorf("vocos: mel has %d values, want %d x %d", len(mel), m.Cfg.NMels, frames)
	}
	x, err := tensor.New(mel, []int{1, m.Cfg.NMels, frames}, m.dev)
	if err != nil {
		return nil, err
	}
	h, err := m.Features(x)
	if err != nil {
		return nil, err
	}
	y, err := m.out.forward(h) // (frames, n_fft + 2)
	if err != nil {
		return nil, err
	}
	spec, err := kHost(y)
	if err != nil {
		return nil, err
	}
	return vocosISTFT(spec, frames, m.Cfg.NFFT, m.Cfg.HopLength, m.Cfg.Padding == "center"), nil
}

// Features runs the backbone on (1, n_mels, frames): (frames, dim).
func (m *Vocos) Features(x *tensor.Tensor) (*tensor.Tensor, error) {
	x, err := m.embed.forward(x)
	if err != nil {
		return nil, err
	}
	T, D := x.Dim(2), x.Dim(1)
	h, err := transposeC(x)
	if err != nil {
		return nil, err
	}
	if h, err = h.Reshape(T, D); err != nil {
		return nil, err
	}
	if h, err = m.norm.forward(h); err != nil {
		return nil, err
	}
	for _, b := range m.blocks {
		if h, err = b.forward(h); err != nil {
			return nil, err
		}
	}
	return m.final.forward(h)
}

// forward is one ConvNeXt block on (T, D): depthwise conv, LayerNorm,
// pointwise MLP with GELU, layer scale, residual.
func (b *vocosBlock) forward(h *tensor.Tensor) (*tensor.Tensor, error) {
	T, D := h.Dim(0), h.Dim(1)
	c, err := transposeC(h) // (D, T)
	if err != nil {
		return nil, err
	}
	if c, err = c.Reshape(1, D, T); err != nil {
		return nil, err
	}
	if c, err = b.dw.forward(c); err != nil {
		return nil, err
	}
	if c, err = transposeC(c); err != nil {
		return nil, err
	}
	if c, err = c.Reshape(T, D); err != nil {
		return nil, err
	}
	if c, err = b.norm.forward(c); err != nil {
		return nil, err
	}
	if c, err = b.pw1.forward(c); err != nil {
		return nil, err
	}
	if c, err = ops.GeluErf(c); err != nil {
		return nil, err
	}
	if c, err = b.pw2.forward(c); err != nil {
		return nil, err
	}
	if b.gamma != nil {
		if c, err = ops.Mul(c, b.gamma); err != nil {
			return nil, err
		}
	}
	return ops.Add(h, c)
}

// vocosISTFT is ISTFTHead's synthesis from (frames, n_fft + 2) head
// outputs: magnitude min(exp(first half), 100), phase the second half,
// inverse real DFT, periodic Hann window, overlap-add normalized by the
// summed squared window; center trims n_fft/2 at each end (torch.istft),
// "same" trims (n_fft − hop)/2.
func vocosISTFT(x []float32, frames, nfft, hop int, center bool) []float32 {
	return istftMag(x, frames, nfft, hop, center, func(v float32) float64 {
		return min(float64(float32(math.Exp(float64(v)))), 100)
	})
}

// istftMag is the ISTFT synthesis with the magnitude of each head output
// given by mag.
func istftMag(x []float32, frames, nfft, hop int, center bool, mag func(float32) float64) []float32 {
	bins := nfft/2 + 1
	win := hann(nfft)
	cs, sn := dftTables(nfft)
	total := nfft + hop*(frames-1)
	y := make([]float64, total)
	env := make([]float64, total)
	frame := make([]float64, nfft)
	re := make([]float64, bins)
	im := make([]float64, bins)
	for f := range frames {
		row := x[f*(nfft+2) : (f+1)*(nfft+2)]
		for k := range bins {
			amp := mag(row[k])
			p := float64(row[bins+k])
			re[k] = amp * float64(float32(math.Cos(p)))
			im[k] = amp * float64(float32(math.Sin(p)))
		}
		for i := range nfft {
			v := re[0]
			if nfft%2 == 0 {
				if i%2 == 0 {
					v += re[bins-1]
				} else {
					v -= re[bins-1]
				}
			}
			last := bins - 1
			if nfft%2 == 1 {
				last = bins
			}
			for k := 1; k < last; k++ {
				idx := (k * i) % nfft
				v += 2 * (re[k]*cs[idx] - im[k]*sn[idx])
			}
			frame[i] = v / float64(nfft)
		}
		off := f * hop
		for i := range nfft {
			y[off+i] += frame[i] * win[i]
			env[off+i] += win[i] * win[i]
		}
	}
	pad, n := (nfft-hop)/2, total-2*((nfft-hop)/2)
	if center {
		pad, n = nfft/2, hop*(frames-1)
	}
	out := make([]float32, n)
	for i := range out {
		v := y[pad+i]
		if e := env[pad+i]; e > 1e-11 {
			v /= e
		}
		out[i] = float32(v)
	}
	return out
}
