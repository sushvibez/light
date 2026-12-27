package cli

import (
	"encoding/json"
	"fmt"
	"math/rand/v2"
	"os"
	"strings"

	"github.com/sushvibez/light/audio"
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/engine"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/tokenizer"
	"github.com/sushvibez/light/video"
)

// omniRequest is one `light run` turn on a Qwen3-Omni checkpoint.
type omniRequest struct {
	repo, device, dtype string
	system, prompt      string
	images, audios      []string
	videos              []string // clips (ffmpeg); videoSound: hear their sound tracks too
	videoSound          bool
	speak, speaker      string // speak: WAV path for the spoken reply ("" = text only)
	maxTokens           int
	temp, topP          float64
	topK                int
	seed                uint64
}

// omniTokenizer builds the Qwen2 byte-level BPE from vocab.json and
// merges.txt (Qwen3-Omni ships no tokenizer.json) with the added tokens
// of tokenizer_config.json.
func omniTokenizer(repo string) (tokenizer.Tokenizer, error) {
	read := func(name string) ([]byte, error) {
		p, err := hub.Download(repo, "main", name)
		if err != nil {
			return nil, err
		}
		return os.ReadFile(p)
	}
	vocab, err := read("vocab.json")
	if err != nil {
		return nil, err
	}
	mraw, err := read("merges.txt")
	if err != nil {
		return nil, err
	}
	var merges []string
	for _, l := range strings.Split(strings.ReplaceAll(string(mraw), "\r\n", "\n"), "\n") {
		if l != "" && !strings.HasPrefix(l, "#version") {
			merges = append(merges, l)
		}
	}
	conf, err := read("tokenizer_config.json")
	if err != nil {
		return nil, err
	}
	var c struct {
		Decoder map[string]struct {
			Content string `json:"content"`
			Special bool   `json:"special"`
		} `json:"added_tokens_decoder"`
	}
	if err := json.Unmarshal(conf, &c); err != nil {
		return nil, fmt.Errorf("tokenizer_config.json: %w", err)
	}
	var added []map[string]any
	for id, a := range c.Decoder {
		var n int
		if _, err := fmt.Sscan(id, &n); err != nil {
			continue
		}
		added = append(added, map[string]any{"id": n, "content": a.Content, "single_word": false, "lstrip": false,
			"rstrip": false, "normalized": false, "special": a.Special})
	}
	doc := map[string]any{
		"added_tokens": added,
		"normalizer":   map[string]any{"type": "NFC"},
		"pre_tokenizer": map[string]any{"type": "Sequence", "pretokenizers": []any{
			map[string]any{"type": "Split", "pattern": map[string]any{"Regex": `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`},
				"behavior": "Isolated", "invert": false},
			map[string]any{"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false},
		}},
		"decoder": map[string]any{"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false},
		"model": map[string]any{"type": "BPE", "vocab": json.RawMessage(vocab), "merges": merges,
			"byte_fallback": false, "ignore_merges": false},
	}
	data, err := json.Marshal(doc)
	if err != nil {
		return nil, err
	}
	return tokenizer.Parse(data)
}

// runOmni answers one prompt with Qwen3-Omni: images, videos and audio in, text out
// (streamed), and with r.speak the spoken reply in a 24 kHz WAV.
func runOmni(r omniRequest) error {
	dev, err := engine.PickDevice(r.device)
	if err != nil {
		return err
	}
	dt := dtype.BF16
	switch strings.ToLower(r.dtype) {
	case "f32":
		dt = dtype.F32
	case "", "bf16":
		if !device.IsCUDA(dev) {
			dt = dtype.F32 // F32 compute off CUDA
		}
	default:
		return fmt.Errorf("light run: Qwen3-Omni takes -dtype f32 or bf16, not %q", r.dtype)
	}
	tok, err := omniTokenizer(r.repo)
	if err != nil {
		return fmt.Errorf("qwen3-omni tokenizer: %w", err)
	}
	fmt.Fprintf(os.Stderr, "loading %s …\n", r.repo)
	m, err := models.LoadQwen3Omni(r.repo, dev, dt, models.Qwen3OmniOptions{Speech: r.speak != ""})
	if err != nil {
		return err
	}
	tk := m.Cfg.Tokens
	enc := func(s string) []int64 {
		var out []int64
		for _, id := range tok.Encode(s) {
			out = append(out, int64(id))
		}
		return out
	}
	p := models.Qwen3OmniPrompt{}
	ids := []int64{}
	if r.system != "" {
		ids = append(ids, tk.IMStart)
		ids = append(ids, enc("system\n"+r.system)...)
		ids = append(ids, tk.IMEnd)
		ids = append(ids, enc("\n")...)
	}
	ids = append(ids, tk.IMStart)
	ids = append(ids, enc("user\n")...)
	for _, path := range r.images {
		if m.Vision == nil {
			return fmt.Errorf("%s has no vision tower", r.repo)
		}
		img, err := engine.LoadImage(path)
		if err != nil {
			return err
		}
		cfg := m.Vision.ImageConfig()
		cfg.MinPixels, cfg.MaxPixels = 3136, 12845056 // the checkpoint's preprocessor_config.json
		px, grid, err := models.Qwen35ImagePatches(img, cfg)
		if err != nil {
			return err
		}
		pt, err := tensor.New(px, []int{grid[0] * grid[1] * grid[2], len(px) / (grid[0] * grid[1] * grid[2])}, dev)
		if err != nil {
			return err
		}
		v, err := m.EncodeVision(pt, grid, 0)
		if err != nil {
			return err
		}
		p.Images = append(p.Images, v)
		ids = append(ids, tk.VisionStart)
		for range v.Merged.Dim(0) {
			ids = append(ids, tk.Image)
		}
		ids = append(ids, tk.VisionEnd)
	}
	filters := audio.MelFilterBank(m.Audio.Cfg.NumMelBins, 400, 16000, 0, 8000)
	encodeAudio := func(samples []float32) (*tensor.Tensor, error) {
		mel, _, err := audio.LogMelFrames(samples, filters)
		if err != nil {
			return nil, err
		}
		mel, valid, err := m.PadMel(mel)
		if err != nil {
			return nil, err
		}
		return m.EncodeAudio(mel, valid)
	}
	vc := models.DefaultQwen3OmniVideoConfig()
	for _, path := range r.videos {
		if m.Vision == nil {
			return fmt.Errorf("%s has no vision tower", r.repo)
		}
		clip, err := loadVideo(path)
		if err != nil {
			return err
		}
		cfg := m.Vision.ImageConfig()
		cfg.MinPixels, cfg.MaxPixels = vc.MinPixels, vc.MaxPixels
		idx := models.QwenSampleFrames(clip.Total, clip.FPS, vc.FPS, vc.MinFrames, vc.MaxFrames, cfg.TemporalPatchSize)
		frames, err := clip.Source.ReadFrames(idx)
		if err != nil {
			return err
		}
		px, grid, err := models.QwenVideoPatches(frames, cfg)
		if err != nil {
			return err
		}
		n := grid[0] * grid[1] * grid[2]
		pt, err := tensor.New(px, []int{n, len(px) / n}, dev)
		if err != nil {
			return err
		}
		spg := float64(cfg.TemporalPatchSize) / vc.FPS
		v, err := m.EncodeVision(pt, grid, spg)
		if err != nil {
			return err
		}
		p.Videos = append(p.Videos, v)
		sound := 0
		if r.videoSound {
			has, err := video.HasAudio(path)
			if err != nil {
				return err
			}
			if has {
				samples, err := video.ReadAudio(path, 16000)
				if err != nil {
					return err
				}
				a, err := encodeAudio(samples)
				if err != nil {
					return err
				}
				p.Audio = append(p.Audio, a)
				p.AudioInVideo = true
				sound = a.Dim(0)
			}
		}
		fmt.Fprintf(os.Stderr, "%s: %d frames at %dx%d, %d video and %d audio tokens\n", path, len(frames),
			grid[2]*cfg.PatchSize, grid[1]*cfg.PatchSize, v.Merged.Dim(0), sound)
		ids = append(ids, tk.VisionStart)
		ids = append(ids, models.Qwen3OmniVideoPlaceholders(tk, grid, cfg.MergeSize, spg, m.Cfg.PositionPerSecond, sound)...)
		ids = append(ids, tk.VisionEnd)
	}
	for _, path := range r.audios {
		samples, rate, err := audio.ReadWAV(path)
		if err != nil {
			return err
		}
		if samples, err = audio.Resample(samples, rate, 16000); err != nil {
			return err
		}
		a, err := encodeAudio(samples)
		if err != nil {
			return err
		}
		p.Audio = append(p.Audio, a)
		ids = append(ids, tk.AudioStart)
		for range a.Dim(0) {
			ids = append(ids, tk.Audio)
		}
		ids = append(ids, tk.AudioEnd)
	}
	ids = append(ids, enc(r.prompt)...)
	ids = append(ids, tk.IMEnd)
	ids = append(ids, enc("\n")...)
	ids = append(ids, tk.IMStart)
	ids = append(ids, enc("assistant\n")...)
	p.IDs = ids

	so := models.SampleOpts{Temperature: float32(r.temp), TopK: r.topK, TopP: float32(r.topP)}
	if r.temp > 0 {
		seed := r.seed
		if seed == 0 {
			seed = rand.Uint64()
		}
		so.Rng = rand.New(rand.NewPCG(seed, seed^0x9e3779b97f4a7c15))
	}
	var gen []int32
	printed := ""
	st, out, err := m.GenerateText(p, models.Qwen3OmniTextOptions{MaxTokens: r.maxTokens, Sample: so,
		OnToken: func(id int64) bool {
			if id == tk.IMEnd {
				return true
			}
			gen = append(gen, int32(id))
			s := tok.Decode(gen)
			if strings.HasPrefix(s, printed) && !strings.HasSuffix(s, "�") {
				fmt.Print(s[len(printed):])
				printed = s
			}
			return true
		}})
	fmt.Println()
	if err != nil {
		return err
	}
	if r.speak == "" {
		return nil
	}
	o := models.DefaultQwen3OmniSpeechOptions()
	o.Speaker = r.speaker
	o.Sample.Rng = so.Rng
	if r.temp == 0 {
		o.Sample = models.SampleOpts{}
	}
	_, wav, err := m.Speak(st, out, o)
	if err != nil {
		return err
	}
	if err := writeWAVAt(r.speak, wav, 24000); err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "[%.1f s of speech: %s]\n", float64(len(wav))/24000, r.speak)
	return nil
}
