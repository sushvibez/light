package engine

import (
	"encoding/json"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"

	"github.com/sushvibez/light/diffusion"
	"github.com/sushvibez/light/gguf"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/models"
)

// Entry is one chat model the catalog found on disk.
type Entry struct {
	Spec      Spec   `json:"spec"`
	Kind      string `json:"kind"`       // "safetensors" or "gguf"
	ModelType string `json:"model_type"` // llama, mistral, qwen2, phi3, ...
	Params    string `json:"params"`     // e.g. "0.5B" (from the name when known)
	SizeBytes int64  `json:"size_bytes"` // weight bytes on disk
	VocabSize int    `json:"vocab_size"`
}

var supportedTypes = map[string]bool{"llama": true, "mistral": true, "qwen2": true, "qwen2_5": true, "qwen3": true, "qwen3_moe": true, "qwen3moe": true, "mellum": true, "qwen3_5": true, "qwen3_5_text": true, "qwen3_5_moe": true, "qwen3_5_moe_text": true, "qwen4_moe": true, "qwen4_moe_text": true, "qwen4_exp": true, "qwen4_exp_text": true, "muse_glimmer": true, "muse_glimmer_text": true, "qwen35": true, "muse-glimmer": true, "deepseek_v2": true, "deepseek_v3": true, "glm": true, "glm4": true, "nemotron": true, "nemotron_h": true, "granite": true, "granitemoehybrid": true, "mistral3": true, "ministral3": true, "mimo": true, "minimax": true, "sdar": true, "phi3": true, "gemma3_text": true, "gemma3": true, "gemma2": true, "gemma4": true, "gemma4_text": true, "falcon": true, "lfm3": true, "spark2_5": true, "glm5_next": true, "deepseek_v41": true, "kimi_k31": true, "inkling2_loop": true, "inkling2_loop_text": true, "dory2": true, "llada": true, "Dream": true, "qwen3_vl": true, "qwen3_vl_moe": true, "qwen2_5_omni": true, "k2_horizon": true, "apertus": true, "apertus1p5": true, "phi": true, "gemma": true, "starcoder2": true, "stablelm": true, "olmo2": true, "smollm3": true, "mpt": true, "mamba": true, "gpt2": true, "mixtral": true, "llava": true, "llava_next": true, "paligemma": true, "rwkv5": true, "rwkv6": true}

// Catalog scans the HF hub cache for supported causal LMs and the GGUF
// directory (LIGHT_GGUF_DIR or ~/.cache/light/gguf) for quantized files.
// GGUF entries use the tokenizer embedded in the file unless a sidecar
// `<file>.tokenizer.json` or a cached HF repo of the same family overrides
// it (those also carry generation_config EOS ids); they borrow the tokenizer from a sidecar `<file>.tokenizer.json`
// or, failing that, from the cached HF repo whose vocabulary size matches.
func Catalog() ([]Entry, error) {
	var out []Entry
	hf, _ := scanHFCache()
	out = append(out, hf...)
	gg, _ := scanGGUF(hf)
	out = append(out, gg...)
	sort.Slice(out, func(i, j int) bool { return out[i].Spec.ID < out[j].Spec.ID })
	return out, nil
}

type hfConfig struct {
	ModelType string `json:"model_type"`
	VocabSize int    `json:"vocab_size"`
	Dtype     string `json:"torch_dtype"`
	DModel    int    `json:"d_model"` // Whisper width (params of fine-tunes named without a size)
	// NeMo SALM (nvidia/canary-qwen-2.5b) has no model_type: a perception
	// block and the LLM it wraps.
	Perception    json.RawMessage `json:"perception"`
	PretrainedLLM string          `json:"pretrained_llm"`
	TextConfig    *struct {
		VocabSize int `json:"vocab_size"`
	} `json:"text_config"` // multimodal wrappers (qwen3_asr)
}

// sttTypes are the speech-to-text model_types the Transcriber loads
// ("canary_qwen" stands for a NeMo SALM config, which has none).
var sttTypes = map[string]bool{"whisper": true, "qwen3_asr": true,
	"parakeet_tdt": true, "parakeet_rnnt": true, "parakeet_ctc": true, "indicconformer": true, "canary_qwen": true,
	"stt": true} // "stt": Kyutai STT (kyutai/stt-*)

func scanHFCache() ([]Entry, error) {
	root, err := hub.CacheDir()
	if err != nil {
		return nil, err
	}
	dirs, err := os.ReadDir(root)
	if err != nil {
		return nil, err
	}
	var out []Entry
	for _, d := range dirs {
		if !d.IsDir() || !strings.HasPrefix(d.Name(), "models--") {
			continue
		}
		repo := strings.ReplaceAll(strings.TrimPrefix(d.Name(), "models--"), "--", "/")
		snaps, err := filepath.Glob(filepath.Join(root, d.Name(), "snapshots", "*", "config.json"))
		if err != nil || len(snaps) == 0 {
			if e, ok := speechEntry(root, d.Name(), repo); ok {
				out = append(out, e)
			} else if e, ok := mistral5Entry(root, d.Name(), repo); ok {
				out = append(out, e)
			} else if e, ok := imageEntry(root, d.Name(), repo); ok {
				out = append(out, e)
			} else {
				out = append(out, rwkvPthEntries(root, d.Name(), repo)...)
			}
			continue
		}
		raw, err := os.ReadFile(snaps[len(snaps)-1])
		if err != nil {
			continue
		}
		var cfg hfConfig
		if json.Unmarshal(raw, &cfg) == nil && cfg.ModelType == "" && len(cfg.Perception) > 0 && cfg.PretrainedLLM != "" {
			cfg.ModelType = "canary_qwen"
		}
		if cfg.ModelType == "" || (!supportedTypes[cfg.ModelType] && !sttTypes[cfg.ModelType] && !embedTypes[cfg.ModelType]) {
			continue
		}
		if cfg.VocabSize == 0 && cfg.TextConfig != nil {
			cfg.VocabSize = cfg.TextConfig.VocabSize
		}
		snapDir := filepath.Dir(snaps[len(snaps)-1])
		if !hasTokenizer(snapDir, cfg.ModelType) && !sttOwnTokenizer(snapDir, cfg.ModelType) {
			continue
		}
		if sttTypes[cfg.ModelType] {
			var size int64
			for _, w := range []string{"model.safetensors", "pytorch_model.bin"} {
				if fi, err := os.Stat(filepath.Join(snapDir, w)); err == nil {
					size = fi.Size()
					break
				}
			}
			dt, params := "f32", whisperParams(repo)
			switch cfg.ModelType {
			case "qwen3_asr", "canary_qwen", "stt":
				dt, params = "bf16", paramsFromName(repo)
			case "parakeet_tdt", "parakeet_rnnt", "parakeet_ctc", "indicconformer":
				params = paramsFromName(repo)
			case "whisper":
				if params == "" {
					params = whisperParamsByWidth(cfg.DModel)
				}
			}
			out = append(out, Entry{
				Spec: Spec{ID: repo, Repo: repo, DType: dt, Device: "gpu"}, Kind: "stt",
				ModelType: cfg.ModelType, Params: params, SizeBytes: size, VocabSize: cfg.VocabSize,
			})
			continue
		}
		if embedTypes[cfg.ModelType] || ((cfg.ModelType == "qwen3" || cfg.ModelType == "mistral3") && isSentenceEmbedder(snapDir)) {
			var size int64
			sts, _ := filepath.Glob(filepath.Join(snapDir, "*.safetensors"))
			for _, p := range sts {
				if fi, err := os.Stat(p); err == nil {
					size += fi.Size()
				}
			}
			dt, params := "bf16", paramsFromName(repo)
			switch cfg.ModelType {
			case "embedding_gemma2":
				params = "270M"
			case "bert", "roberta", "xlm-roberta", "modernbert":
				dt = "f32" // the BERT family loads at F32
			}
			out = append(out, Entry{
				Spec: Spec{ID: repo, Repo: repo, DType: dt, Device: "gpu"}, Kind: "embedding",
				ModelType: cfg.ModelType, Params: params, SizeBytes: size, VocabSize: cfg.VocabSize,
			})
			continue
		}
		var size int64
		kind := "safetensors"
		sts, _ := filepath.Glob(filepath.Join(snapDir, "*.safetensors"))
		if len(sts) == 0 { // torch zip checkpoints (falcon-rw-1b) load through light/pth
			sts, _ = filepath.Glob(filepath.Join(snapDir, "pytorch_model*.bin"))
			kind = "pytorch"
		}
		if len(sts) == 0 {
			continue
		}
		for _, p := range sts {
			if fi, err := os.Stat(p); err == nil {
				size += fi.Size()
			}
		}
		dt := "bf16"
		if size > 6<<30 { // >6 GB of weights: BF16 is the only option on a 16 GB card
			dt = "bf16"
		} else if cfg.Dtype == "float32" {
			dt = "f32"
		}
		out = append(out, Entry{
			Spec:      Spec{ID: repo, Repo: repo, DType: dt, Device: "gpu"},
			Kind:      kind,
			ModelType: cfg.ModelType,
			Params:    paramsFromName(repo),
			SizeBytes: size,
			VocabSize: cfg.VocabSize,
		})
	}
	return out, nil
}

// mistral5Entry recognises a Mistral 5 consolidated checkpoint (params.json
// with a hybrid_layer_pattern, tekken.json, no config.json) as a chat model.
func mistral5Entry(root, dir, repo string) (Entry, bool) {
	snaps, _ := filepath.Glob(filepath.Join(root, dir, "snapshots", "*", "params.json"))
	if len(snaps) == 0 {
		return Entry{}, false
	}
	snapDir := filepath.Dir(snaps[len(snaps)-1])
	if !models.IsMistral5(snapDir) {
		return Entry{}, false
	}
	if _, err := os.Stat(filepath.Join(snapDir, "tekken.json")); err != nil {
		return Entry{}, false
	}
	var size int64
	sts, _ := filepath.Glob(filepath.Join(snapDir, "*.safetensors"))
	for _, p := range sts {
		if fi, err := os.Stat(p); err == nil {
			size += fi.Size()
		}
	}
	if len(sts) == 0 {
		return Entry{}, false
	}
	return Entry{
		Spec: Spec{ID: repo, Repo: repo, DType: "bf16", Device: "gpu"}, Kind: "safetensors",
		ModelType: "mistral5", Params: paramsFromName(repo), SizeBytes: size, VocabSize: 262144,
	}, true
}

// rwkvPthEntries lists the cached BlinkDL RWKV v5 / v6 .pth files of a
// repo without config.json (BlinkDL/rwkv-6-world ships several sizes), one
// chat entry each, as "<repo>/<file without .pth>"; the spec's Repo is the
// file itself.
func rwkvPthEntries(root, dir, repo string) []Entry {
	files, _ := filepath.Glob(filepath.Join(root, dir, "snapshots", "*", "*.pth"))
	var out []Entry
	for _, p := range files {
		mt, err := models.RWKVPthModelType(p)
		if err != nil {
			continue
		}
		var size int64
		if fi, err := os.Stat(p); err == nil {
			size = fi.Size()
		}
		name := strings.TrimSuffix(filepath.Base(p), filepath.Ext(p))
		out = append(out, Entry{
			Spec: Spec{ID: repo + "/" + name, Repo: p, DType: "bf16", Device: "gpu"}, Kind: "pytorch",
			ModelType: mt, Params: rwkvParams(name), SizeBytes: size, VocabSize: 65536,
		})
	}
	return out
}

// rwkvSizeRe matches BlinkDL's size field: "-1B6-" (1.6B), "-3B-", "-430M-".
var rwkvSizeRe = regexp.MustCompile(`-(\d+)([BM])(\d*)-`)

func rwkvParams(name string) string {
	m := rwkvSizeRe.FindStringSubmatch(name)
	if m == nil {
		return paramsFromName(name)
	}
	if m[3] != "" {
		return m[1] + "." + m[3] + m[2]
	}
	return m[1] + m[2]
}

// speechEntry recognises a Moshi repo (no config.json; a moshi-core GGUF
// with the depformer tensors, e.g. kyutai/moshiko-candle-q8) and lists it
// as kind "speech".
func speechEntry(root, dir, repo string) (Entry, bool) {
	ggufs, _ := filepath.Glob(filepath.Join(root, dir, "snapshots", "*", "*.gguf"))
	for _, p := range ggufs {
		fh, err := os.Open(p)
		if err != nil {
			continue
		}
		g, err := gguf.Open(fh)
		fh.Close()
		if err != nil {
			continue
		}
		if _, ok := g.Tensors["depformer.0.linear_in.weight"]; !ok {
			continue
		}
		var size int64
		if fi, err := os.Stat(p); err == nil {
			size = fi.Size()
		}
		dt := "q8_0"
		if info, ok := g.Tensors["text_linear.weight"]; ok {
			dt = strings.ToLower(info.DType.String())
		}
		return Entry{
			Spec: Spec{ID: repo, Repo: repo, GGUF: p, DType: dt, Device: "gpu"}, Kind: "speech",
			ModelType: "moshi", Params: "7.7B", SizeBytes: size, VocabSize: 32000,
		}, true
	}
	return Entry{}, false
}

func scanGGUF(hf []Entry) ([]Entry, error) {
	dir := ggufDir()
	files, err := filepath.Glob(filepath.Join(dir, "*.gguf"))
	if err != nil {
		return nil, err
	}
	var out []Entry
	for _, p := range files {
		fh, err := os.Open(p)
		if err != nil {
			continue
		}
		g, err := gguf.Open(fh)
		if err != nil {
			fh.Close()
			continue
		}
		arch, _ := g.String("general.architecture")
		tokModel, _ := g.String("tokenizer.ggml.model")
		vocab := 0
		if toks, ok := g.Meta["tokenizer.ggml.tokens"].([]any); ok {
			vocab = len(toks)
		}
		fh.Close()
		if !supportedTypes[arch] {
			continue
		}
		fi, _ := os.Stat(p)
		e := Entry{
			Spec:      Spec{ID: "gguf/" + filepath.Base(p), GGUF: p, Device: "gpu"},
			Kind:      "gguf",
			ModelType: arch,
			Params:    paramsFromName(p),
			VocabSize: vocab,
		}
		if fi != nil {
			e.SizeBytes = fi.Size()
		}
		if side := strings.TrimSuffix(p, ".gguf") + ".tokenizer.json"; fileExists(side) {
			e.Spec.TokenizerPath = side
		} else if repo := matchTokenizerRepo(hf, arch, vocab, filepath.Base(p)); repo != "" {
			e.Spec.Repo = repo
		} else if tokModel != "llama" && tokModel != "gpt2" {
			continue // no sidecar, no HF repo, and no embedded tokenizer we can read
		}
		// Otherwise engine.Load builds the tokenizer from tokenizer.ggml.*.
		out = append(out, e)
	}
	return out, nil
}

// matchTokenizerRepo finds a cached HF repo of the same family with the
// same vocabulary size; among several, the one whose name shares the most
// prefix with the GGUF file name wins.
func matchTokenizerRepo(hf []Entry, arch string, vocab int, base string) string {
	// GGUF architectures (llama.cpp spelling) and HF model_types of one family.
	family := map[string]string{"qwen2_5": "qwen2", "qwen3_moe": "qwen3", "qwen3moe": "qwen3",
		"qwen35": "qwen3_5", "qwen3_5_text": "qwen3_5", "qwen3_5_moe": "qwen35moe", "qwen3_5_moe_text": "qwen35moe", "muse-glimmer": "muse_glimmer", "muse_glimmer_text": "muse_glimmer"}
	norm := func(s string) string {
		s = strings.ToLower(s)
		if f, ok := family[s]; ok {
			return f
		}
		return s
	}
	best, bestScore := "", -1
	b := strings.ToLower(base)
	for _, e := range hf {
		if norm(e.ModelType) != norm(arch) || e.VocabSize != vocab {
			continue
		}
		name := strings.ToLower(strings.ReplaceAll(filepath.Base(e.Spec.Repo), "-", ""))
		score := 0
		for _, part := range strings.FieldsFunc(b, func(r rune) bool { return r == '-' || r == '_' || r == '.' }) {
			if strings.Contains(name, part) {
				score += len(part)
			}
		}
		if score > bestScore {
			best, bestScore = e.Spec.Repo, score
		}
	}
	return best
}

var paramsRe = regexp.MustCompile(`(?i)(?:^|[-_/ ])(\d+(?:\.\d+)?)([bm])(?:[-_. ]|$)`)

// paramsFromName extracts "0.5B" / "7B" / "270M" from a model name.
func paramsFromName(name string) string {
	m := paramsRe.FindStringSubmatch(strings.ToLower(name))
	if m == nil {
		return ""
	}
	return m[1] + strings.ToUpper(m[2])
}

// whisperParams maps the OpenAI size names to parameter counts.
func whisperParams(repo string) string {
	n := strings.ToLower(repo)
	for _, p := range []struct{ k, v string }{{"large", "1.5B"}, {"medium", "769M"}, {"small", "244M"}, {"base", "74M"}, {"tiny", "39M"}} {
		if strings.Contains(n, p.k) {
			return p.v
		}
	}
	return ""
}

// whisperParamsByWidth names a Whisper size from d_model (fine-tunes such
// as kavyamanohar/AI4B-Indicwhisper-ml do not carry it in the repo name).
func whisperParamsByWidth(d int) string {
	return map[int]string{384: "39M", 512: "74M", 768: "244M", 1024: "769M", 1280: "1.5B"}[d]
}

// sttOwnTokenizer reports whether a speech repo without tokenizer.json
// still has what its loader needs: IndicConformer's vocab.json, a
// Whisper fine-tune's vocab.json + merges.txt (AI4Bharat IndicWhisper);
// Canary-Qwen takes Qwen3's tokenizer from its pretrained_llm repo.
func sttOwnTokenizer(dir, modelType string) bool {
	switch modelType {
	case "indicconformer":
		return fileExists(filepath.Join(dir, "vocab.json"))
	case "whisper":
		return fileExists(filepath.Join(dir, "vocab.json")) && fileExists(filepath.Join(dir, "merges.txt"))
	case "canary_qwen":
		return true
	case "stt": // Kyutai: config.json names its SentencePiece model
		return true
	}
	return false
}

func fileExists(p string) bool {
	_, err := os.Stat(p)
	return err == nil
}

// imagePipelines are the diffusers pipeline classes GenerateImage runs.
var imagePipelines = map[string]bool{
	"StableDiffusionPipeline": true, "StableDiffusionXLPipeline": true, "FluxPipeline": true,
	"Flux2KleinPipeline": true, "Flux2Pipeline": true, "ZImagePipeline": true, "QwenImage21Pipeline": true,
	"Flux3ModularPipeline": true, "Krea2Pipeline": true,
	"MiniMaxH3ImagePipeline": true, diffusion.MingImageClass: true,
}

// imageEntry recognises a diffusers pipeline repo (model_index.json, or
// modular_model_index.json for FLUX 3) in the cache: Kind "image",
// ModelType the pipeline class.
func imageEntry(root, dir, repo string) (Entry, bool) {
	class, snapDir := imagePipelineClass(filepath.Join(root, dir))
	if class == "" || !imagePipelines[class] {
		return Entry{}, false
	}
	var size int64
	_ = filepath.WalkDir(snapDir, func(p string, d os.DirEntry, err error) error {
		if err == nil && !d.IsDir() && strings.HasSuffix(p, ".safetensors") {
			if fi, err := os.Stat(p); err == nil {
				size += fi.Size()
			}
		}
		return nil
	})
	if size == 0 {
		return Entry{}, false
	}
	return Entry{
		Spec: Spec{ID: repo, Repo: repo, DType: "bf16", Device: "gpu"}, Kind: "image",
		ModelType: class, Params: paramsFromName(repo), SizeBytes: size,
	}, true
}

// imagePipelineClass reads the pipeline class of a cached diffusers repo
// and returns it with the snapshot directory ("" when it is not one).
func imagePipelineClass(modelDir string) (string, string) {
	if m, _ := filepath.Glob(filepath.Join(modelDir, "snapshots", "*", "modular_model_index.json")); len(m) > 0 {
		return "Flux3ModularPipeline", filepath.Dir(m[len(m)-1])
	}
	if m, _ := filepath.Glob(filepath.Join(modelDir, "snapshots", "*", "mllm", "config.json")); len(m) > 0 {
		if dir := filepath.Dir(filepath.Dir(m[len(m)-1])); diffusion.IsMingImage(dir) {
			return diffusion.MingImageClass, dir
		}
	}
	m, _ := filepath.Glob(filepath.Join(modelDir, "snapshots", "*", "model_index.json"))
	if len(m) == 0 {
		return "", ""
	}
	raw, err := os.ReadFile(m[len(m)-1])
	if err != nil {
		return "", ""
	}
	var mi struct {
		Class string `json:"_class_name"`
	}
	if json.Unmarshal(raw, &mi) != nil {
		return "", ""
	}
	return mi.Class, filepath.Dir(m[len(m)-1])
}
