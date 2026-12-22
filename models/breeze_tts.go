package models

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/tokenizer"
)

// BreezeTTSRepo is BreezeBlue's Breeze TTS 2 (English and Chinese TTS
// with voice design from a text instruction). Code Apache 2.0 (GitHub
// breezeblue-ai/breeze-tts); weights under the BreezeBlue Research and
// Non-Commercial License.
const BreezeTTSRepo = "BreezeBlue/Breeze-TTS-2"

// Breeze TTS 2 (model_type breeze) is a CSM-style codec-token TTS:
//
//   - a T5Gemma 2 text encoder (Gemma 3 layers, bidirectional, sliding
//     layers with the window split around the query) reads each text
//     segment ("<bos>[S0]text", or with "<ins_bos>instruction<ins_eos>"
//     before the text) and text_encoder_proj maps it to the backbone width;
//   - a Qwen3 backbone over those embeddings, then one input per audio
//     frame (the sum of its 16 codes' embeddings), predicts each frame's
//     first code or EOS (lm_head: audio vocabulary + 1);
//   - a Llama depth decoder (llama3 RoPE) starts from the backbone's last
//     hidden state and the first code and predicts codes 1..15, one head
//     per codebook, embedding code i with the shared audio table at offset
//     i·vocab;
//   - the Qwen3-TTS 12 Hz tokenizer's decoder (Qwen3TTSCodec) turns the
//     frames into 24 kHz audio.
//
// Generation follows breeze_infer (FastBreezeStreamingRuntime's eager
// path): the backbone's first-code logits get the repetition penalty over
// the generated first codes, the reserved ids [codebook size, vocab) are
// never sampled, and classifier-free guidance (an instruction against the
// plain prompt) mixes the backbone's and the depth decoder's logits as
// uncond + scale·(cond − uncond).

// BreezeTTSConfig is what generation needs from config.json.
type BreezeTTSConfig struct {
	NumCodebooks int   // num_codebooks (16)
	AudioVocab   int   // vocab_size (2051): codes, then reserved ids; EOS is AudioVocab
	CodebookSize int   // codec_config.codebook_size (2048)
	BOS          int64 // the text tokenizer's <bos> (2)
}

// BreezeTTS is a loaded Breeze TTS 2 checkpoint.
type BreezeTTS struct {
	Cfg        BreezeTTSConfig
	Text       *Gemma3       // T5Gemma 2 text encoder
	TextProj   *nn.Linear    // text_encoder_proj
	Backbone   *Llama        // Qwen3 decoder; LMHead is lm_head (AudioVocab + 1)
	AudioEmb   *nn.Embedding // (NumCodebooks·AudioVocab, audio embed width), shared by backbone and depth decoder
	Depth      *Llama        // depth decoder; LMHead is swapped per codebook
	DepthIn    *nn.Linear    // inputs_embeds_projector
	DepthHeads []*nn.Linear  // codebooks_head: NumCodebooks-1 heads (AudioVocab outputs)
	Codec      *Qwen3TTSCodec
	Tok        tokenizer.Tokenizer // nil when the repo has no tokenizer.json
	dev        device.Device
}

type breezeLlamaHF struct {
	HiddenSize       int             `json:"hidden_size"`
	IntermediateSize int             `json:"intermediate_size"`
	NumLayers        int             `json:"num_hidden_layers"`
	NumHeads         int             `json:"num_attention_heads"`
	NumKVHeads       int             `json:"num_key_value_heads"`
	HeadDim          int             `json:"head_dim"`
	RmsEps           float64         `json:"rms_norm_eps"`
	RopeTheta        float64         `json:"rope_theta"`
	MaxPosition      int             `json:"max_position_embeddings"`
	RopeScaling      *breezeRopeHF   `json:"rope_scaling"`
	AttentionBias    bool            `json:"attention_bias"`
	MLPBias          bool            `json:"mlp_bias"`
	HiddenAct        string          `json:"hidden_act"`
	BackboneHidden   int             `json:"backbone_hidden_size"`
	AudioEmbedSize   int             `json:"audio_embed_size"`
	RopeParameters   json.RawMessage `json:"rope_parameters"`
	UseSlidingWindow bool            `json:"use_sliding_window"`
}

type breezeRopeHF struct {
	Type      string  `json:"rope_type"`
	Factor    float64 `json:"factor"`
	LowFreq   float64 `json:"low_freq_factor"`
	HighFreq  float64 `json:"high_freq_factor"`
	OrigMaxPE int     `json:"original_max_position_embeddings"`
}

type breezeHF struct {
	ModelType      string          `json:"model_type"`
	NumCodebooks   int             `json:"num_codebooks"`
	VocabSize      int             `json:"vocab_size"`
	HiddenSize     int             `json:"hidden_size"`
	AudioEmbedSize int             `json:"audio_embed_size"`
	BOS            int64           `json:"bos_token_id"`
	BackboneType   string          `json:"backbone_model_type"`
	Backbone       breezeLlamaHF   `json:"backbone_config"`
	Depth          breezeLlamaHF   `json:"depth_decoder_config"`
	TextEncoder    json.RawMessage `json:"text_encoder_config"`
	TextProjType   string          `json:"text_encoder_proj_type"`
	FeatureLayer   json.RawMessage `json:"text_encoder_feature_layer_idx"`
	Codec          struct {
		CodebookSize int `json:"codebook_size"`
	} `json:"codec_config"`
}

// IsBreezeTTSRepo reports whether repo's config.json is a Breeze TTS
// checkpoint (model_type breeze).
func IsBreezeTTSRepo(repo string) bool {
	p, err := repoFile(repo, "config.json")
	if err != nil {
		return false
	}
	raw, err := os.ReadFile(p)
	if err != nil {
		return false
	}
	var head struct {
		ModelType string `json:"model_type"`
	}
	return json.Unmarshal(raw, &head) == nil && head.ModelType == "breeze"
}

func (c breezeLlamaHF) llama(vocab int, wdt dtype.DType) (LlamaConfig, error) {
	if c.AttentionBias || c.MLPBias || (c.HiddenAct != "" && c.HiddenAct != "silu") {
		return LlamaConfig{}, fmt.Errorf("breeze: unsupported decoder (bias %v / %v, act %q)", c.AttentionBias, c.MLPBias, c.HiddenAct)
	}
	if c.UseSlidingWindow {
		return LlamaConfig{}, fmt.Errorf("breeze: sliding-window backbones are not supported")
	}
	hd := c.HeadDim
	if hd == 0 && c.NumHeads > 0 {
		hd = c.HiddenSize / c.NumHeads
	}
	kv := c.NumKVHeads
	if kv == 0 {
		kv = c.NumHeads
	}
	lc := LlamaConfig{
		VocabSize: vocab, HiddenSize: c.HiddenSize, IntermediateSize: c.IntermediateSize, NumLayers: c.NumLayers,
		NumHeads: c.NumHeads, NumKVHeads: kv, HeadDim: hd, MaxPosition: c.MaxPosition, RopeBase: c.RopeTheta,
		RmsEps: c.RmsEps, WeightDType: wdt, SkipInit: true,
	}
	if lc.RopeBase == 0 {
		lc.RopeBase = 10000
	}
	if lc.RmsEps == 0 {
		lc.RmsEps = 1e-6
	}
	if r := c.RopeScaling; r != nil && r.Type != "" && r.Type != "default" {
		if r.Type != "llama3" {
			return LlamaConfig{}, fmt.Errorf("breeze: rope_scaling %q not supported (llama3)", r.Type)
		}
		lc.RopeScaling = &RopeScaling{Type: "llama3", Factor: r.Factor, LowFreqFactor: r.LowFreq, HighFreqFactor: r.HighFreq, OriginalMaxPositions: r.OrigMaxPE}
	}
	return lc, nil
}

// LoadBreezeTTS loads a Breeze TTS 2 checkpoint (a Hub repo or a local
// folder): the text encoder, backbone, depth decoder and the codec in
// audio_tokenizer/. weightDT is F32 or BF16 for the three transformers
// (the codec runs in F32). The tokenizer is loaded when the repo has one.
func LoadBreezeTTS(repo string, dev device.Device, weightDT dtype.DType) (*BreezeTTS, error) {
	if weightDT != dtype.BF16 {
		weightDT = dtype.F32
	}
	p, err := repoFile(repo, "config.json")
	if err != nil {
		return nil, err
	}
	raw, err := os.ReadFile(p)
	if err != nil {
		return nil, err
	}
	var hf breezeHF
	if err := json.Unmarshal(raw, &hf); err != nil {
		return nil, fmt.Errorf("breeze config: %w", err)
	}
	if hf.ModelType != "breeze" {
		return nil, fmt.Errorf("breeze: %s has model_type %q", repo, hf.ModelType)
	}
	if hf.BackboneType != "qwen3" {
		return nil, fmt.Errorf("breeze: backbone_model_type %q not supported (qwen3)", hf.BackboneType)
	}
	if hf.TextProjType != "" && hf.TextProjType != "linear" {
		return nil, fmt.Errorf("breeze: text_encoder_proj_type %q not supported (linear)", hf.TextProjType)
	}
	if fl := strings.TrimSpace(string(hf.FeatureLayer)); fl != "" && fl != "null" && fl != "-1" && fl != "[-1]" {
		return nil, fmt.Errorf("breeze: text_encoder_feature_layer_idx %s not supported (-1)", fl)
	}
	K, AV := hf.NumCodebooks, hf.VocabSize
	bc, dc := hf.Backbone, hf.Depth
	embW := hf.AudioEmbedSize
	if embW == 0 {
		embW = bc.HiddenSize
	}
	if embW != bc.HiddenSize || (dc.BackboneHidden != 0 && dc.BackboneHidden != embW) ||
		(dc.AudioEmbedSize != 0 && dc.AudioEmbedSize != embW) {
		return nil, fmt.Errorf("breeze: audio embedding width %d, backbone %d, depth decoder's %d / %d: the projectors between them are not supported",
			embW, bc.HiddenSize, dc.BackboneHidden, dc.AudioEmbedSize)
	}
	if K < 2 || AV <= 0 || hf.Codec.CodebookSize <= 0 || hf.Codec.CodebookSize > AV {
		return nil, fmt.Errorf("breeze: %d codebooks, vocab %d, codec codebook %d", K, AV, hf.Codec.CodebookSize)
	}
	m := &BreezeTTS{Cfg: BreezeTTSConfig{NumCodebooks: K, AudioVocab: AV, CodebookSize: hf.Codec.CodebookSize, BOS: hf.BOS}, dev: dev}
	if m.Cfg.BOS == 0 {
		m.Cfg.BOS = 2
	}

	// Text encoder config: T5Gemma 2's text config read as Gemma 3's.
	var tg gemmaHFConfig
	if err := json.Unmarshal(hf.TextEncoder, &tg); err != nil {
		return nil, fmt.Errorf("breeze text_encoder_config: %w", err)
	}
	tg.ModelType = "gemma3_text"
	tcfg, err := gemma3ConfigFromHF(tg)
	if err != nil {
		return nil, fmt.Errorf("breeze text encoder: %w", err)
	}
	tcfg.Bidirectional, tcfg.BidiSplitWindow, tcfg.WeightDType = true, true, weightDT
	if tcfg.MaxPosition == 0 {
		tcfg.MaxPosition = 8192
	}
	bl, err := bc.llama(AV+1, weightDT)
	if err != nil {
		return nil, err
	}
	bl.QKNorm = true
	if bl.MaxPosition == 0 {
		bl.MaxPosition = 4096
	}
	dl, err := dc.llama(AV, weightDT)
	if err != nil {
		return nil, err
	}
	if dl.MaxPosition < K+1 {
		dl.MaxPosition = K + 1
	}

	all, err := loadCheckpointTensors(repo)
	if err != nil {
		return nil, err
	}
	need := func(name string) (*tensor.Tensor, error) {
		t, ok := all[name]
		if !ok {
			return nil, fmt.Errorf("breeze: missing tensor %s", name)
		}
		return t, nil
	}
	linear := func(name string) (*nn.Linear, error) {
		w, err := need(name + ".weight")
		if err != nil {
			return nil, err
		}
		l, err := nn.NewLinearUninit(w.Dim(1), w.Dim(0), false, weightDT, dev)
		if err != nil {
			return nil, err
		}
		return l, copyExactCast(l.W, all, name+".weight")
	}

	// Text encoder: T5Gemma 2's layer names mapped onto Gemma 3's.
	tw := map[string]*tensor.Tensor{}
	for k, v := range all {
		rest, ok := strings.CutPrefix(k, "text_encoder.")
		if !ok {
			continue
		}
		delete(all, k)
		rest = strings.Replace(rest, ".pre_self_attn_layernorm.", ".input_layernorm.", 1)
		rest = strings.Replace(rest, ".post_self_attn_layernorm.", ".post_attention_layernorm.", 1)
		tw["model."+rest] = v
	}
	delete(tw, "model.embed_tokens.eoi_embedding") // replaces <end_of_image> (id eoi_token_index), never in a TTS prompt
	if m.Text, err = NewGemma3(tcfg, dev); err != nil {
		return nil, err
	}
	if err := loadGemma3Weights(m.Text, tw, "model.", dev); err != nil {
		return nil, fmt.Errorf("breeze text encoder: %w", err)
	}
	// The official model builds its text encoder in BF16
	// (AutoModel.from_config(..., dtype=torch.bfloat16)), so the embedding
	// scale buffer sqrt(hidden) is BF16-rounded even when the model runs in
	// F32 afterwards (25.25 for the real 640, not 25.298).
	es, err := tensor.New([]float32{bf16RoundF32(float32(math.Sqrt(float64(m.Text.TokenEmb.Weight.Dim(1)))))}, []int{1}, dev)
	if err != nil {
		return nil, err
	}
	if dt := m.Text.embScale.DType(); dt != dtype.F32 {
		if es, err = ops.Cast(es, dt); err != nil {
			return nil, err
		}
	}
	m.Text.embScale = es
	if m.TextProj, err = linear("text_encoder_proj"); err != nil {
		return nil, err
	}

	// Shared audio embedding (tied: the checkpoint keeps the depth
	// decoder's copy only).
	const audioEmb = "depth_decoder.model.embed_tokens.weight"
	ae, err := need(audioEmb)
	if err != nil {
		return nil, err
	}
	if ae.Dim(0) != K*AV || ae.Dim(1) != embW {
		return nil, fmt.Errorf("breeze: %s is %v, want (%d, %d)", audioEmb, ae.Shape(), K*AV, embW)
	}
	if m.AudioEmb, err = nn.NewEmbeddingUninit(K*AV, embW, weightDT, dev); err != nil {
		return nil, err
	}
	if err := copyExactCast(m.AudioEmb.Weight, all, audioEmb); err != nil {
		return nil, err
	}

	// Backbone: lm_head stands in for the unused token table (same shape).
	if m.Backbone, err = NewLlama(bl, dev); err != nil {
		return nil, err
	}
	head, err := need("lm_head.weight")
	if err != nil {
		return nil, err
	}
	all["backbone_model.embed_tokens.weight"] = head
	if err := mapHFToLlamaPrefix(m.Backbone, all, "backbone_model."); err != nil {
		return nil, fmt.Errorf("breeze backbone: %w", err)
	}

	// Depth decoder: codebooks_head (K-1, H, AV) becomes K-1 (AV, H) heads;
	// head 0 also stands in for the unused token table.
	ch, err := need("depth_decoder.codebooks_head.weight")
	if err != nil {
		return nil, err
	}
	H := dl.HiddenSize
	if ch.Rank() != 3 || ch.Dim(0) != K-1 || ch.Dim(1) != H || ch.Dim(2) != AV {
		return nil, fmt.Errorf("breeze: codebooks_head is %v, want (%d, %d, %d)", ch.Shape(), K-1, H, AV)
	}
	chf, err := ops.Cast(ch, dtype.F32)
	if err != nil {
		return nil, err
	}
	if chf, err = chf.Contiguous(); err != nil {
		return nil, err
	}
	cv := tensor.MustSlice[float32](chf)
	delete(all, "depth_decoder.codebooks_head.weight")
	heads := map[string]*tensor.Tensor{}
	for i := range K - 1 {
		tr := make([]float32, AV*H)
		for h := range H {
			for v := range AV {
				tr[v*H+h] = cv[(i*H+h)*AV+v]
			}
		}
		t, err := tensor.New(tr, []int{AV, H}, device.CPU())
		if err != nil {
			return nil, err
		}
		l, err := nn.NewLinearUninit(H, AV, false, weightDT, dev)
		if err != nil {
			return nil, err
		}
		heads["h"] = t
		if err := copyExactCast(l.W, heads, "h"); err != nil {
			return nil, err
		}
		m.DepthHeads = append(m.DepthHeads, l)
		if i == 0 {
			all["depth_decoder.model.embed_tokens.weight"] = t
			all["lm_head.weight"] = t
		}
	}
	if m.Depth, err = NewLlama(dl, dev); err != nil {
		return nil, err
	}
	if err := mapHFToLlamaPrefix(m.Depth, all, "depth_decoder.model."); err != nil {
		return nil, fmt.Errorf("breeze depth decoder: %w", err)
	}
	m.Depth.LMHead = m.DepthHeads[0]
	if m.DepthIn, err = linear("depth_decoder.model.inputs_embeds_projector"); err != nil {
		return nil, err
	}

	if m.Codec, err = LoadQwen3TTSCodec(repo, "audio_tokenizer", dev); err != nil {
		return nil, fmt.Errorf("breeze codec: %w", err)
	}
	if tp, err := repoFile(repo, "tokenizer.json"); err == nil {
		if m.Tok, err = tokenizer.Load(tp); err != nil {
			return nil, err
		}
	}
	return m, nil
}

// SampleRate is the codec's output rate (24 kHz).
func (m *BreezeTTS) SampleRate() int { return m.Codec.SampleRate }

// BreezeTTSPromptText is the text of one prompt segment as breeze_infer's
// templates write it: "[S0]text", with "<ins_bos>instruction<ins_eos>"
// before the text when there is an instruction (voice design). speaker ""
// is S0.
func BreezeTTSPromptText(text, speaker, instruction string) string {
	if speaker == "" {
		speaker = "S0"
	}
	if !strings.HasPrefix(speaker, "[") {
		speaker = "[" + speaker + "]"
	}
	if instruction = strings.TrimSpace(instruction); instruction != "" {
		return speaker + "<ins_bos>" + instruction + "<ins_eos>" + text
	}
	return speaker + text
}

// PromptIDs tokenizes a segment as tokenizer(segment) does with special
// tokens: <bos>, then the text (special tokens such as [S0] and <ins_bos>
// matched whole).
func (m *BreezeTTS) PromptIDs(text, speaker, instruction string) ([]int64, error) {
	if m.Tok == nil {
		return nil, fmt.Errorf("breeze: no tokenizer loaded")
	}
	ids := m.Tok.Encode(BreezeTTSPromptText(text, speaker, instruction))
	out := make([]int64, 0, len(ids)+1)
	out = append(out, m.Cfg.BOS)
	for _, id := range ids {
		out = append(out, int64(id))
	}
	return out, nil
}

// TextEmbeds runs the text encoder on one segment (no padding, positions
// from 0) and projects it to the backbone width: (1, n, D), F32 (the
// activations stay F32 when the weights are BF16).
func (m *BreezeTTS) TextEmbeds(ids []int64) (*tensor.Tensor, error) {
	if len(ids) == 0 {
		return nil, fmt.Errorf("breeze: empty text segment")
	}
	for _, id := range ids {
		if id < 0 || int(id) >= m.Text.Cfg.VocabSize {
			return nil, fmt.Errorf("breeze: token %d outside the text vocabulary (%d)", id, m.Text.Cfg.VocabSize)
		}
	}
	t, err := tensor.New(ids, []int{1, len(ids)}, m.dev)
	if err != nil {
		return nil, err
	}
	h, err := T5GemmaEncode(m.Text, t)
	if err != nil {
		return nil, err
	}
	if h, err = breezeCast(h, dtype.F32); err != nil {
		return nil, err
	}
	if h, err = m.TextProj.Forward(h); err != nil {
		return nil, err
	}
	return h, nil
}

func breezeCast(x *tensor.Tensor, dt dtype.DType) (*tensor.Tensor, error) {
	if x.DType() == dt {
		return x, nil
	}
	return ops.Cast(x, dt)
}

// audioEmbed embeds ids (absolute rows of the shared table) as (1, n, W).
func (m *BreezeTTS) audioEmbed(ids []int64) (*tensor.Tensor, error) {
	t, err := tensor.New(ids, []int{1, len(ids)}, m.dev)
	if err != nil {
		return nil, err
	}
	return m.AudioEmb.Forward(t)
}

// FrameEmbed is the backbone input for one frame: the sum of its codes'
// embeddings, code k at row k·AudioVocab + code. (1, 1, D).
func (m *BreezeTTS) FrameEmbed(frame []int64) (*tensor.Tensor, error) {
	K, AV := m.Cfg.NumCodebooks, int64(m.Cfg.AudioVocab)
	if len(frame) != K {
		return nil, fmt.Errorf("breeze: frame of %d codes, want %d", len(frame), K)
	}
	ids := make([]int64, K)
	for k, c := range frame {
		ids[k] = c + int64(k)*AV
	}
	e, err := m.audioEmbed(ids)
	if err != nil {
		return nil, err
	}
	// Summed in F32 (no BF16 sum kernel on CUDA; torch accumulates a BF16
	// sum in F32 too), rounded to BF16 again where the backbone runs BF16.
	if e, err = breezeCast(e, dtype.F32); err != nil {
		return nil, err
	}
	return ops.Sum(e, ops.ReduceOptions{Axes: []int{1}, KeepDims: true})
}

// breezeBranch is one prompt's backbone state (cond or uncond).
type breezeBranch struct {
	cache  *KVCache
	logits []float32      // last first-code logits (AudioVocab + 1)
	hidden *tensor.Tensor // last normed hidden state (1, 1, D)
}

func (m *BreezeTTS) backbone(b *breezeBranch, in *tensor.Tensor) error {
	// At BF16 the decoder runs BF16 activations (its norms are BF16).
	in, err := breezeCast(in, m.Backbone.TokenEmb.Weight.DType())
	if err != nil {
		return err
	}
	logits, err := m.Backbone.ForwardEmbeds(in, b.cache)
	if err != nil {
		return err
	}
	if b.logits, err = lastRow(logits); err != nil {
		return err
	}
	b.hidden, err = lastHidden(m.Backbone.LastHidden)
	return err
}

// prefill starts a branch on a prompt's text segment.
func (m *BreezeTTS) prefill(ids []int64) (*breezeBranch, error) {
	e, err := m.TextEmbeds(ids)
	if err != nil {
		return nil, err
	}
	b := &breezeBranch{cache: NewKVCache(m.Backbone.NumLayers())}
	return b, m.backbone(b, e)
}

// depthBranch is one depth decoder pass in progress.
type depthBranch struct {
	cache *KVCache
}

// depthStep feeds embeddings x (1, n, W) and returns the logits of codebook
// k+1 (head k) at the last position.
func (m *BreezeTTS) depthStep(d *depthBranch, x *tensor.Tensor, k int) ([]float32, error) {
	x, err := breezeCast(x, dtype.F32)
	if err != nil {
		return nil, err
	}
	if x, err = m.DepthIn.Forward(x); err != nil {
		return nil, err
	}
	if x, err = breezeCast(x, m.Depth.TokenEmb.Weight.DType()); err != nil {
		return nil, err
	}
	m.Depth.LMHead = m.DepthHeads[k]
	defer func() { m.Depth.LMHead = m.DepthHeads[0] }()
	logits, err := m.Depth.ForwardEmbeds(x, d.cache)
	if err != nil {
		return nil, err
	}
	return lastRow(logits)
}

// BreezeTTSOptions controls generation.
type BreezeTTSOptions struct {
	Speaker     string  // prompt speaker token: "S0" (default) .. "S9"
	Instruction string  // voice description (voice design); "" for none
	CFGScale    float64 // classifier-free guidance against the prompt without the instruction; 0 or 1: none
	MaxFrames   int     // frames to generate at most (12.5 a second; 0: 1500)
	// Sampling of the first code (Sample) and of the depth decoder's codes
	// (DepthSample); Temperature 0 is greedy. breeze_infer: temperature
	// 0.9, top-k 50 for both, repetition penalty 1.1 on the first codes.
	Sample            SampleOpts
	DepthSample       SampleOpts
	RepetitionPenalty float64
	// OnFrame, when set, sees each frame as it is generated.
	OnFrame func(i int, frame []int64)
}

// DefaultBreezeTTSOptions are breeze_infer's settings (infer.py).
func DefaultBreezeTTSOptions() BreezeTTSOptions {
	s := SampleOpts{Temperature: 0.9, TopK: 50}
	return BreezeTTSOptions{Sample: s, DepthSample: s, RepetitionPenalty: 1.1, MaxFrames: 1500}
}

// breezeMaxSeq is breeze_infer's backbone length cap (prompt and frames).
const breezeMaxSeq = 2048

// Generate writes audio frames (NumCodebooks codes each) for a prompt
// segment until the backbone's EOS or o.MaxFrames. negative is the CFG
// prompt (used when o.CFGScale is not 0 or 1).
func (m *BreezeTTS) Generate(prompt, negative []int64, o BreezeTTSOptions) ([][]int64, error) {
	AV, CB := m.Cfg.AudioVocab, m.Cfg.CodebookSize
	if o.MaxFrames <= 0 {
		o.MaxFrames = 1500
	}
	cfg := o.CFGScale != 0 && o.CFGScale != 1
	if cfg && len(negative) == 0 {
		return nil, fmt.Errorf("breeze: CFG scale %g needs a negative prompt", o.CFGScale)
	}
	cond, err := m.prefill(prompt)
	if err != nil {
		return nil, err
	}
	var unc *breezeBranch
	if cfg {
		if unc, err = m.prefill(negative); err != nil {
			return nil, err
		}
	}
	guide := func(c, u []float32) []float32 {
		r := make([]float32, len(c))
		for i := range c {
			if u == nil {
				r[i] = c[i]
			} else {
				r[i] = float32(float64(u[i]) + o.CFGScale*(float64(c[i])-float64(u[i])))
			}
		}
		for i := CB; i < AV; i++ { // reserved codec ids
			r[i] = float32(math.Inf(-1))
		}
		return r
	}
	var history []int64
	pickFirst := func() int64 {
		var u []float32
		if unc != nil {
			u = unc.logits
		}
		r := guide(cond.logits, u)
		if p := o.RepetitionPenalty; p > 0 && p != 1 {
			seen := map[int64]bool{}
			for _, t := range history {
				if seen[t] {
					continue
				}
				seen[t] = true
				if r[t] > 0 {
					r[t] = float32(float64(r[t]) / p)
				} else {
					r[t] = float32(float64(r[t]) * p)
				}
			}
		}
		return int64(SampleLogits(r, o.Sample))
	}
	prefillLen := len(prompt)
	if cfg {
		prefillLen = max(prefillLen, len(negative))
	}
	var frames [][]int64
	tok := pickFirst()
	for step := 0; step < o.MaxFrames && tok != int64(AV); step++ {
		if prefillLen+step >= breezeMaxSeq-1 {
			break
		}
		frame, err := m.depthFrame(cond.hidden, hiddenOf(unc), tok, o, guide)
		if err != nil {
			return nil, err
		}
		frames = append(frames, frame)
		if o.OnFrame != nil {
			o.OnFrame(step, frame)
		}
		if step == o.MaxFrames-1 {
			break
		}
		history = append(history, tok)
		e, err := m.FrameEmbed(frame)
		if err != nil {
			return nil, err
		}
		if err := m.backbone(cond, e); err != nil {
			return nil, err
		}
		if unc != nil {
			if err := m.backbone(unc, e); err != nil {
				return nil, err
			}
		}
		tok = pickFirst()
	}
	return frames, nil
}

func hiddenOf(b *breezeBranch) *tensor.Tensor {
	if b == nil {
		return nil
	}
	return b.hidden
}

// depthFrame runs the depth decoder from the backbone hidden state(s) and
// the first code and returns the whole frame.
func (m *BreezeTTS) depthFrame(hc, hu *tensor.Tensor, first int64, o BreezeTTSOptions, guide func(c, u []float32) []float32) ([]int64, error) {
	K, AV := m.Cfg.NumCodebooks, int64(m.Cfg.AudioVocab)
	e0, err := m.audioEmbed([]int64{first})
	if err != nil {
		return nil, err
	}
	start := func(h *tensor.Tensor) (*tensor.Tensor, error) {
		if h, err = breezeCast(h, e0.DType()); err != nil {
			return nil, err
		}
		return ops.Concat([]*tensor.Tensor{h, e0}, 1)
	}
	xc, err := start(hc)
	if err != nil {
		return nil, err
	}
	var xu *tensor.Tensor
	if hu != nil {
		if xu, err = start(hu); err != nil {
			return nil, err
		}
	}
	dc := &depthBranch{cache: NewKVCache(m.Depth.NumLayers())}
	du := &depthBranch{cache: NewKVCache(m.Depth.NumLayers())}
	frame := []int64{first}
	for k := range K - 1 {
		c, err := m.depthStep(dc, xc, k)
		if err != nil {
			return nil, err
		}
		var u []float32
		if xu != nil {
			if u, err = m.depthStep(du, xu, k); err != nil {
				return nil, err
			}
		}
		code := int64(SampleLogits(guide(c, u), o.DepthSample))
		frame = append(frame, code)
		if k == K-2 {
			break
		}
		if xc, err = m.audioEmbed([]int64{code + int64(k+1)*AV}); err != nil {
			return nil, err
		}
		xu = xc
		if hu == nil {
			xu = nil
		}
	}
	return frame, nil
}

// Speak synthesizes text at SampleRate. With o.Instruction set and
// o.CFGScale not 0 or 1, the prompt without the instruction is the CFG
// negative, as breeze_infer's tts_instruction template.
func (m *BreezeTTS) Speak(text string, o BreezeTTSOptions) ([]float32, error) {
	prompt, err := m.PromptIDs(text, o.Speaker, o.Instruction)
	if err != nil {
		return nil, err
	}
	var negative []int64
	if strings.TrimSpace(o.Instruction) != "" && o.CFGScale != 0 && o.CFGScale != 1 {
		if negative, err = m.PromptIDs(text, o.Speaker, ""); err != nil {
			return nil, err
		}
	} else {
		o.CFGScale = 1
	}
	frames, err := m.Generate(prompt, negative, o)
	if err != nil {
		return nil, err
	}
	if len(frames) == 0 {
		return nil, fmt.Errorf("breeze: no audio frames generated")
	}
	return m.Codec.ChunkedDecode(frames, 300, 25)
}
