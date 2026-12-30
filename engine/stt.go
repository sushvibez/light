package engine

import (
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"github.com/sushvibez/light/audio"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/tokenizer"
)

// Transcriber is a loaded speech-to-text checkpoint with its tokenizer and
// mel filterbank: Whisper (openai/whisper-* and fine-tunes such as
// AI4Bharat's IndicWhisper), Qwen3-ASR (Qwen/Qwen3-ASR-*-hf), NVIDIA
// Parakeet (nvidia/parakeet-tdt-0.6b-v3 and the -ctc / -rnnt checkpoints
// in transformers' layout), NVIDIA Canary-Qwen (nvidia/canary-qwen-2.5b)
// or AI4Bharat IndicConformer (a folder converted by scripts/verify/
// convert_indicconformer.py). Exactly one model field is set.
type Transcriber struct {
	Spec     Spec
	Model    *models.Whisper        // Family "whisper"
	Qwen     *models.Qwen3ASR       // Family "qwen3_asr"
	Parakeet *models.Parakeet       // Family "parakeet_tdt" / "parakeet_rnnt" / "parakeet_ctc"
	Indic    *models.IndicConformer // Family "indicconformer"
	Canary   *models.CanaryQwen     // Family "canary_qwen"
	Cohere   *models.CohereASR      // Family "cohere_asr_v2" (Cohere Transcribe 2)
	CohereTk *models.CohereASRTokens
	Kyutai   *models.KyutaiSTT // Family "stt" (Kyutai STT, streaming)
	TinyASR  *models.TinyASR   // Family "tinyasr" (Telegram TinyASR, Zipformer packs)
	Tok      *tokenizer.BPE    // nil for IndicConformer (vocab.json per language)
	Filters  [][]float32
	Mel      audio.NeMoMelConfig // Parakeet / IndicConformer / Canary-Qwen front end
	LoadTime time.Duration
}

// TranscribeResult is one transcription with timings.
type TranscribeResult struct {
	Text      string                 `json:"text"`
	Language  string                 `json:"language,omitempty"`
	Words     []models.CohereASRWord `json:"words,omitempty"`
	AudioSec  float64                `json:"audio_sec"`
	MelMS     float64                `json:"mel_ms"`
	EncodeMS  float64                `json:"encode_ms"`
	DecodeMS  float64                `json:"decode_ms"`
	Tokens    int                    `json:"tokens"`
	Chunks    int                    `json:"chunks"`
	RealTimeX float64                `json:"real_time_x"` // audio seconds per wall second
}

// LoadTranscriber loads a speech-to-text repo or folder (see Transcriber).
// Spec.DType picks the Qwen3-ASR / Canary-Qwen decoder precision (bf16
// default; their encoders are always F32) and Cohere Transcribe 2's weight
// storage ("f32"; by default the checkpoint's 16 bits under F32 compute).
func LoadTranscriber(spec Spec) (*Transcriber, error) {
	t0 := time.Now()
	dev, err := pickDevice(spec.Device)
	if err != nil {
		return nil, err
	}
	if spec.Repo == "" {
		return nil, errors.New("engine: transcriber spec needs Repo")
	}
	if p, ok, err := models.ResolveTinyASR(spec.Repo); ok || err != nil {
		if err != nil {
			return nil, err
		}
		tr := &Transcriber{Spec: spec}
		if tr.TinyASR, err = models.LoadTinyASR(p); err != nil {
			return nil, err
		}
		tr.Spec.Family = "tinyasr"
		tr.LoadTime = time.Since(t0)
		return tr, nil
	}
	modelType, err := models.SpeechModelType(spec.Repo) // config.json's model_type, repo or folder
	if err != nil {
		return nil, err
	}
	tr := &Transcriber{Spec: spec}
	if modelType == "indicconformer" {
		if err = loadWeights(false, 0, func() (err error) { tr.Indic, err = models.LoadIndicConformer(spec.Repo, dev); return }); err != nil {
			return nil, err
		}
		tr.Mel = tr.Indic.MelConfig()
		tr.Filters = tr.Mel.NeMoFilterBank()
		tr.Spec.Family = modelType
		tr.LoadTime = time.Since(t0)
		return tr, nil
	}
	if modelType == "cohere_asr_v2" {
		if tr.CohereTk, err = models.LoadCohereASRTokens(spec.Repo); err != nil {
			return nil, err
		}
		// matmul weights at the checkpoint's 16 bits (F32 compute: the F32
		// model's numbers in half the memory) unless spec.DType is f32
		store16, w16 := w16StorageDType(spec.Repo)
		if strings.EqualFold(spec.DType, "f32") {
			w16 = false
		}
		if err = loadWeights(w16, store16, func() (err error) { tr.Cohere, err = models.LoadCohereASR(spec.Repo, dev); return }); err != nil {
			return nil, err
		}
		tr.Mel = tr.CohereTk.Features.MelConfig()
		tr.Filters = tr.Mel.NeMoFilterBank()
		tr.Spec.Family = modelType
		tr.LoadTime = time.Since(t0)
		return tr, nil
	}
	if modelType == "stt" {
		// LM weights at the checkpoint's BF16 (F32 compute) unless spec.DType
		// is f32 or q8
		var wdt dtype.DType
		switch strings.ToLower(spec.DType) {
		case "f32":
			wdt = dtype.F32
		case "q8", "q8_0":
			wdt = dtype.Q8_0
		}
		if err = loadWeights(false, 0, func() (err error) {
			tr.Kyutai, err = models.LoadKyutaiSTT(spec.Repo, dev, models.KyutaiSTTOptions{WeightDType: wdt})
			return
		}); err != nil {
			return nil, err
		}
		tr.Spec.Family = modelType
		tr.LoadTime = time.Since(t0)
		return tr, nil
	}
	if modelType == "canary_qwen" {
		dt := dtype.BF16
		if strings.EqualFold(spec.DType, "f32") {
			dt = dtype.F32
		}
		if err = loadWeights(false, 0, func() (err error) { tr.Canary, err = models.LoadCanaryQwen(spec.Repo, dev, dt); return }); err != nil {
			return nil, err
		}
		if tr.Tok, err = loadRepoBPE(tr.Canary.LLMRepo); err != nil { // Qwen3's tokenizer
			return nil, err
		}
		models.CanaryQwenAudioTagID(tr.Tok, tr.Canary.AudioTag) // register <|audioplaceholder|> before sharing
		tr.Mel = tr.Canary.Mel
		tr.Filters = tr.Canary.Filters
		tr.Spec.Family = modelType
		tr.LoadTime = time.Since(t0)
		return tr, nil
	}
	if modelType == "whisper" {
		tr.Tok, err = models.LoadWhisperTokenizer(spec.Repo) // tokenizer.json, else vocab.json + merges.txt
	} else {
		tr.Tok, err = loadRepoBPE(spec.Repo)
	}
	if err != nil {
		return nil, err
	}
	switch modelType {
	case "whisper":
		if err = loadWeights(false, 0, func() (err error) { tr.Model, err = models.LoadWhisperFromHF(spec.Repo, dev); return }); err != nil {
			return nil, err
		}
		if tr.Filters, err = models.LoadWhisperMelFilters(spec.Repo); err != nil {
			return nil, err
		}
		tr.Spec.Family = "whisper"
	case "qwen3_asr":
		dt := dtype.BF16
		if strings.EqualFold(spec.DType, "f32") {
			dt = dtype.F32
		}
		if err = loadWeights(false, 0, func() (err error) { tr.Qwen, err = models.LoadQwen3ASRFromHF(spec.Repo, dev, dt); return }); err != nil {
			return nil, err
		}
		tr.Filters = audio.MelFilterBank(tr.Qwen.Cfg.NumMelBins, audio.WhisperNFFT, audio.WhisperSampleRate, 0, 8000)
		tr.Spec.Family = "qwen3_asr"
	case "parakeet_tdt", "parakeet_rnnt", "parakeet_ctc":
		if err = loadWeights(false, 0, func() (err error) { tr.Parakeet, err = models.LoadParakeet(spec.Repo, dev); return }); err != nil {
			return nil, err
		}
		tr.Mel = tr.Parakeet.MelConfig()
		tr.Filters = tr.Mel.NeMoFilterBank()
		tr.Spec.Family = modelType
	default:
		return nil, fmt.Errorf("engine: %s is model_type %q, not a speech model", spec.Repo, modelType)
	}
	tr.LoadTime = time.Since(t0)
	return tr, nil
}

// hfModelType reads model_type from a repo's config.json.
func hfModelType(repo string) (string, error) {
	return models.HFModelType(repo)
}

// loadRepoBPE loads tokenizer.json from a Hub repo or a folder.
func loadRepoBPE(repo string) (*tokenizer.BPE, error) {
	path := filepath.Join(repo, "tokenizer.json")
	if st, err := os.Stat(repo); err != nil || !st.IsDir() {
		if path, err = hub.Download(repo, "main", "tokenizer.json"); err != nil {
			return nil, err
		}
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	return tokenizer.LoadBPE(f)
}

// TranscribeWAV decodes a WAV file and transcribes it.
func (t *Transcriber) TranscribeWAV(path string, opts models.TranscribeOpts) (*TranscribeResult, error) {
	samples, rate, err := audio.ReadWAV(path)
	if err != nil {
		return nil, err
	}
	return t.Transcribe(samples, rate, opts)
}

// Transcribe runs the model over mono samples at any rate. Whisper cuts
// audio longer than 30 s into consecutive 30-second chunks whose
// transcripts are joined; Qwen3-ASR takes the whole clip in one pass
// (its encoder attends in 8-second windows and the decoder sees every
// audio token).
func (t *Transcriber) Transcribe(samples []float32, rate int, opts models.TranscribeOpts) (*TranscribeResult, error) {
	if t.Qwen != nil {
		return t.transcribeQwen(samples, rate, opts)
	}
	if t.Cohere != nil {
		return t.transcribeCohere(samples, rate, opts)
	}
	if t.Kyutai != nil {
		return t.transcribeKyutai(samples, rate, opts, nil)
	}
	if t.TinyASR != nil {
		return t.transcribeTinyASR(samples, rate, opts)
	}
	if t.Parakeet != nil || t.Indic != nil || t.Canary != nil {
		return t.transcribeConformer(samples, rate, opts)
	}
	start := time.Now()
	s16, err := audio.Resample(samples, rate, audio.WhisperSampleRate)
	if err != nil {
		return nil, err
	}
	res := &TranscribeResult{AudioSec: float64(len(s16)) / audio.WhisperSampleRate}
	chunk := audio.WhisperSampleRate * audio.WhisperChunkSec
	dev := t.Model.Device()
	var parts []string
	for off := 0; off < len(s16) || off == 0; off += chunk {
		end := min(off+chunk, len(s16))
		t0 := time.Now()
		mel, err := audio.LogMel(s16[off:end], t.Filters)
		if err != nil {
			return nil, err
		}
		res.MelMS += ms(time.Since(t0))
		melT, err := tensor.New(mel, []int{1, len(t.Filters), audio.WhisperFrames}, dev)
		if err != nil {
			return nil, err
		}
		t1 := time.Now()
		enc, err := t.Model.Encode(melT)
		if err != nil {
			return nil, err
		}
		res.EncodeMS += ms(time.Since(t1))
		t2 := time.Now()
		ids, err := t.Model.TranscribeEncoded(enc, opts)
		if err != nil {
			return nil, err
		}
		res.DecodeMS += ms(time.Since(t2))
		res.Tokens += len(ids)
		res.Chunks++
		ids32 := make([]int32, len(ids))
		for i, v := range ids {
			ids32[i] = int32(v)
		}
		// A chunk cut off mid-character ends in U+FFFD, as HF's decode.
		parts = append(parts, tokenizer.ReplaceInvalidUTF8(t.Tok.Decode(ids32)))
		if len(s16) == 0 {
			break
		}
	}
	res.Text = strings.TrimSpace(strings.Join(parts, ""))
	res.Language = opts.Language
	if wall := time.Since(start).Seconds(); wall > 0 {
		res.RealTimeX = res.AudioSec / wall
	}
	return res, nil
}

// conformerChunkSec bounds one IndicConformer / Canary-Qwen (and short
// Parakeet) encoder pass: the encoder attends over the whole chunk (memory grows
// with its square), so longer audio is cut into consecutive chunks whose
// transcripts are joined. 40 s is also Canary-Qwen's training maximum.
const conformerChunkSec = 40

// Parakeet takes audio over conformerChunkSec whole, with NeMo's local
// attention (its long-audio recipe: change_attention_model
// "rel_pos_local_attn", context [256, 256]); only beyond parakeetMaxSec,
// where the subsampling convolutions' activations near 4 GB, is it cut
// into chunks of that length.
const (
	parakeetLocalContext = 256
	parakeetMaxSec       = 20 * 60
)

// transcribeConformer is the Parakeet / IndicConformer / Canary-Qwen
// pipeline: 16 kHz audio, NeMo log-mel features, the FastConformer
// encoder, then greedy TDT / RNN-T / CTC decoding or (Canary-Qwen) the
// projected frames in the Qwen3 prompt, decoded greedily. IndicConformer
// needs opts.Language and takes opts.Decoder ("ctc", the default, or
// "rnnt"); Canary-Qwen takes opts.Prompt as the user turn (default
// "Transcribe the following: <|audioplaceholder|>"; the tag is appended
// when missing).
func (t *Transcriber) transcribeConformer(samples []float32, rate int, opts models.TranscribeOpts) (*TranscribeResult, error) {
	start := time.Now()
	var lang string
	if t.Indic != nil {
		var err error
		if lang, err = t.Indic.Language(opts.Language); err != nil {
			return nil, err
		}
	}
	s16, err := audio.Resample(samples, rate, audio.WhisperSampleRate)
	if err != nil {
		return nil, err
	}
	res := &TranscribeResult{AudioSec: float64(len(s16)) / audio.WhisperSampleRate, Language: lang}
	var prompt []int64
	var audioTag int64
	if t.Canary != nil {
		text := opts.Prompt
		if text == "" {
			text = "Transcribe the following: " + t.Canary.AudioTag
		} else if !strings.Contains(text, t.Canary.AudioTag) {
			text += " " + t.Canary.AudioTag
		}
		if prompt, audioTag, err = models.CanaryQwenPrompt(t.Tok, text, t.Canary.AudioTag); err != nil {
			return nil, err
		}
	}
	chunk := audio.WhisperSampleRate * conformerChunkSec
	local := false
	if t.Parakeet != nil && t.Canary == nil && t.Indic == nil && len(s16) > chunk {
		chunk, local = audio.WhisperSampleRate*parakeetMaxSec, true
	}
	minLen := 2*t.Mel.Hop + t.Mel.NFFT/2 + 1 // two frames, and room for reflect padding
	var parts []string
	for off := 0; off < len(s16) || off == 0; off += chunk {
		piece := s16[off:min(off+chunk, len(s16))]
		if len(piece) < minLen {
			if off > 0 {
				break // a sliver after the last full chunk
			}
			piece = append(slices.Clone(piece), make([]float32, minLen-len(piece))...)
		}
		t0 := time.Now()
		mel, frames, err := audio.NeMoLogMel(piece, t.Filters, t.Mel)
		if err != nil {
			return nil, err
		}
		res.MelMS += ms(time.Since(t0))
		t1 := time.Now()
		var enc *tensor.Tensor
		if t.Canary != nil {
			enc, err = t.Canary.Encode(mel, frames)
		} else if t.Indic != nil {
			enc, err = t.Indic.Enc.Encode(mel, frames)
		} else if local {
			enc, err = t.Parakeet.Enc.EncodeLocal(mel, frames, parakeetLocalContext)
		} else {
			enc, err = t.Parakeet.Enc.Encode(mel, frames)
		}
		if err != nil {
			return nil, err
		}
		res.EncodeMS += ms(time.Since(t1))
		t2 := time.Now()
		var ids []int64
		switch {
		case t.Canary != nil:
			ids, err = t.Canary.Generate(enc, prompt, audioTag, opts.MaxTokens, nil)
		case t.Indic == nil:
			ids, err = t.Parakeet.Decode(enc)
		case strings.EqualFold(opts.Decoder, "rnnt"):
			ids, err = t.Indic.DecodeRNNT(enc, lang)
		case opts.Decoder == "" || strings.EqualFold(opts.Decoder, "ctc"):
			ids, err = t.Indic.DecodeCTC(enc, lang)
		default:
			err = fmt.Errorf("IndicConformer: decoder %q (ctc or rnnt)", opts.Decoder)
		}
		if err != nil {
			return nil, err
		}
		res.DecodeMS += ms(time.Since(t2))
		res.Tokens += len(ids)
		res.Chunks++
		if t.Indic != nil {
			parts = append(parts, t.Indic.Text(ids, lang))
		} else {
			parts = append(parts, strings.TrimSpace(t.Tok.Decode(toInt32(ids))))
		}
		if len(s16) == 0 {
			break
		}
	}
	res.Text = strings.Join(slices.DeleteFunc(parts, func(s string) bool { return s == "" }), " ")
	if wall := time.Since(start).Seconds(); wall > 0 {
		res.RealTimeX = res.AudioSec / wall
	}
	return res, nil
}

// transcribeCohere is CohereAsrV2Processor + generate: 16 kHz audio, cut at
// its quietest points into chunks of at most 35 s when longer than 30 s;
// per chunk the dithered log-mel, the encoder, greedy decoding after the
// prompt (opts.Language or detection, opts.Mode verbatim or clean), and with
// opts.Words the word times of the transcript (CTC forced alignment refined
// by the word boundary head). Chunk texts are joined with a space, or none
// for Chinese and Japanese. opts.AlignText skips decoding and times the
// words of that text (forced alignment, over all the chunks of long audio as
// one sequence).
func (t *Transcriber) transcribeCohere(samples []float32, rate int, opts models.TranscribeOpts) (*TranscribeResult, error) {
	start := time.Now()
	tk := t.CohereTk
	prompt, err := tk.Prompt(opts.Language, opts.Mode)
	if err != nil {
		return nil, err
	}
	s16, err := audio.Resample(samples, rate, tk.Features.SamplingRate)
	if err != nil {
		return nil, err
	}
	res := &TranscribeResult{AudioSec: float64(len(s16)) / float64(tk.Features.SamplingRate), Language: opts.Language}
	chunks, _ := models.CohereASRSplit(len(s16), s16, tk.Features)
	minLen := 2 * tk.Features.Hop // two feature frames
	hopSec := float64(tk.Features.Hop) / float64(tk.Features.SamplingRate)
	var texts, errs []string
	var across []models.CohereASRChunkLogits // AlignText over several chunks
	offset := 0.0
	for _, c := range chunks {
		piece := s16[c.Start:c.End]
		if len(piece) < minLen {
			piece = append(slices.Clone(piece), make([]float32, minLen-len(piece))...)
		}
		t0 := time.Now()
		mel, frames, err := models.CohereASRFeatures(piece, t.Filters, tk.Features)
		if err != nil {
			return nil, err
		}
		res.MelMS += ms(time.Since(t0))
		t1 := time.Now()
		enc, err := t.Cohere.Encode(mel, frames)
		if err != nil {
			return nil, err
		}
		res.EncodeMS += ms(time.Since(t1))
		text := opts.AlignText
		if text == "" {
			t2 := time.Now()
			ids, err := t.Cohere.Generate(enc.Out, prompt, opts.MaxTokens, nil)
			if err != nil {
				return nil, err
			}
			res.DecodeMS += ms(time.Since(t2))
			res.Tokens += len(ids)
			text = tk.Decode(ids)
		}
		res.Chunks++
		if text = strings.TrimSpace(text); text != "" {
			texts = append(texts, text)
		}
		if opts.Words || opts.AlignText != "" {
			ctc, err := t.Cohere.WordTimestampLogits(enc)
			if err != nil {
				return nil, err
			}
			wb, err := t.Cohere.WordBoundaryLogits(enc, mel, frames)
			if err != nil {
				return nil, err
			}
			if opts.AlignText != "" && len(chunks) > 1 {
				across = append(across, models.CohereASRChunkLogits{CTC: ctc, Boundary: wb, SpecFrames: frames})
				offset += float64(frames) * hopSec
				continue
			}
			words, unaligned, msg := tk.AlignRow(text, opts.Language, ctc, t.Cohere.Cfg.Align.Vocab, wb, frames)
			if len(unaligned) > 0 {
				msg = fmt.Sprintf("%d words not timed. %s", len(unaligned), msg)
			}
			for _, w := range words {
				w.Start = math.Round((offset+w.Start)*100) / 100
				w.End = math.Round((offset+w.End)*100) / 100
				res.Words = append(res.Words, w)
			}
			if msg != "" {
				errs = append(errs, msg)
			}
		}
		offset += float64(frames) * hopSec
	}
	if across != nil {
		// one given text aligned over all the chunks as one sequence
		texts = []string{strings.TrimSpace(opts.AlignText)}
		words, unaligned, msg := tk.AlignAcross(opts.AlignText, opts.Language, across, t.Cohere.Cfg.Align.Vocab)
		res.Words = words
		if len(unaligned) > 0 {
			msg = fmt.Sprintf("%d words not timed. %s", len(unaligned), msg)
		}
		if msg != "" {
			errs = append(errs, msg)
		}
	}
	sep := " "
	if lang := strings.ToLower(opts.Language); lang == "zh" || lang == "ja" || ((lang == "" || lang == "auto") && models.CohereNoSpaceText(strings.Join(texts, ""))) {
		sep = ""
	}
	res.Text = strings.Join(texts, sep)
	if len(errs) > 0 {
		fmt.Fprintf(os.Stderr, "word timestamps: %s\n", strings.Join(errs, " "))
	}
	if wall := time.Since(start).Seconds(); wall > 0 {
		res.RealTimeX = res.AudioSec / wall
	}
	return res, nil
}

// qwen3ASRMinSamples mirrors the feature extractor's min_length.
const qwen3ASRMinSamples = 8000

// transcribeQwen is the Qwen3ASRProcessor pipeline: 16 kHz audio padded
// to ≥ 0.5 s, 128-bin log-mel zero-padded to whole 100-frame chunks,
// one encoder pass, then greedy decoding of "language <Name><asr_text>…".
func (t *Transcriber) transcribeQwen(samples []float32, rate int, opts models.TranscribeOpts) (*TranscribeResult, error) {
	start := time.Now()
	s16, err := audio.Resample(samples, rate, audio.WhisperSampleRate)
	if err != nil {
		return nil, err
	}
	res := &TranscribeResult{AudioSec: float64(len(s16)) / audio.WhisperSampleRate, Chunks: 1}
	if len(s16) < qwen3ASRMinSamples {
		s16 = append(slices.Clone(s16), make([]float32, qwen3ASRMinSamples-len(s16))...)
	}
	t0 := time.Now()
	mel, frames, err := audio.LogMelFrames(s16, t.Filters)
	if err != nil {
		return nil, err
	}
	ch := t.Qwen.Cfg.ChunkFrames()
	padded := (frames + ch - 1) / ch * ch
	nMel := len(t.Filters)
	full := make([]float32, nMel*padded)
	for b := range nMel {
		copy(full[b*padded:], mel[b*frames:(b+1)*frames])
	}
	res.MelMS = ms(time.Since(t0))
	t1 := time.Now()
	enc, err := t.Qwen.Encode(full, frames)
	if err != nil {
		return nil, err
	}
	audioEmb, err := t.Qwen.Project(enc)
	if err != nil {
		return nil, err
	}
	res.EncodeMS = ms(time.Since(t1))

	var prefill []int64
	if name := qwen3ASRLanguageName(opts.Language); name != "" {
		for _, id := range t.Tok.Encode("language " + name) {
			prefill = append(prefill, int64(id))
		}
		prefill = append(prefill, t.Qwen.Cfg.ASRTextID)
	}
	var system []int64
	if opts.Prompt != "" {
		for _, id := range t.Tok.Encode(opts.Prompt) {
			system = append(system, int64(id))
		}
	}
	t2 := time.Now()
	ids, err := t.Qwen.TranscribeAudio(audioEmb, system, prefill, opts.MaxTokens)
	if err != nil {
		return nil, err
	}
	res.DecodeMS = ms(time.Since(t2))
	res.Tokens = len(ids)
	all := append(slices.Clone(prefill), ids...)
	res.Language, res.Text = t.parseQwenOutput(all)
	if wall := time.Since(start).Seconds(); wall > 0 {
		res.RealTimeX = res.AudioSec / wall
	}
	return res, nil
}

// parseQwenOutput splits "language <Name><asr_text>text" into its parts
// (language code when the name is known, else the raw name).
func (t *Transcriber) parseQwenOutput(ids []int64) (lang, text string) {
	split := slices.Index(ids, t.Qwen.Cfg.ASRTextID)
	if split < 0 {
		return "", strings.TrimSpace(t.Tok.Decode(toInt32(ids)))
	}
	head := strings.TrimSpace(t.Tok.Decode(toInt32(ids[:split])))
	name := strings.TrimSpace(strings.TrimPrefix(head, "language"))
	lang = name
	for code, n := range qwen3ASRLanguages {
		if strings.EqualFold(n, name) {
			lang = code
			break
		}
	}
	if strings.EqualFold(name, "none") {
		lang = ""
	}
	return lang, strings.TrimSpace(t.Tok.Decode(toInt32(ids[split+1:])))
}

func toInt32(ids []int64) []int32 {
	out := make([]int32, len(ids))
	for i, v := range ids {
		out[i] = int32(v)
	}
	return out
}

// qwen3ASRLanguages is the processor's LANGUAGE_CODE_TO_NAME table.
var qwen3ASRLanguages = map[string]string{
	"ar": "Arabic", "yue": "Cantonese", "zh": "Chinese", "cs": "Czech", "da": "Danish", "nl": "Dutch",
	"en": "English", "fil": "Filipino", "fi": "Finnish", "fr": "French", "de": "German", "el": "Greek",
	"hi": "Hindi", "hu": "Hungarian", "id": "Indonesian", "it": "Italian", "ja": "Japanese", "ko": "Korean",
	"mk": "Macedonian", "ms": "Malay", "fa": "Persian", "pl": "Polish", "pt": "Portuguese", "ro": "Romanian",
	"ru": "Russian", "es": "Spanish", "sv": "Swedish", "th": "Thai", "tr": "Turkish", "vi": "Vietnamese",
}

// qwen3ASRLanguageName maps a code ("en") or name ("English") to the name
// the model was trained with; "" means auto-detect.
func qwen3ASRLanguageName(lang string) string {
	if lang == "" {
		return ""
	}
	if n, ok := qwen3ASRLanguages[strings.ToLower(lang)]; ok {
		return n
	}
	for _, n := range qwen3ASRLanguages {
		if strings.EqualFold(n, lang) {
			return n
		}
	}
	return lang
}

func ms(d time.Duration) float64 { return float64(d.Microseconds()) / 1000 }

// Describe is a one-line summary.
func (t *Transcriber) Describe() string {
	n := 0
	if t.Model != nil {
		n = t.Model.ParamCount()
	} else if t.Qwen != nil {
		n = t.Qwen.ParamCount()
	} else if t.Parakeet != nil {
		n = t.Parakeet.ParamCount()
	} else if t.Indic != nil {
		n = t.Indic.ParamCount()
	} else if t.Canary != nil {
		n = t.Canary.ParamCount()
	} else if t.Cohere != nil {
		n = t.Cohere.ParamCount()
	} else if t.Kyutai != nil {
		n = t.Kyutai.LM.ParamCount() + t.Kyutai.Mimi.ParamCount()
	} else if t.TinyASR != nil {
		n = t.TinyASR.ParamCount()
	}
	return fmt.Sprintf("%s (%.0fM params)", t.Spec.ID, float64(n)/1e6)
}

// transcribeKyutai is delayed-streams-modeling's stt_from_file_pytorch.py:
// the audio resampled to 24 kHz (julius' resample_frac), streamed through
// Mimi and the LM 80 ms at a time between the release's silence prefix and
// suffix, greedy. onUpdate, when set, receives what every 80 ms push
// decided (text pieces as soon as their token is emitted, words once the
// token after them closes them); the result lists the words with
// opts.Words.
func (t *Transcriber) transcribeKyutai(samples []float32, rate int, opts models.TranscribeOpts, onUpdate func(models.KyutaiSTTUpdate)) (*TranscribeResult, error) {
	start := time.Now()
	m := t.Kyutai
	x, err := audio.ResampleFrac(samples, rate, m.SampleRate())
	if err != nil {
		return nil, err
	}
	res := &TranscribeResult{AudioSec: float64(len(x)) / float64(m.SampleRate()), Language: opts.Language}
	s := m.NewStream()
	var words []models.KyutaiSTTWord
	fs := m.FrameSamples()
	for off := 0; off < len(x); off += fs {
		u, err := s.Push(x[off:min(off+fs, len(x))])
		if err != nil {
			return nil, err
		}
		words = append(words, u.Words...)
		if onUpdate != nil {
			onUpdate(u)
		}
	}
	u, err := s.Flush()
	if err != nil {
		return nil, err
	}
	words = append(words, u.Words...)
	if onUpdate != nil {
		onUpdate(u)
	}
	toks := s.Tokens()
	res.Text = m.Text(toks)
	res.Tokens = len(toks)
	res.Chunks = 1
	for _, w := range words {
		if opts.Words {
			res.Words = append(res.Words, models.CohereASRWord{Text: w.Text, Start: w.Start, End: w.End})
		}
	}
	res.DecodeMS = ms(time.Since(start))
	if wall := time.Since(start).Seconds(); wall > 0 {
		res.RealTimeX = res.AudioSec / wall
	}
	return res, nil
}

// StreamWAV transcribes a WAV file with a streaming model (Kyutai STT),
// pushing it 80 ms at a time and calling onUpdate with what each push
// decided.
func (t *Transcriber) StreamWAV(path string, opts models.TranscribeOpts, onUpdate func(models.KyutaiSTTUpdate)) (*TranscribeResult, error) {
	if t.Kyutai == nil {
		return nil, errors.New("engine: streaming transcription needs a streaming model (kyutai/stt-*)")
	}
	samples, rate, err := audio.ReadWAV(path)
	if err != nil {
		return nil, err
	}
	return t.transcribeKyutai(samples, rate, opts, onUpdate)
}

// transcribeTinyASR is TinyASR's full-context pass over 16 kHz audio
// (pieces of at most 20 s, cut at the quietest 40 ms of each one's last
// 5 s), beam search of width 4 (opts.Decoder "greedy": greedy), in
// opts.Language (a code the model names; default its first language).
// The words, with times, come out with opts.Words.
func (t *Transcriber) transcribeTinyASR(samples []float32, rate int, opts models.TranscribeOpts) (*TranscribeResult, error) {
	start := time.Now()
	lang, err := t.TinyASR.LangIndex(opts.Language)
	if err != nil {
		return nil, err
	}
	s16, err := audio.Resample(samples, rate, 16000)
	if err != nil {
		return nil, err
	}
	beam := 4
	if strings.EqualFold(opts.Decoder, "greedy") {
		beam = 1
	}
	ws := t.TinyASR.Transcribe(s16, lang, beam)
	res := &TranscribeResult{Text: models.TinyASRText(ws), Language: t.TinyASR.Langs[lang].Code, AudioSec: float64(len(s16)) / 16000, Tokens: len(ws)}
	if opts.Words {
		for _, w := range ws {
			res.Words = append(res.Words, models.CohereASRWord{Text: w.Text, Start: float64(w.Start), End: float64(w.End)})
		}
	}
	res.DecodeMS = ms(time.Since(start))
	if wall := time.Since(start).Seconds(); wall > 0 {
		res.RealTimeX = res.AudioSec / wall
	}
	return res, nil
}
