package engine

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"strconv"
	"strings"
	"time"

	"github.com/sushvibez/light/audio"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/models"
)

// Limits bounds what one HTTP request may ask of the server. Zero fields
// take DefaultLimits' values.
type Limits struct {
	JSONBytes       int64   // chat / embeddings request body (images ride inline as data URLs)
	UploadBytes     int64   // whole multipart audio request body
	AudioSeconds    float64 // decoded audio for /v1/audio/transcriptions
	ConverseSeconds float64 // decoded audio for /v1/audio/conversations
	ExtraSeconds    float64 // extra_seconds of /v1/audio/conversations
	EmbedInputs     int     // strings per embeddings request
	EmbedTokens     int     // padded tokens (inputs × longest input) per embeddings request
	MaxTokens       int     // max_tokens of a chat completion
	SpeechChars     int     // input characters of /v1/audio/speech
	// AllowDownload lets a request load a model that is not fully cached
	// (a Hub download the client chose). Off by default: requests may load
	// only the ids / repos in Allow, local files and fully cached repos.
	AllowDownload bool
	Allow         []string
}

// DefaultLimits are the OpenAIHandler limits.
var DefaultLimits = Limits{
	JSONBytes:       32 << 20,
	UploadBytes:     64 << 20,
	AudioSeconds:    30 * 60,
	ConverseSeconds: 5 * 60,
	ExtraSeconds:    30,
	EmbedInputs:     256,
	EmbedTokens:     64 << 10,
	MaxTokens:       1 << 17,
	SpeechChars:     4096,
}

func (l Limits) withDefaults() Limits {
	d := DefaultLimits
	if l.JSONBytes <= 0 {
		l.JSONBytes = d.JSONBytes
	}
	if l.UploadBytes <= 0 {
		l.UploadBytes = d.UploadBytes
	}
	if l.AudioSeconds <= 0 {
		l.AudioSeconds = d.AudioSeconds
	}
	if l.ConverseSeconds <= 0 {
		l.ConverseSeconds = d.ConverseSeconds
	}
	if l.ExtraSeconds <= 0 {
		l.ExtraSeconds = d.ExtraSeconds
	}
	if l.EmbedInputs <= 0 {
		l.EmbedInputs = d.EmbedInputs
	}
	if l.EmbedTokens <= 0 {
		l.EmbedTokens = d.EmbedTokens
	}
	if l.MaxTokens <= 0 {
		l.MaxTokens = d.MaxTokens
	}
	if l.SpeechChars <= 0 {
		l.SpeechChars = d.SpeechChars
	}
	return l
}

// OpenAIHandler serves the subset of the OpenAI REST API that chat clients
// use: GET /v1/models, POST /v1/chat/completions (streaming and not) and
// POST /v1/completions (raw prompts as text or token ids, with timings).
// "model" in a request may be a catalog id; if it differs from the loaded
// model, the runtime loads it first. Requests are bounded by
// DefaultLimits.
func OpenAIHandler(rt *Runtime) http.Handler { return OpenAIHandlerLimits(rt, DefaultLimits) }

// OpenAIHandlerLimits is OpenAIHandler with explicit request limits.
func OpenAIHandlerLimits(rt *Runtime, lim Limits) http.Handler {
	lim = lim.withDefaults()
	mux := http.NewServeMux()
	mux.HandleFunc("GET /v1/models", func(w http.ResponseWriter, _ *http.Request) {
		entries, _ := Catalog()
		type mdl struct {
			ID      string `json:"id"`
			Object  string `json:"object"`
			OwnedBy string `json:"owned_by"`
			Created int64  `json:"created"`
		}
		data := make([]mdl, 0, len(entries))
		for _, e := range entries {
			data = append(data, mdl{ID: e.Spec.ID, Object: "model", OwnedBy: "light", Created: 0})
		}
		writeJSON(w, map[string]any{"object": "list", "data": data})
	})
	mux.HandleFunc("POST /v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		var req chatRequest
		if !decodeJSON(w, r, lim.JSONBytes, &req) {
			return
		}
		if len(req.Messages) == 0 {
			httpErr(w, 400, "messages required")
			return
		}
		opts := GenOpts{MaxTokens: req.MaxTokens, Temperature: 0.7, TopP: 0.9}
		if req.Temperature != nil {
			opts.Temperature = float32(*req.Temperature)
		}
		if req.TopP != nil {
			opts.TopP = float32(*req.TopP)
		}
		if req.Seed != nil {
			opts.Seed = uint64(*req.Seed)
		}
		if on := req.TemplateKwargs.EnableThinking; on != nil {
			opts.NoThink = !*on
		}
		if opts.Effort = req.TemplateKwargs.Effort; opts.Effort == "" {
			opts.Effort = req.Effort
		}
		if opts.Effort == "none" { // OpenAI's name
			opts.Effort = "off"
		}
		if msg := validateGenOpts(req, lim); msg != "" {
			httpErr(w, 400, msg)
			return
		}
		// The lease pins the selected model (no other request can replace
		// it or generate on it) until the response is written.
		lease, err := acquireModel(r.Context(), rt, lim, req.Model)
		if err != nil {
			loadErr(w, err)
			return
		}
		defer lease.Release()
		m := lease.Model()
		id := fmt.Sprintf("chatcmpl-%d", time.Now().UnixNano())
		created := time.Now().Unix()
		if !req.Stream {
			text, st, err := lease.Generate(r.Context(), req.Messages, opts, nil)
			if errors.Is(err, ErrOptions) {
				httpErr(w, 400, err.Error())
				return
			}
			if err != nil {
				httpErr(w, 500, err.Error())
				return
			}
			writeJSON(w, map[string]any{
				"id": id, "object": "chat.completion", "created": created, "model": m.Spec.ID,
				"choices": []any{map[string]any{
					"index": 0, "message": Message{Role: "assistant", Content: text}, "finish_reason": finish(st),
				}},
				"usage": map[string]int{"prompt_tokens": st.PromptTokens, "completion_tokens": st.Tokens, "total_tokens": st.PromptTokens + st.Tokens},
			})
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("Cache-Control", "no-cache")
		fl, _ := w.(http.Flusher)
		send := func(v any) {
			b, _ := json.Marshal(v)
			fmt.Fprintf(w, "data: %s\n\n", b)
			if fl != nil {
				fl.Flush()
			}
		}
		chunk := func(delta map[string]any, fin any) map[string]any {
			return map[string]any{
				"id": id, "object": "chat.completion.chunk", "created": created, "model": m.Spec.ID,
				"choices": []any{map[string]any{"index": 0, "delta": delta, "finish_reason": fin}},
			}
		}
		send(chunk(map[string]any{"role": "assistant", "content": ""}, nil))
		_, st, err := lease.Generate(r.Context(), req.Messages, opts, func(s string) {
			send(chunk(map[string]any{"content": s}, nil))
		})
		if err != nil && !errors.Is(err, context.Canceled) {
			send(map[string]any{"error": map[string]string{"message": err.Error()}})
		} else {
			send(chunk(map[string]any{}, finish(st)))
		}
		fmt.Fprint(w, "data: [DONE]\n\n")
		if fl != nil {
			fl.Flush()
		}
	})
	mux.HandleFunc("POST /v1/completions", func(w http.ResponseWriter, r *http.Request) { completions(w, r, rt, lim) })
	// OpenAI audio API: multipart form with `file` (WAV), optional `model`
	// (catalog id of a speech-to-text repo), `language`, `response_format`,
	// and (Light extensions) `prompt` for Qwen3-ASR (context) and
	// Canary-Qwen (the user turn), `decoder` (ctc / rnnt) for IndicConformer.
	mux.HandleFunc("POST /v1/audio/transcriptions", func(w http.ResponseWriter, r *http.Request) {
		samples, rate, ok := readWAVUpload(w, r, lim.UploadBytes, lim.AudioSeconds)
		if !ok {
			return
		}
		tr, err := ensureSTT(rt, lim, r.FormValue("model"))
		if err != nil {
			loadErr(w, err)
			return
		}
		res, err := tr.Transcribe(samples, rate, models.TranscribeOpts{Language: r.FormValue("language"), Prompt: r.FormValue("prompt"),
			Decoder: r.FormValue("decoder")}) // Light extension: IndicConformer's ctc / rnnt
		if err != nil {
			httpErr(w, 500, err.Error())
			return
		}
		if r.FormValue("response_format") == "text" {
			w.Header().Set("Content-Type", "text/plain; charset=utf-8")
			fmt.Fprintln(w, res.Text)
			return
		}
		writeJSON(w, res)
	})
	// OpenAI embeddings API: {"model", "input": string | [string]} →
	// L2-normalised float vectors. Task prefixes ("task: search result |
	// query: …", "title: none | text: …") are the caller's to add, or (a
	// Light extension) "prompt" names one of the model's
	// sentence-transformers prompts ("query", "document"), put in front of
	// every input as the model expects (Qwen3-Embedding's instruction,
	// Nemotron Embed's "query: " through its retrieval template).
	mux.HandleFunc("POST /v1/embeddings", func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Model          string          `json:"model"`
			Input          json.RawMessage `json:"input"`
			EncodingFormat string          `json:"encoding_format"`
			Prompt         string          `json:"prompt"`
		}
		if !decodeJSON(w, r, lim.JSONBytes, &req) {
			return
		}
		if req.EncodingFormat != "" && req.EncodingFormat != "float" {
			httpErr(w, 400, "only encoding_format \"float\" is supported")
			return
		}
		var texts []string
		var one string
		if json.Unmarshal(req.Input, &one) == nil {
			texts = []string{one}
		} else if json.Unmarshal(req.Input, &texts) != nil || len(texts) == 0 {
			httpErr(w, 400, "input must be a string or a non-empty array of strings")
			return
		}
		if len(texts) > lim.EmbedInputs {
			httpErr(w, http.StatusRequestEntityTooLarge, fmt.Sprintf("%d inputs exceeds the limit of %d per request", len(texts), lim.EmbedInputs))
			return
		}
		e, err := ensureEmbedder(rt, lim, req.Model)
		if err != nil {
			loadErr(w, err)
			return
		}
		prefix := ""
		if req.Prompt != "" {
			p, ok := e.Prompts[req.Prompt]
			if !ok {
				httpErr(w, 400, fmt.Sprintf("model %s has no prompt %q", e.Spec.ID, req.Prompt))
				return
			}
			prefix = p
		}
		vecs, tokens, err := e.EmbedPrefixed(texts, prefix, lim.EmbedTokens)
		if errors.Is(err, ErrEmbedTooLarge) {
			httpErr(w, http.StatusRequestEntityTooLarge, err.Error())
			return
		}
		if err != nil {
			httpErr(w, 500, err.Error())
			return
		}
		type item struct {
			Object    string    `json:"object"`
			Index     int       `json:"index"`
			Embedding []float32 `json:"embedding"`
		}
		data := make([]item, len(vecs))
		for i, v := range vecs {
			data[i] = item{Object: "embedding", Index: i, Embedding: v}
		}
		writeJSON(w, map[string]any{
			"object": "list", "data": data, "model": e.Spec.ID,
			"usage": map[string]int{"prompt_tokens": tokens, "total_tokens": tokens},
		})
	})
	// Speech-to-speech (Moshi): multipart form with `file` (WAV of the
	// user's turn), optional `model`, `extra_seconds` (silence appended so
	// the reply can finish, default 2), `greedy` ("1" for argmax), `seed`,
	// and `response_format`: "json" (default: text, timings and the reply
	// as base64 WAV in audio_wav_base64) or "wav" (audio/wav body, text in
	// the X-Light-Text header).
	mux.HandleFunc("POST /v1/audio/conversations", func(w http.ResponseWriter, r *http.Request) {
		samples, rate, ok := readWAVUpload(w, r, lim.UploadBytes, lim.ConverseSeconds)
		if !ok {
			return
		}
		opts := ConverseOpts{Greedy: r.FormValue("greedy") == "1"}
		if s := r.FormValue("extra_seconds"); s != "" {
			v, err := strconv.ParseFloat(s, 64)
			if err != nil || math.IsNaN(v) || v < 0 || v > lim.ExtraSeconds {
				httpErr(w, 400, fmt.Sprintf("extra_seconds must be a number in [0, %g]", lim.ExtraSeconds))
				return
			}
			opts.ExtraSec = v
		}
		if s := r.FormValue("seed"); s != "" {
			v, err := strconv.ParseInt(s, 10, 64)
			if err != nil {
				httpErr(w, 400, "seed must be an integer")
				return
			}
			opts.Seed = v
		}
		sp, err := ensureSpeech(rt, lim, r.FormValue("model"))
		if err != nil {
			loadErr(w, err)
			return
		}
		res, err := sp.Converse(samples, rate, opts)
		if err != nil {
			httpErr(w, 500, err.Error())
			return
		}
		var wav bytes.Buffer
		if err := audio.WriteWAV16(&wav, res.Audio, res.SampleRate); err != nil {
			httpErr(w, 500, err.Error())
			return
		}
		if r.FormValue("response_format") == "wav" {
			w.Header().Set("Content-Type", "audio/wav")
			w.Header().Set("X-Light-Text", strconv.Quote(res.Text))
			_, _ = w.Write(wav.Bytes())
			return
		}
		writeJSON(w, struct {
			*ConverseResult
			AudioWAV string `json:"audio_wav_base64"`
		}{res, base64.StdEncoding.EncodeToString(wav.Bytes())})
	})
	// OpenAI speech API: {"model", "input", "voice", "instructions",
	// "response_format": "wav" (default) or "pcm" (16-bit little-endian
	// mono at the model's rate, in X-Light-Sample-Rate), "speed"} → audio.
	// model is the loaded TTS model, "tts-1" / "tts-1-hd" /
	// "gpt-4o-mini-tts" (the loaded one), or a Hub repo / folder to load
	// (Kokoro-82M, Parler-TTS, Veena, IndicF5, indic-speak, Breeze TTS 2).
	// For Parler-TTS, instructions is the voice description and voice maps
	// to one (ParlerDescription); speed is Kokoro's and IndicF5's. For
	// indic-speak, instructions is the style and voice the speaker; IndicF5
	// speaks in its model card's example voice. For Breeze TTS 2
	// instructions is the voice instruction and voice a speaker S0..S9.
	// Extra fields: "seed" (sampling), "cfg_scale" (Breeze: guidance of
	// the instruction, 0 or 1 none, the card suggests 4).
	mux.HandleFunc("POST /v1/audio/speech", func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Model          string   `json:"model"`
			Input          string   `json:"input"`
			Voice          string   `json:"voice"`
			Instructions   string   `json:"instructions"`
			ResponseFormat string   `json:"response_format"`
			Speed          *float64 `json:"speed"`
			Seed           uint64   `json:"seed"`
			CFGScale       *float64 `json:"cfg_scale"`
		}
		if !decodeJSON(w, r, lim.JSONBytes, &req) {
			return
		}
		if strings.TrimSpace(req.Input) == "" {
			httpErr(w, 400, "input is empty")
			return
		}
		if n := len([]rune(req.Input)); n > lim.SpeechChars {
			httpErr(w, http.StatusRequestEntityTooLarge, fmt.Sprintf("input has %d characters; the limit is %d", n, lim.SpeechChars))
			return
		}
		format := req.ResponseFormat
		if format == "" {
			format = "wav"
		}
		if format != "wav" && format != "pcm" {
			httpErr(w, 400, fmt.Sprintf("response_format %q is not supported (wav, pcm)", format))
			return
		}
		tts, err := ensureTTS(rt, lim, req.Model)
		if err != nil {
			loadErr(w, err)
			return
		}
		tr := TTSRequest{Text: req.Input, Voice: req.Voice, Seed: req.Seed}
		if req.Speed != nil {
			if *req.Speed < 0.25 || *req.Speed > 4 {
				httpErr(w, 400, "speed must be in [0.25, 4]")
				return
			}
			if tts.Kind == "parler" && *req.Speed != 1 {
				httpErr(w, 400, "Parler-TTS has no speed setting: describe the pace in instructions")
				return
			}
			if (tts.Kind == "veena" || tts.Kind == "indicspeak" || tts.Kind == "breeze") && *req.Speed != 1 {
				httpErr(w, 400, tts.Kind+" has no speed setting")
				return
			}
			tr.Speed = *req.Speed
		}
		if req.CFGScale != nil && tts.Kind != "breeze" {
			httpErr(w, 400, "cfg_scale is Breeze TTS 2's only")
			return
		}
		if req.CFGScale != nil {
			if *req.CFGScale < 0 || *req.CFGScale > 20 {
				httpErr(w, 400, "cfg_scale must be in [0, 20]")
				return
			}
			tr.CFGScale = *req.CFGScale
		}
		if tts.Kind == "parler" || tts.Kind == "indicspeak" || tts.Kind == "breeze" {
			tr.Description = req.Instructions
		}
		samples, err := tts.Speak(tr)
		if err != nil {
			httpErr(w, 500, err.Error())
			return
		}
		w.Header().Set("X-Light-Sample-Rate", strconv.Itoa(tts.Rate))
		if format == "pcm" {
			pcm := make([]byte, 2*len(samples))
			for i, v := range samples {
				q := int16(math.Round(float64(max(-1, min(1, v))) * 32767))
				pcm[2*i], pcm[2*i+1] = byte(q), byte(uint16(q)>>8)
			}
			w.Header().Set("Content-Type", "audio/pcm")
			_, _ = w.Write(pcm)
			return
		}
		var wav bytes.Buffer
		if err := audio.WriteWAV16(&wav, samples, tts.Rate); err != nil {
			httpErr(w, 500, err.Error())
			return
		}
		w.Header().Set("Content-Type", "audio/wav")
		_, _ = w.Write(wav.Bytes())
	})
	mux.HandleFunc("GET /health", func(w http.ResponseWriter, _ *http.Request) {
		writeJSON(w, rt.Status())
	})
	return cors(mux)
}

// completions is the OpenAI completions API without streaming: the prompt
// is used as given, with no chat template. "prompt" is a string (tokenized,
// with the model's BOS when it has one) or an array of token ids, the form
// for a caller that renders the template itself or compares backends on the
// same input. Beyond the OpenAI fields, "ignore_eos" generates max_tokens
// whatever comes out, the choice carries the generated "token_ids", and
// "timings" the prefill, the first token and the whole run in ms.
func completions(w http.ResponseWriter, r *http.Request, rt *Runtime, lim Limits) {
	var req struct {
		chatRequest
		Prompt    json.RawMessage `json:"prompt"`
		IgnoreEOS bool            `json:"ignore_eos"`
	}
	if !decodeJSON(w, r, lim.JSONBytes, &req) {
		return
	}
	var text string
	var ids []int32
	if json.Unmarshal(req.Prompt, &text) != nil && json.Unmarshal(req.Prompt, &ids) != nil {
		httpErr(w, 400, "prompt must be a string or an array of token ids")
		return
	}
	if text == "" && len(ids) == 0 {
		httpErr(w, 400, "prompt required")
		return
	}
	if req.Stream {
		httpErr(w, 400, "stream is not supported here; use /v1/chat/completions")
		return
	}
	if msg := validateGenOpts(req.chatRequest, lim); msg != "" {
		httpErr(w, 400, msg)
		return
	}
	opts := GenOpts{MaxTokens: req.MaxTokens, Temperature: 0.7, TopP: 0.9, IgnoreEOS: req.IgnoreEOS}
	if req.Temperature != nil {
		opts.Temperature = float32(*req.Temperature)
	}
	if req.TopP != nil {
		opts.TopP = float32(*req.TopP)
	}
	if req.Seed != nil {
		opts.Seed = uint64(*req.Seed)
	}
	lease, err := acquireModel(r.Context(), rt, lim, req.Model)
	if err != nil {
		loadErr(w, err)
		return
	}
	defer lease.Release()
	m := lease.Model()
	if text != "" {
		ids = m.Tok.Encode(text)
		if m.hasBOS && (len(ids) == 0 || int64(ids[0]) != m.bos) {
			ids = append([]int32{int32(m.bos)}, ids...)
		}
	}
	out, st, err := lease.GenerateTokens(r.Context(), ids, opts, nil)
	if err != nil {
		httpErr(w, 500, err.Error())
		return
	}
	tokenIDs := st.IDs
	if tokenIDs == nil {
		tokenIDs = []int32{}
	}
	writeJSON(w, map[string]any{
		"id": fmt.Sprintf("cmpl-%d", time.Now().UnixNano()), "object": "text_completion", "created": time.Now().Unix(), "model": m.Spec.ID,
		"choices": []any{map[string]any{"index": 0, "text": out, "token_ids": tokenIDs, "finish_reason": finish(st)}},
		"usage":   map[string]int{"prompt_tokens": st.PromptTokens, "completion_tokens": st.Tokens, "total_tokens": st.PromptTokens + st.Tokens},
		"timings": map[string]float64{"prefill_ms": st.PrefillMS, "first_token_ms": st.FirstTokenMS, "total_ms": st.TotalMS},
	})
}

// tooLarge reports whether err comes from an http.MaxBytesReader limit
// (multipart wraps it without %w, so the message is checked too).
func tooLarge(err error) bool {
	var mbe *http.MaxBytesError
	return errors.As(err, &mbe) || (err != nil && strings.Contains(err.Error(), "request body too large"))
}

// decodeJSON decodes a body of at most limit bytes into v, writing a 413
// or 400 and returning false on failure.
func decodeJSON(w http.ResponseWriter, r *http.Request, limit int64, v any) bool {
	r.Body = http.MaxBytesReader(w, r.Body, limit)
	if err := json.NewDecoder(r.Body).Decode(v); err != nil {
		if tooLarge(err) {
			httpErr(w, http.StatusRequestEntityTooLarge, fmt.Sprintf("request body exceeds %d bytes", limit))
		} else {
			httpErr(w, 400, "invalid JSON: "+err.Error())
		}
		return false
	}
	return true
}

// readWAVUpload parses a multipart body of at most limit bytes and decodes
// its `file` field as WAV of at most maxSec seconds, writing the error
// response and returning ok=false on failure.
func readWAVUpload(w http.ResponseWriter, r *http.Request, limit int64, maxSec float64) (samples []float32, rate int, ok bool) {
	r.Body = http.MaxBytesReader(w, r.Body, limit)
	if err := r.ParseMultipartForm(8 << 20); err != nil {
		if tooLarge(err) {
			httpErr(w, http.StatusRequestEntityTooLarge, fmt.Sprintf("request body exceeds %d bytes", limit))
		} else {
			httpErr(w, 400, "multipart form required: "+err.Error())
		}
		return nil, 0, false
	}
	f, _, err := r.FormFile("file")
	if err != nil {
		httpErr(w, 400, "missing file field")
		return nil, 0, false
	}
	defer f.Close()
	raw, err := io.ReadAll(f) // bounded by limit
	if err != nil {
		httpErr(w, 400, err.Error())
		return nil, 0, false
	}
	samples, rate, err = audio.DecodeWAV(raw)
	if err != nil {
		httpErr(w, 400, "only WAV input is supported: "+err.Error())
		return nil, 0, false
	}
	if sec := float64(len(samples)) / float64(rate); sec > maxSec {
		httpErr(w, http.StatusRequestEntityTooLarge, fmt.Sprintf("audio is %.0f s, the limit is %.0f s", sec, maxSec))
		return nil, 0, false
	}
	return samples, rate, true
}

// validateGenOpts checks a chat request's numeric options; "" when valid.
func validateGenOpts(req chatRequest, lim Limits) string {
	if req.MaxTokens < 0 || req.MaxTokens > lim.MaxTokens {
		return fmt.Sprintf("max_tokens must be in [0, %d]", lim.MaxTokens)
	}
	if t := req.Temperature; t != nil && (*t < 0 || *t > 100) {
		return "temperature must be in [0, 100]"
	}
	if p := req.TopP; p != nil && (*p < 0 || *p > 1) {
		return "top_p must be in [0, 1]"
	}
	return ""
}

type chatRequest struct {
	Model       string    `json:"model"`
	Messages    []Message `json:"messages"`
	Stream      bool      `json:"stream"`
	MaxTokens   int       `json:"max_tokens"`
	Temperature *float64  `json:"temperature"`
	TopP        *float64  `json:"top_p"`
	Seed        *int64    `json:"seed"`
	Effort      string    `json:"reasoning_effort"`
	// TemplateKwargs is vLLM's and SGLang's field; only enable_thinking and
	// reasoning_effort are read.
	TemplateKwargs struct {
		EnableThinking *bool  `json:"enable_thinking"`
		Effort         string `json:"reasoning_effort"`
	} `json:"chat_template_kwargs"`
}

// acquireModel leases the chat model a request names (a catalog id, or
// ""/"default" for whatever is loaded), loading it first when another
// model is loaded. Selection and lease are atomic: the returned lease's
// model is the requested one and stays loaded until Release. A load runs
// under ctx (the request's), so a client that disconnects stops waiting
// and, if no other request waits on the same load, cancels it.
func acquireModel(ctx context.Context, rt *Runtime, lim Limits, id string) (*Lease, error) {
	anyModel := id == "" || strings.EqualFold(id, "default")
	l, err := rt.Acquire(func(m *Model) bool { return anyModel || id == m.Spec.ID })
	if !errors.Is(err, ErrNoModel) {
		return l, err
	}
	if anyModel {
		return nil, errors.New("no model loaded; pass a catalog id as \"model\"")
	}
	entries, _ := Catalog()
	for _, e := range entries {
		if e.Spec.ID == id {
			if err := lim.mayLoad(e.Spec); err != nil {
				return nil, err
			}
			return rt.LoadAndAcquireContext(ctx, e.Spec)
		}
	}
	if m := rt.Model(); m != nil {
		return nil, fmt.Errorf("model %q not in catalog (loaded: %s)", id, m.Spec.ID)
	}
	return nil, fmt.Errorf("model %q not in catalog", id)
}

// ensureEmbedder returns the loaded embedder, loading the requested (or the
// first cached) embedding catalog entry when needed.
func ensureEmbedder(rt *Runtime, lim Limits, id string) (*Embedder, error) {
	if e := rt.Embedder(); e != nil && (id == "" || e.Spec.ID == id) {
		return e, nil
	}
	entries, _ := Catalog()
	var refused error
	for _, e := range entries {
		if e.Kind == "embedding" && (id == "" || e.Spec.ID == id) {
			if refused = lim.mayLoad(e.Spec); refused != nil {
				continue
			}
			return rt.LoadEmbedder(e.Spec)
		}
	}
	if refused != nil {
		return nil, refused
	}
	if id == "" {
		return nil, errors.New("no embedding model in the catalog")
	}
	return nil, fmt.Errorf("embedding model %q not in catalog", id)
}

// ensureSTT returns the loaded transcriber, loading the requested (or the
// first cached) Whisper catalog entry when needed.
func ensureSTT(rt *Runtime, lim Limits, id string) (*Transcriber, error) {
	if t := rt.STT(); t != nil && (id == "" || id == t.Spec.ID) {
		return t, nil
	}
	entries, _ := Catalog()
	var refused error
	for _, e := range entries {
		if e.Kind == "stt" && (id == "" || e.Spec.ID == id) {
			if refused = lim.mayLoad(e.Spec); refused != nil {
				continue
			}
			return rt.LoadSTT(e.Spec)
		}
	}
	if refused != nil {
		return nil, refused
	}
	if id != "" {
		return nil, fmt.Errorf("speech model %q not in catalog", id)
	}
	return nil, errors.New("no Whisper checkpoint in the HF cache")
}

// ensureTTS returns the loaded text-to-speech model when id is empty, one
// of OpenAI's model names or the loaded model's id; otherwise it loads id
// (a Hub repo or a folder) on the CPU.
func ensureTTS(rt *Runtime, lim Limits, id string) (*TTS, error) {
	t := rt.TTS()
	switch id {
	case "", "tts-1", "tts-1-hd", "gpt-4o-mini-tts":
		if t == nil {
			return nil, errors.New("no text-to-speech model loaded: start light serve -tts <repo> or name a repo in model")
		}
		return t, nil
	}
	if t != nil && (id == t.Spec.ID || id == t.Spec.Repo) {
		return t, nil
	}
	if !strings.Contains(id, "/") && !strings.Contains(id, "\\") {
		return nil, fmt.Errorf("text-to-speech model %q: give a Hub repo (org/name) or a folder", id)
	}
	spec := Spec{ID: id, Repo: id}
	if err := lim.mayLoad(spec); err != nil {
		return nil, err
	}
	return rt.LoadTTS(spec)
}

// ensureSpeech returns the loaded Moshi stack, loading the requested (or
// the first cached) speech catalog entry when needed.
func ensureSpeech(rt *Runtime, lim Limits, id string) (*Speech, error) {
	if s := rt.Speech(); s != nil && (id == "" || id == s.Spec.ID) {
		return s, nil
	}
	entries, _ := Catalog()
	var refused error
	for _, e := range entries {
		if e.Kind == "speech" && (id == "" || e.Spec.ID == id) {
			if refused = lim.mayLoad(e.Spec); refused != nil {
				continue
			}
			return rt.LoadSpeech(e.Spec)
		}
	}
	if refused != nil {
		return nil, refused
	}
	if id != "" {
		return nil, fmt.Errorf("speech model %q not in catalog", id)
	}
	return nil, errors.New("no Moshi checkpoint in the HF cache (kyutai/moshiko-candle-q8)")
}

func finish(st Stats) string {
	if st.Stop == "length" {
		return "length"
	}
	return "stop"
}

func writeJSON(w http.ResponseWriter, v any) {
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(v)
}

// loadErr writes a model-selection error: 403 when the model may not be
// downloaded, 503 otherwise.
func loadErr(w http.ResponseWriter, err error) {
	if errors.Is(err, ErrNotAllowed) || errors.Is(err, hub.ErrOffline) {
		httpErr(w, http.StatusForbidden, err.Error())
		return
	}
	httpErr(w, 503, err.Error())
}

func httpErr(w http.ResponseWriter, code int, msg string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	_ = json.NewEncoder(w).Encode(map[string]any{"error": map[string]any{"message": msg, "type": "server_error"}})
}

func cors(h http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Access-Control-Allow-Origin", "*")
		w.Header().Set("Access-Control-Allow-Headers", "Authorization, Content-Type")
		w.Header().Set("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
		if r.Method == http.MethodOptions {
			w.WriteHeader(204)
			return
		}
		h.ServeHTTP(w, r)
	})
}
