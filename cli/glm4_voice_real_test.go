package cli

import (
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/sushvibez/light/models"
)

// TestGLM4VoiceRealTextTokenizer checks `light glm4-voice`'s text side
// against scripts/verify/ref_glm4_voice_real.py's ChatGLM4Tokenizer (the
// release's own class under transformers 4.44.1) on glm-4-voice-9b: the
// special ids, a few strings encoded, the spoken question's whole prompt
// and the decoded replies, all exact.
//
//	LIGHT_GLM4_VOICE_REF=<out> LIGHT_GLM4_VOICE_LM=<glm-4-voice-9b dir> go test ./cli -run TestGLM4VoiceRealTextTokenizer -v
func TestGLM4VoiceRealTextTokenizer(t *testing.T) {
	dir, lm := os.Getenv("LIGHT_GLM4_VOICE_REF"), os.Getenv("LIGHT_GLM4_VOICE_LM")
	if dir == "" || lm == "" {
		t.Skip("set LIGHT_GLM4_VOICE_REF (scripts/verify/ref_glm4_voice_real.py's folder) and LIGHT_GLM4_VOICE_LM")
	}
	var meta struct {
		Prompt     []int64 `json:"prompt"`
		PromptText string  `json:"prompt_text"`
		History    *struct {
			Inputs         string  `json:"inputs"`
			CompletionIDs  []int64 `json:"completion_ids"`
			CompletionText string  `json:"completion_text"`
		} `json:"history"`
		Strings []string         `json:"encode_strings"`
		IDs     [][]int32        `json:"encode_ids"`
		Special map[string]int64 `json:"special"`
		BF16    struct {
			TextIDs []int32 `json:"text_ids"`
			Text    string  `json:"text"`
		} `json:"bf16"`
		F32 struct {
			TextIDs []int32 `json:"text_ids"`
			Text    string  `json:"text"`
		} `json:"f32"`
	}
	raw, err := os.ReadFile(filepath.Join(dir, "ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &meta); err != nil {
		t.Fatal(err)
	}
	tk, err := loadGLM4VoiceText(lm)
	if err != nil {
		t.Fatal(err)
	}
	want := map[string]int64{"<|audio_0|>": models.GLM4VoiceAudio0, "<|user|>": models.GLM4VoiceUser,
		"<|begin_of_audio|>": models.GLM4VoiceBeginAudio, "<|end_of_audio|>": models.GLM4VoiceEndAudio,
		"[gMASK]": models.GLM4VoiceGMask, "<sop>": models.GLM4VoiceSop}
	for k, v := range want {
		if meta.Special[k] != v {
			t.Errorf("%s: the release has %d, Light's constant %d", k, meta.Special[k], v)
		}
		if ids := tk.Encode(k); len(ids) != 1 || int64(ids[0]) != v {
			t.Errorf("%s encodes to %v, want [%d]", k, ids, v)
		}
	}
	for i, s := range meta.Strings {
		if got := tk.Encode(s); !slices.Equal(got, meta.IDs[i]) {
			t.Errorf("encode %q:\n got  %v\n want %v", s, got, meta.IDs[i])
		}
	}
	t.Logf("%d strings encode as the release", len(meta.Strings))

	// The prompt: the speech codes between the last <|begin_of_audio|> and
	// <|end_of_audio|> in the reference's ids, the turn rebuilt as the CLI
	// does, after the earlier turn (its reply decoded by Light) when there
	// is one.
	history := ""
	if h := meta.History; h != nil {
		got := glm4VoiceReplyText(tk, h.CompletionIDs)
		if got != h.CompletionText {
			t.Errorf("the earlier reply decodes to\n %q\nwant\n %q", got, h.CompletionText)
		}
		history = h.Inputs + got
	}
	b, e := slices.Index(meta.Prompt, models.GLM4VoiceBeginAudio), slices.Index(meta.Prompt, models.GLM4VoiceEndAudio)
	for b >= 0 && e > b {
		nb := slices.Index(meta.Prompt[e:], models.GLM4VoiceBeginAudio)
		if nb < 0 {
			break
		}
		ne := slices.Index(meta.Prompt[e+nb:], models.GLM4VoiceEndAudio)
		if ne < 0 {
			break
		}
		b, e = e+nb, e+nb+ne
	}
	if b < 0 || e < b {
		t.Fatalf("no audio span in the prompt %v", meta.Prompt)
	}
	var speech []int
	for _, id := range meta.Prompt[b+1 : e] {
		speech = append(speech, int(id-models.GLM4VoiceAudio0))
	}
	text := glm4VoiceTurnText(history, glm4VoiceSpeechSystem, glm4VoiceSpeechText(speech))
	if text != meta.PromptText {
		t.Errorf("prompt text:\n got  %q\n want %q", text, meta.PromptText)
	}
	if got := glm4VoicePrompt(tk, text); !slices.Equal(got, meta.Prompt) {
		t.Errorf("prompt:\n got  %v\n want %v", got, meta.Prompt)
	} else {
		t.Logf("prompt: %d ids equal (%d speech tokens in this turn, history %v)", len(got), len(speech), meta.History != nil)
	}
	for _, r := range []struct {
		what string
		ids  []int32
		text string
	}{{"BF16 reply", meta.BF16.TextIDs, meta.BF16.Text}, {"F32 reply", meta.F32.TextIDs, meta.F32.Text}} {
		if got := tk.Decode(r.ids); got != r.text {
			t.Errorf("%s decodes to %q, want %q", r.what, got, r.text)
		} else {
			t.Logf("%s decodes as the release: %q", r.what, got)
		}
	}
}
