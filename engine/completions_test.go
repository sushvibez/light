package engine

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"slices"
	"testing"
)

// /v1/completions runs a raw prompt: as token ids it answers what the chat
// endpoint does on the same rendered prompt, also when a long prompt is
// prefilled in chunks, and it reports the tokens and timings.
func TestCompletionsTokenIDs(t *testing.T) {
	rt := NewRuntime()
	m, err := rt.Load(Spec{ID: "tiny", Repo: "testdata/tiny-chat", DType: "f32", Device: "cpu"})
	if err != nil {
		t.Fatal(err)
	}
	srv := httptest.NewServer(OpenAIHandler(rt))
	defer srv.Close()
	type reply struct {
		Choices []struct {
			Text    string  `json:"text"`
			IDs     []int32 `json:"token_ids"`
			Finish  string  `json:"finish_reason"`
			Message Message `json:"message"`
		} `json:"choices"`
		Usage struct {
			Prompt     int `json:"prompt_tokens"`
			Completion int `json:"completion_tokens"`
		} `json:"usage"`
		Timings struct {
			Prefill float64 `json:"prefill_ms"`
			First   float64 `json:"first_token_ms"`
			Total   float64 `json:"total_ms"`
		} `json:"timings"`
	}
	post := func(path string, req map[string]any) (reply, int) {
		t.Helper()
		b, _ := json.Marshal(req)
		resp, err := http.Post(srv.URL+path, "application/json", bytes.NewReader(b))
		if err != nil {
			t.Fatal(err)
		}
		defer resp.Body.Close()
		raw, _ := io.ReadAll(resp.Body)
		var r reply
		if resp.StatusCode == 200 {
			if err := json.Unmarshal(raw, &r); err != nil {
				t.Fatal(err)
			}
		}
		return r, resp.StatusCode
	}

	msgs := []Message{{Role: "user", Content: "a red fox runs through snow at dawn"}}
	ids := m.Tok.Encode(m.Prompt(msgs))
	chat, _ := post("/v1/chat/completions", map[string]any{"messages": msgs, "temperature": 0, "max_tokens": 12})
	for _, chunk := range []string{"", "5"} {
		t.Setenv("LIGHT_PREFILL_CHUNK", chunk)
		got, code := post("/v1/completions", map[string]any{"prompt": ids, "temperature": 0, "max_tokens": 12})
		if code != 200 || len(got.Choices) != 1 {
			t.Fatalf("status %d, %+v", code, got)
		}
		c := got.Choices[0]
		if c.Text != chat.Choices[0].Message.Content || got.Usage.Prompt != len(ids) || got.Usage.Completion != len(c.IDs) {
			t.Errorf("chunk %q: completion %q (%+v), chat %q", chunk, c.Text, got.Usage, chat.Choices[0].Message.Content)
		}
		var want string // JSON replaces the invalid UTF-8 a random model writes
		if b, _ := json.Marshal(m.Tok.Decode(c.IDs)); json.Unmarshal(b, &want) != nil || want != c.Text {
			t.Errorf("token_ids %v do not decode to %q", c.IDs, c.Text)
		}
		if tm := got.Timings; tm.First < tm.Prefill || tm.Total < tm.First || tm.Total <= 0 {
			t.Errorf("timings %+v", tm)
		}
	}
	t.Setenv("LIGHT_PREFILL_CHUNK", "")

	// The same prompt as text is the same tokens.
	if got, _ := post("/v1/completions", map[string]any{"prompt": m.Prompt(msgs), "temperature": 0, "max_tokens": 12}); got.Usage.Prompt != len(ids) ||
		got.Choices[0].Text != chat.Choices[0].Message.Content {
		t.Errorf("text prompt: %+v", got)
	}

	// Make the first greedy token an end-of-sequence one: the reply is empty,
	// and with ignore_eos it is the fixed length anyway.
	first, _ := post("/v1/completions", map[string]any{"prompt": ids, "temperature": 0, "max_tokens": 1})
	m.eos[int64(first.Choices[0].IDs[0])] = true
	stop, _ := post("/v1/completions", map[string]any{"prompt": ids, "temperature": 0, "max_tokens": 6})
	if c := stop.Choices[0]; c.IDs == nil || len(c.IDs) != 0 || c.Finish != "stop" {
		t.Errorf("stop at once: %+v", c)
	}
	long, _ := post("/v1/completions", map[string]any{"prompt": ids, "temperature": 0, "max_tokens": 6, "ignore_eos": true})
	if c := long.Choices[0]; len(c.IDs) != 6 || c.Finish != "length" || !slices.Equal(c.IDs[:1], first.Choices[0].IDs) {
		t.Errorf("ignore_eos: %+v", c)
	}

	for _, bad := range []map[string]any{
		{"prompt": ""}, {"prompt": []int{}}, {"prompt": 5}, {}, {"prompt": ids, "stream": true}, {"prompt": ids, "max_tokens": -1},
	} {
		if _, code := post("/v1/completions", bad); code != 400 {
			t.Errorf("%v: status %d, want 400", bad, code)
		}
	}
	if _, code := post("/v1/completions", map[string]any{"prompt": []int{1, 1 << 20}}); code != 500 {
		t.Errorf("out-of-vocabulary id: status %d, want 500", code)
	}
}
