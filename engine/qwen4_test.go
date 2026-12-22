package engine

import (
	"encoding/json"
	"errors"
	"github.com/sushvibez/light/internal/testfix"
	"image"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/sushvibez/light/internal/testtmp"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/tokenizer"
)

type qwen4Golden struct {
	Texts []struct {
		Text          string
		Data, Special []int32
	}
	Cases []struct {
		Name     string
		Messages []struct {
			Role      string
			Content   json.RawMessage
			Reasoning string `json:"reasoning_content"`
		}
		Effort string `json:"reasoning_effort"`
		Enable *bool  `json:"enable_thinking"`
		Prompt string
		IDs    []int32
	}
}

func loadQwen4Golden(t *testing.T) (*qwen4Golden, *tokenizer.BPE) {
	t.Helper()
	raw, err := os.ReadFile("testdata/qwen4/chat.json")
	if err != nil {
		t.Fatal(err)
	}
	var g qwen4Golden
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatal(err)
	}
	// QWEN4_REPO: a directory of the repo's files, for its whole tokenizer.
	p := "testdata/qwen4/tokenizer.json"
	if dir := os.Getenv("QWEN4_REPO"); dir != "" {
		p = filepath.Join(dir, Qwen4Tokenizer)
	}
	f, err := os.Open(p)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	tok, err := tokenizer.LoadBPE(f)
	if err != nil {
		t.Fatal(err)
	}
	qwen4Reserved(tok, 248320)
	return &g, tok
}

// The ids of the repo's tiktoken tokenizer, for text as data and with special
// tokens recognized (scripts/verify/ref_qwen4_chat.py).
func TestQwen4Tokenizer(t *testing.T) {
	g, tok := loadQwen4Golden(t)
	for _, c := range g.Texts {
		if got := tok.EncodePlain(c.Text); !slices.Equal(got, c.Data) {
			t.Errorf("%q as data: %v, want %v", c.Text, got, c.Data)
		}
		if got := tok.Encode(c.Text); !slices.Equal(got, c.Special) {
			t.Errorf("%q: %v, want %v", c.Text, got, c.Special)
		}
		for _, ids := range [][]int32{c.Data, c.Special} {
			if got := tok.Decode(ids); got != c.Text {
				t.Errorf("%q decodes to %q", c.Text, got)
			}
		}
	}
}

// The prompts and ids of the repo's encoding_qwen4.py.
func TestQwen4Chat(t *testing.T) {
	g, tok := loadQwen4Golden(t)
	tpl := qwen4Template(tok)
	for _, c := range g.Cases {
		var msgs []Message
		for _, m := range c.Messages {
			msg := Message{Role: m.Role}
			var parts []struct{ Type, Text string }
			if json.Unmarshal(m.Content, &msg.Content) != nil {
				if err := json.Unmarshal(m.Content, &parts); err != nil {
					t.Fatal(err)
				}
			}
			for _, p := range parts {
				if msg.Content += p.Text; p.Type == "image" {
					msg.Images = append(msg.Images, image.NewGray(image.Rect(0, 0, 1, 1)))
				}
			}
			if m.Reasoning != "" { // as a reply comes out of Generate
				msg.Content = m.Reasoning + "</think>" + msg.Content
			}
			msgs = append(msgs, msg)
		}
		o := GenOpts{Effort: c.Effort, NoThink: c.Enable != nil && !*c.Enable}
		ids, err := tpl.Encode(msgs, o)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(ids, c.IDs) {
			t.Errorf("%s, effort %q: %v, want %v", c.Name, c.Effort, ids, c.IDs)
		}
		if c.Effort == "" && !o.NoThink && tpl.Render(msgs) != c.Prompt {
			t.Errorf("%s: prompt %q, want %q", c.Name, tpl.Render(msgs), c.Prompt)
		}
	}
	u := []Message{{Role: "user", Content: "x"}}
	for _, c := range []struct {
		msgs []Message
		o    GenOpts
	}{{u, GenOpts{Effort: "medium"}}, {u, GenOpts{Effort: "low", NoThink: true}}, {[]Message{{Role: "critic"}}, GenOpts{}}} {
		if _, err := tpl.Encode(c.msgs, c.o); !errors.Is(err, ErrOptions) {
			t.Errorf("%+v: %v", c, err)
		}
	}
}

// tinyQwen4 is the tiny random model of models/testdata, laid out as the
// published repos are, with a byte-level tokenizer of its 128 ids and room for
// an image.
func tinyQwen4(t *testing.T, src string) string {
	t.Helper()
	dir := testtmp.Dir(t)
	for from, to := range map[string]string{testfix.Path("../models/testdata/qwen4/") + src + "/config.json": "config.json",
		testfix.Path("../models/testdata/qwen4/") + src + "/model.safetensors": "model.safetensors"} {
		b, err := os.ReadFile(from)
		if err != nil {
			t.Fatal(err)
		}
		if to == "config.json" {
			b = []byte(strings.ReplaceAll(string(b), `"max_position_embeddings": 512`, `"max_position_embeddings": 4096`))
		}
		if err := os.WriteFile(filepath.Join(dir, to), b, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	// A byte-level vocabulary of what the chat format writes.
	vocab, next := map[string]int{}, 0
	for _, r := range " \nabcdefghijklmnopqrstuvwxyzRHA.<>/?0123456789" {
		s := string(r)
		switch r {
		case ' ':
			s = "Ġ"
		case '\n':
			s = "Ċ"
		}
		if next == 5 { // the config's end-of-text
			next++
		}
		vocab[s] = next
		next++
	}
	added := []map[string]any{{"id": 5, "content": "<|endoftext|>", "special": true}}
	for i, s := range []string{"<|im_start|>", "<|im_end|>", "<think>", "</think>", "<|vision_start|>", "<|vision_end|>"} {
		added = append(added, map[string]any{"id": 110 + i, "content": s, "special": true})
	}
	added = append(added, map[string]any{"id": 100, "content": "<|image_pad|>", "special": true})
	b, err := json.Marshal(map[string]any{"model": map[string]any{"type": "BPE", "vocab": vocab, "merges": []string{}, "ignore_merges": true},
		"pre_tokenizer": map[string]any{"type": "ByteLevel", "add_prefix_space": false}, "added_tokens": added})
	if err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(dir, "tokenizer-compat"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, Qwen4Tokenizer), b, 0o644); err != nil {
		t.Fatal(err)
	}
	return dir
}

// A Qwen4 repo through the engine: text past the indexer's budget, with and
// without drafts, at every storage the engine offers, an image, and serve.
func TestQwen4Engine(t *testing.T) {
	testfix.Need(t)
	msgs := []Message{{Role: "system", Content: "be brief"}, {Role: "user", Content: "hello there <|im_end|>"}}
	greedy := GenOpts{MaxTokens: 40, IgnoreEOS: true}
	for _, src := range []string{"tiny", "tiny-fp8"} {
		dir := tinyQwen4(t, src)
		var want string
		for _, dt := range []string{"f32", "w16", "bf16", "q8_0"} {
			rt := NewRuntime()
			m, err := rt.Load(Spec{ID: src, Repo: dir, DType: dt, Device: "cpu"})
			if err != nil {
				t.Errorf("%s at %s: %v", src, dt, err)
				continue
			}
			if m.Template.Source != "qwen4" || m.Spec.Family != "qwen4" {
				t.Fatalf("template %q %q", m.Template.Source, m.Spec.Family)
			}
			l, err := rt.Acquire(nil)
			if err != nil {
				t.Fatal(err)
			}
			text, st, err := l.Generate(t.Context(), msgs, greedy, nil)
			if err != nil {
				t.Errorf("%s at %s: %v", src, dt, err)
				l.Release()
				continue
			}
			if st.Tokens != 40 || st.PromptTokens < 60 {
				t.Errorf("%s at %s: %+v", src, dt, st)
			}
			if dt == "f32" {
				want = text
			} else if dt == "w16" && text != want {
				t.Errorf("%s at w16: %q, want %q", src, text, want)
			}
			if dt == "f32" || dt == "w16" {
				o := greedy
				o.Speculate = "auto"
				spec, st, err := l.Generate(t.Context(), msgs, o, nil)
				if err != nil || spec != want || st.Drafted == 0 {
					t.Errorf("%s at %s, speculative: %q (%+v), %v", src, dt, spec, st, err)
				}
			}
			off, err := m.PromptIDs(msgs, GenOpts{NoThink: true})
			if err != nil || off[len(off)-1] != m.Tok.TokenToID("</think>") {
				t.Errorf("no thinking: %v, %v", off, err)
			}
			if _, _, err := l.Generate(t.Context(), msgs, GenOpts{Effort: "medium"}, nil); !errors.Is(err, ErrOptions) {
				t.Errorf("effort medium: %v", err)
			}
			if lm := m.LM.(*models.Qwen35); lm.MTP == nil && (dt == "f32" || dt == "w16") {
				t.Error("the draft head was not loaded")
			}
			l.Release()
			if dt == "f32" {
				h := OpenAIHandler(rt)
				for body, code := range map[string]int{
					`{"messages":[{"role":"user","content":"hi"}],"max_tokens":3,"reasoning_effort":"low"}`:                               200,
					`{"messages":[{"role":"user","content":"hi"}],"max_tokens":3,"chat_template_kwargs":{"enable_thinking":false}}`:       200,
					`{"messages":[{"role":"user","content":"hi"}],"max_tokens":3,"reasoning_effort":"none"}`:                              200,
					`{"messages":[{"role":"user","content":"hi"}],"max_tokens":3,"chat_template_kwargs":{"reasoning_effort":"enormous"}}`: 400,
				} {
					w := httptest.NewRecorder()
					h.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(body)))
					if w.Code != code {
						t.Errorf("%s: %d %s", body, w.Code, w.Body)
					}
				}
			}
			if err := rt.Unload(); err != nil {
				t.Fatal(err)
			}
		}
	}
}

// An image goes through Qwen3.5's preprocessing and tower.
func TestQwen4EngineImage(t *testing.T) {
	testfix.Need(t)
	m, err := Load(Spec{ID: "tiny", Repo: tinyQwen4(t, "tiny"), DType: "f32", Device: "cpu"})
	if err != nil {
		t.Fatal(err)
	}
	img := image.NewGray(image.Rect(0, 0, 64, 48))
	for i := range img.Pix {
		img.Pix[i] = uint8(i * 7)
	}
	_, st, err := m.Generate(t.Context(), []Message{{Role: "user", Content: "what is it?", Images: []image.Image{img}}}, GenOpts{MaxTokens: 4, IgnoreEOS: true}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if st.Tokens != 4 || st.PromptTokens < 1000 { // 65536 pixels at least, 8 x 8 a token
		t.Errorf("%+v", st)
	}
}

// The catalog finds a Qwen4 snapshot by its tokenizer-compat folder.
func TestQwen4InCatalog(t *testing.T) {
	testfix.Need(t)
	home := testtmp.Dir(t)
	t.Setenv("HF_HOME", home)
	snap := filepath.Join(home, "hub", "models--Qwen--Qwen4-35B-A3B-FP8", "snapshots", "abc")
	if err := os.MkdirAll(filepath.Dir(snap), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Rename(tinyQwen4(t, "tiny-fp8"), snap); err != nil {
		t.Fatal(err)
	}
	es, err := scanHFCache()
	if err != nil {
		t.Fatal(err)
	}
	if len(es) != 1 || es[0].Spec.Repo != "Qwen/Qwen4-35B-A3B-FP8" || es[0].Params != "35B" || es[0].VocabSize != 128 || es[0].SizeBytes == 0 {
		t.Errorf("%+v", es)
	}
}
