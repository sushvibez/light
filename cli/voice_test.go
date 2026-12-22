package cli

import (
	"bytes"
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/sushvibez/light/audio"
	"github.com/sushvibez/light/engine"
	"github.com/sushvibez/light/internal/testtmp"
)

// A voice turn chains STT → chat → TTS and speaks each sentence while the
// reply is still streaming: the fake chat model holds its second sentence
// until the first one has been spoken.
func TestVoiceTurnStreamsSentences(t *testing.T) {
	dir := testtmp.Dir(t)
	in := filepath.Join(dir, "turn.wav")
	var wav bytes.Buffer
	if err := audio.WriteWAV16(&wav, make([]float32, 1600), 16000); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(in, wav.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}
	var mu sync.Mutex
	var spoken []string
	firstSpoken := make(chan struct{})
	var heard []string
	var gotMsgs [][]engine.Message
	deps := voiceDeps{
		transcribe: func(p string) (string, error) {
			heard = append(heard, p)
			return " आज मौसम कैसा है? ", nil
		},
		chat: func(ctx context.Context, msgs []engine.Message, onDelta func(string)) (string, error) {
			gotMsgs = append(gotMsgs, msgs)
			parts := []string{"आज ", "मौसम **अच्छा** है।", " बाहर", " चलें", "?", " हाँ"}
			for i, p := range parts {
				onDelta(p)
				if i == 2 { // the first sentence was complete after part 1
					select {
					case <-firstSpoken:
					case <-time.After(5 * time.Second):
						return "", fmt.Errorf("first sentence not spoken while streaming")
					}
				}
			}
			return strings.Join(parts, ""), nil
		},
		speak: func(s string) ([]float32, error) {
			mu.Lock()
			spoken = append(spoken, s)
			if len(spoken) == 1 {
				close(firstSpoken)
			}
			mu.Unlock()
			return make([]float32, 100*len([]rune(s))), nil
		},
		rate: 44100,
	}
	var out, msg bytes.Buffer
	var played []string
	v := &voiceSession{deps: deps, system: "be brief", outDir: filepath.Join(dir, "out"), out: &out, msg: &msg,
		play: func(p string) error { played = append(played, filepath.Base(p)); return nil }}
	res, err := v.doTurn(context.Background(), in)
	if err != nil {
		t.Fatalf("%v\n%s", err, msg.String())
	}
	if len(heard) != 1 || res.User != "आज मौसम कैसा है?" {
		t.Fatalf("heard %v, user %q", heard, res.User)
	}
	want := []string{"आज मौसम अच्छा है।", "बाहर चलें?", "हाँ"}
	if fmt.Sprintf("%q", spoken) != fmt.Sprintf("%q", want) {
		t.Fatalf("spoke %q, want %q", spoken, want)
	}
	total := 0
	for i, p := range res.Chunks {
		s, rate, err := audio.ReadWAV(p)
		if err != nil || rate != 44100 || len(s) != 100*len([]rune(want[i])) {
			t.Errorf("%s: %d samples at %d (%v)", p, len(s), rate, err)
		}
		total += len(s)
	}
	if s, _, err := audio.ReadWAV(res.Combined); err != nil || len(s) != total || filepath.Base(res.Combined) != "reply_001.wav" {
		t.Errorf("combined %s: %d samples, want %d (%v)", res.Combined, len(s), total, err)
	}
	if fmt.Sprint(played) != "[reply_001_01.wav reply_001_02.wav reply_001_03.wav]" {
		t.Errorf("played %v", played)
	}
	if !strings.Contains(out.String(), "you: आज मौसम कैसा है?") || !strings.Contains(out.String(), "assistant: आज मौसम **अच्छा** है। बाहर चलें? हाँ") {
		t.Errorf("transcript:\n%s", out.String())
	}
	// A typed second turn carries the history (system, user, assistant).
	if _, err := v.doTurn(context.Background(), "और कल?"); err != nil {
		t.Fatal(err)
	}
	if len(gotMsgs) != 2 || len(gotMsgs[1]) != 4 || gotMsgs[1][0].Role != "system" || gotMsgs[1][2].Role != "assistant" || gotMsgs[1][3].Content != "और कल?" {
		t.Errorf("second turn messages %+v", gotMsgs[1])
	}
	if _, err := os.Stat(filepath.Join(dir, "out", "reply_002.wav")); err != nil {
		t.Error(err)
	}
}

func TestVoiceSessionCommands(t *testing.T) {
	dir := testtmp.Dir(t)
	var n int
	deps := voiceDeps{
		transcribe: func(string) (string, error) { return "", fmt.Errorf("unused") },
		chat: func(ctx context.Context, msgs []engine.Message, onDelta func(string)) (string, error) {
			n = len(msgs)
			onDelta("Ok.")
			return "Ok.", nil
		},
		speak: func(s string) ([]float32, error) { return make([]float32, 10), nil },
		rate:  24000,
	}
	var out, msg bytes.Buffer
	v := &voiceSession{deps: deps, outDir: dir, out: &out, msg: &msg}
	if err := v.run(context.Background(), strings.NewReader("hello\nagain\n/reset\nfresh\n/q\nignored\n")); err != nil {
		t.Fatal(err)
	}
	if n != 1 || v.turn != 3 {
		t.Errorf("after /reset the chat saw %d messages, turns %d\n%s", n, v.turn, msg.String())
	}
}

func TestSpeakable(t *testing.T) {
	if got := speakable("## Title\n- **bold** item\n`code` here"); got != "Title bold item code here" {
		t.Errorf("%q", got)
	}
}

// A reasoning model's <think> block (tags split across deltas) is printed
// but not spoken (Qwen3-4B's thoughts were read out in English by Parler).
func TestVoiceTurnSkipsThinking(t *testing.T) {
	var spoken []string
	deps := voiceDeps{
		chat: func(ctx context.Context, msgs []engine.Message, onDelta func(string)) (string, error) {
			parts := []string{"<thi", "nk>\nThe user asks. I should answer.</th", "ink>\n\nनमस्ते। ", "ठीक है?", " a <", " b"}
			for _, p := range parts {
				onDelta(p)
			}
			return strings.Join(parts, ""), nil
		},
		speak: func(s string) ([]float32, error) { spoken = append(spoken, s); return make([]float32, 10), nil },
		rate:  44100,
	}
	var out, msg bytes.Buffer
	v := &voiceSession{deps: deps, outDir: testtmp.Dir(t), out: &out, msg: &msg}
	if _, err := v.doTurn(context.Background(), "hi"); err != nil {
		t.Fatal(err)
	}
	if want := []string{"नमस्ते।", "ठीक है?", "a < b"}; fmt.Sprintf("%q", spoken) != fmt.Sprintf("%q", want) {
		t.Fatalf("spoke %q, want %q", spoken, want)
	}
	if !strings.Contains(out.String(), "I should answer.") {
		t.Errorf("thoughts not printed:\n%s", out.String())
	}
	var f thinkFilter // an unclosed block drops the rest
	if got := f.Push("ok <think>never") + f.Push(" closed") + f.Flush(); got != "ok " {
		t.Errorf("unclosed: %q", got)
	}
}
