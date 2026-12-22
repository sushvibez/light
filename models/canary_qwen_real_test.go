package models

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/sushvibez/light/audio"
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/tokenizer"
)

// asrRealFeatTol is the bar for features against NeMo's or transformers'
// own front end (a float32 torch STFT; Light's runs in float64).
const asrRealFeatTol = 1e-3

func asrRealCmp(t *testing.T, name string, got, want []float32, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: %d values, want %d", name, len(got), len(want))
	}
	if rel, mx := relErr(got, want); !(rel <= tol) {
		t.Errorf("%s: relative error %.3g (max %.3g) > %g", name, rel, mx, tol)
	} else {
		t.Logf("%s: rel %.3g, max abs %.3g", name, rel, mx)
	}
}

// TestCanaryQwenRealMatchesReference replays
// scripts/verify/ref_canary_qwen_real.py (NeMo's SALM on
// nvidia/canary-qwen-2.5b, greedy): the stored window / filterbank, the
// prompt ids from Qwen3's tokenizer, and per clip Light's features, the
// encoder and projection on the reference features, the greedy ids and
// text (exact when both ran at F32), and the ids from Light's features.
// LIGHT_CANARY_QWEN_DTYPE bf16 runs the LLM in BF16 (ids then only
// logged); LIGHT_CANARY_QWEN points at a local copy of the repo.
//
//	LIGHT_CANARY_QWEN_REF=<out> go test ./models -run TestCanaryQwenRealMatchesReference -v -timeout 60m
func TestCanaryQwenRealMatchesReference(t *testing.T) {
	dir := os.Getenv("LIGHT_CANARY_QWEN_REF")
	if dir == "" {
		t.Skip("set LIGHT_CANARY_QWEN_REF to the folder of scripts/verify/ref_canary_qwen_real.py")
	}
	var meta struct {
		Repo      string  `json:"repo"`
		DType     string  `json:"dtype"`
		Prompt    string  `json:"prompt"`
		PromptIDs []int64 `json:"prompt_ids"`
		AudioTag  int64   `json:"audio_tag_id"`
		EOS       int64   `json:"eos"`
		MaxNew    int     `json:"max_new_tokens"`
		Runs      []struct {
			Clip    string `json:"clip"`
			IDs     []int  `json:"ids"`
			Text    string `json:"text"`
			Valid   int    `json:"valid_frames"`
			Encoder int    `json:"encoder_frames"`
		} `json:"runs"`
	}
	raw, err := os.ReadFile(filepath.Join(dir, "ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &meta); err != nil {
		t.Fatal(err)
	}
	ref, _, err := safetensors.LoadFiles([]string{filepath.Join(dir, "ref.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	repo := meta.Repo
	if r := os.Getenv("LIGHT_CANARY_QWEN"); r != "" {
		repo = r
	}
	lmDT := dtype.F32
	if strings.EqualFold(os.Getenv("LIGHT_CANARY_QWEN_DTYPE"), "bf16") {
		lmDT = dtype.BF16
	}
	exact := lmDT == dtype.F32 && meta.DType == "float32"
	dev := asrRealDevice(t)
	t0 := time.Now()
	m, err := LoadCanaryQwen(repo, dev, lmDT)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("%s on %v (LLM %v): load %.1fs, %.0fM params", repo, dev.Kind(), lmDT, time.Since(t0).Seconds(), float64(m.ParamCount())/1e6)
	asrRealCmp(t, "window", m.Mel.Window, refF32(t, ref, "window"), 0)
	var fb []float32
	for _, r := range m.Filters {
		fb = append(fb, r...)
	}
	asrRealCmp(t, "filterbank", fb, refF32(t, ref, "fb"), 0)

	tokPath, err := repoFile(m.LLMRepo, "tokenizer.json")
	if err != nil {
		t.Fatal(err)
	}
	f, err := os.Open(tokPath)
	if err != nil {
		t.Fatal(err)
	}
	tok, err := tokenizer.LoadBPE(f)
	f.Close()
	if err != nil {
		t.Fatal(err)
	}
	prompt, tag, err := CanaryQwenPrompt(tok, meta.Prompt, m.AudioTag)
	if err != nil {
		t.Fatal(err)
	}
	if tag != meta.AudioTag || !slices.Equal(prompt, meta.PromptIDs) {
		t.Fatalf("prompt %v (tag %d), want %v (tag %d)", prompt, tag, meta.PromptIDs, meta.AudioTag)
	}
	for i, r := range meta.Runs {
		name := fmt.Sprintf("%d %s", i, r.Clip)
		samples := refF32(t, ref, fmt.Sprintf("audio.%d", i))
		mel, frames, err := audio.NeMoLogMel(samples, m.Filters, m.Mel)
		if err != nil {
			t.Fatal(err)
		}
		if frames != r.Valid {
			t.Fatalf("%s: %d frames, want %d", name, frames, r.Valid)
		}
		refMel := refF32(t, ref, fmt.Sprintf("mel.%d", i))
		asrRealCmp(t, name+" features", mel, refMel, asrRealFeatTol)
		t1 := time.Now()
		enc, err := m.Enc.Encode(refMel, r.Valid)
		if err != nil {
			t.Fatal(err)
		}
		got, err := kHost(enc)
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("%s: encode %.0f ms", name, float64(time.Since(t1).Microseconds())/1000)
		asrRealCmp(t, name+" encoder", got, refF32(t, ref, fmt.Sprintf("enc.%d", i)), asrRealEncTol)
		emb, err := m.Encode(refMel, r.Valid)
		if err != nil {
			t.Fatal(err)
		}
		if got, err = kHost(emb); err != nil {
			t.Fatal(err)
		}
		asrRealCmp(t, name+" projection", got, refF32(t, ref, fmt.Sprintf("emb.%d", i)), asrRealEncTol)
		t2 := time.Now()
		ids, err := m.Generate(emb, prompt, tag, meta.MaxNew, []int64{meta.EOS})
		if err != nil {
			t.Fatal(err)
		}
		text := tok.Decode(toInt32(ids))
		t.Logf("%s: decode %.0f ms, %d tokens: %q", name, float64(time.Since(t2).Microseconds())/1000, len(ids), text)
		if exact {
			asrIDs(t, name, ids, r.IDs)
			if text != r.Text {
				t.Errorf("%s: text %q, want %q", name, text, r.Text)
			}
		} else if text != r.Text {
			t.Logf("%s: reference (%s) text %q", name, meta.DType, r.Text)
		}
		var embOwn *tensor.Tensor
		if embOwn, err = m.Encode(mel, frames); err != nil {
			t.Fatal(err)
		}
		if ids, err = m.Generate(embOwn, prompt, tag, meta.MaxNew, []int64{meta.EOS}); err != nil {
			t.Fatal(err)
		}
		if exact {
			asrIDs(t, name+" (own features)", ids, r.IDs)
		}
	}
}
