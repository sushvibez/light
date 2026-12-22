package models

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/sushvibez/light/audio"
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/tokenizer"
)

// TestIndicWhisperRealMatchesReference replays
// scripts/verify/ref_indicwhisper_real.py (transformers'
// WhisperForConditionalGeneration on an IndicWhisper model folder, greedy,
// F32): per clip Light's features, the encoder output on the reference
// features, the greedy ids and the text (special tokens skipped).
//
//	LIGHT_INDICWHISPER_REF=<out> go test ./models -run TestIndicWhisperRealMatchesReference -v -timeout 60m
func TestIndicWhisperRealMatchesReference(t *testing.T) {
	dir := os.Getenv("LIGHT_INDICWHISPER_REF")
	if dir == "" {
		t.Skip("set LIGHT_INDICWHISPER_REF to the folder of scripts/verify/ref_indicwhisper_real.py")
	}
	var meta struct {
		Model  string `json:"model"`
		Lang   string `json:"lang"`
		MaxNew int    `json:"max_new_tokens"`
		Runs   []struct {
			Clip string `json:"clip"`
			IDs  []int  `json:"ids"`
			Text string `json:"text"`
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
	model := meta.Model
	if m := os.Getenv("LIGHT_INDICWHISPER"); m != "" {
		model = m
	}
	dev := asrRealDevice(t)
	t0 := time.Now()
	m, err := LoadWhisperFromHF(model, dev)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("%s on %v: load %.1fs, %.0fM params, %d languages", model, dev.Kind(), time.Since(t0).Seconds(), float64(m.ParamCount())/1e6, len(m.Cfg.LangToID))
	tok, err := LoadWhisperTokenizer(model)
	if err != nil {
		t.Fatal(err)
	}
	filters, err := LoadWhisperMelFilters(model)
	if err != nil {
		t.Fatal(err)
	}
	F := audio.WhisperFrames
	for i, r := range meta.Runs {
		name := fmt.Sprintf("%d %s", i, r.Clip)
		samples := refF32(t, ref, fmt.Sprintf("audio.%d", i))
		mel, err := audio.LogMel(samples, filters)
		if err != nil {
			t.Fatal(err)
		}
		refMel := refF32(t, ref, fmt.Sprintf("mel.%d", i))
		asrRealCmp(t, name+" features", mel, refMel, asrRealFeatTol)
		melT, err := tensor.New(refMel, []int{1, len(filters), F}, dev)
		if err != nil {
			t.Fatal(err)
		}
		t1 := time.Now()
		enc, err := m.Encode(melT)
		if err != nil {
			t.Fatal(err)
		}
		got, err := kHost(enc)
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("%s: encode %.0f ms", name, float64(time.Since(t1).Microseconds())/1000)
		asrRealCmp(t, name+" encoder", got, refF32(t, ref, fmt.Sprintf("enc.%d", i)), asrRealEncTol)
		t2 := time.Now()
		ids, err := m.TranscribeEncoded(enc, TranscribeOpts{Language: meta.Lang, MaxTokens: meta.MaxNew})
		if err != nil {
			t.Fatal(err)
		}
		var plain []int32 // the reference text skips special tokens
		for _, id := range ids {
			if int(id) < m.Cfg.EOSToken {
				plain = append(plain, int32(id))
			}
		}
		text := tokenizer.ReplaceInvalidUTF8(tok.Decode(plain))
		t.Logf("%s: decode %.0f ms, %d tokens: %q", name, float64(time.Since(t2).Microseconds())/1000, len(ids), text)
		asrIDs(t, name, ids, r.IDs)
		if strings.TrimSpace(text) != strings.TrimSpace(r.Text) {
			t.Errorf("%s: text %q, want %q", name, text, r.Text)
		}
	}
}
