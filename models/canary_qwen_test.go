package models

import (
	"github.com/sushvibez/light/internal/testfix"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/sushvibez/light/audio"
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/tokenizer"
)

type canaryQwenRef struct {
	Prompt   []int64 `json:"prompt"`
	AudioTag int64   `json:"audio_tag"`
	EOS      int64   `json:"eos"`
	IDs      []int   `json:"ids"`
	Valid    int     `json:"valid_frames"`
	Encoder  int     `json:"encoder_frames"`
}

// Tiny Canary-Qwen (scripts/verify/ref_canary_qwen.py: NeMo's featurizer
// with the stored BF16 window and filterbank, transformers'
// ParakeetEncoder and Qwen3 with a peft LoRA, saved under SALM's names) on
// CPU and WebGPU: features, encoder output, projected audio rows, the
// first-step logits (LoRA merged at load against the unmerged reference)
// and the greedy ids up to EOS, from the reference features and from
// Light's own.
func TestCanaryQwenMatchesReference(t *testing.T) {
	testfix.Need(t)
	dir := filepath.Join(testfix.Path("testdata/canary-qwen-tiny"))
	var meta canaryQwenRef
	ref := loadASRRef(t, dir, &meta)
	mel := refF32(t, ref, "mel")
	samples := refF32(t, ref, "audio")
	for _, dev := range codecDevices() {
		t.Run(dev.Kind().String(), func(t *testing.T) {
			m, err := LoadCanaryQwen(dir, dev, dtype.F32)
			if err != nil {
				t.Fatal(err)
			}
			if m.Mel.Window == nil || len(m.Filters) != 16 {
				t.Fatalf("stored window / filterbank not used: window %d values, %d filters", len(m.Mel.Window), len(m.Filters))
			}
			own, frames, err := audio.NeMoLogMel(samples, m.Filters, m.Mel)
			if err != nil {
				t.Fatal(err)
			}
			if frames != meta.Valid {
				t.Fatalf("%d frames, want %d", frames, meta.Valid)
			}
			asrCmp(t, "features", own, mel)
			enc, err := m.Enc.Encode(mel, meta.Valid)
			if err != nil {
				t.Fatal(err)
			}
			if enc.Dim(0) != meta.Encoder {
				t.Fatalf("%d encoder frames, want %d", enc.Dim(0), meta.Encoder)
			}
			got, err := kHost(enc)
			if err != nil {
				t.Fatal(err)
			}
			asrCmp(t, "encoder", got, refF32(t, ref, "enc"))
			emb, err := m.Encode(mel, meta.Valid)
			if err != nil {
				t.Fatal(err)
			}
			if got, err = kHost(emb); err != nil {
				t.Fatal(err)
			}
			asrCmp(t, "projection", got, refF32(t, ref, "audio_emb"))

			at := slices.Index(meta.Prompt, meta.AudioTag)
			ids := slices.Concat(meta.Prompt[:at], make([]int64, emb.Dim(0)), meta.Prompt[at+1:])
			row, err := prefillWithAudio(m.LM, dev, ids, at, emb, NewKVCache(m.LM.Cfg.NumLayers))
			if err != nil {
				t.Fatal(err)
			}
			asrCmp(t, "first logits", row, refF32(t, ref, "logits0"))

			out, err := m.Generate(emb, meta.Prompt, meta.AudioTag, 24, []int64{meta.EOS})
			if err != nil {
				t.Fatal(err)
			}
			asrIDs(t, "greedy", out, meta.IDs)
			if emb, err = m.Encode(own, frames); err != nil {
				t.Fatal(err)
			}
			if out, err = m.Generate(emb, meta.Prompt, meta.AudioTag, 24, []int64{meta.EOS}); err != nil {
				t.Fatal(err)
			}
			asrIDs(t, "greedy (own features)", out, meta.IDs)
		})
	}
}

// mergeLoRA against a hand computation: W + (alpha/r) B A.
func TestMergeLoRA(t *testing.T) {
	mk := func(v []float32, dims ...int) *tensor.Tensor {
		x, err := tensor.New(v, dims, device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		return x
	}
	hf := map[string]*tensor.Tensor{
		"m.q.base_layer.weight":     mk([]float32{1, 2, 3, 4, 5, 6}, 2, 3),
		"m.q.lora_A.default.weight": mk([]float32{1, 0, 2}, 1, 3),
		"m.q.lora_B.default.weight": mk([]float32{1, -1}, 2, 1),
		"m.k.base_layer.weight":     mk([]float32{7}, 1, 1), // no pair: renamed only
	}
	n, err := mergeLoRA(hf, 2)
	if err != nil {
		t.Fatal(err)
	}
	if n != 1 || len(hf) != 2 {
		t.Fatalf("%d merges, %d tensors left", n, len(hf))
	}
	got, err := kHost(hf["m.q.weight"])
	if err != nil {
		t.Fatal(err)
	}
	if want := []float32{3, 2, 7, 2, 5, 2}; !slices.Equal(got, want) {
		t.Fatalf("merged %v, want %v", got, want)
	}
	if hf["m.k.weight"] == nil {
		t.Fatal("unpaired base_layer not renamed")
	}
}

// The prompt of nvidia/canary-qwen-2.5b with Qwen/Qwen3-1.7B's tokenizer,
// as NeMo's qwen formatter builds it (ids from transformers'
// AutoTokenizer with <|audioplaceholder|> added). Skips unless the
// tokenizer is in the HF cache.
func TestCanaryQwenPromptIDs(t *testing.T) {
	hub.SetOffline(true)
	defer hub.SetOffline(false)
	p, err := hub.Download("Qwen/Qwen3-1.7B", "main", "tokenizer.json")
	if err != nil {
		t.Skip("Qwen/Qwen3-1.7B tokenizer.json not in the HF cache")
	}
	f, err := os.Open(p)
	if err != nil {
		t.Fatal(err)
	}
	tok, err := tokenizer.LoadBPE(f)
	f.Close()
	if err != nil {
		t.Fatal(err)
	}
	ids, tag, err := CanaryQwenPrompt(tok, "Transcribe the following: <|audioplaceholder|>", "<|audioplaceholder|>")
	if err != nil {
		t.Fatal(err)
	}
	want := []int64{151644, 872, 198, 3167, 3114, 279, 2701, 25, 220, 151669, 151645, 198, 151644, 77091, 198}
	if tag != 151669 || !slices.Equal(ids, want) {
		t.Fatalf("ids %v (tag %d), want %v (tag 151669)", ids, tag, want)
	}
}
