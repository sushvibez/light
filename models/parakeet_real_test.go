package models

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/sushvibez/light/audio"
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/tokenizer"
)

// asrRealDevice is LIGHT_ASR_DEVICE (cpu, webgpu, cuda), else CUDA when
// present, else the CPU.
func asrRealDevice(t *testing.T) device.Device {
	t.Helper()
	switch os.Getenv("LIGHT_ASR_DEVICE") {
	case "cpu":
		return device.CPU()
	case "webgpu":
		d, err := device.WebGPU(0)
		if err != nil {
			t.Fatal(err)
		}
		return d
	}
	if device.CUDAAvailable() {
		d, err := device.CUDA(0)
		if err != nil {
			t.Fatal(err)
		}
		return d
	}
	return device.CPU()
}

// asrRealEncTol is the bar for real encoder outputs (24 F32 layers on
// another BLAS than the reference's).
const asrRealEncTol = 2e-3

// TestParakeetRealMatchesReference replays scripts/verify/ref_parakeet_real.py
// (transformers' ParakeetForTDT on nvidia/parakeet-tdt-0.6b-v3, F32,
// greedy): per clip Light's features (relative 1e-4), the encoder output
// on the reference features (relative 2e-3), the greedy ids and the
// decoded text exactly, and the ids from Light's own features. With
// scripts/verify/ref_parakeet_long_real.py's folder (NeMo itself on audio
// over 40 s, with the local attention of its long-audio recipe,
// att_context 256 in ref.json) the encoder runs EncodeLocal with that
// context and the ids are NeMo's greedy TDT ones.
//
//	LIGHT_PARAKEET_REF=<out> go test ./models -run TestParakeetRealMatchesReference -v -timeout 30m
func TestParakeetRealMatchesReference(t *testing.T) {
	dir := os.Getenv("LIGHT_PARAKEET_REF")
	if dir == "" {
		t.Skip("set LIGHT_PARAKEET_REF to the folder of scripts/verify/ref_parakeet_real.py")
	}
	var meta struct {
		Repo      string `json:"repo"`
		ModelType string `json:"model_type"`
		Context   int    `json:"att_context"` // > 0: local attention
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
	dev := asrRealDevice(t)
	t0 := time.Now()
	m, err := LoadParakeet(meta.Repo, dev)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("%s (%s) on %v: load %.1fs, %.0fM params", meta.Repo, m.Kind, dev.Kind(), time.Since(t0).Seconds(), float64(m.ParamCount())/1e6)
	tokPath, err := repoFile(meta.Repo, "tokenizer.json")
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
	cfg := m.MelConfig()
	fb := cfg.NeMoFilterBank()
	for i, r := range meta.Runs {
		name := fmt.Sprintf("%d %s", i, r.Clip)
		samples := refF32(t, ref, fmt.Sprintf("audio.%d", i))
		mel, frames, err := audio.NeMoLogMel(samples, fb, cfg)
		if err != nil {
			t.Fatal(err)
		}
		if frames != r.Valid {
			t.Fatalf("%s: %d frames, want %d", name, frames, r.Valid)
		}
		refMel := refF32(t, ref, fmt.Sprintf("mel.%d", i))
		asrCmp(t, name+" features", mel, refMel)
		encode := func(mel []float32, frames int) (*tensor.Tensor, error) {
			if meta.Context > 0 {
				return m.Enc.EncodeLocal(mel, frames, meta.Context)
			}
			return m.Enc.Encode(mel, frames)
		}
		t1 := time.Now()
		enc, err := encode(refMel, r.Valid)
		if err != nil {
			t.Fatal(err)
		}
		got, err := kHost(enc)
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("%s: encode %.0f ms", name, float64(time.Since(t1).Microseconds())/1000)
		want := refF32(t, ref, fmt.Sprintf("enc.%d", i))
		if len(got) != len(want) {
			t.Fatalf("%s: encoder %d values, want %d (%d frames)", name, len(got), len(want), r.Encoder)
		}
		if rel, mx := relErr(got, want); !(rel <= asrRealEncTol) {
			t.Errorf("%s: encoder relative error %.3g (max %.3g) > %g", name, rel, mx, asrRealEncTol)
		} else {
			t.Logf("%s: encoder rel %.3g, max abs %.3g", name, rel, mx)
		}
		t2 := time.Now()
		ids, err := m.Decode(enc)
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("%s: decode %.0f ms, %d tokens", name, float64(time.Since(t2).Microseconds())/1000, len(ids))
		asrIDs(t, name, ids, r.IDs)
		if text := tok.Decode(toInt32(ids)); text != r.Text {
			t.Errorf("%s: text %q, want %q", name, text, r.Text)
		}
		if enc, err = encode(mel, frames); err != nil {
			t.Fatal(err)
		}
		if ids, err = m.Decode(enc); err != nil {
			t.Fatal(err)
		}
		asrIDs(t, name+" (own features)", ids, r.IDs)
	}
}

// TestIndicConformerRealMatchesReference replays
// scripts/verify/ref_indicconformer_real.py (the official model_onnx.py
// pipeline: preprocessor.ts and the ONNX encoder / decoders on
// onnxruntime) with the folder scripts/verify/convert_indicconformer.py
// wrote: per clip Light's features, the encoder output on the reference
// features, and per language the CTC and RNN-T ids and text.
//
//	LIGHT_INDICCONFORMER_REF=<out> LIGHT_INDICCONFORMER=<converted> go test ./models -run TestIndicConformerRealMatchesReference -v -timeout 30m
func TestIndicConformerRealMatchesReference(t *testing.T) {
	dir, model := os.Getenv("LIGHT_INDICCONFORMER_REF"), os.Getenv("LIGHT_INDICCONFORMER")
	if dir == "" || model == "" {
		t.Skip("set LIGHT_INDICCONFORMER_REF (ref_indicconformer_real.py output) and LIGHT_INDICCONFORMER (convert_indicconformer.py output)")
	}
	var meta struct {
		Runs []struct {
			Clip    string `json:"clip"`
			Frames  int    `json:"frames"`
			Encoder int    `json:"encoder_frames"`
			Langs   []struct {
				Lang     string `json:"lang"`
				CTC      []int  `json:"ctc_ids"`
				CTCText  string `json:"ctc_text"`
				RNNT     []int  `json:"rnnt_ids"`
				RNNTText string `json:"rnnt_text"`
			} `json:"langs"`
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
	dev := asrRealDevice(t)
	t0 := time.Now()
	m, err := LoadIndicConformer(model, dev)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("IndicConformer on %v: load %.1fs, %.0fM params, %d languages", dev.Kind(), time.Since(t0).Seconds(), float64(m.ParamCount())/1e6, len(m.Languages))
	cfg := m.MelConfig()
	fb := cfg.NeMoFilterBank()
	for i, r := range meta.Runs {
		name := fmt.Sprintf("%d %s", i, r.Clip)
		samples := refF32(t, ref, fmt.Sprintf("audio.%d", i))
		mel, frames, err := audio.NeMoLogMel(samples, fb, cfg)
		if err != nil {
			t.Fatal(err)
		}
		if frames != r.Frames {
			t.Fatalf("%s: %d frames, want %d", name, frames, r.Frames)
		}
		refMel := refF32(t, ref, fmt.Sprintf("mel.%d", i))
		asrCmp(t, name+" features", mel, refMel)
		enc, err := m.Enc.Encode(refMel, r.Frames)
		if err != nil {
			t.Fatal(err)
		}
		got, err := kHost(enc)
		if err != nil {
			t.Fatal(err)
		}
		want := refF32(t, ref, fmt.Sprintf("enc.%d", i))
		if len(got) != len(want) {
			t.Fatalf("%s: encoder %d values, want %d (%d frames)", name, len(got), len(want), r.Encoder)
		}
		if rel, mx := relErr(got, want); !(rel <= asrRealEncTol) {
			t.Errorf("%s: encoder relative error %.3g (max %.3g) > %g", name, rel, mx, asrRealEncTol)
		} else {
			t.Logf("%s: encoder rel %.3g, max abs %.3g", name, rel, mx)
		}
		for _, l := range r.Langs {
			ids, err := m.DecodeCTC(enc, l.Lang)
			if err != nil {
				t.Fatal(err)
			}
			asrIDs(t, name+" "+l.Lang+" ctc", ids, l.CTC)
			if text := m.Text(ids, l.Lang); text != l.CTCText {
				t.Errorf("%s %s ctc: %q, want %q", name, l.Lang, text, l.CTCText)
			}
			if ids, err = m.DecodeRNNT(enc, l.Lang); err != nil {
				t.Fatal(err)
			}
			asrIDs(t, name+" "+l.Lang+" rnnt", ids, l.RNNT)
			if text := m.Text(ids, l.Lang); text != l.RNNTText {
				t.Errorf("%s %s rnnt: %q, want %q", name, l.Lang, text, l.RNNTText)
			}
		}
	}
}
