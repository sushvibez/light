package models

import (
	"encoding/json"
	"github.com/sushvibez/light/internal/testfix"
	"os"
	"path/filepath"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

type breezeTTSRef struct {
	Plain             []int64   `json:"plain"`
	Instruction       []int64   `json:"instruction"`
	Frames            int       `json:"frames"`
	RepetitionPenalty float64   `json:"repetition_penalty"`
	CFGScale          float64   `json:"cfg_scale"`
	Chunk             int       `json:"chunk"`
	LeftContext       int       `json:"left_context"`
	FramesList        [][]int64 `json:"frames_list"`
	FramesCFGList     [][]int64 `json:"frames_cfg_list"`
}

func loadBreezeTTSRef(t *testing.T, dir string) (breezeTTSRef, map[string]*tensor.Tensor) {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join(dir, "ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	var meta breezeTTSRef
	if err := json.Unmarshal(raw, &meta); err != nil {
		t.Fatal(err)
	}
	ref, _, err := safetensors.LoadFiles([]string{filepath.Join(dir, "ref.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	return meta, ref
}

func breezeFramesEqual(t *testing.T, name string, got, want [][]int64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: %d frames %v, want %d %v", name, len(got), got, len(want), want)
	}
	for i := range want {
		for k := range want[i] {
			if got[i][k] != want[i][k] {
				t.Fatalf("%s: frame %d is %v, want %v (all: %v)", name, i, got[i], want[i], got)
			}
		}
	}
}

// breezeTeacherForced is the depth decoder's logits for frame (K-1 rows,
// head k at position k+1) from the backbone hidden state h.
func breezeTeacherForced(m *BreezeTTS, h *tensor.Tensor, frame []int64) ([]float32, error) {
	K, AV := m.Cfg.NumCodebooks, int64(m.Cfg.AudioVocab)
	e0, err := m.audioEmbed([]int64{frame[0]})
	if err != nil {
		return nil, err
	}
	if h, err = breezeCast(h, e0.DType()); err != nil {
		return nil, err
	}
	x, err := ops.Concat([]*tensor.Tensor{h, e0}, 1)
	if err != nil {
		return nil, err
	}
	d := &depthBranch{cache: NewKVCache(m.Depth.NumLayers())}
	var out []float32
	for k := range K - 1 {
		row, err := m.depthStep(d, x, k)
		if err != nil {
			return nil, err
		}
		out = append(out, row...)
		if x, err = m.audioEmbed([]int64{frame[k+1] + int64(k+1)*AV}); err != nil {
			return nil, err
		}
	}
	return out, nil
}

// Tiny Breeze TTS 2 (scripts/verify/ref_breeze_tts.py: the official
// breeze-tts code and qwen-tts' 12 Hz decoder with random weights) on CPU
// and WebGPU: the text encoder, the backbone input and first logits, the
// depth decoder's logits, greedy frames with the repetition penalty, with
// CFG against the plain prompt, and the codec's audio in one pass and
// chunked.
func TestBreezeTTSMatchesReference(t *testing.T) {
	testfix.Need(t)
	dir := filepath.Join(testfix.Path("testdata/breeze-tts-tiny"))
	meta, ref := loadBreezeTTSRef(t, dir)
	for _, dev := range codecDevices() {
		t.Run(dev.Kind().String(), func(t *testing.T) {
			m, err := LoadBreezeTTS(dir, dev, dtype.F32)
			if err != nil {
				t.Fatal(err)
			}
			ids, err := tensor.New(meta.Plain, []int{1, len(meta.Plain)}, dev)
			if err != nil {
				t.Fatal(err)
			}
			th, err := T5GemmaEncode(m.Text, ids)
			if err != nil {
				t.Fatal(err)
			}
			got, err := kHost(th)
			if err != nil {
				t.Fatal(err)
			}
			codecCmp(t, "text_hidden", got, refF32(t, ref, "text_hidden"), 1e-4)
			e, err := m.TextEmbeds(meta.Plain)
			if err != nil {
				t.Fatal(err)
			}
			if got, err = kHost(e); err != nil {
				t.Fatal(err)
			}
			codecCmp(t, "embeds", got, refF32(t, ref, "embeds"), 1e-4)
			b, err := m.prefill(meta.Plain)
			if err != nil {
				t.Fatal(err)
			}
			codecCmp(t, "logits0", b.logits, refF32(t, ref, "logits0"), 1e-4)
			dl, err := breezeTeacherForced(m, b.hidden, meta.FramesList[0])
			if err != nil {
				t.Fatal(err)
			}
			codecCmp(t, "depth_logits0", dl, refF32(t, ref, "depth_logits0"), 1e-4)

			o := BreezeTTSOptions{MaxFrames: meta.Frames, RepetitionPenalty: meta.RepetitionPenalty}
			frames, err := m.Generate(meta.Plain, nil, o)
			if err != nil {
				t.Fatal(err)
			}
			breezeFramesEqual(t, "frames", frames, meta.FramesList)
			o.CFGScale = meta.CFGScale
			fc, err := m.Generate(meta.Instruction, meta.Plain, o)
			if err != nil {
				t.Fatal(err)
			}
			breezeFramesEqual(t, "frames_cfg", fc, meta.FramesCFGList)

			audio, err := m.Codec.Decode(meta.FramesList)
			if err != nil {
				t.Fatal(err)
			}
			codecCmp(t, "audio", audio, refF32(t, ref, "audio"), 1e-4)
			cc := refInts(t, ref, "codec_codes") // (K, T)
			K := m.Cfg.NumCodebooks
			T := len(cc) / K
			cf := make([][]int64, T)
			for i := range T {
				cf[i] = make([]int64, K)
				for k := range K {
					cf[i][k] = int64(cc[k*T+i])
				}
			}
			ch, err := m.Codec.ChunkedDecode(cf, meta.Chunk, meta.LeftContext)
			if err != nil {
				t.Fatal(err)
			}
			codecCmp(t, "audio_chunked", ch, refF32(t, ref, "audio_chunked"), 1e-4)
		})
	}
}
