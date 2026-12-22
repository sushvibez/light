package models

import (
	"encoding/json"
	"github.com/sushvibez/light/internal/testfix"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
)

// relCmp fails when got and want differ by more than tol times want's
// largest magnitude.
func relCmp(t *testing.T, name string, got, want []float32, tol float64) {
	t.Helper()
	codecCmp(t, name, got, want, tol*max(1, maxAbs(want)))
}

// TestIndicF5MatchesReference runs a tiny F5-TTS DiT (IndicF5's
// architecture: ConvNeXt-V2 text blocks, the conv position embedding,
// adaLN-Zero blocks with rotary positions on head 0) with a tiny Vocos
// against the official infer_batch_process (scripts/verify/ref_indicf5.py):
// the character tokens of the reference transcript and the text, the
// reference mel, the first step's conditional and unconditional
// velocities, every Euler state with sway sampling and CFG (recorded
// noise), the generated mel and the audio. CPU and WebGPU.
func TestIndicF5MatchesReference(t *testing.T) {
	dir := testfix.Path(filepath.Join("testdata", "indicf5-tiny"))
	raw, err := os.ReadFile(filepath.Join(dir, "ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	var meta struct {
		Vocos     VocosConfig `json:"vocos"`
		RefText   string      `json:"ref_text"`
		GenText   string      `json:"gen_text"`
		NFE       int         `json:"nfe"`
		CFG       float64     `json:"cfg"`
		Sway      float64     `json:"sway"`
		TargetRMS float64     `json:"target_rms"`
		Duration  int         `json:"duration"`
		Chars     []string    `json:"chars"`
	}
	if err := json.Unmarshal(raw, &meta); err != nil {
		t.Fatal(err)
	}
	ref, _, err := safetensors.LoadFiles([]string{filepath.Join(dir, "ref.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	if got := F5RefText(meta.RefText); got != meta.RefText {
		t.Fatalf("F5RefText(%q) = %q", meta.RefText, got)
	}
	full := meta.RefText + " " + meta.GenText // infer_batch_process's extra space
	if got := F5Chars(full); !slices.Equal(got, meta.Chars) {
		t.Fatalf("chars %q, want %q", got, meta.Chars)
	}
	for _, dev := range codecDevices() {
		t.Run(dev.String(), func(t *testing.T) {
			m, err := LoadIndicF5Files(filepath.Join(dir, "model.safetensors"), filepath.Join(dir, "vocab.txt"), meta.Vocos, dev)
			if err != nil {
				t.Fatal(err)
			}
			ids := m.TextIDs(full)
			if w := refInts(t, ref, "text_ids"); !slices.Equal(ids, w) {
				t.Fatalf("text ids %v, want %v", ids, w)
			}
			audio := refF32(t, ref, "audio")
			rms := f5RMS(audio)
			tr := float32(meta.TargetRMS)
			norm := make([]float32, len(audio))
			for i, v := range audio {
				norm[i] = v * tr / rms
			}
			mel, frames, err := m.Vocos.Mel(norm)
			if err != nil {
				t.Fatal(err)
			}
			wantMel := refF32(t, ref, "cond_mel")
			if frames != ref["cond_mel"].Dim(1) {
				t.Fatalf("%d cond frames, want %d", frames, ref["cond_mel"].Dim(1))
			}
			codecCmp(t, "cond mel", mel, wantMel, 1e-4*max(1, maxAbs(wantMel)))
			C := m.Cfg.MelDim
			cond := make([]float32, frames*C)
			for c := range C {
				for f := range frames {
					cond[f*C+c] = wantMel[c*frames+f]
				}
			}

			// The first step's two velocities.
			N := meta.Duration
			noise := refF32(t, ref, "noise")
			condP := make([]float32, N*C)
			copy(condP, cond)
			ts := IndicF5Times(meta.NFE, meta.Sway)
			s, err := m.step(ts[0])
			if err != nil {
				t.Fatal(err)
			}
			r, err := m.rope(N)
			if err != nil {
				t.Fatal(err)
			}
			x, err := m.upload(noise, N, C)
			if err != nil {
				t.Fatal(err)
			}
			for _, br := range []struct {
				name string
				cond []float32
				drop bool
			}{{"pred0", condP, false}, {"null0", nil, true}} {
				ctx, err := m.context(br.cond, ids, N, br.drop)
				if err != nil {
					t.Fatal(err)
				}
				v, err := m.velocity(x, ctx, s, r)
				if err != nil {
					t.Fatal(err)
				}
				vh, err := kHost(v)
				if err != nil {
					t.Fatal(err)
				}
				relCmp(t, br.name, vh, refF32(t, ref, br.name), 1e-4)
			}

			// Every Euler state, then the generated mel and audio.
			traj := refF32(t, ref, "trajectory")
			o := IndicF5Options{Steps: meta.NFE, CFG: meta.CFG, Sway: meta.Sway, Speed: 1, TargetRMS: meta.TargetRMS,
				Noise: func(n, c int) []float32 { return noise }}
			o.Trace = func(i int, y []float32) {
				relCmp(t, "state "+string(rune('0'+i)), y, traj[i*N*C:(i+1)*N*C], 1e-4)
			}
			wave, gm, _, err := m.Generate(audio, meta.RefText, meta.GenText, o)
			if err != nil {
				t.Fatal(err)
			}
			relCmp(t, "generated mel", gm, refF32(t, ref, "mel"), 1e-4)
			relCmp(t, "audio", wave, refF32(t, ref, "wave"), 1e-4)
		})
	}
}

// TestIndicF5Text checks F5-TTS's text side against the official code
// (ref_indicf5.py --text, testdata/indicf5-tiny/text.json):
// convert_char_to_pinyin and list_str_to_idx with IndicF5's vocab.txt on
// Indic, English and mixed text; chunk_text at three sizes; the 32-step
// sway time grid.
func TestIndicF5Text(t *testing.T) {
	dir := testfix.Path(filepath.Join("testdata", "indicf5-tiny"))
	raw, err := os.ReadFile(filepath.Join(dir, "text.json"))
	if err != nil {
		t.Fatal(err)
	}
	var ref struct {
		Texts []struct {
			Text  string
			Chars []string
			IDs   []int
		}
		ChunkText string              `json:"chunk_text"`
		Chunks    map[string][]string `json:"chunks"`
		Times32   []float64           `json:"times32"`
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	vocab, err := ReadF5Vocab(filepath.Join(dir, "vocab.txt"))
	if err != nil {
		t.Fatal(err)
	}
	if len(vocab) != 2545 || vocab[" "] != 0 {
		t.Fatalf("vocab: %d tokens, space %d", len(vocab), vocab[" "])
	}
	m := &IndicF5{Vocab: vocab}
	for _, c := range ref.Texts {
		if got := F5Chars(c.Text); !slices.Equal(got, c.Chars) {
			t.Errorf("%q:\n got %q\nwant %q", c.Text, strings.Join(got, ""), strings.Join(c.Chars, ""))
		}
		if got := m.TextIDs(c.Text); !slices.Equal(got, c.IDs) {
			t.Errorf("%q: ids\n got %v\nwant %v", c.Text, got, c.IDs)
		}
	}
	for n, want := range map[int]string{20: "20", 60: "60", 135: "135"} {
		if got := F5ChunkText(ref.ChunkText, n); !slices.Equal(got, ref.Chunks[want]) {
			t.Errorf("chunk_text %d:\n got %q\nwant %q", n, got, ref.Chunks[want])
		}
	}
	ts := IndicF5Times(32, -1)
	for i, w := range ref.Times32 {
		if math.Abs(float64(ts[i])-w) > 2e-7 {
			t.Errorf("t[%d] = %v, want %v", i, ts[i], w)
		}
	}
	for in, want := range map[string]string{"abc": "abc. ", "abc.": "abc. ", "abc. ": "abc. ", "नमस्ते।": "नमस्ते।. ", "好。": "好。"} {
		if got := F5RefText(in); got != want {
			t.Errorf("F5RefText(%q) = %q, want %q", in, got, want)
		}
	}
}
