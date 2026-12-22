package models

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/npy"
	"github.com/sushvibez/light/tensor"
)

// Real Indic Parler-TTS against parler_tts: LIGHT_PARLER_REF names the
// folder scripts/verify/ref_parler_real.py wrote (one subfolder per
// sentence), LIGHT_PARLER_REPO the checkpoint (default ParlerRepo; a
// byte-identical mirror or a local folder works). Checks, per sentence:
// prompt / description ids, the description states, teacher-forced logits
// over the reference's greedy sequence, Light's own greedy sequence (steps
// equal before the first difference) and the DAC audio of the reference's
// codes. LIGHT_PARLER_DEVICE=webgpu / cuda runs on that device.
func TestParlerRealMatchesReference(t *testing.T) {
	dir := os.Getenv("LIGHT_PARLER_REF")
	if dir == "" {
		t.Skip("LIGHT_PARLER_REF not set")
	}
	repo := os.Getenv("LIGHT_PARLER_REPO")
	if repo == "" {
		repo = ParlerRepo
	}
	dev := device.CPU()
	switch os.Getenv("LIGHT_PARLER_DEVICE") {
	case "webgpu":
		g, err := device.WebGPU(0)
		if err != nil {
			t.Fatal(err)
		}
		dev = g
	case "cuda":
		g, err := device.CUDA(0)
		if err != nil {
			t.Fatal(err)
		}
		dev = g
	}
	t0 := time.Now()
	m, err := LoadParlerFromHF(repo, dev)
	if err != nil {
		t.Fatal(err)
	}
	tk, err := LoadParlerTokenizers(repo, "", m.Cfg)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("loaded in %.1f s", time.Since(t0).Seconds())
	subs, _ := filepath.Glob(filepath.Join(dir, "*", "ref.json"))
	if len(subs) == 0 {
		t.Fatalf("no */ref.json in %s", dir)
	}
	for _, refPath := range subs {
		sd := filepath.Dir(refPath)
		t.Run(filepath.Base(sd), func(t *testing.T) {
			raw, err := os.ReadFile(refPath)
			if err != nil {
				t.Fatal(err)
			}
			var ref struct {
				Text, Description string
				DescIDs           []int `json:"desc_ids"`
				PromptIDs         []int `json:"prompt_ids"`
				MaxLength         int   `json:"max_length"`
				Seq, Codes        [][]int
				GreedyS           float64 `json:"greedy_s"`
			}
			if err := json.Unmarshal(raw, &ref); err != nil {
				t.Fatal(err)
			}
			load := func(name string) ([]float32, []int) {
				x, err := npy.ReadFile(filepath.Join(sd, name), device.CPU())
				if err != nil {
					t.Fatal(err)
				}
				return tensor.MustSlice[float32](x), x.Shape().Dims()
			}
			if got := tk.DescriptionIDs(ref.Description); fmt.Sprint(got) != fmt.Sprint(ref.DescIDs) {
				t.Errorf("description ids %v, want %v", got, ref.DescIDs)
			}
			if got := tk.PromptIDs(ref.Text); fmt.Sprint(got) != fmt.Sprint(ref.PromptIDs) {
				t.Errorf("prompt ids %v, want %v", got, ref.PromptIDs)
			}
			enc, err := m.EncodeDescription(ref.DescIDs)
			if err != nil {
				t.Fatal(err)
			}
			ev, err := kHost(enc)
			if err != nil {
				t.Fatal(err)
			}
			want, _ := load("enc.npy")
			r, err := maxRel(ev, want)
			if err != nil {
				t.Fatal(err)
			}
			t.Logf("description states  max |Δ| / max |ref| = %.3g", r)
			if r > 1e-4 {
				t.Errorf("description states: %.3g", r)
			}

			NCB := m.Cfg.Decoder.NumCodebooks
			tfl, dims := load("tf_logits.npy") // (TF, NCB, V)
			TF, V := dims[0], dims[2]
			frames := make([][]int, NCB)
			for k := range NCB {
				for j := range TF {
					id := ref.Seq[k][j]
					switch {
					case j <= k:
						id = m.Cfg.DecoderStartTokenID
					case j-k >= ref.MaxLength-NCB+1:
						id = m.Cfg.Decoder.PadTokenID
					}
					frames[k] = append(frames[k], id)
				}
			}
			lg, err := m.teacherForce(ref.DescIDs, ref.PromptIDs, frames)
			if err != nil {
				t.Fatal(err)
			}
			P := len(ref.PromptIDs)
			var got []float32
			for j := range TF {
				got = append(got, lg[P+j]...)
			}
			if r, err = maxRel(got, tfl); err != nil {
				t.Fatal(err)
			}
			flips := 0
			for j := range TF {
				for k := range NCB {
					if parlerArgmax(got[(j*NCB+k)*V:(j*NCB+k+1)*V]) != parlerArgmax(tfl[(j*NCB+k)*V:(j*NCB+k+1)*V]) {
						flips++
					}
				}
			}
			t.Logf("teacher-forced logits (%d steps) max |Δ| / max |ref| = %.3g, argmax differs at %d / %d", TF, r, flips, TF*NCB)
			if r > 1e-3 {
				t.Errorf("teacher-forced logits: %.3g", r)
			}

			t1 := time.Now()
			res, err := m.Generate(ref.DescIDs, ref.PromptIDs, ParlerGenOpts{MaxLength: ref.MaxLength, Greedy: true})
			if err != nil {
				t.Fatal(err)
			}
			el := time.Since(t1).Seconds()
			same := len(res.Seq[0])
			for k := range NCB {
				for j := range min(len(res.Seq[k]), len(ref.Seq[k])) {
					if res.Seq[k][j] != ref.Seq[k][j] {
						same = min(same, j)
						break
					}
				}
			}
			sec := float64(len(res.Audio)) / float64(m.SampleRate())
			t.Logf("greedy: %d steps (reference %d), equal for the first %d; %.2f s of audio in %.1f s (RTF %.2f; reference %.1f s)",
				len(res.Seq[0]), len(ref.Seq[0]), same, sec, el, el/sec, ref.GreedyS)
			if same < len(ref.Seq[0]) || len(res.Seq[0]) != len(ref.Seq[0]) {
				t.Errorf("greedy sequence differs from step %d", same)
			}

			audio, err := m.DAC.Decode(ref.Codes)
			if err != nil {
				t.Fatal(err)
			}
			wantA, _ := load("audio.npy")
			if r, err = maxRel(audio, wantA); err != nil {
				t.Fatal(err)
			}
			var se, ss float64
			for i := range audio {
				d := float64(audio[i] - wantA[i])
				se += d * d
				ss += float64(wantA[i]) * float64(wantA[i])
			}
			t.Logf("DAC audio of the reference codes max |Δ| / max |ref| = %.3g, SNR %.1f dB", r, 10*math.Log10(ss/max(se, 1e-30)))
			if r > 1e-3 {
				t.Errorf("DAC audio: %.3g", r)
			}
		})
	}
}
