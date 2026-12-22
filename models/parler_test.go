package models

import (
	"encoding/json"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"slices"
	"testing"

	"github.com/sushvibez/light/device"
)

type parlerRef struct {
	Desc, Prompt  []int
	Enc           []float32
	EncProj       []float32 `json:"enc_proj"`
	GreedySeq     []int     `json:"greedy_seq"`
	GreedyCodes   []int     `json:"greedy_codes"`
	GreedyAudio   []float32 `json:"greedy_audio"`
	EosSeq        []int     `json:"eos_seq"`
	EosCodes      []int     `json:"eos_codes"`
	EosAudio      []float32 `json:"eos_audio"`
	TFLogitsShape []int     `json:"tf_logits_shape"`
	TFLogits      []float32 `json:"tf_logits"`
	DecIn         []int     `json:"dec_in"`
	DACCodes      []int     `json:"dac_codes"`
	DACAudio      []float32 `json:"dac_audio"`
}

func flatInts(rows [][]int) []int {
	var out []int
	for _, r := range rows {
		out = append(out, r...)
	}
	return out
}

// parlerTinyHooks are ref_parler.py's extra logits processors: ids past
// EOS are suppressed and, with boost > 0, EOS gains +50 from that step on
// (the processors see the sequence length, step + 1).
func parlerTinyHooks(eos, boost int) func(int, [][]float32) {
	return func(step int, lg [][]float32) {
		for _, row := range lg {
			for i := eos + 1; i < len(row); i++ {
				row[i] = float32(math.Inf(-1))
			}
			if boost > 0 && step+1 >= boost {
				row[eos] += 50
			}
		}
	}
}

// Tiny random-weight Parler-TTS (scripts/verify/ref_parler.py: the
// parler_tts package's ParlerTTSForConditionalGeneration, CPU F32): the
// description encoder, teacher-forced decoder logits over the delayed
// greedy sequence, greedy generation without and with EOS (each codebook
// ending after the one below it, the delay undone, padded frames dropped),
// and the DAC decoder, on CPU and WebGPU.
func TestParlerTinyMatchesReference(t *testing.T) {
	raw, err := os.ReadFile("testdata/parler-tiny.json")
	if err != nil {
		t.Fatal(err)
	}
	var ref parlerRef
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	devs := testDevices()
	if g, err := device.CUDA(0); err == nil {
		devs = append(devs, g)
	}
	for _, dev := range devs {
		t.Run(dev.String(), func(t *testing.T) {
			m, err := LoadParlerFromHF("testdata/parler-tiny", dev)
			if err != nil {
				t.Fatal(err)
			}
			NCB := m.Cfg.Decoder.NumCodebooks
			eos := m.Cfg.Decoder.EosTokenID
			check := func(name string, got, want []float32, tol float64) {
				t.Helper()
				r, err := maxRel(got, want)
				if err != nil {
					t.Fatalf("%s: %v", name, err)
				}
				t.Logf("%-10s max |Δ| / max |ref| = %.3g", name, r)
				if r > tol {
					t.Errorf("%s: relative error %.3g > %g", name, r, tol)
				}
			}
			enc, err := m.EncodeDescription(ref.Desc)
			if err != nil {
				t.Fatal(err)
			}
			ev, err := kHost(enc)
			if err != nil {
				t.Fatal(err)
			}
			check("enc_proj", ev, ref.EncProj, 1e-5)

			// Teacher-forced logits: the delayed input without its last column.
			T := len(ref.DecIn)/NCB - 1
			frames := make([][]int, NCB)
			for k := range NCB {
				frames[k] = ref.DecIn[k*(T+1) : k*(T+1)+T]
			}
			lg, err := m.teacherForce(ref.Desc, ref.Prompt, frames)
			if err != nil {
				t.Fatal(err)
			}
			// Reference (NCB, P+T, V) → Go rows (P+T) of NCB·V.
			V := ref.TFLogitsShape[2]
			rows := ref.TFLogitsShape[1]
			if len(lg) != rows {
				t.Fatalf("%d logit rows, want %d", len(lg), rows)
			}
			var got []float32
			for k := range NCB {
				for r := range rows {
					got = append(got, lg[r][k*V:(k+1)*V]...)
				}
			}
			check("tf logits", got, ref.TFLogits, 1e-5)

			for _, c := range []struct {
				name       string
				maxLen     int
				boost      int
				seq, codes []int
				audio      []float32
			}{
				{"greedy", 24, 0, ref.GreedySeq, ref.GreedyCodes, ref.GreedyAudio},
				{"eos", 40, 10, ref.EosSeq, ref.EosCodes, ref.EosAudio},
			} {
				res, err := m.Generate(ref.Desc, ref.Prompt, ParlerGenOpts{MaxLength: c.maxLen, Greedy: true, Logits: parlerTinyHooks(eos, c.boost)})
				if err != nil {
					t.Fatal(err)
				}
				if fmt.Sprint(flatInts(res.Seq)) != fmt.Sprint(c.seq) {
					t.Fatalf("%s: sequence\n%v\nwant\n%v", c.name, res.Seq, c.seq)
				}
				if fmt.Sprint(flatInts(res.Codes)) != fmt.Sprint(c.codes) {
					t.Fatalf("%s: codes %v, want %v", c.name, res.Codes, c.codes)
				}
				check(c.name+" audio", res.Audio, c.audio, 1e-4)
			}

			codes := make([][]int, NCB)
			F := len(ref.DACCodes) / NCB
			for k := range NCB {
				codes[k] = ref.DACCodes[k*F : (k+1)*F]
			}
			audio, err := m.DAC.Decode(codes)
			if err != nil {
				t.Fatal(err)
			}
			check("dac", audio, ref.DACAudio, 1e-4)

			// Sampling: the same seed gives the same codes; another differs.
			gen := func(seed uint64) []int {
				res, err := m.Generate(ref.Desc, ref.Prompt, ParlerGenOpts{MaxLength: 24, Seed: seed, Logits: parlerTinyHooks(eos, 0)})
				if err != nil {
					t.Fatal(err)
				}
				return flatInts(res.Seq)
			}
			a, b, c := gen(1), gen(1), gen(2)
			if fmt.Sprint(a) != fmt.Sprint(b) {
				t.Errorf("seed 1 twice: %v vs %v", a, b)
			}
			if fmt.Sprint(a) == fmt.Sprint(c) {
				t.Errorf("seeds 1 and 2 gave the same codes")
			}
		})
	}
}

// sampleTopK's threshold is the k-th largest scaled logit: the draws equal
// those of a full sort, ties and -Inf entries included.
func TestSampleTopKMatchesSort(t *testing.T) {
	ref := func(logits []float32, temp float64, k int, rng *rand.Rand) int {
		s := make([]float64, len(logits))
		for i, v := range logits {
			s[i] = float64(float32(float64(v) / temp))
		}
		slices.Sort(s)
		cut := slices.Clone(logits)
		for i, v := range logits {
			if float64(v)/temp < s[len(s)-k] {
				cut[i] = float32(math.Inf(-1))
			}
		}
		return sampleTopK(cut, temp, 0, rng)
	}
	rng := rand.New(rand.NewPCG(3, 4))
	for c := range 400 {
		v := make([]float32, 64)
		for i := range v {
			v[i] = float32(math.Round(rng.NormFloat64()*8) / 4) // many ties
			if rng.IntN(10) == 0 {
				v[i] = float32(math.Inf(-1))
			}
		}
		k := 1 + rng.IntN(63)
		temp := []float64{1, 0.5}[c%2] // exact, so the F32 rounding of the threshold is no matter
		a := sampleTopK(v, temp, k, rand.New(rand.NewPCG(uint64(c), 1)))
		if b := ref(v, temp, k, rand.New(rand.NewPCG(uint64(c), 1))); a != b {
			t.Fatalf("case %d, k %d: %d, want %d", c, k, a, b)
		}
	}
}
