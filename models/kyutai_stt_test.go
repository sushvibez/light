package models

import (
	"math"
	"os"
	"slices"
	"testing"

	"github.com/sushvibez/light/audio"
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// Fixtures from scripts/verify/ref_kyutai_stt_tiny.py: the release's own
// code (moshi LMModel + LMGen, MimiModel in the loaders' layout, julius) at
// toy size with random weights.
const kyutaiSTTTinyDir = "testdata/kyutai-stt-tiny"

func tinyKyutaiMimiConfig() MimiConfig {
	return MimiConfig{
		Channels: 1, NumFilters: 4, HiddenSize: 16, KernelSize: 7, LastKernelSize: 3, ResidualKernelSize: 3,
		Compress: 2, DilationGrowth: 2, NumResidualLayers: 1, UpsamplingRatios: []int{8, 6, 5, 4},
		NumLayers: 2, NumHeads: 2, HeadDim: 8, IntermediateSize: 32, NormEps: 1e-5, RopeBase: 1e4,
		SlidingWindow: 6, CodebookSize: 16, CodebookDim: 8, NumQuantizers: 4, NumSemantic: 1,
		LatentStride: 2, UpsampleGroups: 16, SampleRate: 24000, FrameRate: 12.5, LayerScaleInit: 0.01,
	}
}

func kyutaiSTTTinyRef(t *testing.T) map[string]*tensor.Tensor {
	t.Helper()
	f, err := os.Open(kyutaiSTTTinyDir + "/ref.safetensors")
	if err != nil {
		t.Skip(err)
	}
	defer f.Close()
	ref, _, err := safetensors.Load(f, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	return ref
}

func kyutaiF32(t *testing.T, x *tensor.Tensor) []float32 {
	t.Helper()
	if x.DType() != dtype.F32 {
		t.Fatalf("want F32, got %v", x.DType())
	}
	return tensor.MustSlice[float32](x)
}

// TestKyutaiSTTTinyMatchesReference checks the whole streaming path
// against the release's code: Mimi's streaming codes per 80 ms chunk
// (silence prefix, padded audio, silence suffix), the LM's text logits per
// step teacher-forced on the reference codes and tokens, and Light's own
// free run (its Mimi codes into its LM, greedy) giving the same tokens —
// with the LM's weights kept in BF16 (the default) and widened to F32.
func TestKyutaiSTTTinyMatchesReference(t *testing.T) {
	ref := kyutaiSTTTinyRef(t)
	mc := tinyKyutaiMimiConfig()
	codes := tensor.MustSlice[int64](ref["codes"])
	refToks := tensor.MustSlice[int64](ref["tokens"])
	logits := kyutaiF32(t, ref["text_logits"])
	samples := kyutaiF32(t, ref["audio"])
	for _, wdt := range []dtype.DType{dtype.BF16, dtype.F32} {
		t.Run(wdt.String(), func(t *testing.T) {
			m, err := LoadKyutaiSTT(kyutaiSTTTinyDir, device.CPU(), KyutaiSTTOptions{WeightDType: wdt, Mimi: &mc})
			if err != nil {
				t.Fatal(err)
			}
			nq, steps := m.Cfg.NQ, len(refToks)
			if pre, suf := m.Cfg.PrefixFrames(), m.Cfg.SuffixFrames(); pre != 2 || suf != 3 {
				t.Fatalf("prefix/suffix frames %d/%d, want 2/3", pre, suf)
			}
			// Mimi: the chunks the script feeds, one EncodeStep each.
			fs := m.FrameSamples()
			padded := append(slices.Clone(samples), make([]float32, (fs-len(samples)%fs)%fs)...)
			chunks := append(make([]float32, m.Cfg.PrefixFrames()*fs), padded...)
			chunks = append(chunks, make([]float32, m.Cfg.SuffixFrames()*fs)...)
			if len(chunks)/fs != steps {
				t.Fatalf("%d chunks, reference ran %d steps", len(chunks)/fs, steps)
			}
			cs := m.Mimi.NewMoshiStream()
			for i := range steps {
				x, _ := tensor.New(slices.Clone(chunks[i*fs:(i+1)*fs]), []int{1, 1, fs}, device.CPU())
				c, err := cs.EncodeStep(x, nq)
				if err != nil {
					t.Fatal(err)
				}
				got := tensor.MustSlice[int64](c)
				if !slices.Equal(got, codes[i*nq:(i+1)*nq]) {
					t.Fatalf("step %d codes %v, reference %v", i, got, codes[i*nq:(i+1)*nq])
				}
			}
			// The latents before quantization: moshi's streaming ring caches
			// (NewMoshiStream) against its streaming run, the plain stream
			// against its full-sequence pass (the two differ once the toy
			// window of 6 encoder steps is full).
			D := m.Mimi.Cfg.HiddenSize
			for _, c := range []struct {
				name string
				st   *MimiStream
				want []float32
			}{{"moshi streaming", m.Mimi.NewMoshiStream(), kyutaiF32(t, ref["latents"])},
				{"full sequence", m.Mimi.NewStream(), kyutaiF32(t, ref["full_latents"])}} {
				worst := 0.0
				for i := range steps {
					x, _ := tensor.New(slices.Clone(chunks[i*fs:(i+1)*fs]), []int{1, 1, fs}, device.CPU())
					lat, err := m.Mimi.latents(x, c.st.enc) // (1, D, 1)
					if err != nil {
						t.Fatal(err)
					}
					got := tensor.MustSlice[float32](lat)
					for d := range D {
						worst = max(worst, math.Abs(float64(got[d]-c.want[i*D+d])))
					}
				}
				t.Logf("Mimi latents vs %s: max |diff| %.2e", c.name, worst)
				if worst > 1e-5 {
					t.Errorf("Mimi latents differ from the %s run by %.2e", c.name, worst)
				}
			}
			// LM teacher-forced on the reference codes and tokens.
			s := m.NewStream()
			V := m.Cfg.TextCard
			worst := 0.0
			for i := range steps {
				prev := int64(-1)
				if i > 0 {
					prev = refToks[i-1]
				}
				_, row, err := s.StepCodes(codes[i*nq:(i+1)*nq], prev)
				if err != nil {
					t.Fatal(err)
				}
				want := logits[i*V : (i+1)*V]
				scale := 0.0
				for _, v := range want {
					scale = max(scale, math.Abs(float64(v)))
				}
				for j := range row {
					worst = max(worst, math.Abs(float64(row[j]-want[j]))/scale)
				}
			}
			t.Logf("teacher-forced text logits: worst |diff|/max|ref| %.2e over %d steps", worst, steps)
			if worst > 1e-4 {
				t.Fatalf("text logits differ by %.2e", worst)
			}
			// Free run through the stream API, in uneven pushes.
			s = m.NewStream()
			var got []int64
			for off := 0; off < len(samples); {
				n := min(len(samples)-off, 777+off%1000)
				u, err := s.Push(samples[off : off+n])
				if err != nil {
					t.Fatal(err)
				}
				got = append(got, u.Tokens...)
				off += n
			}
			u, err := s.Flush()
			if err != nil {
				t.Fatal(err)
			}
			got = append(got, u.Tokens...)
			if !slices.Equal(got, refToks) {
				t.Fatalf("tokens %v\nreference %v", got, refToks)
			}
		})
	}
}

// TestResampleFracMatchesJulius compares audio.ResampleFrac with
// julius.resample_frac(x, 16000, 24000).
func TestResampleFracMatchesJulius(t *testing.T) {
	ref := kyutaiSTTTinyRef(t)
	in, want := kyutaiF32(t, ref["julius_in"]), kyutaiF32(t, ref["julius_out"])
	got, err := audio.ResampleFrac(in, 16000, 24000)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != len(want) {
		t.Fatalf("%d samples, julius %d", len(got), len(want))
	}
	worst := 0.0
	for i := range got {
		worst = max(worst, math.Abs(float64(got[i]-want[i])))
	}
	t.Logf("max |diff| %.2e over %d samples", worst, len(got))
	if worst > 1e-5 {
		t.Fatalf("max |diff| %.2e", worst)
	}
}
