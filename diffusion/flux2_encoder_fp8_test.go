package diffusion

import (
	"fmt"
	"github.com/sushvibez/light/internal/testfix"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/internal/testtmp"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// makeFP8Encoder writes src (a text_encoder folder) to a new folder as
// scripts/verify/make_flux2_encoder_fp8_real.py does: every 2-D linear
// weight (not the embedding or a vision tower's) as float8_e4m3fn codes of w / s with a
// per-tensor F32 <name>.weight_scale s = amax / 448, the rest as stored,
// the JSON files copied.
func makeFP8Encoder(t *testing.T, src string) string { return makeFP8EncoderScaled(t, src, false) }

// makeFP8EncoderScaled is makeFP8Encoder with, when perRow, a scale per
// output row (amax of the row / 448, F32 (rows)), as ideogram-ai/ideogram-4-fp8's
// Qwen3-VL stores them.
func makeFP8EncoderScaled(t *testing.T, src string, perRow bool) string {
	t.Helper()
	cpu := device.CPU()
	hf, _, err := safetensors.LoadFiles([]string{filepath.Join(src, "model.safetensors")}, cpu)
	if err != nil {
		t.Fatal(err)
	}
	out := map[string]*tensor.Tensor{}
	for k, w := range hf {
		if w.Rank() != 2 || !strings.HasSuffix(k, ".weight") || strings.Contains(k, "embed_tokens") || strings.Contains(k, "visual.") {
			if out[k], err = w.Contiguous(); err != nil {
				t.Fatal(err)
			}
			continue
		}
		w32, err := ops.Cast(w, dtype.F32)
		if err != nil {
			t.Fatal(err)
		}
		if w32, err = w32.Contiguous(); err != nil {
			t.Fatal(err)
		}
		v := tensor.MustSlice[float32](w32)
		rows, cols := w.Dim(0), w.Dim(1)
		groups, size := 1, len(v)
		if perRow {
			groups, size = rows, cols
		}
		scale := make([]float32, groups)
		codes := make([]byte, len(v))
		for g := range groups {
			var amax float32
			for _, x := range v[g*size : (g+1)*size] {
				amax = max(amax, float32(math.Abs(float64(x))))
			}
			scale[g] = max(amax, 1e-12) / 448
			for i := g * size; i < (g+1)*size; i++ {
				codes[i] = byte(dtype.F8FromF32(v[i] / scale[g]))
			}
		}
		if out[k], err = tensor.FromBytes(codes, dtype.F8E4M3, w.Shape().Dims(), cpu); err != nil {
			t.Fatal(err)
		}
		if out[strings.TrimSuffix(k, ".weight")+".weight_scale"], err = tensor.New(scale, []int{groups}, cpu); err != nil {
			t.Fatal(err)
		}
	}
	dir := testtmp.Dir(t)
	f, err := os.Create(filepath.Join(dir, "model.safetensors"))
	if err != nil {
		t.Fatal(err)
	}
	if err := safetensors.Write(f, out, map[string]string{"format": "pt"}); err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	js, _ := filepath.Glob(filepath.Join(src, "*.json"))
	for _, j := range js {
		raw, err := os.ReadFile(j)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, filepath.Base(j)), raw, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	return dir
}

func testDevices() []device.Device {
	devs := []device.Device{device.CPU()}
	if device.CUDAAvailable() {
		if g, err := device.CUDA(0); err == nil {
			devs = append(devs, g)
		}
	} else if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	return devs
}

// relDiff is max |a − b| / max |b| and the relative RMS error ‖a − b‖ / ‖b‖.
func relDiff(t *testing.T, a, b *tensor.Tensor) (float64, float64) {
	t.Helper()
	get := func(x *tensor.Tensor) []float32 {
		x, err := x.To(device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		if x, err = ops.Cast(x, dtype.F32); err != nil {
			t.Fatal(err)
		}
		if x, err = x.Contiguous(); err != nil {
			t.Fatal(err)
		}
		return tensor.MustSlice[float32](x)
	}
	av, bv := get(a), get(b)
	if len(av) != len(bv) {
		t.Fatalf("%d vs %d values", len(av), len(bv))
	}
	md, mb, se, sb := 0.0, 0.0, 0.0, 0.0
	for i := range av {
		d := float64(av[i] - bv[i])
		md, mb = math.Max(md, math.Abs(d)), math.Max(mb, math.Abs(float64(bv[i])))
		se, sb = se+d*d, sb+float64(bv[i])*float64(bv[i])
	}
	return md / math.Max(mb, 1e-30), math.Sqrt(se / math.Max(sb, 1e-30))
}

// TestFlux2EncoderFP8TinyKeptMatchesDequantized: a weight-only FP8 Qwen3
// text encoder (the tiny FLUX.2 klein pipeline's, cast as
// make_flux2_encoder_fp8_real.py does) loaded under 16-bit weight storage
// keeps its linears F8E4M3 (no 16-bit copy) and gives the hidden states of
// the same checkpoint dequantized to F32 at load, to F32 rounding, on the
// CPU and the GPU.
// Also with a scale per output row (ideogram-ai/ideogram-4-fp8's layout).
func TestFlux2EncoderFP8TinyKeptMatchesDequantized(t *testing.T) {
	testfix.Need(t)
	ids := []int64{151644, 872, 198, 64, 2518, 23739, 389, 264, 6303, 1965, 151645, 198, 151643, 151643}
	layers := []int{1, 2, 3}
	for _, perRow := range []bool{false, true} {
		dir := makeFP8EncoderScaled(t, testfix.Path("testdata/flux2-tiny-pipe/text_encoder"), perRow)
		for _, dev := range testDevices() {
			t.Run(fmt.Sprintf("%v/per-row=%v", dev, perRow), func(t *testing.T) {
				var kept *models.Llama
				if err := nn.WithWeightStorage16(dtype.BF16, func() (err error) {
					kept, err = models.LoadCausalLMFromHF(dir, dev, dtype.F32)
					return
				}); err != nil {
					t.Fatal(err)
				}
				for i, b := range kept.Blocks {
					for _, l := range []*nn.Linear{b.QProj, b.KProj, b.VProj, b.OProj, b.GateProj, b.UpProj, b.DownProj} {
						if !l.F8WeightOnly || l.W.DType() != dtype.F8E4M3 || (l.WScale == 0) != perRow || (l.WBlockScale != nil) != perRow {
							t.Fatalf("layer %d: weight %v (weight-only FP8 %v, scale %v, per row %v); want F8E4M3 kept", i, l.W.DType(), l.F8WeightOnly, l.WScale, l.WBlockScale != nil)
						}
					}
				}
				deq, err := models.LoadCausalLMFromHF(dir, dev, dtype.F32)
				if err != nil {
					t.Fatal(err)
				}
				if dt := deq.Blocks[0].QProj.W.DType(); dt != dtype.F32 || deq.Blocks[0].QProj.F8WeightOnly {
					t.Fatalf("dequantized q_proj %v", dt)
				}
				x, err := tensor.New(ids, []int{1, len(ids)}, dev)
				if err != nil {
					t.Fatal(err)
				}
				hk, err := kept.HiddenStates(x, layers, 12)
				if err != nil {
					t.Fatal(err)
				}
				hd, err := deq.HiddenStates(x, layers, 12)
				if err != nil {
					t.Fatal(err)
				}
				for i := range layers {
					md, rms := relDiff(t, hk[i], hd[i])
					t.Logf("layer %d: kept vs dequantized max %.3g, RMS %.3g (relative)", layers[i], md, rms)
					if md > 2e-5 {
						t.Errorf("layer %d: kept FP8 differs from the dequantized weights by %.3g", layers[i], md)
					}
				}
			})
		}
	}
}

// TestFlux2PipelineFP8TextEncoderTiny: the tiny FLUX.2 klein pipeline with
// an FP8 text encoder folder (Components["text_encoder"], 16-bit storage):
// resident and loaded in turn, the encoder's linears stay FP8 and the text
// conditioning and image stay near the BF16 encoder's.
func TestFlux2PipelineFP8TextEncoderTiny(t *testing.T) {
	testfix.Need(t)
	tj, err := hub.Download("black-forest-labs/FLUX.2-klein-4B", "main", "tokenizer/tokenizer.json")
	if err != nil {
		t.Skip(err)
	}
	dir := makeFP8Encoder(t, testfix.Path("testdata/flux2-tiny-pipe/text_encoder"))
	gen := func(t *testing.T, dev device.Device, o Flux2LoadOptions) (*Flux2, *Flux2Result) {
		o.TokenizerJSON, o.Storage16 = tj, true
		p, err := LoadFlux2(testfix.Path("testdata/flux2-tiny-pipe"), dev, o)
		if err != nil {
			t.Fatal(err)
		}
		res, err := p.Generate(Flux2Options{Prompt: "a red cube on a blue table", Width: 64, Height: 64, Steps: 2, Guidance: 3, MaxSeqLen: 40, Layers: []int{1, 2, 3}, Seed: 3})
		if err != nil {
			t.Fatal(err)
		}
		return p, res
	}
	for _, dev := range testDevices() {
		t.Run(dev.String(), func(t *testing.T) {
			_, base := gen(t, dev, Flux2LoadOptions{})
			for _, seq := range []bool{false, true} {
				p, res := gen(t, dev, Flux2LoadOptions{KeepFP8: true, Sequential: seq, Components: map[string]string{"text_encoder": dir}})
				if !seq && (p.TextEncoder == nil || !p.TextEncoder.Blocks[0].QProj.F8WeightOnly) {
					t.Fatalf("seq=%v: the text encoder's linears are not FP8", seq)
				}
				_, er := relDiff(t, res.PromptEmbeds, base.PromptEmbeds)
				im, _ := relDiff(t, res.Image, base.Image)
				t.Logf("seq=%v: FP8 vs BF16 encoder: text conditioning relative RMS %.3g, image max %.3g", seq, er, im)
				if er > 0.1 || im > 0.1 || math.IsNaN(er+im) {
					t.Errorf("seq=%v: FP8 encoder too far from BF16 (conditioning %.3g, image %.3g)", seq, er, im)
				}
			}
		})
	}
}
