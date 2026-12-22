package diffusion

import (
	"bytes"
	"fmt"
	"github.com/sushvibez/light/internal/testfix"
	"strings"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/tensor"
)

// hiddenBytes runs HiddenStates and returns each requested layer's bytes.
func hiddenBytes(t *testing.T, m *models.Llama, dev device.Device, ids []int64, layers []int, valid int) [][]byte {
	t.Helper()
	x, err := tensor.New(ids, []int{1, len(ids)}, dev)
	if err != nil {
		t.Fatal(err)
	}
	hs, err := m.HiddenStates(x, layers, valid)
	if err != nil {
		t.Fatal(err)
	}
	out := make([][]byte, len(hs))
	for i, h := range hs {
		out[i] = imageBytes(t, h)
	}
	return out
}

// TestFlux2EncoderTrimmedAndStreamedBitIdentical: the tiny FLUX.2 klein
// (Qwen3, 4 layers) and dev (Mistral, 3 layers) text encoders loaded with
// only the layers the pipeline reads (CausalLMOptions.Layers: no LM head,
// the rest never read) and streamed layer by layer (CausalLMOptions.Stream:
// no resident block, host embedding) give bit-identical hidden states to
// the full resident encoder, at F32, BF16 storage and FP8 (kept at 8
// bits), on the CPU and the GPU; with the last layer asked for, the final
// norm still applies (streamed too), and a trimmed encoder refuses a layer
// it did not load.
func TestFlux2EncoderTrimmedAndStreamedBitIdentical(t *testing.T) {
	testfix.Need(t)
	ids := []int64{151644, 872, 198, 64, 2518, 23739, 389, 264, 6303, 1965, 151645, 198, 151643, 151643}
	devIDs := []int64{1, 3, 1500, 2000, 4, 17, 300, 2, 11, 11, 11, 11}
	type enc struct {
		name   string
		dir    string
		layers []int // the pipeline's (not the last layer)
		n      int   // the checkpoint's layers
		ids    []int64
	}
	encs := []enc{
		{"klein", testfix.Path("testdata/flux2-tiny-pipe/text_encoder"), []int{1, 2, 3}, 4, ids},
		{"dev", testfix.Path("testdata/flux2dev-tiny-pipe/text_encoder"), []int{1, 2}, 3, devIDs},
	}
	fp8 := makeFP8Encoder(t, testfix.Path("testdata/flux2-tiny-pipe/text_encoder"))
	encs = append(encs, enc{"klein-fp8", fp8, []int{1, 2, 3}, 4, ids})
	for _, dev := range testDevices() {
		for _, e := range encs {
			for _, storage := range []string{"f32", "bf16"} {
				if e.name == "klein-fp8" && storage == "f32" {
					continue // dequantized at load: the same path as klein's
				}
				t.Run(fmt.Sprintf("%v/%s/%s", dev, e.name, storage), func(t *testing.T) {
					ids := e.ids
					load := func(o models.CausalLMOptions) *models.Llama {
						t.Helper()
						var m *models.Llama
						f := func() (err error) {
							m, err = models.LoadCausalLMFromHFOpts(e.dir, dev, dtype.F32, o)
							return
						}
						var err error
						if storage == "bf16" {
							err = nn.WithWeightStorage16(dtype.BF16, f)
						} else {
							err = f()
						}
						if err != nil {
							t.Fatal(err)
						}
						return m
					}
					depth := e.layers[len(e.layers)-1]
					full := load(models.CausalLMOptions{})
					trim := load(models.CausalLMOptions{Layers: depth})
					stream := load(models.CausalLMOptions{Layers: depth, Stream: true})
					freed := 0
					hosted := load(models.CausalLMOptions{Layers: depth, Stream: true, HostAlloc: func(n int) ([]byte, func(), error) {
						return make([]byte, n), func() { freed++ }, nil
					}})
					if n, err := hosted.StreamHostCopy(); n == 0 || err != nil {
						t.Fatalf("host copy of the streamed layers: %d bytes, %v", n, err)
					}
					if len(trim.Blocks) != depth || trim.LMHead != nil || trim.KeptLayers() != depth {
						t.Fatalf("trimmed: %d blocks (want %d), LM head %v", len(trim.Blocks), depth, trim.LMHead != nil)
					}
					if len(stream.Blocks) != 0 || !stream.Streamed() || stream.KeptLayers() != depth {
						t.Fatalf("streamed: %d resident blocks, streamed %v, %d layers", len(stream.Blocks), stream.Streamed(), stream.KeptLayers())
					}
					if !device.IsCPU(stream.TokenEmb.Weight.Device()) {
						t.Errorf("streamed: embedding on %v, want host memory", stream.TokenEmb.Weight.Device())
					}
					if e.name == "klein-fp8" && storage == "bf16" {
						if l := trim.Blocks[0].QProj; !l.F8WeightOnly || l.W.DType() != dtype.F8E4M3 {
							t.Fatalf("trimmed FP8 q_proj %v (weight-only %v)", l.W.DType(), l.F8WeightOnly)
						}
					}
					want := hiddenBytes(t, full, dev, ids, e.layers, 12)
					for name, m := range map[string]*models.Llama{"trimmed": trim, "streamed": stream, "streamed from a host copy": hosted} {
						got := hiddenBytes(t, m, dev, ids, e.layers, 12)
						for i := range want {
							if !bytes.Equal(got[i], want[i]) {
								t.Errorf("%s: layer %d differs from the full encoder's", name, e.layers[i])
							}
						}
					}
					if b := stream.StreamBuilds(); b != depth {
						t.Errorf("streamed: %d layer builds for one call, want %d", b, depth)
					}
					x, _ := tensor.New(ids, []int{1, len(ids)}, dev)
					if _, err := trim.HiddenStates(x, []int{e.n}, 12); err == nil || !strings.Contains(err.Error(), "first") {
						t.Errorf("trimmed encoder asked for layer %d: %v", e.n, err)
					}
					// The last layer (final norm), streamed: as the full model.
					last := []int{1, e.n}
					wantLast := hiddenBytes(t, full, dev, ids, last, 12)
					gotLast := hiddenBytes(t, load(models.CausalLMOptions{Layers: e.n, Stream: true}), dev, ids, last, 12)
					for i := range last {
						if !bytes.Equal(gotLast[i], wantLast[i]) {
							t.Errorf("streamed, all layers: layer %d differs", last[i])
						}
					}
				})
			}
		}
	}
}

// TestFlux2StreamedEncoderPipelineTiny: the tiny FLUX.2 klein pipeline in
// the StreamedEncoder residency (a load option, or switched to from the
// resident and host-cached modes) keeps the transformer loaded across
// images, streams the encoder, and makes bit-identical images to the
// resident pipeline; the prompt cache then skips the encoder for an
// unchanged prompt (one notice per reuse), still bit-identical.
func TestFlux2StreamedEncoderPipelineTiny(t *testing.T) {
	testfix.Need(t)
	tj, err := hub.Download("black-forest-labs/FLUX.2-klein-4B", "main", "tokenizer/tokenizer.json")
	if err != nil {
		t.Skip(err)
	}
	gen := func(t *testing.T, p *Flux2, prompt string, seed uint64) []byte {
		t.Helper()
		r, err := p.Generate(Flux2Options{Prompt: prompt, Width: 64, Height: 64, Steps: 2, Guidance: 3, MaxSeqLen: 40, Seed: seed})
		if err != nil {
			t.Fatal(err)
		}
		return imageBytes(t, r.Image)
	}
	for _, dev := range testDevices() {
		for _, s16 := range []bool{false, true} {
			t.Run(fmt.Sprintf("%v/storage16=%v", dev, s16), func(t *testing.T) {
				o := Flux2LoadOptions{TokenizerJSON: tj, Storage16: s16, Layers: []int{1, 2, 3}}
				ref, err := LoadFlux2(testfix.Path("testdata/flux2-tiny-pipe"), dev, o)
				if err != nil {
					t.Fatal(err)
				}
				if ref.TextEncoder.KeptLayers() != 3 || ref.TextEncoder.Streamed() {
					t.Fatalf("resident encoder: %d layers, streamed %v; want 3 resident", ref.TextEncoder.KeptLayers(), ref.TextEncoder.Streamed())
				}
				const a, b = "a red cube on a blue table", "a green sphere"
				want3, want4, wantB := gen(t, ref, a, 3), gen(t, ref, a, 4), gen(t, ref, b, 3)

				so := o
				so.StreamEncoder = true
				var notes bytes.Buffer
				p, err := LoadFlux2(testfix.Path("testdata/flux2-tiny-pipe"), dev, so)
				if err != nil {
					t.Fatal(err)
				}
				p.Notes = &notes
				if p.Residency() != StreamedEncoder || !p.TextEncoder.Streamed() || p.Transformer == nil {
					t.Fatalf("StreamEncoder load: residency %v", p.Residency())
				}
				if n, _ := p.HostCache(); n == 0 && p.StreamHostErr() == nil && !device.IsCPU(dev) {
					t.Error("no host cache and no reason")
				}
				tr := p.Transformer
				if got := gen(t, p, a, 3); !bytes.Equal(got, want3) {
					t.Error("streamed-encoder image differs from the resident one")
				}
				if p.Transformer != tr || p.TextEncoder == nil {
					t.Error("the transformer was reloaded or the streamed encoder dropped")
				}
				// The prompt cache: same prompt, another seed.
				n := p.Encodes()
				if got := gen(t, p, a, 4); !bytes.Equal(got, want4) {
					t.Error("image with reused prompt embeddings differs")
				}
				if p.Encodes() != n {
					t.Errorf("unchanged prompt ran the encoder %d more times", p.Encodes()-n)
				}
				if c := strings.Count(notes.String(), "reusing prompt embeddings"); c != 1 {
					t.Errorf("%d reuse notices, want 1", c)
				}
				if got := gen(t, p, b, 3); !bytes.Equal(got, wantB) || p.Encodes() == n {
					t.Error("a new prompt: not re-encoded or a different image")
				}

				// Switching into and out of the mode (the session's fallback).
				for _, r := range []Residency{Resident, StreamedEncoder, HostCached, StreamedEncoder, SequentialLoad, StreamedEncoder} {
					if err := ref.SetResidency(r); err != nil {
						t.Fatal(err)
					}
					if got := gen(t, ref, fmt.Sprint("switch ", r), 3); len(got) == 0 {
						t.Fatal("no image")
					}
					if got := gen(t, ref, a, 3); !bytes.Equal(got, want3) {
						t.Errorf("%v image differs from the resident one", r)
					}
					if r == StreamedEncoder && (!ref.TextEncoder.Streamed() || ref.Transformer == nil) {
						t.Errorf("after SetResidency(%v): encoder streamed %v, transformer loaded %v", r, ref.TextEncoder.Streamed(), ref.Transformer != nil)
					}
				}
				if err := ref.SetResidency(Resident); err != nil {
					t.Fatal(err)
				}
			})
		}
	}
}

// TestFlux2PromptCacheSequential: loading in turn, an unchanged prompt
// loads no text encoder at all (the cached conditioning is reused), and
// the image is the fresh pipeline's.
func TestFlux2PromptCacheSequential(t *testing.T) {
	testfix.Need(t)
	tj, err := hub.Download("black-forest-labs/FLUX.2-klein-4B", "main", "tokenizer/tokenizer.json")
	if err != nil {
		t.Skip(err)
	}
	cpu := device.CPU()
	p, err := LoadFlux2(testfix.Path("testdata/flux2-tiny-pipe"), cpu, Flux2LoadOptions{TokenizerJSON: tj, Sequential: true})
	if err != nil {
		t.Fatal(err)
	}
	fresh, err := LoadFlux2(testfix.Path("testdata/flux2-tiny-pipe"), cpu, Flux2LoadOptions{TokenizerJSON: tj, Sequential: true})
	if err != nil {
		t.Fatal(err)
	}
	o := Flux2Options{Prompt: "a red cube", Width: 64, Height: 64, Steps: 2, Guidance: 3, MaxSeqLen: 40, Layers: []int{1, 2, 3}, Seed: 1}
	if _, err := p.Generate(o); err != nil {
		t.Fatal(err)
	}
	n := p.Encodes()
	o.Seed = 2
	r, err := p.Generate(o)
	if err != nil {
		t.Fatal(err)
	}
	if p.Encodes() != n || p.TextEncoder != nil {
		t.Errorf("unchanged prompt: %d encodes (want %d), encoder loaded %v", p.Encodes(), n, p.TextEncoder != nil)
	}
	w, err := fresh.Generate(o)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(imageBytes(t, r.Image), imageBytes(t, w.Image)) {
		t.Error("image with the cached conditioning differs from a fresh pipeline's")
	}
}
