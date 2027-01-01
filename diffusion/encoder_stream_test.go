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

// TestZImageFlux3EncoderTrimmedAndStreamedBitIdentical: the tiny Z-Image
// (Qwen3Model, 3 layers; the caption is layer 2) and FLUX 3 (Qwen3-VL text
// model, 3 layers; stacked layers 1, 2 of a right-padded window with the
// padding at RoPE position 1) encoders loaded trimmed (no later layer, no
// LM head, no vision tower read), streamed and streamed from a host copy
// give bit-identical hidden states to the full encoder, at F32, BF16
// storage and FP8 kept at 8 bits, on the CPU and the GPU.
func TestZImageFlux3EncoderTrimmedAndStreamedBitIdentical(t *testing.T) {
	testfix.Need(t)
	ids := []int64{151644, 872, 198, 64, 2518, 23739, 389, 264, 6303, 1965, 151645, 198, 151643, 151643}
	type enc struct {
		name   string
		dir    string
		layers []int
		padPos int64 // -1: HiddenStates (Z-Image), else HiddenStatesPadPos (FLUX 3)
	}
	encs := []enc{
		{"zimage", testfix.Path("testdata/zimage-tiny-pipe/text_encoder"), []int{2}, -1},
		{"flux3", testfix.Path("testdata/flux3-tiny-pipe/text_encoder"), []int{1, 2}, 1},
	}
	for _, e := range encs[:2] {
		encs = append(encs, enc{e.name + "-fp8", makeFP8Encoder(t, e.dir), e.layers, e.padPos})
	}
	const valid = 12
	for _, dev := range testDevices() {
		for _, e := range encs {
			for _, storage := range []string{"f32", "bf16"} {
				fp8 := strings.HasSuffix(e.name, "-fp8")
				if fp8 && storage == "f32" {
					continue
				}
				t.Run(fmt.Sprintf("%v/%s/%s", dev, e.name, storage), func(t *testing.T) {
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
					run := func(m *models.Llama) [][]byte {
						t.Helper()
						x, err := tensor.New(ids, []int{1, len(ids)}, dev)
						if err != nil {
							t.Fatal(err)
						}
						hs, err := m.HiddenStatesPadPos(x, e.layers, valid, e.padPos)
						if err != nil {
							t.Fatal(err)
						}
						out := make([][]byte, len(hs))
						for i, h := range hs {
							out[i] = imageBytes(t, h)
						}
						return out
					}
					depth := e.layers[len(e.layers)-1]
					full := load(models.CausalLMOptions{})
					trim := load(models.CausalLMOptions{Layers: depth})
					t.Setenv("LIGHT_STREAM_READ", "off")
					stream := load(models.CausalLMOptions{Layers: depth, Stream: true})
					hosted := load(models.CausalLMOptions{Layers: depth, Stream: true, HostAlloc: func(n int) ([]byte, func(), error) {
						return make([]byte, n), func() {}, nil
					}})
					// The layers read ahead from the files (the range reader).
					read := map[string]*models.Llama{}
					for _, mode := range []string{"buffered", "direct"} {
						t.Setenv("LIGHT_STREAM_READ", mode)
						m := load(models.CausalLMOptions{Layers: depth, Stream: true})
						if got := m.StreamRead(); got != mode {
							t.Fatalf("LIGHT_STREAM_READ=%s: StreamRead %q", mode, got)
						}
						read["streamed, "+mode+" reads"] = m
					}
					if stream.StreamRead() != "" || hosted.StreamRead() != "" {
						t.Fatalf("mapped / host copy: StreamRead %q %q", stream.StreamRead(), hosted.StreamRead())
					}
					if n, err := hosted.StreamHostCopy(); n == 0 || err != nil {
						t.Fatalf("host copy: %d bytes, %v", n, err)
					}
					if len(trim.Blocks) != depth || trim.LMHead != nil || trim.FullLayers() != 3 {
						t.Fatalf("trimmed: %d blocks (want %d), LM head %v, full %d", len(trim.Blocks), depth, trim.LMHead != nil, trim.FullLayers())
					}
					if len(stream.Blocks) != 0 || !stream.Streamed() || !device.IsCPU(stream.TokenEmb.Weight.Device()) {
						t.Fatalf("streamed: %d resident blocks, embedding on %v", len(stream.Blocks), stream.TokenEmb.Weight.Device())
					}
					if fp8 {
						if l := trim.Blocks[0].QProj; !l.F8WeightOnly || l.W.DType() != dtype.F8E4M3 {
							t.Fatalf("trimmed FP8 q_proj %v (weight-only %v)", l.W.DType(), l.F8WeightOnly)
						}
					}
					want := run(full)
					all := map[string]*models.Llama{"trimmed": trim, "streamed": stream, "streamed from a host copy": hosted}
					for k, m := range read {
						all[k] = m
					}
					for name, m := range all {
						for pass := range 2 { // a second call reads the layers again
							got := run(m)
							for i := range want {
								if !bytes.Equal(got[i], want[i]) {
									t.Errorf("%s, call %d: layer %d differs from the full encoder's", name, pass+1, e.layers[i])
								}
							}
						}
					}
					if b := stream.StreamBuilds(); b != 2*depth {
						t.Errorf("streamed: %d layer builds, want %d", b, 2*depth)
					}
				})
			}
		}
	}
}

// streamCase drives one pipeline for TestStreamedEncoderPipelinesTiny.
type streamCase struct {
	name string
	load func(t *testing.T, dev device.Device, s16, stream, seq bool) streamPipeline
}

type streamPipeline interface {
	SetResidency(Residency) error
	Residency() Residency
	HostCache() (int64, bool)
	StreamHostErr() error
	Encodes() int
	setNotes(*bytes.Buffer)
	encoder() *models.Llama
	loaded() bool // the transformer
	gen(t *testing.T, prompt string, seed uint64) []byte
}

type zimageStream struct{ *ZImage }

func (p zimageStream) setNotes(b *bytes.Buffer) { p.Notes = b }
func (p zimageStream) encoder() *models.Llama   { return p.TextEncoder }
func (p zimageStream) loaded() bool             { return p.Transformer != nil }
func (p zimageStream) gen(t *testing.T, prompt string, seed uint64) []byte {
	t.Helper()
	r, err := p.Generate(ZImageOptions{Prompt: prompt, Width: 64, Height: 64, Steps: 2, Guidance: 2, MaxSeqLen: 64, Seed: seed})
	if err != nil {
		t.Fatal(err)
	}
	return imageBytes(t, r.Image)
}

type flux3Stream struct{ *Flux3 }

func (p flux3Stream) setNotes(b *bytes.Buffer) { p.Notes = b }
func (p flux3Stream) encoder() *models.Llama   { return p.TextEncoder }
func (p flux3Stream) loaded() bool             { return p.Transformer != nil }
func (p flux3Stream) gen(t *testing.T, prompt string, seed uint64) []byte {
	t.Helper()
	r, err := p.Generate(Flux3Options{Prompt: prompt, Width: 48, Height: 64, Steps: 2, Seed: seed})
	if err != nil {
		t.Fatal(err)
	}
	return imageBytes(t, r.Image)
}

func streamCases(t *testing.T) []streamCase {
	zt, zerr := hub.Download("black-forest-labs/FLUX.2-klein-4B", "main", "tokenizer/tokenizer.json")
	ft, ferr := hub.Download("Qwen/Qwen3-VL-4B-Instruct", "main", "tokenizer.json")
	return []streamCase{
		{"zimage", func(t *testing.T, dev device.Device, s16, stream, seq bool) streamPipeline {
			t.Helper()
			if zerr != nil {
				t.Skip(zerr)
			}
			p, err := LoadZImage(testfix.Path("testdata/zimage-tiny-pipe"), dev, ZImageLoadOptions{TokenizerJSON: zt, Storage16: s16, StreamEncoder: stream, Sequential: seq})
			if err != nil {
				t.Fatal(err)
			}
			return zimageStream{p}
		}},
		{"flux3", func(t *testing.T, dev device.Device, s16, stream, seq bool) streamPipeline {
			t.Helper()
			if ferr != nil {
				t.Skip(ferr)
			}
			// three stacked states (the tiny transformer takes 3 x 16), the deepest
			// layer 2 of 3: the encoder is trimmed to 2
			p, err := LoadFlux3(testfix.Path("testdata/flux3-tiny-pipe"), dev, Flux3LoadOptions{TokenizerJSON: ft, Storage16: s16, StreamEncoder: stream, Sequential: seq, Layers: []int{0, 1, 2}})
			if err != nil {
				t.Fatal(err)
			}
			return flux3Stream{p}
		}},
	}
}

// TestStreamedEncoderPipelinesTiny: the tiny Z-Image and FLUX 3 pipelines
// load a trimmed encoder (Z-Image: 2 of 3 layers, its caption layer;
// FLUX 3 with layers 0, 1, 2: 2 of 3), and in the StreamedEncoder residency
// (a load option, or switched to from the resident, host-cached and
// sequential modes) keep the transformer loaded, stream the encoder and
// make bit-identical images to the resident pipeline; the prompt cache
// skips the encoder for an unchanged prompt (one notice), still identical.
func TestStreamedEncoderPipelinesTiny(t *testing.T) {
	testfix.Need(t)
	for _, c := range streamCases(t) {
		for _, dev := range testDevices() {
			for _, s16 := range []bool{false, true} {
				t.Run(fmt.Sprintf("%s/%v/storage16=%v", c.name, dev, s16), func(t *testing.T) {
					ref := c.load(t, dev, s16, false, false)
					if e := ref.encoder(); e.KeptLayers() != 2 || e.FullLayers() != 3 || e.Streamed() || e.LMHead != nil {
						t.Fatalf("resident encoder: %d of %d layers, streamed %v, head %v; want 2 of 3 resident", e.KeptLayers(), e.FullLayers(), e.Streamed(), e.LMHead != nil)
					}
					const a, b = "a red cube on a blue table", "a green sphere"
					want3, want4, wantB := ref.gen(t, a, 3), ref.gen(t, a, 4), ref.gen(t, b, 3)

					p := c.load(t, dev, s16, true, false)
					var notes bytes.Buffer
					p.setNotes(&notes)
					if p.Residency() != StreamedEncoder || !p.encoder().Streamed() || !p.loaded() {
						t.Fatalf("StreamEncoder load: residency %v", p.Residency())
					}
					if n, _ := p.HostCache(); n == 0 && p.StreamHostErr() == nil && !device.IsCPU(dev) {
						t.Error("no host copy and no reason")
					}
					if got := p.gen(t, a, 3); !bytes.Equal(got, want3) {
						t.Error("streamed-encoder image differs from the resident one")
					}
					if !p.loaded() || p.encoder() == nil {
						t.Error("the transformer or the streamed encoder was dropped")
					}
					n := p.Encodes()
					if got := p.gen(t, a, 4); !bytes.Equal(got, want4) {
						t.Error("image with reused prompt embeddings differs")
					}
					if p.Encodes() != n {
						t.Errorf("unchanged prompt ran the encoder %d more times", p.Encodes()-n)
					}
					if k := strings.Count(notes.String(), "reusing prompt embeddings"); k != 1 {
						t.Errorf("%d reuse notices, want 1", k)
					}
					if got := p.gen(t, b, 3); !bytes.Equal(got, wantB) || p.Encodes() == n {
						t.Error("a new prompt: not re-encoded or a different image")
					}

					for _, r := range []Residency{Resident, StreamedEncoder, HostCached, StreamedEncoder, SequentialLoad, StreamedEncoder} {
						if err := ref.SetResidency(r); err != nil {
							t.Fatal(err)
						}
						if got := ref.gen(t, fmt.Sprint("switch ", r), 3); len(got) == 0 {
							t.Fatal("no image")
						}
						if got := ref.gen(t, a, 3); !bytes.Equal(got, want3) {
							t.Errorf("%v image differs from the resident one", r)
						}
						if r == StreamedEncoder && (ref.encoder() == nil || !ref.encoder().Streamed() || !ref.loaded()) {
							t.Errorf("after SetResidency(%v): encoder not streamed or transformer not loaded", r)
						}
					}
					if err := ref.SetResidency(Resident); err != nil {
						t.Fatal(err)
					}
				})
			}
		}
	}
}

// TestPromptCacheSequentialZImageFlux3: loading in turn, an unchanged
// prompt loads no text encoder (the cached conditioning is reused) and the
// image equals a fresh pipeline's.
func TestPromptCacheSequentialZImageFlux3(t *testing.T) {
	testfix.Need(t)
	for _, c := range streamCases(t) {
		t.Run(c.name, func(t *testing.T) {
			cpu := device.CPU()
			p := c.load(t, cpu, false, false, true)
			fresh := c.load(t, cpu, false, false, true)
			const a = "a red cube"
			p.gen(t, a, 1)
			n := p.Encodes()
			got := p.gen(t, a, 2)
			if p.Encodes() != n || p.encoder() != nil {
				t.Errorf("unchanged prompt: %d encodes (want %d), encoder loaded %v", p.Encodes(), n, p.encoder() != nil)
			}
			if !bytes.Equal(got, fresh.gen(t, a, 2)) {
				t.Error("image with the cached conditioning differs from a fresh pipeline's")
			}
		})
	}
}

// The footprints weigh the trimmed encoder (Z-Image: 2 of 3 layers; FLUX 3
// with its default layers up to 32: all 3 tiny layers, no vision tower).
func TestZImageFlux3Footprint(t *testing.T) {
	testfix.Need(t)
	z, err := ZImageFootprint(testfix.Path("testdata/zimage-tiny-pipe"), ZImageLoadOptions{Storage16: true, KeepFP8: true})
	if err != nil {
		t.Fatal(err)
	}
	f, err := Flux3Footprint(testfix.Path("testdata/flux3-tiny-pipe"), Flux3LoadOptions{Storage16: true, KeepFP8: true})
	if err != nil {
		t.Fatal(err)
	}
	f2, err := Flux3Footprint(testfix.Path("testdata/flux3-tiny-pipe"), Flux3LoadOptions{Storage16: true, KeepFP8: true, Layers: []int{1}})
	if err != nil {
		t.Fatal(err)
	}
	for name, s := range map[string]PipelineSizes{"zimage": z, "flux3": f, "flux3 layer 1": f2} {
		if s.EncoderLayer == 0 || s.Transformer == 0 || s.Encoder <= s.EncoderEmbed {
			t.Errorf("%s: footprint %+v", name, s)
		}
	}
	if z.EncoderLayers != 2 || f.EncoderLayers != 3 || f2.EncoderLayers != 1 {
		t.Errorf("encoder layers: zimage %d (want 2), flux3 %d (want 3), flux3 layer 1 %d (want 1)", z.EncoderLayers, f.EncoderLayers, f2.EncoderLayers)
	}
	if want := f2.Encoder + 2*f2.EncoderLayer; f.Encoder != want {
		t.Errorf("flux3 encoder %d bytes, want %d (1 more layer per layer; no vision tower)", f.Encoder, want)
	}
}
