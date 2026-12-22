package diffusion

import (
	"encoding/json"
	"fmt"
	"github.com/sushvibez/light/internal/testfix"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/sushvibez/light/convert"
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/internal/testtmp"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// qwen21Ref is scripts/verify/ref_qwenimage21_fp8.py's output.
type qwen21Ref struct {
	Prompt   string                `json:"prompt"`
	Negative string                `json:"negative"`
	Height   int                   `json:"height"`
	Width    int                   `json:"width"`
	TrueCFG  float32               `json:"true_cfg"`
	Res      int                   `json:"resolution"`
	Sigmas   []float64             `json:"sample_sigmas"`
	Comfy    int                   `json:"comfy_fp8"`
	FP8      int                   `json:"light_fp8"`
	Drift    map[string][2]float64 `json:"drift"` // the reference's own at BF16: latents, image
	t        map[string]*tensor.Tensor
	tok      string
}

var (
	qwen21Pipe = testfix.Path("testdata/qwenimage21-tiny-pipe") // encoder, VAE, scheduler
	qwen21Dir  = testfix.Path("testdata/qwenimage21-tiny")      // transformer, references
)

func loadQwen21Ref(t *testing.T) *qwen21Ref {
	t.Helper()
	tj, err := hub.Download("Qwen/Qwen-Image-2.1", "main", "processor/tokenizer.json")
	if err != nil {
		t.Skip(err)
	}
	raw, err := os.ReadFile(filepath.Join(qwen21Dir, "ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	r := &qwen21Ref{tok: tj}
	if err := json.Unmarshal(raw, r); err != nil {
		t.Fatal(err)
	}
	if r.t, _, err = safetensors.LoadFiles([]string{filepath.Join(qwen21Dir, "ref.safetensors")}, device.CPU()); err != nil {
		t.Fatal(err)
	}
	return r
}

func (r *qwen21Ref) f32(t *testing.T, name string) []float32 {
	t.Helper()
	if r.t[name] == nil {
		t.Fatalf("no reference %q", name)
	}
	return tensor.MustSlice[float32](r.t[name])
}

// load opens the tiny pipeline with the transformer tr ("": the fixture's).
func (r *qwen21Ref) load(t *testing.T, dev device.Device, o QwenImage21LoadOptions, tr string) *QwenImage21 {
	t.Helper()
	if tr == "" {
		tr = filepath.Join(qwen21Dir, "transformer")
	}
	c := map[string]string{"transformer": tr}
	for k, v := range o.Components {
		c[k] = v
	}
	o.Components, o.TokenizerJSON = c, r.tok
	p, err := LoadQwenImage21(qwen21Pipe, dev, o)
	if err != nil {
		t.Fatal(err)
	}
	return p
}

// run generates the reference's prompt from its noise and returns the final
// latents (1, tokens, C) and the result.
func (r *qwen21Ref) run(t *testing.T, p *QwenImage21, o QwenImage21Options) (*tensor.Tensor, *QwenImage21Result) {
	t.Helper()
	h, w := r.Height/16, r.Width/16
	o.Height = r.Height
	if o.Width < 0 { // the default size: the last image's shape at 256 x 256 pixels
		h, w = 16, 16
		o.Width, o.Height = 0, 0
	} else {
		o.Width = r.Width
	}
	n := r.t[fmt.Sprintf("noise%d", h*w)]
	lat, err := transposeTokens(n)
	if err != nil {
		t.Fatal(err)
	}
	if lat, err = lat.Reshape(1, n.Dim(2), h, w); err != nil {
		t.Fatal(err)
	}
	if o.Latents, err = lat.To(p.Dev); err != nil {
		t.Fatal(err)
	}
	o.Prompt = r.Prompt
	var last *tensor.Tensor
	o.OnStep = func(_ int, x, _ *tensor.Tensor) { last = x }
	res, err := p.Generate(o)
	if err != nil {
		t.Fatal(err)
	}
	return last, res
}

// check compares a run with the reference's case; bf16 says the transformer
// computed at BF16 (Mixed16 on CUDA), where the reference's own drift is the
// measure.
func (r *qwen21Ref) check(t *testing.T, name string, x *tensor.Tensor, res *QwenImage21Result, bf16 bool) {
	t.Helper()
	tolX, tolI := 1e-4, 1e-4
	if device.IsCUDA(x.Device()) {
		tolX, tolI = 1e-3, 1e-3
		if bf16 {
			tolX, tolI = r.Drift[name][0], r.Drift[name][1]
		}
	}
	sg, err := tensor.New(res.Sigmas, []int{len(res.Sigmas)}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	if d := imageMaxDiff(t, sg, r.f32(t, name+".sigmas")); d > 2e-7 {
		t.Errorf("%s: sigmas differ by %.3g", name, d)
	}
	dx, di := imageMaxDiff(t, x, r.f32(t, name+".x")), 0.0
	if r.t[name+".image"] != nil {
		di = imageMaxDiff(t, res.Image, r.f32(t, name+".image"))
	}
	t.Logf("%s: final latents max diff %.3g, image %.3g (allowed %.2g, %.2g)", name, dx, di, tolX, tolI)
	if dx > tolX || di > tolI {
		t.Errorf("%s differs from diffusers: latents %.3g, image %.3g", name, dx, di)
	}
}

// comfyFolder is the ComfyUI-layout file beside the tiny config (a single
// file has the released model's configuration).
func comfyFolder(t *testing.T) string {
	t.Helper()
	dir := testtmp.Dir(t)
	for from, to := range map[string]string{"transformer/config.json": "config.json", "comfy-fp8.safetensors": "diffusion_pytorch_model.safetensors"} {
		raw, err := os.ReadFile(filepath.Join(qwen21Dir, filepath.FromSlash(from)))
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, to), raw, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	return dir
}

// Text to image with diffusers' cached prefix, in every way the models can
// be held; a session reuses its prompt's states.
func TestQwenImage21ResidenciesMatchDiffusers(t *testing.T) {
	testfix.Need(t)
	r := loadQwen21Ref(t)
	for _, dev := range fp8PipeDevices() {
		for _, c := range []struct {
			name string
			o    QwenImage21LoadOptions
		}{
			{"f32", QwenImage21LoadOptions{}},
			{"bf16", QwenImage21LoadOptions{Storage16: true}},
			{"bf16 compute, in turn", QwenImage21LoadOptions{Storage16: true, Mixed16: true, Sequential: true}},
			{"host cache", QwenImage21LoadOptions{Storage16: true, Mixed16: true, HostCache: true}},
			{"streamed encoder", QwenImage21LoadOptions{Storage16: true, Mixed16: true, StreamEncoder: true}},
		} {
			t.Run(fmt.Sprintf("%v/%s", dev, c.name), func(t *testing.T) {
				p := r.load(t, dev, c.o, "")
				for range 2 {
					x, res := r.run(t, p, QwenImage21Options{Steps: 3})
					r.check(t, "t2i", x, res, c.o.Mixed16)
				}
				if p.Encodes() != 1 {
					t.Errorf("%d text encoder runs for one prompt", p.Encodes())
				}
				if c.o.StreamEncoder {
					if err := p.SetResidency(SequentialLoad); err != nil {
						t.Fatal(err)
					}
					x, res := r.run(t, p, QwenImage21Options{Steps: 3})
					r.check(t, "t2i", x, res, c.o.Mixed16)
				}
			})
		}
	}
}

// `light convert`'s FP8 folder and a ComfyUI-layout scaled-FP8 file against
// diffusers on the same E4M3 values, kept at 8 bits and widened at load; and
// the FP8 text encoder beside them.
func TestQwenImage21FP8MatchesDiffusers(t *testing.T) {
	testfix.Need(t)
	r := loadQwen21Ref(t)
	out := testtmp.Dir(t)
	tr, te := filepath.Join(out, "tr"), filepath.Join(out, "te")
	res, err := convert.FP8(convert.Options{Source: filepath.Join(qwen21Dir, "transformer"), Component: convert.Transformer, Out: tr})
	if err != nil {
		t.Fatal(err)
	}
	if !res.Scaled {
		t.Error("the transformer is cast without scales")
	}
	if _, err := convert.FP8(convert.Options{Source: qwen21Pipe, Component: convert.TextEncoder, Out: te}); err != nil {
		t.Fatal(err)
	}
	ts, _, err := safetensors.LoadFiles([]string{filepath.Join(tr, "diffusion_pytorch_model.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	n := 0
	for k, v := range ts {
		if v.DType() == dtype.F8E4M3 {
			n++
			if !strings.HasPrefix(k, "transformer_blocks.") {
				t.Errorf("%s cast to FP8", k)
			}
		}
	}
	if n != r.FP8 {
		t.Errorf("%d FP8 weights, want %d", n, r.FP8)
	}
	comfy := comfyFolder(t)
	for _, dev := range fp8PipeDevices() {
		for _, c := range []struct {
			name string
			o    QwenImage21LoadOptions
		}{
			{"kept", QwenImage21LoadOptions{KeepFP8: true}},
			{"kept, bf16, in turn", QwenImage21LoadOptions{KeepFP8: true, Storage16: true, Mixed16: true, Sequential: true}},
			{"widened", QwenImage21LoadOptions{}},
		} {
			t.Run(fmt.Sprintf("%v/%s", dev, c.name), func(t *testing.T) {
				for ref, dir := range map[string]string{"fp8": tr, "comfy": comfy} {
					p := r.load(t, dev, c.o, dir)
					if c.o.KeepFP8 && p.Transformer != nil {
						for _, l := range []string{"Gate", "Proj", "Q"} {
							b := p.Transformer.Blocks[1]
							w := map[string]*tensor.Tensor{"Gate": b.Gate.W, "Proj": b.Proj.W, "Q": b.Attn.Q.W}[l]
							if w.DType() != dtype.F8E4M3 {
								t.Errorf("%s: %s is %v, want F8E4M3 kept", ref, l, w.DType())
							}
						}
					}
					x, res := r.run(t, p, QwenImage21Options{Steps: 4, NoShiftTerminal: true})
					r.check(t, ref, x, res, c.o.Mixed16)
				}
			})
		}
		t.Run(fmt.Sprintf("%v/fp8 encoder", dev), func(t *testing.T) {
			var first []float32
			exact := r.load(t, dev, QwenImage21LoadOptions{Storage16: true}, "")
			_, want := r.run(t, exact, QwenImage21Options{Steps: 1})
			w, err := want.PromptEmbeds.To(device.CPU())
			if err != nil {
				t.Fatal(err)
			}
			for _, stream := range []bool{false, true} {
				p := r.load(t, dev, QwenImage21LoadOptions{KeepFP8: true, Storage16: true, StreamEncoder: stream,
					Components: map[string]string{"text_encoder": te}}, tr)
				_, res := r.run(t, p, QwenImage21Options{Steps: 4})
				if d := imageMaxDiff(t, res.PromptEmbeds, tensor.MustSlice[float32](w)); d == 0 || d > 0.5 {
					t.Errorf("text states move by %.3g under an FP8 encoder", d)
				}
				img := tensor.MustSlice[float32](res.Image)
				if first == nil {
					first = img
				} else if !slices.Equal(img, first) {
					t.Error("the streamed FP8 encoder gives another image")
				}
			}
		})
	}
}

// The few-step schedules against diffusers: 4 steps without the terminal
// stretch (shift_terminal None) and a pipeline with sample_sigmas, as
// Qwen-Image-2.1-Turbo is, whose list goes through the same shift and
// stretch.
func TestQwenImage21FewStepsMatchDiffusers(t *testing.T) {
	testfix.Need(t)
	r := loadQwen21Ref(t)
	turbo := testtmp.Dir(t)
	if err := os.CopyFS(turbo, os.DirFS(qwen21Pipe)); err != nil {
		t.Fatal(err)
	}
	f := filepath.Join(turbo, "model_index.json")
	raw, err := os.ReadFile(f)
	if err != nil {
		t.Fatal(err)
	}
	var idx map[string]any
	if err := json.Unmarshal(raw, &idx); err != nil {
		t.Fatal(err)
	}
	idx["sample_sigmas"] = r.Sigmas
	if raw, err = json.Marshal(idx); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(f, raw, 0o644); err != nil {
		t.Fatal(err)
	}
	if d, err := DefaultsOf(turbo, ""); err != nil || d.Steps != len(r.Sigmas) {
		t.Errorf("defaults %+v, %v", d, err)
	}
	if d, err := DefaultsOf(qwen21Pipe, ""); err != nil || d.Steps != 40 {
		t.Errorf("defaults %+v, %v", d, err)
	}
	for _, dev := range fp8PipeDevices() {
		for _, o := range []QwenImage21LoadOptions{{}, {Storage16: true, Mixed16: true}} {
			t.Run(fmt.Sprintf("%v/bf16=%v", dev, o.Mixed16), func(t *testing.T) {
				p := r.load(t, dev, o, "")
				x, res := r.run(t, p, QwenImage21Options{Steps: 4, NoShiftTerminal: true})
				r.check(t, "turbo", x, res, o.Mixed16)
				o.TokenizerJSON, o.Components = r.tok, map[string]string{"transformer": filepath.Join(qwen21Dir, "transformer")}
				p, err := LoadQwenImage21(turbo, dev, o)
				if err != nil {
					t.Fatal(err)
				}
				for _, steps := range []int{0, len(r.Sigmas)} {
					x, res = r.run(t, p, QwenImage21Options{Steps: steps})
					r.check(t, "fixed", x, res, o.Mixed16)
				}
				if _, err := p.Generate(QwenImage21Options{Prompt: "x", Steps: 4, Width: 64, Height: 64}); err == nil {
					t.Error("4 steps were accepted with an 8-step schedule")
				}
			})
		}
	}
}

// Files the loader must refuse.
func TestQwenImage21ComfyErrors(t *testing.T) {
	testfix.Need(t)
	read := func() map[string]*tensor.Tensor {
		ts, _, err := safetensors.LoadFiles([]string{filepath.Join(qwen21Dir, "comfy-fp8.safetensors")}, device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		return ts
	}
	const q = "transformer_blocks.0.attn.to_q"
	for _, c := range []struct {
		name string
		edit func(map[string]*tensor.Tensor)
		want string
	}{
		{"a missing weight", func(m map[string]*tensor.Tensor) { delete(m, q+".weight") }, "missing tensor \"" + q + ".weight\""},
		{"both gate layouts", func(m map[string]*tensor.Tensor) {
			m["transformer_blocks.0.img_mlp.proj.weight"] = m["transformer_blocks.0.img_mlp.gate_up.weight"]
		}, "two tensors for"},
		{"another quantization", func(m map[string]*tensor.Tensor) {
			b := []byte(`{"format": "int8_tensorwise"}`)
			m[q+".comfy_quant"], _ = tensor.New(b, []int{len(b)}, device.CPU())
		}, "int8_tensorwise"},
	} {
		dir := comfyFolder(t)
		ts := read()
		c.edit(ts)
		if err := os.Remove(filepath.Join(dir, "diffusion_pytorch_model.safetensors")); err != nil {
			t.Fatal(err)
		}
		f, err := os.Create(filepath.Join(dir, "model.safetensors"))
		if err != nil {
			t.Fatal(err)
		}
		if err := safetensors.Write(f, ts, nil); err != nil {
			t.Fatal(err)
		}
		if err := f.Close(); err != nil {
			t.Fatal(err)
		}
		if _, err := models.LoadQwenImage21Transformer(dir, device.CPU()); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: %v, want %q", c.name, err, c.want)
		}
	}
	// A single file is read with the released configuration, which the tiny
	// one does not have.
	if _, err := models.LoadQwenImage21Transformer(filepath.Join(qwen21Dir, "comfy-fp8.safetensors"), device.CPU()); err == nil || !strings.Contains(err.Error(), "time_text_embed") {
		t.Errorf("a tiny single file: %v", err)
	}
}
