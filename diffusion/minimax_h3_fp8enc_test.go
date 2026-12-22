package diffusion

import (
	"encoding/json"
	"fmt"
	"github.com/sushvibez/light/internal/testfix"
	"image"
	"net/http"
	"net/http/httptest"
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
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// h3FP8Encoder converts the tiny pipeline's text encoder to FP8 and writes
// the same rounded weights at F32 as well, the layers not converted at
// their stored values.
func h3FP8Encoder(t *testing.T) (fp8, wide string) {
	t.Helper()
	var src = testfix.Path("testdata/minimax-h3-tiny-pipe")
	fp8, wide = filepath.Join(testtmp.Dir(t), "fp8"), filepath.Join(testtmp.Dir(t), "wide")
	if _, err := convert.FP8(convert.Options{Source: src, Component: convert.TextEncoder, Out: fp8}); err != nil {
		t.Fatal(err)
	}
	files, _ := filepath.Glob(filepath.Join(fp8, "*.safetensors"))
	q, _, err := safetensors.LoadFiles(files, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	w, _, err := safetensors.LoadFiles([]string{filepath.Join(src, "text_encoder", "model.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	n8 := 0
	for k, v := range q {
		if v.DType() != dtype.F8E4M3 {
			continue
		}
		n8++
		f, err := ops.Cast(v, dtype.F32)
		if err != nil {
			t.Fatal(err)
		}
		s := tensor.MustSlice[float32](q[strings.TrimSuffix(k, ".weight")+".weight_scale"])[0]
		if w[k], err = ops.Affine(f, float64(s), 0); err != nil {
			t.Fatal(err)
		}
	}
	if n8 != 14 { // q, k, v, o, up, gate, down of two layers
		t.Fatalf("%d FP8 weights, want 14", n8)
	}
	if err := os.MkdirAll(wide, 0o755); err != nil {
		t.Fatal(err)
	}
	f, err := os.Create(filepath.Join(wide, "model.safetensors"))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if err := safetensors.Write(f, w, nil); err != nil {
		t.Fatal(err)
	}
	cfg, err := os.ReadFile(filepath.Join(src, "text_encoder", "config.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(wide, "config.json"), cfg, 0o644); err != nil {
		t.Fatal(err)
	}
	return fp8, wide
}

// The text encoder as `light convert` leaves it (FP8 linears, only the
// layers the pipeline reads) against the same rounded weights at F32: text
// states and final latents of t2va, fl2va (a keyframe through the vision
// tower) and ref2va, resident, streamed and loaded in turn. The encoder's
// linears are at 8 bits on the device.
func TestMiniMaxH3FP8TextEncoder(t *testing.T) {
	testfix.Need(t)
	tj, err := hub.Download("MiniMaxAI/MiniMax-H3", "main", "tokenizer/tokenizer.json")
	if err != nil {
		t.Skipf("MiniMax-H3 tokenizer: %v", err)
	}
	fp8, wide := h3FP8Encoder(t)
	f, err := os.Open("testdata/minimax-h3-keyframe.png")
	if err != nil {
		t.Fatal(err)
	}
	kf, _, err := image.Decode(f)
	f.Close()
	if err != nil {
		t.Fatal(err)
	}
	run := func(dev device.Device, o MiniMaxH3LoadOptions, tasks ...string) map[string]*MiniMaxH3Result {
		t.Helper()
		o.TokenizerJSON = tj
		out := map[string]*MiniMaxH3Result{}
		for _, task := range tasks {
			o, g := o, MiniMaxH3Options{Prompt: "a red fox runs through the snow", Width: 64, Height: 32, Frames: 22, Steps: 3, Seed: 5}
			switch task {
			case "fl2va":
				g.Image = kf
			case "ref2va":
				g.References, g.RefShortEdge = []MiniMaxH3Reference{{Image: kf}}, 32
				o.Ref, o.Transformer = true, testfix.Path("testdata/minimax-h3-tiny-pipe/transformer")
			}
			p, err := LoadMiniMaxH3(testfix.Path("testdata/minimax-h3-tiny-pipe"), dev, o)
			if err != nil {
				t.Fatal(err)
			}
			if !o.Sequential && !o.StreamEncoder && o.TextEncoder == fp8 {
				if l := p.TextEncoder.Blocks[0].UpProj; len(p.TextEncoder.Blocks) != 2 || l.W.DType() != dtype.F8E4M3 || !l.F8WeightOnly {
					t.Errorf("%d layers, weights %v", len(p.TextEncoder.Blocks), l.W.DType())
				}
			}
			if out[task], err = p.Generate(g); err != nil {
				t.Fatalf("%s: %v", task, err)
			}
		}
		return out
	}
	all := []string{"t2va", "fl2va", "ref2va"}
	cpu := run(device.CPU(), MiniMaxH3LoadOptions{TextEncoder: wide}, all...)
	bf16 := run(device.CPU(), MiniMaxH3LoadOptions{}, "t2va")
	if d := minimaxDiff(t, "FP8 rounding itself, states", cpu["t2va"].Embeds, bf16["t2va"].Embeds); d < 1e-4 {
		t.Errorf("the rounding changes the states by %.3g only: the test sees nothing", d)
	}
	for _, dev := range fp8PipeDevices() {
		tolE, tolX := 2e-5, 2e-5
		if device.IsCUDA(dev) {
			tolE, tolX = 2e-3, 2e-3 // transformers' encoder at BF16 is off by 4e-3 here
		}
		for i, o := range []MiniMaxH3LoadOptions{
			{StreamEncoder: true, Sequential: true},
			{},
			{Sequential: true, Storage16: true},
		} {
			tasks := all
			if dev.Kind() == device.KindWebGPU { // the tiny audio decoder takes most of a minute there
				if i > 0 {
					continue
				}
				tasks = all[1:2]
			}
			o.TextEncoder = fp8
			name := fmt.Sprintf("%v stream=%v sequential=%v bf16=%v", dev, o.StreamEncoder, o.Sequential, o.Storage16)
			got := run(dev, o, tasks...)
			for task, g := range got {
				w := cpu[task]
				if !slices.Equal(g.IDs, w.IDs) {
					t.Fatalf("%s %s: token ids differ", name, task)
				}
				te, tx := tolE, tolX
				if o.Storage16 { // BF16 embedding and DiT: the files' own, but for the DiT's F32 ones
					te, tx = max(te, 1e-4), 2e-2
				}
				if d := minimaxDiff(t, name+" "+task+" states", g.Embeds, w.Embeds); d > te {
					t.Errorf("%s %s: states differ by %.3g", name, task, d)
				}
				if d := minimaxDiff(t, name+" "+task+" latents", g.Latents, w.Latents); d > tx {
					t.Errorf("%s %s: latents differ by %.3g", name, task, d)
				}
			}
		}
	}
	// Asking for more layers than the folder holds is an error.
	p, err := LoadMiniMaxH3(testfix.Path("testdata/minimax-h3-tiny-pipe"), device.CPU(), MiniMaxH3LoadOptions{TokenizerJSON: tj, TextEncoder: fp8, Sequential: true})
	if err != nil {
		t.Fatal(err)
	}
	p.TextLayer = 3
	if err := p.loadEnc(); err == nil || !strings.Contains(err.Error(), "first 2 of 3") {
		t.Errorf("a third layer: %v", err)
	}
}

// With -text-encoder and -transformer folders the Hub is asked for neither
// component's weights, nor for the other transformer's.
func TestMiniMaxH3SkipsReplacedDownloads(t *testing.T) {
	testfix.Need(t)
	const sha = "0123456789abcdef0123456789abcdef01234567"
	files := []string{"model_index.json", "tokenizer/tokenizer.json", "text_encoder/config.json", "text_encoder/model-00001-of-00014.safetensors",
		"transformer/config.json", "transformer/diffusion_pytorch_model-00001-of-00014.safetensors",
		"transformer_ref/diffusion_pytorch_model-00001-of-00014.safetensors", "vae/config.json"}
	var fetched []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasPrefix(r.URL.Path, "/api/models/org/h3") {
			var sib []map[string]any
			for _, n := range files {
				sib = append(sib, map[string]any{"rfilename": n, "size": 2})
			}
			json.NewEncoder(w).Encode(map[string]any{"sha": sha, "siblings": sib})
			return
		}
		name := strings.TrimPrefix(r.URL.Path, "/org/h3/resolve/"+sha+"/")
		if !slices.Contains(files, name) {
			http.NotFound(w, r)
			return
		}
		fetched = append(fetched, name)
		if name == "model_index.json" {
			w.Write([]byte(`{"_class_name":"MiniMaxH3ModularPipeline","transformer":[],"transformer_ref":[],"text_encoder":[],"tokenizer":[],"vae":[]}`))
			return
		}
		w.Write([]byte("{}"))
	}))
	defer srv.Close()
	t.Setenv("HF_HOME", testtmp.Dir(t))
	t.Setenv("HF_ENDPOINT", srv.URL)
	t.Setenv("HF_HUB_OFFLINE", "")
	var pipe = testfix.Path("testdata/minimax-h3-tiny-pipe/")
	_, err := LoadMiniMaxH3("org/h3", device.CPU(), MiniMaxH3LoadOptions{Sequential: true, TextEncoder: pipe + "text_encoder", Transformer: pipe + "transformer"})
	if err == nil {
		t.Fatal("the fake repo's empty tokenizer loaded")
	}
	if !slices.Contains(fetched, "vae/config.json") {
		t.Errorf("stopped before the downloads: %v", err)
	}
	for _, f := range fetched {
		if strings.HasSuffix(f, ".safetensors") {
			t.Errorf("fetched %s", f)
		}
	}
	// A folder that is no Qwen3-VL fails before anything is fetched.
	fetched = nil
	if _, err := LoadMiniMaxH3("org/h3", device.CPU(), MiniMaxH3LoadOptions{TextEncoder: pipe + "transformer"}); err == nil || len(fetched) > 0 {
		t.Errorf("a transformer as the text encoder: %v, fetched %v", err, fetched)
	}
}
