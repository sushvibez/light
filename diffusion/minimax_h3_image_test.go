package diffusion

import (
	"encoding/json"
	"fmt"
	"github.com/sushvibez/light/internal/testfix"
	"math"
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
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

var h3ImageTD = testfix.Path("testdata/minimax-h3-image-tiny/")

type h3ImageRef struct {
	t         *testing.T
	m         map[string]*tensor.Tensor
	Prompt    string                `json:"prompt"`
	Edit      string                `json:"edit"`
	BF16Drift map[string][2]float64 `json:"bf16_drift"`
}

// loadH3ImageRef reads scripts/verify/ref_minimax_h3_image.py's output.
func loadH3ImageRef(t *testing.T) *h3ImageRef {
	t.Helper()
	r := &h3ImageRef{t: t}
	b, err := os.ReadFile(h3ImageTD + "ref.json")
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(b, r); err != nil {
		t.Fatal(err)
	}
	if r.m, _, err = safetensors.LoadFiles([]string{h3ImageTD + "ref.safetensors"}, device.CPU()); err != nil {
		t.Fatal(err)
	}
	return r
}

func (r *h3ImageRef) at(name string, dev device.Device) *tensor.Tensor {
	r.t.Helper()
	x, err := r.m[name].To(dev)
	if err != nil {
		r.t.Fatal(err)
	}
	return x
}

func intsOf(x *tensor.Tensor) []int {
	var out []int
	for _, v := range tensor.MustSlice[int64](x) {
		out = append(out, int(v))
	}
	return out
}

// h3ImageTol is the tolerance for F32 runs, and on CUDA, whose fused and
// 16-bit paths round differently, the reference's own drift at BF16.
func h3ImageTol(dev device.Device, cpu, cuda float64) float64 {
	if device.IsCUDA(dev) {
		return cuda
	}
	return cpu
}

// One transformer call over [text | two references | image] with each of the
// six output heads, the positions against the reference's layout, with the
// AdaLN rows on the host and the blocks streamed as well.
func TestMiniMaxH3ImageTransformer(t *testing.T) {
	testfix.Need(t)
	ref := loadH3ImageRef(t)
	tags := intsOf(ref.m["dit.tags"])
	l, nref, _, err := MiniMaxH3PackRef2VA(tags, []h3RefBlock{{Kind: "image", F: 1, H: 4, W: 2}, {Kind: "image", F: 1, H: 2, W: 6}}, 1, 4, 6, 0, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	for i, w := range tensor.MustSlice[float64](ref.m["dit.pos"]) {
		if g := l.Pos[i/3][i%3]; math.Abs(g-w) > 1e-12 {
			t.Fatalf("position %d, axis %d: %g, want %g", i/3, i%3, g, w)
		}
	}
	minimaxRowTimesteps(l, nref, 0, 0.25, 0, minimaxH3NoiseAug)
	if !slices.Equal(l.Timesteps, tensor.MustSlice[float32](ref.m["dit.timesteps"])) {
		t.Fatalf("timesteps %v", l.Timesteps)
	}
	for _, dev := range fp8PipeDevices() {
		for _, o := range []models.MiniMaxH3TransformerLoadOptions{{}, {HostAdaLN: true}, {HostAdaLN: true, Stream: true, Resident: 1}} {
			m, err := models.LoadMiniMaxH3TransformerOpts(h3ImageTD+"pipe/transformer_diffusers", dev, o)
			if err != nil {
				t.Fatal(err)
			}
			if o.HostAdaLN {
				if err := m.PrecomputeAdaLN([][]float32{l.Timesteps}); err != nil {
					t.Fatal(err)
				}
			}
			for i := range 6 {
				v, err := m.ForwardImage(ref.at("dit.x", dev), ref.at("dit.text", dev), l, i)
				if err != nil {
					t.Fatal(err)
				}
				if d := minimaxDiff(t, fmt.Sprintf("%v %+v head %d", dev, o, i), v, ref.m[fmt.Sprintf("dit.out%d", i)]); d > 1e-5 {
					t.Errorf("%v head %d differs by %.3g", dev, i, d)
				}
			}
			if _, err := m.ForwardImage(ref.at("dit.x", dev), ref.at("dit.text", dev), l, 6); err == nil {
				t.Error("a seventh step was accepted")
			}
			if _, _, err := m.Forward(ref.at("dit.x", dev), nil, ref.at("dit.text", dev), l); err == nil {
				t.Error("the video forward took the image transformer")
			}
		}
	}
}

// The VAE decoder on one tile and on 2 x 3 blended ones.
func TestMiniMaxH3ImageVAEDecode(t *testing.T) {
	testfix.Need(t)
	ref := loadH3ImageRef(t)
	for _, dev := range fp8PipeDevices() {
		v, err := models.LoadMiniMaxH3VAE(h3ImageTD+"pipe/vae_diffusers", dev)
		if err != nil {
			t.Fatal(err)
		}
		img, err := v.DecodeImage(ref.at("vae.z", dev))
		if err != nil {
			t.Fatal(err)
		}
		if d := minimaxDiff(t, fmt.Sprint(dev, " decode"), img, ref.m["vae.image"]); d > 1e-4 {
			t.Errorf("%v: decode differs by %.3g", dev, d)
		}
		if img, err = v.DecodeImage(ref.at("vae.ztile", dev)); err != nil {
			t.Fatal(err)
		}
		if img.Dim(2) != 288 || img.Dim(3) != 528 {
			t.Fatalf("tiled decode: %v", img.Shape())
		}
		px, want := tensor.MustSlice[float32](img), tensor.MustSlice[float32](ref.m["vae.imagetile"])
		k, worst := 0, 0.0
		for c := range 3 { // the reference keeps [::5, ::7]
			for y := 0; y < 288; y += 5 {
				for x := 0; x < 528; x += 7 {
					worst = max(worst, math.Abs(float64(px[(c*288+y)*528+x]-want[k])))
					k++
				}
			}
		}
		t.Logf("%v tiled decode: max diff %.3g", dev, worst)
		if k != len(want) || worst > 1e-4 {
			t.Errorf("%v: tiled decode differs by %.3g (%d of %d values)", dev, worst, k, len(want))
		}
	}
}

// checkH3Image compares an 8-bit image: at most one level off, in few pixels.
func checkH3Image(t *testing.T, name string, got, want *tensor.Tensor, share float64) {
	t.Helper()
	g, w := minimaxF32(t, got), minimaxF32(t, want)
	if len(g) != len(w) {
		t.Fatalf("%s: image %v, want %v", name, got.Shape(), want.Shape())
	}
	off, worst := 0, 0.0
	for i := range w {
		d := math.Abs(float64(g[i]-w[i])) * 255
		worst = max(worst, d)
		if d > 0.5 {
			off++
		}
	}
	t.Logf("%s: image %.0f levels at most, %d of %d values off", name, worst, off, len(w))
	if worst > 1.01 || float64(off) > share*float64(len(w)) {
		t.Errorf("%s: image %.1f levels off, %d of %d values", name, worst, off, len(w))
	}
}

// Text to image, and an image made on a larger canvas, from the reference's
// noise: every model kept, each in turn, and with the encoder and the blocks
// streamed. The second image of a pipeline reuses the prompt's states and
// the AdaLN rows.
func TestMiniMaxH3ImagePipeline(t *testing.T) {
	testfix.Need(t)
	ref := loadH3ImageRef(t)
	for _, dev := range fp8PipeDevices() {
		for _, o := range []MiniMaxH3ImageLoadOptions{
			{},
			{Sequential: true, StreamEncoder: true, Stream: true, Resident: 1},
			{Sequential: true, Storage16: true, FitDevice: true},
		} {
			name := fmt.Sprintf("%v stream=%v bf16=%v", dev, o.Stream, o.Storage16)
			p, err := LoadMiniMaxH3Image(h3ImageTD+"pipe", dev, o)
			if err != nil {
				t.Fatal(err)
			}
			tolE, tolX, share := h3ImageTol(dev, 1e-5, 1e-3), h3ImageTol(dev, 2e-5, 1e-4), 0.001
			if o.Storage16 { // the reference at BF16 is this far from itself at F32
				tolX, share = h3ImageTol(dev, 2e-5, 2*ref.BF16Drift["t2i"][0]), h3ImageTol(dev, 0.001, 0.25)
			}
			for _, c := range []struct {
				run           string
				w, h, minArea int
			}{{"t2i", 96, 64, 1024}, {"canvas", 60, 40, 7000}} {
				steps := 0
				r, err := p.Generate(MiniMaxH3ImageOptions{Prompt: ref.Prompt, Width: c.w, Height: c.h, MinArea: c.minArea, Latents: ref.m["latents"],
					OnStep: func(int, *tensor.Tensor, *tensor.Tensor) { steps++ }})
				if err != nil {
					t.Fatalf("%s %s: %v", name, c.run, err)
				}
				if steps != 6 {
					t.Errorf("%s: %d steps", name, steps)
				}
				if d := minimaxDiff(t, name+" "+c.run+" states", r.Embeds, ref.m[c.run+".embeds"]); d > tolE {
					t.Errorf("%s %s: states differ by %.3g", name, c.run, d)
				}
				if d := minimaxDiff(t, name+" "+c.run+" latents", r.Latents, ref.m[c.run+".x"]); d > tolX {
					t.Errorf("%s %s: latents differ by %.3g", name, c.run, d)
				}
				checkH3Image(t, name+" "+c.run, r.Image, ref.m[c.run+".image"], share)
			}
			if p.Encodes() != 1 {
				t.Errorf("%s: the prompt was encoded %d times", name, p.Encodes())
			}
			if o.Sequential && (p.TextEncoder != nil || p.Transformer != nil || p.VAE != nil) {
				t.Errorf("%s: a model is still loaded", name)
			}
		}
	}
}

// h3ImageFP8 is the tiny DiT as light convert casts it.
func h3ImageFP8(t *testing.T) string {
	t.Helper()
	tr := filepath.Join(testtmp.Dir(t), "fp8")
	if _, err := convert.FP8(convert.Options{Source: h3ImageTD + "pipe", Out: tr}); err != nil {
		t.Fatal(err)
	}
	return tr
}

// The DiT cast to FP8 by light convert's code, kept at 8 bits, resident and
// streamed, against diffusers with the same rounded weights.
func TestMiniMaxH3ImageFP8(t *testing.T) {
	testfix.Need(t)
	ref := loadH3ImageRef(t)
	tr := h3ImageFP8(t)
	for _, dev := range fp8PipeDevices() {
		for _, stream := range []bool{false, true} {
			p, err := LoadMiniMaxH3Image(h3ImageTD+"pipe", dev, MiniMaxH3ImageLoadOptions{Sequential: true, Storage16: true, KeepFP8: true,
				Stream: stream, Components: map[string]string{"transformer": tr}})
			if err != nil {
				t.Fatal(err)
			}
			r, err := p.Generate(MiniMaxH3ImageOptions{Prompt: ref.Prompt, Width: 96, Height: 64, MinArea: 1024, Latents: ref.m["latents"]})
			if err != nil {
				t.Fatal(err)
			}
			name := fmt.Sprintf("%v FP8 stream=%v", dev, stream)
			// On CUDA the compute is BF16, which moves the reference's latents
			// by 4e-3; the rounding to FP8 itself by 1e-2.
			if d := minimaxDiff(t, name+" latents", r.Latents, ref.m["t2i.fp8.x"]); d > h3ImageTol(dev, 2e-5, 2*ref.BF16Drift["t2i"][0]) {
				t.Errorf("%s: latents differ by %.3g", name, d)
			}
			checkH3Image(t, name, r.Image, ref.m["t2i.fp8.image"], h3ImageTol(dev, 0.001, 0.25))
		}
	}
	if d := minimaxDiff(t, "FP8 rounding itself", ref.m["t2i.fp8.x"], ref.m["t2i.x"]); d < 1e-3 {
		t.Errorf("the rounding moves the latents by %.3g only: the test sees nothing", d)
	}
	// The blocks' linears are FP8 on the device.
	err := nn.WithWeightStorage16(dtype.BF16, func() error {
		m, err := models.LoadMiniMaxH3TransformerOpts(tr, device.CPU(), models.MiniMaxH3TransformerLoadOptions{KeepFP8: true})
		if err == nil && m.Blocks[0].Attn.Q.W.DType() != dtype.F8E4M3 {
			t.Errorf("attention weights are %v", m.Blocks[0].Attn.Q.W.DType())
		}
		return err
	})
	if err != nil {
		t.Fatal(err)
	}
}

// Canvas sizes, block placement, and what is refused.
func TestMiniMaxH3ImageLimits(t *testing.T) {
	testfix.Need(t)
	for _, c := range [][4]int{{2048, 2048, 2048, 2048}, {1024, 1024, 2048, 2048}, {1920, 1080, 2720, 1536}, {4096, 4096, 4096, 4096}, {512, 2048, 1024, 4096}} {
		w, h, err := MiniMaxH3ImageCanvas(c[0], c[1], 2048*2048)
		if err != nil || w != c[2] || h != c[3] {
			t.Errorf("%dx%d is made at %dx%d, want %dx%d (%v)", c[0], c[1], w, h, c[2], c[3], err)
		}
	}
	// The release's FP8 blocks on 15.3 GB free: what 2048 and 4096 pixels leave.
	cfg, err := models.ReadMiniMaxH3Config(h3ImageTD + "pipe/transformer_diffusers")
	if err != nil {
		t.Fatal(err)
	}
	cfg.NumHeads, cfg.HeadDim, cfg.Hidden, cfg.FFNDim = 56, 128, 5376, 14336
	const block, rest, total = 385_400_000, 1_850_000_000, 16 << 30
	last := 50
	for _, side := range []int{2048, 4096} {
		S := side/32*(side/32) + 200
		work := h3Work(cfg, S, total)
		pl := fitMiniMaxH3(15_300_000_000, rest, work, block, 50, 2)
		t.Logf("%d: %d rows, %.2f GB beside the weights, %d blocks resident", side, S, float64(work)/1e9, pl.resident)
		if !pl.stream || pl.resident <= 0 || pl.resident >= last || rest+work+int64(pl.resident+3)*block > 15_300_000_000 {
			t.Errorf("%d: %+v", side, pl)
		}
		last = pl.resident
	}
	if pl := fitMiniMaxH3(40<<30, rest, 2<<30, block, 50, 2); pl.stream || pl.resident != 50 {
		t.Errorf("40 GB: %+v", pl)
	}
	if pl := fitMiniMaxH3(1<<30, rest, 2<<30, block, 50, 2); !pl.stream || pl.resident != 0 {
		t.Errorf("1 GB: %+v", pl)
	}

	p, err := LoadMiniMaxH3Image(h3ImageTD+"pipe", device.CPU(), MiniMaxH3ImageLoadOptions{})
	if err != nil {
		t.Fatal(err)
	}
	for _, o := range []MiniMaxH3ImageOptions{{}, {Prompt: "a", Steps: 8}, {Prompt: "a", Width: 64}, {Prompt: "a", MinArea: 5}} {
		if _, err := p.Generate(o); err == nil {
			t.Errorf("%+v was accepted", o)
		}
	}
}

// What a (fake) Hub is asked for: the diffusers copies of the DiT and the
// VAE only, and the text encoder from MiniMax-H3's repo, or from this one
// when the cache has it; with converted folders neither model's weights.
func TestMiniMaxH3ImageDownloads(t *testing.T) {
	testfix.Need(t)
	const sha = "0123456789abcdef0123456789abcdef01234567"
	image := map[string]string{}
	for _, n := range []string{"model_index.json", "modular_model_index.json", "tokenizer/tokenizer.json", "transformer_diffusers/config.json",
		"vae_diffusers/config.json", "text_encoder/config.json"} {
		b, err := os.ReadFile(filepath.Join(h3ImageTD, "pipe", filepath.FromSlash(n)))
		if err != nil {
			t.Fatal(err)
		}
		image[n] = string(b)
	}
	for _, n := range []string{"text_encoder/model-00001-of-00014.safetensors", "transformer/model-00001-of-00014.safetensors", "pdd_fused_heads.safetensors",
		"vae/model.safetensors", "vae_diffusers/diffusion_pytorch_model.safetensors", "transformer_diffusers/diffusion_pytorch_model.safetensors"} {
		image[n] = "weights"
	}
	video := map[string]string{"model_index.json": `{"_class_name":"MiniMaxH3ModularPipeline"}`, "text_encoder/config.json": image["text_encoder/config.json"],
		"text_encoder/model-00001-of-00014.safetensors": "weights", "transformer/model.safetensors": "weights"}
	repos := map[string]map[string]string{"MiniMaxAI/MiniMax-H3-Image": image, "MiniMaxAI/MiniMax-H3": video}
	var fetched []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		for repo, files := range repos {
			if rest, ok := strings.CutPrefix(r.URL.Path, "/api/models/"+repo); ok && (rest == "" || rest[0] == '/') {
				var sib []map[string]any
				for n, b := range files {
					sib = append(sib, map[string]any{"rfilename": n, "size": len(b)})
				}
				json.NewEncoder(w).Encode(map[string]any{"sha": sha, "siblings": sib})
				return
			}
			for _, rev := range []string{sha, "main"} {
				if b, ok := files[strings.TrimPrefix(r.URL.Path, "/"+repo+"/resolve/"+rev+"/")]; ok {
					if strings.HasSuffix(r.URL.Path, ".safetensors") {
						fetched = append(fetched, strings.Replace(strings.TrimPrefix(r.URL.Path, "/MiniMaxAI/"), "/resolve/"+rev, "", 1))
					}
					w.Write([]byte(b))
					return
				}
			}
		}
		http.NotFound(w, r)
	}))
	defer srv.Close()
	t.Setenv("HF_ENDPOINT", srv.URL)
	t.Setenv("HF_HUB_OFFLINE", "")
	const tr, vae = "MiniMax-H3-Image/transformer_diffusers/diffusion_pytorch_model.safetensors", "MiniMax-H3-Image/vae_diffusers/diffusion_pytorch_model.safetensors"
	const te = "/text_encoder/model-00001-of-00014.safetensors"
	for _, c := range []struct {
		name   string
		comp   map[string]string
		cached bool // this repo's own text encoder
		want   []string
	}{
		{"nothing cached", nil, false, []string{"MiniMax-H3" + te, tr, vae}},
		{"own encoder cached", nil, true, []string{tr, vae}},
		{"converted folders", map[string]string{"text_encoder": h3ImageTD + "pipe/text_encoder", "transformer": h3ImageTD + "pipe/transformer_diffusers"}, false, []string{vae}},
	} {
		t.Setenv("HF_HOME", testtmp.Dir(t))
		if c.cached {
			if _, err := hub.Download("MiniMaxAI/MiniMax-H3-Image", "main", strings.TrimPrefix(te, "/")); err != nil {
				t.Fatal(err)
			}
		}
		fetched = nil
		if _, err := LoadMiniMaxH3Image("MiniMaxAI/MiniMax-H3-Image", device.CPU(), MiniMaxH3ImageLoadOptions{Components: c.comp}); err != nil {
			t.Fatalf("%s: %v", c.name, err)
		}
		slices.Sort(fetched)
		slices.Sort(c.want)
		if !slices.Equal(fetched, c.want) {
			t.Errorf("%s: fetched %v, want %v", c.name, fetched, c.want)
		}
	}
}
