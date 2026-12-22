package diffusion

import (
	"encoding/json"
	"fmt"
	"github.com/sushvibez/light/internal/testfix"
	"io/fs"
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
	"github.com/sushvibez/light/internal/testtmp"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

var mingDir = testfix.Path("testdata/ming-image-tiny")

// mingRef is scripts/verify/ref_ming_image.py's output.
type mingRef struct {
	Prompt  string             `json:"prompt"`
	Height  int                `json:"height"`
	Width   int                `json:"width"`
	Steps   int                `json:"steps"`
	FP8     int                `json:"fp8_transformer"`
	FP8Enc  int                `json:"fp8_encoder"`
	Drift   map[string]float64 `json:"bf16_drift"` // the reference's own at BF16
	tensors map[string]*tensor.Tensor
}

func loadMingRef(t *testing.T) *mingRef {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join(mingDir, "ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	r := &mingRef{}
	if err := json.Unmarshal(raw, r); err != nil {
		t.Fatal(err)
	}
	if r.tensors, _, err = safetensors.LoadFiles([]string{filepath.Join(mingDir, "ref.safetensors")}, device.CPU()); err != nil {
		t.Fatal(err)
	}
	return r
}

// check compares got with a reference tensor, within twice the reference's
// BF16 drift where the run computes at BF16 (CUDA with 16-bit storage).
func (r *mingRef) check(t *testing.T, got *tensor.Tensor, name string, tol float64, bf16 bool, drift string) {
	t.Helper()
	if r.tensors[name] == nil {
		t.Fatalf("no reference %q", name)
	}
	if bf16 {
		tol = 2 * r.Drift[drift]
	}
	d := imageMaxDiff(t, got, tensor.MustSlice[float32](r.tensors[name]))
	t.Logf("%s: max diff %.3g (tolerance %.3g)", name, d, tol)
	if !(d <= tol) {
		t.Errorf("%s differs from the reference by %.3g (tolerance %.3g)", name, d, tol)
	}
}

func (r *mingRef) load(t *testing.T, repo string, dev device.Device, o MingImageLoadOptions) *MingImage {
	t.Helper()
	p, err := LoadMingImage(repo, dev, o)
	if err != nil {
		t.Fatal(err)
	}
	p.exactSize = true
	return p
}

func (r *mingRef) run(t *testing.T, p *MingImage, guidance float32) *MingImageResult {
	t.Helper()
	calls := 0
	res, err := p.Generate(MingImageOptions{Prompt: r.Prompt, Width: r.Width, Height: r.Height, Steps: r.Steps, Guidance: guidance,
		Latents: r.tensors["latents"], OnStep: func(i int, _, _ *tensor.Tensor) { calls++ }})
	if err != nil {
		t.Fatal(err)
	}
	if calls != r.Steps {
		t.Errorf("OnStep called %d times, want %d", calls, r.Steps)
	}
	return res
}

// The whole pipeline on a tiny checkpoint against the reference: tokens,
// schedule, conditions, final latents and RGBA image without and with
// guidance, in every way the models can be held.
func TestMingImagePipelineMatchesReference(t *testing.T) {
	testfix.Need(t)
	r := loadMingRef(t)
	repo := filepath.Join(mingDir, "repo")
	if !IsMingImage(repo) {
		t.Fatal("the fixture is not recognised")
	}
	for _, dev := range fp8PipeDevices() {
		for _, c := range []struct {
			name string
			o    MingImageLoadOptions
		}{
			{"f32", MingImageLoadOptions{}},
			{"in turn, resident encoder", MingImageLoadOptions{Sequential: true, ResidentEncoder: true}},
			{"bf16 storage", MingImageLoadOptions{Storage16: true, Sequential: true, FitDevice: true}},
			{"encoder on the CPU", MingImageLoadOptions{EncoderDevice: device.CPU()}},
		} {
			t.Run(fmt.Sprintf("%v/%s", dev, c.name), func(t *testing.T) {
				p := r.load(t, repo, dev, c.o)
				bf16 := c.o.Storage16 && device.IsCUDA(dev)
				ref := ""
				if c.o.Storage16 { // the connector and the projections are F32 in the checkpoint
					ref = "bf16."
				}
				res := r.run(t, p, 0)
				if want := tensor.MustSlice[int64](r.tensors["ids"]); !slices.Equal(res.IDs, want) {
					t.Fatalf("ids %v, want %v", res.IDs, want)
				}
				sg, _ := tensor.New(res.Sigmas, []int{len(res.Sigmas)}, device.CPU())
				r.check(t, sg, "sigmas", 2e-7, false, "")
				r.check(t, res.Cond, ref+"cond1", 2e-5, bf16, "cond1")
				r.check(t, res.Direct, ref+"cond2", 2e-5, bf16, "cond2")
				base, cfg := "base.x", "cfg.x"
				if c.o.Storage16 {
					base, cfg = "bf16.x", "bf16_cfg.x"
				}
				r.check(t, res.Latents, base, 1e-4, bf16, "base.x")
				if !c.o.Storage16 || bf16 {
					r.check(t, res.Decoded, "base.image", 2e-5, bf16, "base.image")
				}
				n := p.encodes
				res = r.run(t, p, 2.5)
				if p.encodes != n {
					t.Error("the same prompt was encoded again")
				}
				r.check(t, res.Latents, cfg, 2e-4, bf16, "cfg.x")
				if !c.o.Storage16 || bf16 {
					r.check(t, res.Decoded, "cfg.image", 2e-5, bf16, "cfg.image")
				}
				if c.o.Sequential && (p.Encoder != nil || p.Connector != nil || p.Transformer != nil || p.VAE != nil) {
					t.Error("a model was kept")
				}
			})
		}
	}
}

// `light convert`'s FP8 folders of the language model (experts included) and
// the transformer against the reference on the same scaled E4M3 values.
func TestMingImageFP8MatchesReference(t *testing.T) {
	testfix.Need(t)
	r := loadMingRef(t)
	repo, out := filepath.Join(mingDir, "repo"), testtmp.Dir(t)
	dirs := map[string]string{}
	for c, want := range map[string]int{convert.Transformer: r.FP8, convert.TextEncoder: r.FP8Enc} {
		dirs[c] = filepath.Join(out, c)
		res, err := convert.FP8(convert.Options{Source: repo, Component: c, Out: dirs[c]})
		if err != nil {
			t.Fatal(err)
		}
		files, _ := filepath.Glob(filepath.Join(dirs[c], "*.safetensors"))
		ts, _, err := safetensors.LoadFiles(files, device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		n := 0
		for k, v := range ts {
			if v.DType() == dtype.F8E4M3 {
				n++
			}
			if strings.Contains(k, "vision") || strings.Contains(k, "lm_head") || strings.Contains(k, "audio_gate") {
				t.Errorf("%s was kept", k)
			}
		}
		if n != want || !res.Scaled {
			t.Errorf("%s: %d FP8 weights (scaled %v), want %d with scales", c, n, res.Scaled, want)
		}
	}
	found := convert.Find([]string{out})
	for c, d := range dirs {
		if f, _, ok := convert.Match(repo, c, found); !ok || f.Path != d {
			t.Errorf("%s: matched %q (%v), want %q", c, f.Path, ok, d)
		}
	}
	for _, dev := range fp8PipeDevices() {
		for _, c := range []struct {
			ref  string
			comp string
			keep bool
		}{{"fp8", convert.Transformer, true}, {"fp8", convert.Transformer, false}, {"fp8_te", convert.TextEncoder, true}, {"fp8_te", convert.TextEncoder, false}} {
			t.Run(fmt.Sprintf("%v/%s/keep=%v", dev, c.ref, c.keep), func(t *testing.T) {
				p := r.load(t, repo, dev, MingImageLoadOptions{KeepFP8: c.keep, Sequential: true, Components: map[string]string{c.comp: dirs[c.comp]}})
				res := r.run(t, p, 0)
				if c.comp == convert.TextEncoder {
					r.check(t, res.Cond, "fp8_te.cond1", 2e-5, false, "")
					r.check(t, res.Direct, "fp8_te.cond2", 2e-5, false, "")
				}
				r.check(t, res.Latents, c.ref+".x", 1e-4, false, "")
			})
		}
		t.Run(fmt.Sprintf("%v/both, bf16", dev), func(t *testing.T) {
			p := r.load(t, repo, dev, MingImageLoadOptions{KeepFP8: true, Storage16: true, Sequential: true, FitDevice: true, Components: dirs})
			res := r.run(t, p, 0)
			// No reference has both casts: the conditions are the language
			// model's, with its connector and projections at BF16.
			r.check(t, res.Cond, "fp8_te.cond1", r.Drift["cond1"]*2, false, "")
			// BF16 rounding can change which expert a token gets when two
			// score alike (margins here go down to 1e-5), which moves that
			// token alone: by up to 0.99 in the reference at BF16 on these
			// FP8 values. The other tokens keep the BF16 tolerance.
			direct, err := res.Direct.To(device.CPU())
			if err != nil {
				t.Fatal(err)
			}
			got, want := tensor.MustSlice[float32](direct), tensor.MustSlice[float32](r.tensors["fp8_te.cond2"])
			dim := r.tensors["fp8_te.cond2"].Dim(r.tensors["fp8_te.cond2"].Rank() - 1)
			if len(got) != len(want) {
				t.Fatalf("cond2 has %d values, want %d", len(got), len(want))
			}
			moved := map[int]float64{}
			for i := range got {
				if d := math.Abs(float64(got[i] - want[i])); !(d <= 2*r.Drift["cond2"]) {
					moved[i/dim] = max(moved[i/dim], d)
				}
			}
			t.Logf("cond2: tokens of %d beyond %.3g: %v", len(want)/dim, 2*r.Drift["cond2"], moved)
			if len(moved) > 3 {
				t.Errorf("cond2: %d tokens differ from the reference", len(moved))
			}
		})
	}
}

// Every requested size maps to the reference's, and the result is resized as
// Pillow resizes RGBA.
func TestMingImageSizes(t *testing.T) {
	testfix.Need(t)
	r := loadMingRef(t)
	var rows []int
	switch b := r.tensors["buckets"]; b.DType() {
	case dtype.I32:
		for _, v := range tensor.MustSlice[int32](b) {
			rows = append(rows, int(v))
		}
	default:
		for _, v := range tensor.MustSlice[int64](b) {
			rows = append(rows, int(v))
		}
	}
	for i := 0; i+6 <= len(rows); i += 6 {
		w, h, err := MingImageSize(rows[i], rows[i+1])
		if err != nil || w != rows[i+2] || h != rows[i+3] {
			t.Errorf("%dx%d: %dx%d (%v), want %dx%d", rows[i], rows[i+1], w, h, err, rows[i+2], rows[i+3])
		}
	}
	t.Logf("%d sizes", len(rows)/6)
	for _, s := range [][2]int{{4000, 900}, {900, 4000}, {0, 1024}} {
		if _, _, err := MingImageSize(s[0], s[1]); err == nil {
			t.Errorf("%v accepted", s)
		}
	}
	in, want := r.tensors["resize.in"], tensor.MustSlice[uint8](r.tensors["resize.out"])
	ih, iw, oh, ow := in.Dim(0), in.Dim(1), r.tensors["resize.out"].Dim(0), r.tensors["resize.out"].Dim(1)
	px := make([]float32, 4*ih*iw)
	for i, v := range tensor.MustSlice[uint8](in) {
		px[i%4*ih*iw+i/4] = float32(v) / 255
	}
	x, _ := tensor.New(px, []int{1, 4, ih, iw}, device.CPU())
	got, err := mingPixels(x, ow, oh)
	if err != nil {
		t.Fatal(err)
	}
	for i, v := range tensor.MustSlice[float32](got) {
		if w := want[i%(oh*ow)*4+i/(oh*ow)]; uint8(math.Round(float64(v)*255)) != w {
			t.Fatalf("resized value %d is %g, want %d", i, v*255, w)
		}
	}
}

// A checkpoint on a (fake) Hub: recognised from two config files, its
// language model and transformer converted file by file, and then run without
// the weights they replace or the files beside the models.
func TestMingImageDownloads(t *testing.T) {
	testfix.Need(t)
	r := loadMingRef(t)
	repo := filepath.Join(mingDir, "repo")
	files := map[string][]byte{"assets/demo.png": []byte("not asked for"), "config.json": []byte("{}")}
	repo = testfix.Real(repo)
	if err := filepath.WalkDir(repo, func(p string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return err
		}
		rel, _ := filepath.Rel(repo, p)
		files[filepath.ToSlash(rel)], err = os.ReadFile(p)
		return err
	}); err != nil {
		t.Fatal(err)
	}
	const sha = "0123456789abcdef0123456789abcdef01234567"
	var fetched []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, q *http.Request) {
		if strings.HasPrefix(q.URL.Path, "/api/models/org/ming") {
			var sib []map[string]any
			for n, b := range files {
				sib = append(sib, map[string]any{"rfilename": n, "size": len(b)})
			}
			json.NewEncoder(w).Encode(map[string]any{"sha": sha, "siblings": sib})
			return
		}
		name := strings.TrimPrefix(q.URL.Path, "/org/ming/resolve/"+sha+"/")
		b, ok := files[name]
		if !ok {
			http.NotFound(w, q)
			return
		}
		fetched = append(fetched, name)
		w.Write(b)
	}))
	defer srv.Close()
	t.Setenv("HF_HOME", testtmp.Dir(t))
	t.Setenv("HF_ENDPOINT", srv.URL)
	t.Setenv("HF_HUB_OFFLINE", "")

	if !IsMingImage("org/ming") {
		t.Fatal("not recognised")
	}
	if slices.ContainsFunc(fetched, func(n string) bool { return strings.HasSuffix(n, ".safetensors") }) {
		t.Fatalf("recognising it fetched %v", fetched)
	}
	out := testtmp.Dir(t)
	comp := map[string]string{}
	for _, c := range []string{convert.Transformer, convert.TextEncoder} {
		comp[c] = filepath.Join(out, c)
		if _, err := convert.FP8(convert.Options{Source: "org/ming", Component: c, Out: comp[c], DeleteSource: true}); err != nil {
			t.Fatal(err)
		}
		if f, how, ok := convert.Match("org/ming", c, convert.Find([]string{out})); !ok || f.Path != comp[c] || how != "source" {
			t.Errorf("%s not found again: %+v", c, f)
		}
	}
	fetched = nil
	if _, err := SnapshotExcept("org/ming", nil, comp); err != nil {
		t.Fatal(err)
	}
	p := r.load(t, "org/ming", device.CPU(), MingImageLoadOptions{KeepFP8: true, Components: comp})
	r.run(t, p, 0)
	for _, n := range fetched {
		if strings.HasPrefix(n, "assets/") || strings.HasSuffix(n, ".safetensors") && (strings.HasPrefix(n, "mllm/") || strings.HasPrefix(n, "transformer/")) {
			t.Errorf("fetched %s", n)
		}
	}
	if !slices.ContainsFunc(fetched, func(n string) bool { return strings.HasPrefix(n, "connector/") && strings.HasSuffix(n, ".safetensors") }) {
		t.Errorf("fetched %v, without the connector", fetched)
	}
}

// What Ming-Image does not do is refused, and other checkpoints are told
// apart.
func TestMingImageRefuses(t *testing.T) {
	testfix.Need(t)
	repo := filepath.Join(mingDir, "repo")
	if IsMingImage(filepath.Join(krea2Dir, "pipe")) || IsMingImage(testtmp.Dir(t)) {
		t.Error("another folder is taken for Ming-Image")
	}
	p, err := LoadMingImage(repo, device.CPU(), MingImageLoadOptions{})
	if err != nil {
		t.Fatal(err)
	}
	one, _ := tensor.New([]float32{1}, []int{1}, device.CPU())
	for name, o := range map[string]MingImageOptions{
		"no prompt":  {},
		"one side":   {Prompt: "x", Width: 1024},
		"the ratio":  {Prompt: "x", Width: 5000, Height: 1000},
		"steps":      {Prompt: "x", Steps: -1},
		"the latent": {Prompt: "x", Width: 1024, Height: 1024, Latents: one},
	} {
		if _, err := p.Generate(o); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
	if _, err := LoadMingImage(repo, device.CPU(), MingImageLoadOptions{Components: map[string]string{convert.Transformer: filepath.Join(krea2Dir, "pipe", "transformer")}}); err == nil {
		t.Error("another model's transformer was taken")
	}
	// Ming-Image-0.1-Design-Layer pads with learned tokens and gives several layers.
	dir := testtmp.Dir(t)
	if err := os.CopyFS(dir, os.DirFS(repo)); err != nil {
		t.Fatal(err)
	}
	f := filepath.Join(dir, "transformer", "config.json")
	raw, err := os.ReadFile(f)
	if err != nil {
		t.Fatal(err)
	}
	s := strings.Replace(string(raw), `"zero_masked"`, `"learned"`, 1)
	if s == string(raw) {
		t.Fatal("the fixture's padding is not zero_masked")
	}
	if err := os.WriteFile(f, []byte(s), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := LoadMingImage(dir, device.CPU(), MingImageLoadOptions{}); err == nil || !strings.Contains(err.Error(), "layer") {
		t.Errorf("the layer checkpoint: %v", err)
	}
}
