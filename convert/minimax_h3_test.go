package convert

import (
	"bytes"
	"encoding/json"
	"fmt"
	"github.com/sushvibez/light/internal/testfix"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/internal/testtmp"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// shardedH3 writes the tiny MiniMax-H3 pipeline's text encoder as four
// files, one per decoder layer (0, 1, 2) with the rest and an LM head in the
// first and the last, and returns the repo's files by name.
func shardedH3(t *testing.T) map[string][]byte {
	t.Helper()
	pipe := testfix.Path(td + "minimax-h3-tiny-pipe/")
	files := map[string][]byte{}
	for _, n := range []string{"model_index.json", "text_encoder/config.json", "text_encoder/preprocessor_config.json"} {
		b, err := os.ReadFile(pipe + n)
		if err != nil {
			t.Fatal(err)
		}
		files[n] = b
	}
	shard := make([]map[string]*tensor.Tensor, 4)
	for i := range shard {
		shard[i] = map[string]*tensor.Tensor{}
	}
	wm := map[string]string{}
	put := func(i int, k string, v *tensor.Tensor) {
		shard[i][k] = v
		wm[k] = fmt.Sprintf("model-%05d-of-00004.safetensors", i+1)
	}
	for k, v := range loadDir(t, pipe+"text_encoder") {
		i := 0
		for l := range 3 {
			if strings.Contains(k, fmt.Sprintf("language_model.layers.%d.", l)) {
				i = l
			}
		}
		put(i, k, v)
		if strings.Contains(k, "embed_tokens") {
			put(3, "lm_head.weight", v)
		}
	}
	for i, s := range shard {
		var b bytes.Buffer
		if err := safetensors.Write(&b, s, nil); err != nil {
			t.Fatal(err)
		}
		files[fmt.Sprintf("text_encoder/model-%05d-of-00004.safetensors", i+1)] = b.Bytes()
	}
	idx, _ := json.Marshal(map[string]any{"weight_map": wm})
	files["text_encoder/model.safetensors.index.json"] = idx
	files["transformer/diffusion_pytorch_model.safetensors"] = []byte("not asked for")
	return files
}

// MiniMax-H3's text encoder from a (fake) Hub: only the two decoder layers
// the tiny pipeline reads are converted, the files holding nothing else are
// never requested, the source files go when asked and only then, and a
// conversion that stopped half way goes on without fetching the first file
// again. The result is the folder's conversion, tensor for tensor.
func TestFP8MiniMaxH3TextEncoder(t *testing.T) {
	testfix.Need(t)
	files := shardedH3(t)
	const sha = "0123456789abcdef0123456789abcdef01234567"
	var fetched []string
	broken := "" // a file the server refuses
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasPrefix(r.URL.Path, "/api/models/org/h3") {
			var sib []map[string]any
			for n, b := range files {
				sib = append(sib, map[string]any{"rfilename": n, "size": len(b)})
			}
			json.NewEncoder(w).Encode(map[string]any{"sha": sha, "siblings": sib})
			return
		}
		name := strings.TrimPrefix(r.URL.Path, "/org/h3/resolve/"+sha+"/")
		b, ok := files[name]
		if !ok || name == broken {
			http.NotFound(w, r)
			return
		}
		fetched = append(fetched, name)
		w.Write(b)
	}))
	defer srv.Close()
	t.Setenv("HF_HOME", testtmp.Dir(t))
	t.Setenv("HF_ENDPOINT", srv.URL)
	t.Setenv("HF_HUB_OFFLINE", "")

	local := filepath.Join(testtmp.Dir(t), "local")
	if _, err := FP8(Options{Source: testfix.Path(td + "minimax-h3-tiny-pipe"), Component: TextEncoder, Out: local}); err != nil {
		t.Fatal(err)
	}
	want := loadDir(t, local)
	for k := range want {
		if strings.Contains(k, "layers.2.") || strings.HasPrefix(k, "lm_head.") {
			t.Errorf("converted %s", k)
		}
	}
	for _, k := range []string{"model.language_model.embed_tokens.weight", "model.visual.merger.linear_fc1.weight", "model.language_model.layers.1.mlp.up_proj.weight_scale"} {
		if want[k] == nil {
			t.Errorf("no %s in the converted folder", k)
		}
	}
	check := func(out string) {
		t.Helper()
		got := loadDir(t, out)
		if len(got) != len(want) {
			t.Fatalf("%d tensors, want %d", len(got), len(want))
		}
		for k, w := range want {
			if g := got[k]; g == nil || g.DType() != w.DType() || !bytes.Equal(raw(t, g), raw(t, w)) {
				t.Errorf("%s differs from the folder's conversion", k)
			}
		}
		if _, err := hub.DownloadModelSafetensors(out, "main"); err != nil {
			t.Error(err) // the index names every file
		}
		var cfg struct {
			Kept int `json:"light_kept_layers"`
			Text struct {
				Layers int `json:"num_hidden_layers"`
			} `json:"text_config"`
		}
		b, _ := os.ReadFile(filepath.Join(out, "config.json"))
		if json.Unmarshal(b, &cfg) != nil || cfg.Kept != 2 || cfg.Text.Layers != 3 {
			t.Errorf("config: %+v", cfg)
		}
		f, ok := Inspect(out)
		if !ok || f.Component != TextEncoder || !f.Recorded || !f.Scaled {
			t.Errorf("Inspect: %+v %v", f, ok)
		}
	}
	cached := func() int {
		n, _ := filepath.Glob(filepath.Join(os.Getenv("HF_HOME"), "hub", "models--org--h3", "snapshots", sha, "text_encoder", "*.safetensors"))
		return len(n)
	}

	out := filepath.Join(testtmp.Dir(t), "kept")
	res, err := FP8(Options{Source: "org/h3", Component: "text-encoder", Out: out})
	if err != nil {
		t.Fatal(err)
	}
	if res.Layers != 2 || res.Pipeline != "MiniMaxH3ModularPipeline" || res.RelErr <= 0 {
		t.Errorf("result %+v", res)
	}
	check(out)
	if cached() != 2 {
		t.Errorf("%d source files in the cache, want the 2 converted", cached())
	}
	for _, f := range fetched {
		if strings.HasPrefix(f, "transformer/") || strings.Contains(f, "00003-of") || strings.Contains(f, "00004-of") {
			t.Errorf("fetched %s", f)
		}
	}
	if len(out) == 0 || slices.Contains(res.Files, "model.safetensors") {
		t.Errorf("files %v", res.Files)
	}

	// Interrupted after the first file, then resumed, deleting as it goes.
	out = filepath.Join(testtmp.Dir(t), "deleted")
	broken = "text_encoder/model-00002-of-00004.safetensors"
	o := Options{Source: "org/h3", Component: TextEncoder, Out: out, DeleteSource: true}
	if err := removeCached(filepath.Join(os.Getenv("HF_HOME"), "hub", "models--org--h3", "snapshots", sha, filepath.FromSlash(broken))); err != nil {
		t.Fatal(err)
	}
	if _, err := FP8(o); err == nil {
		t.Fatal("converted without the second file")
	}
	if _, ok := Inspect(out); ok {
		t.Error("an unfinished conversion is offered to -fp8")
	}
	if cached() != 0 {
		t.Errorf("%d source files left in the cache", cached())
	}
	broken, fetched = "", nil
	if _, err := FP8(o); err != nil {
		t.Fatal(err)
	}
	check(out)
	if cached() != 0 || slices.Contains(fetched, "text_encoder/model-00001-of-00004.safetensors") {
		t.Errorf("resumed: %d source files left, fetched %v", cached(), fetched)
	}
	if _, err := FP8(o); err == nil || !strings.Contains(err.Error(), "-force") {
		t.Errorf("converting again: %v", err)
	}
	if _, err := FP8(Options{Source: testfix.Path(td + "minimax-h3-tiny-pipe"), Component: TextEncoder, Out: testtmp.Dir(t), DeleteSource: true}); err == nil {
		t.Error("deleting a folder's files was accepted")
	}
}

// MiniMax-H3-Image: the DiT is converted from transformer_diffusers, and the
// text encoder counts as MiniMax-H3's, whichever repo is named.
func TestFP8MiniMaxH3Image(t *testing.T) {
	testfix.Need(t)
	const video, img = "MiniMaxAI/MiniMax-H3", "MiniMaxAI/MiniMax-H3-Image"
	out := filepath.Join(testtmp.Dir(t), "tr")
	res, err := FP8(Options{Source: testfix.Path(td + "minimax-h3-image-tiny/pipe"), Out: out})
	if err != nil {
		t.Fatal(err)
	}
	n8 := 0
	for k, v := range loadDir(t, out) {
		if v.DType() == dtype.F8E4M3 {
			n8++
			if !strings.HasPrefix(k, "transformer_blocks.") || strings.Contains(k, ".adaln_proj.") {
				t.Errorf("%s was cast", k)
			}
		}
	}
	if n8 != 12 || res.Pipeline != "MiniMaxH3ImagePipeline" { // q, k, v, out, two feed-forward weights of two blocks
		t.Errorf("%d FP8 weights, pipeline %s", n8, res.Pipeline)
	}
	if f, ok := Inspect(out); !ok || f.Class != "MiniMaxH3ImageTransformer2DModel" {
		t.Errorf("Inspect: %+v %v", f, ok)
	}

	found := []Found{{Path: "enc", Component: TextEncoder, Source: video}, {Path: "dit", Component: Transformer, Source: video}}
	for _, repo := range []string{video, img} {
		if f, _, ok := Match(repo, TextEncoder, found); !ok || f.Path != "enc" {
			t.Errorf("%s: text encoder %+v %v", repo, f, ok)
		}
	}
	if f, _, ok := Match(img, Transformer, found); ok {
		t.Errorf("the video DiT %+v matched the image model", f)
	}
	t.Setenv("HF_HOME", testtmp.Dir(t))
	if r := TextEncoderSource(img); r != video {
		t.Errorf("nothing cached: text encoder from %s", r)
	}
	if r := TextEncoderSource("org/other"); r != "org/other" {
		t.Errorf("org/other: text encoder from %s", r)
	}
}

// Of MiniMax-H3's DiT only the blocks' attention and feed-forward are cast,
// as scripts/verify/make_minimax_h3_fp8_real.py does; its fixture is that
// script's output.
func TestFP8MiniMaxH3Transformer(t *testing.T) {
	testfix.Need(t)
	out := filepath.Join(testtmp.Dir(t), "out")
	if _, err := FP8(Options{Source: testfix.Path(td + "minimax-h3-tiny-pipe"), Out: out}); err != nil {
		t.Fatal(err)
	}
	got, want := loadDir(t, out), loadDir(t, testfix.Path(td+"minimax-h3-tiny-fp8"))
	if len(got) != len(want) {
		t.Fatalf("%d tensors, the script wrote %d", len(got), len(want))
	}
	for k, w := range want {
		if g := got[k]; g == nil || g.DType() != w.DType() || !bytes.Equal(raw(t, g), raw(t, w)) {
			t.Errorf("%s differs from the script's", k)
		}
	}
}
