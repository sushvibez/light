package cli

import (
	"fmt"
	"github.com/sushvibez/light/internal/testfix"
	"github.com/sushvibez/light/internal/testtmp"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// light video end to end on the tiny WanPipeline fixture (diffusion/
// testdata/wan-tiny-pipe: 4-channel latents, a 2-layer DiT, a 1000-token
// UMT5) with a small Unigram tokenizer: 2 guided steps at 64 x 64 x 9
// frames on the CPU, written as GIF and AVI.
func TestVideoCommandTiny(t *testing.T) {
	testfix.Need(t)
	dir := testtmp.Dir(t)
	var b strings.Builder
	b.WriteString(`{"version":"1.0","model":{"type":"Unigram","unk_id":2,"byte_fallback":false,"vocab":[["<pad>",0.0],["</s>",0.0],["<unk>",0.0],["▁",-3.0]`)
	for i, w := range []string{"a", "fox", "in", "the", "snow", "blurry"} {
		fmt.Fprintf(&b, `,["▁%s",%d.0]`, w, -1-i)
	}
	for _, c := range "abcdefghijklmnopqrstuvwxyz" {
		fmt.Fprintf(&b, `,["%c",-9.0]`, c)
	}
	b.WriteString(`]},"added_tokens":[{"id":0,"content":"<pad>","special":true},{"id":1,"content":"</s>","special":true},{"id":2,"content":"<unk>","special":true}],"normalizer":null,`)
	b.WriteString(`"pre_tokenizer":{"type":"Metaspace","replacement":"▁","prepend_scheme":"always","split":true},`)
	b.WriteString(`"post_processor":{"type":"TemplateProcessing","single":[{"Sequence":{"id":"A","type_id":0}},{"SpecialToken":{"id":"</s>","type_id":0}}],"pair":[],"special_tokens":{"</s>":{"id":"</s>","ids":[1],"tokens":["</s>"]}}}}`)
	tok := filepath.Join(dir, "tokenizer.json")
	if err := os.WriteFile(tok, []byte(b.String()), 0o644); err != nil {
		t.Fatal(err)
	}
	pipe, err := filepath.Abs(testfix.Path("../diffusion/testdata/wan-tiny-pipe"))
	if err != nil {
		t.Fatal(err)
	}
	// Wan2.2-TI2V (the tiny expand_timesteps pipeline: its configs with the
	// tiny DiT, UMT5 and Wan2.2 VAE): image-to-video at the model's
	// defaults overridden to 96 x 64 x 9.
	ti2v := filepath.Join(dir, "ti2v")
	md := "../models/testdata"
	for dst, src := range map[string]string{
		"model_index.json":                                "../diffusion/testdata/wan22-tiny-pipe/model_index.json",
		"scheduler/scheduler_config.json":                 "../diffusion/testdata/wan22-tiny-pipe/scheduler/scheduler_config.json",
		"text_encoder/config.json":                        md + "/umt5-tiny/config.json",
		"text_encoder/model.safetensors":                  md + "/umt5-tiny/model.safetensors",
		"transformer/config.json":                         md + "/wan-tiny/transformer/config.json",
		"transformer/diffusion_pytorch_model.safetensors": md + "/wan-tiny/transformer/diffusion_pytorch_model.safetensors",
		"vae/config.json":                                 md + "/wan-vae-tiny/wan22/config.json",
		"vae/diffusion_pytorch_model.safetensors":         md + "/wan-vae-tiny/wan22/diffusion_pytorch_model.safetensors",
	} {
		b, err := os.ReadFile(src)
		if err != nil {
			t.Fatal(err)
		}
		p := filepath.Join(ti2v, dst)
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, b, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	out := filepath.Join(dir, "i2v.gif")
	if err := cmdVideo([]string{"-device", "cpu", "-tokenizer", tok, "-image", "../diffusion/testdata/wan22-tiny-image.png",
		"-width", "96", "-height", "64", "-frames", "9", "-steps", "2", "-o", out, ti2v, "a fox in the snow"}); err != nil {
		t.Fatal(err)
	}
	if st, err := os.Stat(out); err != nil || st.Size() < 100 {
		t.Fatalf("i2v.gif: %v", err)
	}
	if err := cmdVideo([]string{"-device", "cpu", "-tokenizer", tok, "-image", "../diffusion/testdata/wan22-tiny-image.png",
		"-frames", "9", "-steps", "1", "-o", filepath.Join(dir, "x.gif"), pipe, "a fox"}); err == nil {
		t.Errorf("-image with a Wan2.1 pipeline: no error")
	}
	for _, name := range []string{"clip.gif", "clip.avi"} {
		out := filepath.Join(dir, name)
		if err := cmdVideo([]string{"-device", "cpu", "-tokenizer", tok, "-width", "64", "-height", "64", "-frames", "9",
			"-steps", "2", "-negative", "blurry", "-o", out, pipe, "a fox in the snow"}); err != nil {
			t.Fatal(err)
		}
		if st, err := os.Stat(out); err != nil || st.Size() < 100 {
			t.Fatalf("%s: %v", name, err)
		}
	}
}

// light video on the tiny two-expert pipelines (diffusion/testdata/
// wan22-a14b*-tiny-pipe): text-to-video, and image-to-video from the FP8
// experts with one block resident and the other streamed; image-to-video
// without -image is an error.
func TestVideoCommandA14BTiny(t *testing.T) {
	testfix.Need(t)
	dir := testtmp.Dir(t)
	md := "../models/testdata"
	pipe := func(name string) string {
		dst := filepath.Join(dir, name)
		files := map[string]string{
			"text_encoder/config.json":                md + "/umt5-tiny/config.json",
			"text_encoder/model.safetensors":          md + "/umt5-tiny/model.safetensors",
			"vae/config.json":                         md + "/wan-vae-tiny/wan21/config.json",
			"vae/diffusion_pytorch_model.safetensors": md + "/wan-vae-tiny/wan21/diffusion_pytorch_model.safetensors",
		}
		src := filepath.Join("../diffusion/testdata", name)
		src = testfix.Real(src)
		if err := filepath.WalkDir(src, func(p string, d os.DirEntry, err error) error {
			if err != nil || d.IsDir() {
				return err
			}
			rel, err := filepath.Rel(src, p)
			files[filepath.ToSlash(rel)] = p
			return err
		}); err != nil {
			t.Fatal(err)
		}
		for to, from := range files {
			b, err := os.ReadFile(from)
			if err != nil {
				t.Fatal(err)
			}
			p := filepath.Join(dst, to)
			if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(p, b, 0o644); err != nil {
				t.Fatal(err)
			}
		}
		return dst
	}
	// The tiny UMT5 has no tokenizer: the Unigram one of TestVideoCommandTiny.
	var b strings.Builder
	b.WriteString(`{"version":"1.0","model":{"type":"Unigram","unk_id":2,"byte_fallback":false,"vocab":[["<pad>",0.0],["</s>",0.0],["<unk>",0.0],["▁",-3.0],["▁a",-1.0],["▁fox",-2.0]`)
	for _, c := range "abcdefghijklmnopqrstuvwxyz" {
		fmt.Fprintf(&b, `,["%c",-9.0]`, c)
	}
	b.WriteString(`]},"added_tokens":[{"id":0,"content":"<pad>","special":true},{"id":1,"content":"</s>","special":true},{"id":2,"content":"<unk>","special":true}],"normalizer":null,`)
	b.WriteString(`"pre_tokenizer":{"type":"Metaspace","replacement":"▁","prepend_scheme":"always","split":true},`)
	b.WriteString(`"post_processor":{"type":"TemplateProcessing","single":[{"Sequence":{"id":"A","type_id":0}},{"SpecialToken":{"id":"</s>","type_id":0}}],"pair":[],"special_tokens":{"</s>":{"id":"</s>","ids":[1],"tokens":["</s>"]}}}}`)
	tok := filepath.Join(dir, "tokenizer.json")
	if err := os.WriteFile(tok, []byte(b.String()), 0o644); err != nil {
		t.Fatal(err)
	}
	t2v, i2v := pipe("wan22-a14b-tiny-pipe"), pipe("wan22-a14b-i2v-tiny-pipe")
	img := "../diffusion/testdata/wan22-tiny-image.png"
	common := []string{"-device", "cpu", "-tokenizer", tok, "-width", "96", "-height", "64", "-frames", "9", "-steps", "4"}
	out := filepath.Join(dir, "t2v.gif")
	if err := cmdVideo(append(common, "-o", out, t2v, "a fox")); err != nil {
		t.Fatal(err)
	}
	out2 := filepath.Join(dir, "i2v.gif")
	if err := cmdVideo(append(common, "-image", img, "-stream", "1", "-transformer", filepath.Join(i2v, "fp8", "transformer"),
		"-transformer2", filepath.Join(i2v, "fp8", "transformer_2"), "-o", out2, i2v, "a fox")); err != nil {
		t.Fatal(err)
	}
	for _, p := range []string{out, out2} {
		if st, err := os.Stat(p); err != nil || st.Size() < 100 {
			t.Fatalf("%s: %v", p, err)
		}
	}
	if err := cmdVideo(append(common, "-o", filepath.Join(dir, "x.gif"), i2v, "a fox")); err == nil {
		t.Errorf("an image-to-video pipeline without -image: no error")
	}
}

// The LTX-2 / MiniMax-H3 probes parse a Wan command line with their own
// flag sets; an unknown flag (-transformer2) must not print their usage.
func TestVideoProbesQuiet(t *testing.T) {
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	old := os.Stderr
	os.Stderr = w
	args := []string{"-transformer2", testtmp.Dir(t), "-shift", "12", testtmp.Dir(t), "a fox"}
	ltx, mm := isLTX2Video(args), isMiniMaxH3Video(args)
	os.Stderr = old
	w.Close()
	out, _ := io.ReadAll(r)
	if ltx || mm {
		t.Errorf("probes matched a Wan command line: LTX-2 %v, MiniMax-H3 %v", ltx, mm)
	}
	if len(out) > 0 {
		t.Errorf("probes printed:\n%s", out)
	}
}

func TestReadLTX2Jobs(t *testing.T) {
	dir := testtmp.Dir(t)
	p := filepath.Join(dir, "clips.jsonl")
	write := func(s string) {
		t.Helper()
		if err := os.WriteFile(p, []byte(s), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	def := ltx2Job{Out: "ad.mp4", Seed: 7, Frames: 121, Width: 768, Height: 512}
	write("# the ad\n{\"prompt\": \"a studio shot\", \"image\": \"a.png\", \"frames\": 481}\n\n{\"prompt\": \"a cafe\", \"o\": \"cafe.mp4\", \"seed\": 3}\n{\"prompt\": \"a street\"}\n")
	jobs, err := readLTX2Jobs(p, def)
	if err != nil {
		t.Fatal(err)
	}
	if len(jobs) != 3 {
		t.Fatalf("%d jobs", len(jobs))
	}
	if j := jobs[0]; j.Out != "ad_001.mp4" || j.Image != "a.png" || j.Frames != 481 || j.Seed != 7 || j.Width != 768 {
		t.Errorf("job 1: %+v", j)
	}
	if j := jobs[1]; j.Out != "cafe.mp4" || j.Seed != 3 || j.Frames != 121 || j.Image != "" {
		t.Errorf("job 2: %+v", j)
	}
	if j := jobs[2]; j.Out != "ad_003.mp4" {
		t.Errorf("job 3: %+v", j)
	}
	for bad, want := range map[string]string{
		"{\"prompt\": \"x\", \"fps\": 30}\n": "unknown field",
		"{\"o\": \"x.mp4\"}\n":               "no prompt",
		"{\"prompt\": \"a\", \"o\": \"x.mp4\"}\n{\"prompt\": \"b\", \"o\": \"x.mp4\"}\n": "also line 1",
		"# nothing\n": "no clips",
	} {
		write(bad)
		if _, err := readLTX2Jobs(p, def); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%q: %v, want %q", bad, err, want)
		}
	}
	// -batch takes the repo only.
	write("{\"prompt\": \"x\"}\n")
	if err := cmdVideoLTX2([]string{"-batch", p, testfix.Path("../diffusion/testdata/ltx2-tiny-pipe"), "extra prompt"}); err == nil || !strings.Contains(err.Error(), "repo only") {
		t.Errorf("-batch with a prompt: %v", err)
	}
}

// -frames 0 plans memory for the duration head's longest clip only when the
// pipeline has one (LTX-2.5); LTX-2 and LTX-2.3 keep 121 frames.
func TestLTX2HasDurationHead(t *testing.T) {
	testfix.Need(t)
	for dir, want := range map[string]bool{
		testfix.Path("../diffusion/testdata/ltx25-tiny-pipe"):  true,
		testfix.Path("../diffusion/testdata/ltx2.3-tiny-pipe"): false,
		testfix.Path("../diffusion/testdata/ltx2-tiny-pipe"):   false,
	} {
		if got := ltx2HasDurationHead(dir); got != want {
			t.Errorf("%s: %v, want %v", dir, got, want)
		}
	}
}
