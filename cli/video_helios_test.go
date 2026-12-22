package cli

import (
	"fmt"
	"github.com/sushvibez/light/internal/testfix"
	"image"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/sushvibez/light/internal/testtmp"
	"github.com/sushvibez/light/video"
)

// light video on tiny Helios pipelines (diffusion/testdata/helios-tiny with
// the tiny DiT, UMT5 and VAE): text-to-video by seconds with Base, its blocks
// streamed, image-to-video with Distilled and, with ffmpeg, continuing a
// video with Mid; one progress line per step.
func TestVideoCommandHeliosTiny(t *testing.T) {
	testfix.Need(t)
	dir := testtmp.Dir(t)
	md, hd := "../models/testdata", testfix.Path("../diffusion/testdata/helios-tiny")
	var b strings.Builder // a small Unigram tokenizer: the tiny UMT5 has none
	b.WriteString(`{"version":"1.0","model":{"type":"Unigram","unk_id":2,"byte_fallback":false,"vocab":[["<pad>",0.0],["</s>",0.0],["<unk>",0.0],["▁",-3.0]`)
	for _, c := range "abcdefghijklmnopqrstuvwxyz" {
		fmt.Fprintf(&b, `,["%c",-9.0]`, c)
	}
	b.WriteString(`]},"added_tokens":[{"id":1,"content":"</s>","special":true},{"id":2,"content":"<unk>","special":true}],"normalizer":null,`)
	b.WriteString(`"pre_tokenizer":{"type":"Metaspace","replacement":"▁","prepend_scheme":"always","split":true},`)
	b.WriteString(`"post_processor":{"type":"TemplateProcessing","single":[{"Sequence":{"id":"A","type_id":0}},{"SpecialToken":{"id":"</s>","type_id":0}}],"pair":[],"special_tokens":{"</s>":{"id":"</s>","ids":[1],"tokens":["</s>"]}}}}`)
	put := func(p string, b []byte) {
		t.Helper()
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, b, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	pipe := func(kind string) string {
		dst := filepath.Join(dir, kind)
		for to, from := range map[string]string{
			"model_index.json":                                hd + "/" + kind + "/model_index.json",
			"scheduler/scheduler_config.json":                 hd + "/" + kind + "/scheduler/scheduler_config.json",
			"text_encoder/config.json":                        md + "/umt5-tiny/config.json",
			"text_encoder/model.safetensors":                  md + "/umt5-tiny/model.safetensors",
			"transformer/config.json":                         md + "/helios-tiny/transformer/config.json",
			"transformer/diffusion_pytorch_model.safetensors": md + "/helios-tiny/transformer/diffusion_pytorch_model.safetensors",
			"vae/config.json":                                 md + "/wan-vae-tiny/wan21/config.json",
			"vae/diffusion_pytorch_model.safetensors":         md + "/wan-vae-tiny/wan21/diffusion_pytorch_model.safetensors",
		} {
			raw, err := os.ReadFile(from)
			if err != nil {
				t.Fatal(err)
			}
			put(filepath.Join(dst, to), raw)
		}
		put(filepath.Join(dst, "tokenizer", "tokenizer.json"), []byte(b.String()))
		return dst
	}
	run := func(args ...string) (string, error) {
		r, w, err := os.Pipe()
		if err != nil {
			t.Fatal(err)
		}
		old := os.Stderr
		os.Stderr = w
		got := make(chan string)
		go func() {
			out, _ := io.ReadAll(r)
			got <- string(out)
		}()
		err = cmdVideo(append([]string{"-device", "cpu", "-width", "64", "-height", "64"}, args...))
		os.Stderr = old
		w.Close()
		return <-got, err
	}
	base, distilled := pipe("base"), pipe("distilled")
	check := func(log, out string, err error, want ...string) {
		t.Helper()
		if err != nil {
			t.Fatalf("%v\n%s", err, log)
		}
		if st, err := os.Stat(out); err != nil || st.Size() < 100 {
			t.Fatalf("%s: %v", out, err)
		}
		for _, w := range want {
			if !strings.Contains(log, w) {
				t.Errorf("no %q in\n%s", w, log)
			}
		}
	}
	out := filepath.Join(dir, "t2v.gif")
	log, err := run("-seconds", "1.5", "-steps", "2", "-stream", "1", "-o", out, base, "a fox")
	check(log, out, err, "65 frames", "streaming 1 of 2 blocks", "chunk 1/2  step 1/2  ", "chunk 2/2  step 2/2  ", "decoded 33/65 frames", "decoded 65/65 frames")
	if n := strings.Count(log, "  step "); n != 4 {
		t.Errorf("%d step lines, want 4", n)
	}
	out = filepath.Join(dir, "i2v.avi")
	log, err = run("-frames", "33", "-steps", "1,1,1", "-input-noise", "0.2", "-image", "../diffusion/testdata/wan22-tiny-image.png", "-o", out, distilled, "a fox")
	check(log, out, err, "Helios (distilled, 3 stages)", "step 6/6", "decoded 33/33 frames")
	for name, args := range map[string][]string{
		"guidance on the distilled model": {"-guidance", "4", distilled, "a fox"},
		"seconds and frames":              {"-seconds", "1", "-frames", "33", base, "a fox"},
		"bad steps":                       {"-steps", "1,x", base, "a fox"},
		"two steps for three stages":      {"-steps", "1,2", distilled, "a fox"},
	} {
		if _, err := run(append([]string{"-o", filepath.Join(dir, "x.gif")}, args...)...); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
	if !video.HaveFFmpeg() {
		t.Log("no ffmpeg: -video not run")
		return
	}
	var clip []image.Image
	for range 40 {
		clip = append(clip, image.NewRGBA(image.Rect(0, 0, 64, 64)))
	}
	in := filepath.Join(dir, "in.mp4")
	if err := video.Save(in, clip, 24); err != nil {
		t.Fatal(err)
	}
	out = filepath.Join(dir, "v2v.mp4")
	log, err = run("-frames", "33", "-steps", "2", "-video", in, "-o", out, pipe("mid"), "a fox")
	check(log, out, err, "step 6/6")
}
