package cli

import (
	"bytes"
	"github.com/sushvibez/light/internal/testfix"
	"image"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/sushvibez/light/diffusion"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/internal/testtmp"
)

// The schedule a run gets: the adapter's, the flags on top of it.
func TestMiniMaxH3SamplingFlags(t *testing.T) {
	pi := &diffusion.MiniMaxH3Sampling{Name: "pi-H3 1.0, 4 steps", Schedule: "pi", Forwards: 4, VideoShift: 12, AudioShift: 3, MaxT: 0.96, FinalStep: 0.6}
	for _, c := range []struct {
		args   string
		preset *diffusion.MiniMaxH3Sampling
		want   diffusion.MiniMaxH3Sampling
	}{
		{"", nil, diffusion.MiniMaxH3Sampling{Schedule: "uniform", Forwards: 49, VideoShift: 12, AudioShift: 3}},
		{"", pi, *pi},
		{"-steps 50", pi, diffusion.MiniMaxH3Sampling{Name: pi.Name, Schedule: "pi", Forwards: 49, VideoShift: 12, AudioShift: 3, MaxT: 0.96, FinalStep: 0.6}},
		{"-steps 9 -schedule simple -video-shift 6 -audio-shift 2", pi, diffusion.MiniMaxH3Sampling{Name: pi.Name, Schedule: "simple", Forwards: 8, VideoShift: 6, AudioShift: 2, MaxT: 0.96, FinalStep: 0.6}},
		{"-steps 5 -schedule pi", nil, diffusion.MiniMaxH3Sampling{Schedule: "pi", Forwards: 4, VideoShift: 12, AudioShift: 3, MaxT: 1, FinalStep: 0.5}},
	} {
		f := newMiniMaxH3Flags()
		if err := f.fs.Parse(strings.Fields(c.args)); err != nil {
			t.Fatal(err)
		}
		out, err := captureStderr(t, func() error {
			s, err := f.sampling(&diffusion.MiniMaxH3{VideoShift: 12, AudioShift: 3, Sampling: c.preset}, strings.Contains(c.args, "-steps"))
			if err == nil && *s != c.want {
				t.Errorf("%q: %+v, want %+v", c.args, *s, c.want)
			}
			return err
		})
		if err != nil {
			t.Fatal(err)
		}
		if (out == "") != (c.args == "" && c.preset == nil) {
			t.Errorf("%q printed %q", c.args, out)
		}
		t.Logf("%q: %s", c.args, strings.TrimSpace(out))
	}
}

// light video -lora on the tiny MiniMax-H3 pipeline: a Pika 2-step file runs
// 2 forwards on its own schedule, says so, and changes the clip; at strength
// 0 it runs the same schedule with the base weights.
func TestVideoCommandMiniMaxH3LoRA(t *testing.T) {
	testfix.Need(t)
	tj, err := hub.Download("MiniMaxAI/MiniMax-H3", "main", "tokenizer/tokenizer.json")
	if err != nil {
		t.Skipf("MiniMax-H3 tokenizer: %v", err)
	}
	dd := "../diffusion/testdata/"
	lora := dd + "minimax-h3-lora/pika/pika_h3_flex_turbo_2step_fl2va_lite_r32.safetensors"
	dir := testtmp.Dir(t)
	run := func(name string, extra ...string) ([]byte, string) {
		t.Helper()
		out := filepath.Join(dir, name+".gif")
		args := append([]string{"-device", "cpu", "-width", "64", "-height", "32", "-frames", "124", "-tokenizer", tj, "-o", out}, extra...)
		log, err := captureStderr(t, func() error { return cmdVideo(append(args, dd+"minimax-h3-tiny-pipe", "a red fox")) })
		if err != nil {
			t.Fatalf("%s: %v\n%s", name, err, log)
		}
		gif, err := os.ReadFile(out)
		if err != nil {
			t.Fatal(err)
		}
		return gif, log
	}
	a, log := run("lora", "-lora", lora)
	if !strings.Contains(log, "Pika H3 Flex Turbo, 2 steps") || !strings.Contains(log, "step 2/2") || !strings.Contains(log, "video shift 6") {
		t.Errorf("the run does not show the adapter's schedule:\n%s", log)
	}
	b, _ := run("lora0", "-lora", lora+":0")
	if bytes.Equal(a, b) {
		t.Error("-lora left the clip unchanged")
	}
	c, _ := run("base", "-steps", "3", "-schedule", "simple", "-video-shift", "6")
	if !bytes.Equal(b, c) {
		t.Error("-lora at strength 0 differs from the base model on the same schedule")
	}
}

// -ref-size: the cost shown before anything loads.
func TestMiniMaxH3RefCost(t *testing.T) {
	refs := []diffusion.MiniMaxH3Reference{{Image: image.NewRGBA(image.Rect(0, 0, 1920, 1080))}, {Audio: [][]float32{{0}}}}
	for _, c := range []struct {
		short int
		want  []string
	}{
		// 3648x2048: 114 x 64 latent patches, as many vision tokens, 2 markers.
		{2048, []string{"1920x1080 -> 3648x2048, 14594 rows", "37710 rows for the clip + 14594", "(attention work x1.9)", "-ref-size 1024: + 3650 (x1.2)"}},
		{768, []string{"-> 1376x768, 2066 rows", "-ref-size 384"}},
	} {
		out, err := captureStderr(t, func() error { return printMiniMaxH3RefCost(refs, c.short, 0, 0, 124) })
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("%s", out)
		for _, w := range c.want {
			if !strings.Contains(out, w) {
				t.Errorf("-ref-size %d: %q lacks %q", c.short, out, w)
			}
		}
	}
	if err := printMiniMaxH3RefCost(refs, 16, 0, 0, 124); err == nil {
		t.Error("-ref-size 16 was accepted")
	}
}

// light convert on the tiny MiniMax-H3 pipeline, then light video -fp8: the
// text encoder and the transformer are found by their source, ref2va asks
// for its own transformer, and -text-encoder / -transformer name the same
// folders. The other video models say the flags are not theirs.
func TestVideoCommandMiniMaxH3FP8(t *testing.T) {
	testfix.Need(t)
	tj, err := hub.Download("MiniMaxAI/MiniMax-H3", "main", "tokenizer/tokenizer.json")
	if err != nil {
		t.Skipf("MiniMax-H3 tokenizer: %v", err)
	}
	dir := testtmp.Dir(t)
	pipe, lib := filepath.Join(dir, "pipe"), filepath.Join(dir, "lib")
	copyTree(t, testfix.Path("../diffusion/testdata/minimax-h3-tiny-pipe"), pipe)
	t.Setenv("LIGHT_MODELS_DIR", lib)
	t.Setenv("LIGHT_CONVERTED_DIRS", filepath.Join(lib, "converted"))
	run := func(name string, extra ...string) ([]byte, string) {
		t.Helper()
		out := filepath.Join(dir, name+".gif")
		args := append([]string{"-device", "cpu", "-width", "64", "-height", "32", "-frames", "124", "-steps", "3", "-tokenizer", tj, "-o", out}, extra...)
		log, err := captureStderr(t, func() error { return cmdVideo(append(args, pipe, "a red fox")) })
		if err != nil {
			t.Fatalf("%s: %v\n%s", name, err, log)
		}
		gif, err := os.ReadFile(out)
		if err != nil {
			t.Fatal(err)
		}
		return gif, log
	}
	base, log := run("none", "-fp8")
	if strings.Count(log, "-fp8: no converted") != 2 {
		t.Errorf("before converting, -fp8 should say both components are missing:\n%s", log)
	}
	for _, c := range []string{"text-encoder", "transformer"} {
		if log, err := captureStderr(t, func() error { return cmdConvert([]string{"-component", c, pipe}) }); err != nil {
			t.Fatalf("%v\n%s", err, log)
		}
	}
	a, log := run("fp8", "-fp8", "-stream-encoder", "-host-adaln", "-stream", "0")
	for _, want := range []string{"-fp8: text-encoder from " + lib, "-fp8: transformer from " + lib, "matched by source"} {
		if !strings.Contains(log, want) {
			t.Errorf("no %q in:\n%s", want, log)
		}
	}
	if bytes.Equal(a, base) {
		t.Error("-fp8 left the clip unchanged")
	}
	conv := filepath.Join(lib, "converted", "pipe-")
	b, _ := run("folders", "-text-encoder", conv+"text-encoder-fp8", "-transformer", conv+"transformer-fp8")
	if !bytes.Equal(a, b) {
		t.Error("-text-encoder / -transformer with the same folders give another clip")
	}
	f := newMiniMaxH3Flags()
	log, _ = captureStderr(t, func() error { f.pickConverted(pipe, true); return nil })
	if *f.tr != "" || *f.te == "" || !strings.Contains(log, "none is converted") {
		t.Errorf("ref2va picked the transformer %q:\n%s", *f.tr, log)
	}
	if err := h3OnlyFlags([]string{"-fp8", "org/wan", "a fox"}); err == nil || !strings.Contains(err.Error(), "MiniMax-H3 only") {
		t.Errorf("-fp8 with another model: %v", err)
	}
}
