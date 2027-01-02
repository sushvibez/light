package cli

import (
	"bytes"
	"errors"
	"fmt"
	"github.com/sushvibez/light/internal/testfix"
	"image"
	"io"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/diffusion"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/internal/testtmp"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// fakePipe is a residencyPipe whose host cache can be refused.
type fakePipe struct {
	res      diffusion.Residency
	cacheErr error
	sets     []diffusion.Residency
}

func (f *fakePipe) SetResidency(r diffusion.Residency) error {
	f.sets = append(f.sets, r)
	if r == diffusion.HostCached && f.cacheErr != nil {
		return f.cacheErr
	}
	f.res = r
	return nil
}
func (f *fakePipe) Residency() diffusion.Residency { return f.res }
func (f *fakePipe) HostCache() (int64, bool) {
	if f.res == diffusion.HostCached {
		return 16 << 30, true
	}
	return 0, false
}

var errFakeOOM = errors.New("cudart: cudaMalloc: out of memory (code 2)")

// An out-of-memory error loading both models resident falls back to the
// host-cached mode (CUDA) or to loading in turn, with one notice; explicit
// modes (no auto) return the error.
func TestLoadTwoModelFallback(t *testing.T) {
	for _, c := range []struct {
		name     string
		plan     memPlan
		cacheErr error
		wantRes  diffusion.Residency
		wantNote string
		wantErr  bool
	}{
		{"swap", memPlan{auto: true, swap: true}, nil, diffusion.HostCached, "switching to the host-cached swap mode (16.0 GB of text encoder + transformer weights in pinned host memory", false},
		{"ram-short", memPlan{auto: true, swap: true}, fmt.Errorf("%w: 16.0 GB of checkpoints, 9.0 GB available", diffusion.ErrHostMemory), diffusion.SequentialLoad,
			"loading them in turn for each prompt (host cache: not enough host memory", false},
		{"no-cuda", memPlan{auto: true}, nil, diffusion.SequentialLoad, "loading them in turn for each prompt", false},
		{"explicit", memPlan{}, nil, 0, "", true},
	} {
		t.Run(c.name, func(t *testing.T) {
			var msg bytes.Buffer
			c.plan.msg = &msg
			var loads []bool
			p, err := loadTwoModel(c.plan, func(inTurn bool) (*fakePipe, error) {
				loads = append(loads, inTurn)
				if !inTurn {
					return nil, errFakeOOM
				}
				return &fakePipe{res: diffusion.SequentialLoad, cacheErr: c.cacheErr}, nil
			})
			if c.wantErr {
				if err == nil || len(loads) != 1 {
					t.Fatalf("err %v after loads %v, want the OOM after one", err, loads)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if fmt.Sprint(loads) != "[false true]" {
				t.Errorf("loads %v, want resident then in turn", loads)
			}
			if p.res != c.wantRes {
				t.Errorf("residency %v, want %v", p.res, c.wantRes)
			}
			out := msg.String()
			if strings.Count(out, "\n") != 1 || !strings.Contains(out, c.wantNote) {
				t.Errorf("notice %q, want one line with %q", out, c.wantNote)
			}
		})
	}
	// -host-cache on a machine short of RAM: loads in turn, says why.
	var msg bytes.Buffer
	p, err := loadTwoModel(memPlan{start: diffusion.HostCached, msg: &msg}, func(inTurn bool) (*fakePipe, error) {
		return &fakePipe{res: diffusion.SequentialLoad, cacheErr: diffusion.ErrHostMemory}, nil
	})
	if err != nil || p.res != diffusion.SequentialLoad || !strings.Contains(msg.String(), "loading the text encoder and transformer in turn instead") {
		t.Errorf("-host-cache without RAM: %v, %v, %q", err, p.res, msg.String())
	}
}

// An out-of-memory error generating with both models resident degrades the
// session once (one notice) and retries the same image, which is written;
// later images run in the new mode without another notice.
func TestImageSessionOOMFallback(t *testing.T) {
	dir := testtmp.Dir(t)
	pix, err := tensor.New(make([]float32, 3*16*16), []int{1, 3, 16, 16}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	fp := &fakePipe{res: diffusion.Resident}
	var seeds []uint64
	var msg bytes.Buffer
	s := &imageSession{msg: &msg, base: filepath.Join(dir, "x.png"), req: imageReq{seed: 5},
		fallback: sessionFallback(fp, memPlan{auto: true, swap: true}),
		gen: func(r imageReq, _ stepFunc) (diffusion.Image, error) {
			seeds = append(seeds, r.seed)
			if fp.res == diffusion.Resident {
				return diffusion.Image{}, errFakeOOM
			}
			return diffusion.Image{Pixels: pix}, nil
		}}
	if err := s.run(strings.NewReader("a\nb\n"), false); err != nil {
		t.Fatal(err)
	}
	out := msg.String()
	if fmt.Sprint(seeds) != "[5 5 5]" {
		t.Errorf("generated seeds %v, want 5 (out of memory), 5 again, 5 (a fixed seed)", seeds)
	}
	if strings.Count(out, "out of memory with the text encoder") != 1 || strings.Contains(out, "error:") {
		t.Errorf("want one notice and no error:\n%s", out)
	}
	for _, f := range []string{"x_001.png", "x_002.png"} {
		if _, err := os.Stat(filepath.Join(dir, f)); err != nil {
			t.Error(err)
		}
	}
	if fp.res != diffusion.HostCached {
		t.Errorf("residency %v after the fallback", fp.res)
	}
	// Explicit -keep-loaded: no fallback (sessionFallback is nil), the
	// error and hint are reported.
	if sessionFallback(&fakePipe{}, memPlan{}) != nil {
		t.Error("a fallback without auto")
	}
}

// streamPipe is a fakePipe that can stream its text encoder (FLUX.2).
type streamPipe struct{ fakePipe }

func (s *streamPipe) StreamHostErr() error { return nil }

// A pipeline that can stream its encoder degrades Resident -> transformer
// resident with the encoder streamed -> host-cached swap -> in turn, one
// notice per step; a plain one skips the streamed step.
func TestDegradeChainStreamedEncoder(t *testing.T) {
	sp := &streamPipe{fakePipe{res: diffusion.Resident}}
	fb := sessionFallback(sp, memPlan{auto: true, swap: true})
	var notes []string
	for range 4 {
		notes = append(notes, fb())
	}
	if fmt.Sprint(sp.sets) != fmt.Sprint([]diffusion.Residency{diffusion.StreamedEncoder, diffusion.HostCached}) {
		t.Errorf("residencies %v, want streamed-encoder then host-cached", sp.sets)
	}
	if !strings.Contains(notes[0], "keeping the transformer loaded and running the text encoder layer by layer") ||
		!strings.Contains(notes[1], "out of memory with the transformer loaded and the text encoder streamed: switching to the host-cached swap mode") ||
		notes[2] != "" || notes[3] != "" {
		t.Errorf("notices %q", notes)
	}
	fp := &fakePipe{res: diffusion.Resident}
	if n := sessionFallback(fp, memPlan{auto: true, swap: true})(); fp.res != diffusion.HostCached || !strings.Contains(n, "host-cached") {
		t.Errorf("plain pipeline: %v, %q", fp.res, n)
	}
}

// LIGHT_DEVICE_FREE_GB stands in for the device's free memory, on any
// device; without it the CPU reports none.
func TestDeviceFreeBytesEnv(t *testing.T) {
	t.Setenv("LIGHT_DEVICE_FREE_GB", "24.5")
	if b, ok := deviceFreeBytes(device.CPU()); !ok || b != int64(24.5*(1<<30)) {
		t.Errorf("LIGHT_DEVICE_FREE_GB=24.5: %d, %v", b, ok)
	}
	t.Setenv("LIGHT_DEVICE_FREE_GB", "")
	if b, ok := deviceFreeBytes(device.CPU()); ok {
		t.Errorf("CPU without the variable: %d, %v", b, ok)
	}
}

// pickResidency: both resident when they fit with the margin, else the
// transformer resident with the encoder streamed when that fits, else
// resident (the out-of-memory fallback takes over). klein-9B at FP8 on a
// 16 GB card (about 15.3 GB free) streams.
func TestPickResidency(t *testing.T) {
	const gb = 1 << 30
	b := func(g float64) int64 { return int64(g * gb) }
	k9 := diffusion.Flux2Sizes{Encoder: b(6.45), EncoderEmbed: b(1.24), EncoderLayer: b(0.193), EncoderLayers: 27, Transformer: b(9.1)}
	for _, c := range []struct {
		free float64
		want diffusion.Residency
	}{{24, diffusion.Resident}, {15.3, diffusion.StreamedEncoder}, {12.6, diffusion.StreamedEncoder}, {12, diffusion.Resident}} {
		r, note := pickResidency(int64(c.free*gb), k9)
		if r != c.want || (r == diffusion.StreamedEncoder) != (note != "") {
			t.Errorf("%.1f GB free: %v %q, want %v", c.free, r, note, c.want)
		}
		if r == diffusion.StreamedEncoder && !strings.Contains(note, "streaming the encoder's 27 layers (5.2 GB uploaded per new prompt)") {
			t.Errorf("note %q", note)
		}
	}
}

// pickResidency on a 16 GB card (about 15.3 GB free) for Z-Image-Turbo
// and FLUX 3 Image Klein (sizes from the Hub configs: Qwen3-4B / Qwen3-VL-4B
// encoders trimmed to 35 / 32 of 36 layers, 0.094 GB per FP8 layer, 0.188
// per BF16 layer, 0.724 GB BF16 embedding): FP8 transformer + FP8 encoder
// stay resident; a BF16 transformer (or a BF16 encoder) streams.
func TestPickResidencyZImageFlux3(t *testing.T) {
	const gb = 1 << 30
	b := func(g float64) int64 { return int64(g * gb) }
	enc := func(layers int, layer float64) diffusion.PipelineSizes {
		return diffusion.PipelineSizes{Encoder: b(float64(layers)*layer + 0.724), EncoderEmbed: b(0.724), EncoderLayer: b(layer), EncoderLayers: layers}
	}
	with := func(s diffusion.PipelineSizes, tr float64) diffusion.PipelineSizes { s.Transformer = b(tr); return s }
	for _, c := range []struct {
		name string
		s    diffusion.PipelineSizes
		want diffusion.Residency
	}{
		{"z-image fp8 + fp8", with(enc(35, 0.094), 5.8), diffusion.Resident},
		{"z-image fp8 + bf16 encoder", with(enc(35, 0.188), 5.8), diffusion.StreamedEncoder},
		{"z-image bf16 + fp8", with(enc(35, 0.094), 11.46), diffusion.StreamedEncoder},
		{"flux3 fp8 + fp8", with(enc(32, 0.094), 5.2), diffusion.Resident},
		{"flux3 bf16 + fp8", with(enc(32, 0.094), 10.33), diffusion.StreamedEncoder},
		{"flux3 bf16 + bf16", with(enc(32, 0.188), 10.33), diffusion.StreamedEncoder},
	} {
		if r, _ := pickResidency(b(15.3), c.s); r != c.want {
			t.Errorf("%s: %v, want %v", c.name, r, c.want)
		}
	}
}

// captureStderr runs f with os.Stderr going to a buffer.
func captureStderr(t *testing.T, f func() error) (string, error) {
	t.Helper()
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	old := os.Stderr
	os.Stderr = w
	done := make(chan string)
	go func() {
		var b bytes.Buffer
		_, _ = b.ReadFrom(r)
		done <- b.String()
	}()
	ferr := f()
	os.Stderr = old
	w.Close()
	return <-done, ferr
}

// light image's session on the tiny FLUX.2 klein pipeline with a device
// memory limit injected between "the transformer + two encoder layers" and
// "both models": it picks the transformer resident with the text encoder
// streamed, says so, and its images equal the one-shot runs (loading in
// turn); the second image, same prompt and seed 1, reuses the
// prompt embeddings (one notice), still equal to its one-shot image.
func TestImageCommandTinyFlux2StreamedSession(t *testing.T) {
	testfix.Need(t)
	tj, err := hub.Download("black-forest-labs/FLUX.2-klein-4B", "main", "tokenizer/tokenizer.json")
	if err != nil {
		t.Skip(err)
	}
	dir := testtmp.Dir(t)
	pipe := filepath.Join(dir, "pipe")
	copyTree(t, testfix.Path("../diffusion/testdata/flux2-tiny-pipe"), pipe)
	copyTree(t, filepath.Dir(tj), filepath.Join(pipe, "tokenizer"))
	layers := []int{1, 2, 3}
	sz, err := diffusion.Flux2Footprint(pipe, diffusion.Flux2LoadOptions{Storage16: true, KeepFP8: true, Layers: layers})
	if err != nil {
		t.Fatal(err)
	}
	if sz.EncoderLayers != 3 || sz.EncoderLayer == 0 || sz.Transformer == 0 || sz.Encoder <= sz.EncoderEmbed {
		t.Fatalf("footprint %+v", sz)
	}
	defer func(f func(device.Device) (int64, bool)) { deviceFreeBytes = f }(deviceFreeBytes)
	deviceFreeBytes = func(device.Device) (int64, bool) { return sz.Transformer + sz.StreamedEncoder() + planMargin, true }

	args := []string{"-device", "cpu", "-steps", "2", "-width", "64", "-height", "64", "-guidance", "3", "-text-layers", "1,2,3"}
	defer func(r io.Reader) { imageStdin = r }(imageStdin)
	imageStdin = strings.NewReader("/seed 0\na red cube on a blue table\n/seed 1\na red cube on a blue table\n/q\n")
	out := filepath.Join(dir, "s.png")
	log, err := captureStderr(t, func() error { return cmdImage(append(args, "-o", out, pipe)) })
	if err != nil {
		t.Fatalf("%v\n%s", err, log)
	}
	for _, want := range []string{"keeping the transformer loaded and streaming the encoder's 3 layers",
		"keeping the transformer loaded; the text encoder runs layer by layer"} {
		if !strings.Contains(log, want) {
			t.Errorf("no %q in:\n%s", want, log)
		}
	}
	if n := strings.Count(log, "reusing prompt embeddings"); n != 1 {
		t.Errorf("%d reuse notices, want 1:\n%s", n, log)
	}
	for i, seed := range []string{"0", "1"} {
		ref := filepath.Join(dir, "ref.png")
		if _, err := captureStderr(t, func() error {
			return cmdImage(append(args, "-seed", seed, "-o", ref, pipe, "a red cube on a blue table"))
		}); err != nil {
			t.Fatal(err)
		}
		got, want := readPNG(t, filepath.Join(dir, fmt.Sprintf("s_%03d.png", i+1))), readPNG(t, ref)
		if got.Bounds() != want.Bounds() {
			t.Fatalf("image %d: %v vs %v", i+1, got.Bounds(), want.Bounds())
		}
		for y := got.Bounds().Min.Y; y < got.Bounds().Max.Y; y++ {
			for x := got.Bounds().Min.X; x < got.Bounds().Max.X; x++ {
				if got.At(x, y) != want.At(x, y) {
					t.Fatalf("session image %d differs from the one-shot run with seed %s at (%d, %d)", i+1, seed, x, y)
				}
			}
		}
	}
}

// light image's session on the tiny Z-Image and FLUX 3 pipelines with a
// device memory limit injected between "the transformer + two encoder
// layers" and "both models": it picks the transformer resident with the
// text encoder streamed (notice and banner), its images equal the one-shot
// runs (loading in turn), and the second image (same prompt, seed 1)
// reuses the prompt embeddings.
func TestImageCommandTinyZImageFlux3StreamedSession(t *testing.T) {
	testfix.Need(t)
	zt, zerr := hub.Download("black-forest-labs/FLUX.2-klein-4B", "main", "tokenizer/tokenizer.json")
	ft, ferr := hub.Download("Qwen/Qwen3-VL-4B-Instruct", "main", "tokenizer.json")
	for _, c := range []struct {
		name, src string
		tokErr    error
		tok, dst  string // tokenizer.json and its place in the pipeline
		args      []string
		footprint func(string) (diffusion.PipelineSizes, error)
		layers    int
	}{
		{"zimage", testfix.Path("../diffusion/testdata/zimage-tiny-pipe"), zerr, zt, "tokenizer", []string{"-width", "64", "-height", "64", "-guidance", "2"},
			func(p string) (diffusion.PipelineSizes, error) {
				return diffusion.ZImageFootprint(p, diffusion.ZImageLoadOptions{Storage16: true, KeepFP8: true})
			}, 2},
		{"flux3", testfix.Path("../diffusion/testdata/flux3-tiny-pipe"), ferr, ft, "text_encoder", []string{"-width", "48", "-height", "64", "-text-layers", "0,1,2"},
			func(p string) (diffusion.PipelineSizes, error) {
				return diffusion.Flux3Footprint(p, diffusion.Flux3LoadOptions{Storage16: true, KeepFP8: true, Layers: []int{0, 1, 2}})
			}, 2},
	} {
		t.Run(c.name, func(t *testing.T) {
			if c.tokErr != nil {
				t.Skip(c.tokErr)
			}
			dir := testtmp.Dir(t)
			pipe := filepath.Join(dir, "pipe")
			copyTree(t, c.src, pipe)
			raw, err := os.ReadFile(c.tok)
			if err != nil {
				t.Fatal(err)
			}
			if err := os.MkdirAll(filepath.Join(pipe, c.dst), 0o755); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(filepath.Join(pipe, c.dst, "tokenizer.json"), raw, 0o644); err != nil {
				t.Fatal(err)
			}
			sz, err := c.footprint(pipe)
			if err != nil {
				t.Fatal(err)
			}
			if sz.EncoderLayers != c.layers || sz.EncoderLayer == 0 || sz.Transformer == 0 {
				t.Fatalf("footprint %+v", sz)
			}
			defer func(f func(device.Device) (int64, bool)) { deviceFreeBytes = f }(deviceFreeBytes)
			deviceFreeBytes = func(device.Device) (int64, bool) { return sz.Transformer + sz.StreamedEncoder() + planMargin, true }

			args := append([]string{"-device", "cpu", "-steps", "2"}, c.args...)
			defer func(r io.Reader) { imageStdin = r }(imageStdin)
			imageStdin = strings.NewReader("/seed 0\na red cube on a blue table\n/seed 1\na red cube on a blue table\n/q\n")
			out := filepath.Join(dir, "s.png")
			log, err := captureStderr(t, func() error { return cmdImage(append(args, "-o", out, pipe)) })
			if err != nil {
				t.Fatalf("%v\n%s", err, log)
			}
			for _, want := range []string{fmt.Sprintf("keeping the transformer loaded and streaming the encoder's %d layers", c.layers),
				"keeping the transformer loaded; the text encoder runs layer by layer"} {
				if !strings.Contains(log, want) {
					t.Errorf("no %q in:\n%s", want, log)
				}
			}
			if n := strings.Count(log, "reusing prompt embeddings"); n != 1 {
				t.Errorf("%d reuse notices, want 1:\n%s", n, log)
			}
			for i, seed := range []string{"0", "1"} {
				ref := filepath.Join(dir, "ref.png")
				if _, err := captureStderr(t, func() error {
					return cmdImage(append(args, "-seed", seed, "-o", ref, pipe, "a red cube on a blue table"))
				}); err != nil {
					t.Fatal(err)
				}
				got, want := readPNG(t, filepath.Join(dir, fmt.Sprintf("s_%03d.png", i+1))), readPNG(t, ref)
				if got.Bounds() != want.Bounds() {
					t.Fatalf("image %d: %v vs %v", i+1, got.Bounds(), want.Bounds())
				}
				for y := got.Bounds().Min.Y; y < got.Bounds().Max.Y; y++ {
					for x := got.Bounds().Min.X; x < got.Bounds().Max.X; x++ {
						if got.At(x, y) != want.At(x, y) {
							t.Fatalf("session image %d differs from the one-shot run with seed %s at (%d, %d)", i+1, seed, x, y)
						}
					}
				}
			}
		})
	}
}

// light image on the tiny Krea 2 pipeline: a session keeps the transformer
// and streams the text encoder when the device holds no more, and its
// images equal the one-shot runs (loading in turn, blocks streamed);
// `light convert` and -fp8; -guidance; the flags Krea 2 does not take.
func TestImageCommandTinyKrea2(t *testing.T) {
	testfix.Need(t)
	var pipe = testfix.Path("../diffusion/testdata/krea2-tiny/pipe")
	dir := testtmp.Dir(t)
	sz, err := diffusion.Krea2Footprint(pipe, diffusion.Krea2LoadOptions{Storage16: true, KeepFP8: true})
	if err != nil {
		t.Fatal(err)
	}
	if sz.EncoderLayers != 3 || sz.EncoderLayer == 0 || sz.Transformer == 0 {
		t.Fatalf("footprint %+v", sz)
	}
	defer func(f func(device.Device) (int64, bool)) { deviceFreeBytes = f }(deviceFreeBytes)
	deviceFreeBytes = func(device.Device) (int64, bool) { return sz.Transformer + sz.StreamedEncoder() + planMargin, true }
	args := []string{"-device", "cpu", "-steps", "2", "-width", "64", "-height", "48"}
	defer func(r io.Reader) { imageStdin = r }(imageStdin)
	imageStdin = strings.NewReader("/seed 0\na red cube\n/seed 1\na red cube\n/q\n")
	log, err := captureStderr(t, func() error { return cmdImage(append(args, "-o", filepath.Join(dir, "s.png"), pipe)) })
	if err != nil {
		t.Fatalf("%v\n%s", err, log)
	}
	if !strings.Contains(log, "streaming the encoder's 3 layers") || strings.Count(log, "reusing prompt embeddings") != 1 {
		t.Errorf("session log:\n%s", log)
	}
	one := func(extra ...string) (image.Image, error) {
		out := filepath.Join(dir, "one.png")
		a := append(append(append([]string{}, args...), extra...), "-o", out, pipe, "a red cube")
		if log, err := captureStderr(t, func() error { return cmdImage(a) }); err != nil {
			return nil, fmt.Errorf("%w\n%s", err, log)
		}
		return readPNG(t, out), nil
	}
	same := func(a, b image.Image) bool {
		for y := a.Bounds().Min.Y; y < a.Bounds().Max.Y; y++ {
			for x := a.Bounds().Min.X; x < a.Bounds().Max.X; x++ {
				if a.At(x, y) != b.At(x, y) {
					return false
				}
			}
		}
		return a.Bounds() == b.Bounds()
	}
	run := func(extra ...string) image.Image {
		t.Helper()
		im, err := one(extra...)
		if err != nil {
			t.Fatal(err)
		}
		return im
	}
	base := run("-seed", "0")
	if !same(readPNG(t, filepath.Join(dir, "s_001.png")), base) || !same(readPNG(t, filepath.Join(dir, "s_002.png")), run("-seed", "1")) {
		t.Error("the session's images differ from the one-shot ones")
	}
	if !same(run("-seed", "0", "-stream"), base) || !same(run("-seed", "0", "-guidance", "-1"), base) {
		t.Error("streamed blocks or guidance off give another image")
	}
	if same(run("-seed", "0", "-guidance", "3", "-negative", "blurry"), base) {
		t.Error("-guidance 3 changes nothing")
	}
	if same(run("-seed", "0", "-lora", testfix.Path("../diffusion/testdata/krea2-tiny/lora.peft.safetensors")+":0.7"), base) {
		t.Error("-lora changes nothing")
	}
	conv := filepath.Join(dir, "conv")
	t.Setenv("LIGHT_CONVERTED_DIRS", conv)
	for _, c := range []string{"transformer", "text-encoder"} {
		if log, err := captureStderr(t, func() error {
			return cmdConvert([]string{"-component", c, "-o", filepath.Join(conv, c), pipe})
		}); err != nil {
			t.Fatalf("%v\n%s", err, log)
		}
	}
	if same(run("-seed", "0", "-fp8"), base) {
		t.Error("-fp8 changes nothing")
	}
	for _, bad := range [][]string{{"-image", filepath.Join(dir, "one.png")}, {"-text-layers", "1,2"}} {
		if _, err := one(bad...); err == nil {
			t.Errorf("%v was accepted", bad)
		}
	}
}

// qwen21TinyPipe is the tiny Qwen-Image 2.1 pipeline with the release's
// tokenizer (skipped when it is neither cached nor downloadable).
func qwen21TinyPipe(t *testing.T) string {
	t.Helper()
	tj, err := hub.Download("Qwen/Qwen-Image-2.1", "main", "processor/tokenizer.json")
	if err != nil {
		t.Skip(err)
	}
	raw, err := os.ReadFile(tj)
	if err != nil {
		t.Fatal(err)
	}
	pipe := filepath.Join(testtmp.Dir(t), "pipe")
	copyTree(t, testfix.Path("../diffusion/testdata/qwenimage21-tiny-pipe"), pipe)
	if err := os.MkdirAll(filepath.Join(pipe, "processor"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(pipe, "processor", "tokenizer.json"), raw, 0o644); err != nil {
		t.Fatal(err)
	}
	return pipe
}

// qwen21TinyLoRA writes a LoRA on the tiny transformer's first to_q.
func qwen21TinyLoRA(t *testing.T, dir string) string {
	t.Helper()
	ts := map[string]*tensor.Tensor{}
	for name, dims := range map[string][]int{"lora_A": {2, 32}, "lora_B": {32, 2}} {
		v := make([]float32, 64)
		for i := range v {
			v[i] = float32(i%5) * 0.2
		}
		x, err := tensor.New(v, dims, device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		ts["transformer.transformer_blocks.0.attn.to_q."+name+".weight"] = x
	}
	path := filepath.Join(dir, "lora.safetensors")
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := safetensors.Write(f, ts, nil); err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	return path
}

// light image on the tiny Qwen-Image 2.1 pipeline: a session streams the
// text encoder when the device holds no more and makes the one-shot runs'
// images, -fp8 finds what light convert leaves, few steps with a LoRA, and
// -image is a reference image but for -strength.
func TestImageCommandTinyQwenImage21(t *testing.T) {
	testfix.Need(t)
	pipe, dir := qwen21TinyPipe(t), testtmp.Dir(t)
	sz, err := diffusion.QwenImage21Footprint(pipe, diffusion.QwenImage21LoadOptions{Storage16: true, KeepFP8: true})
	if err != nil {
		t.Fatal(err)
	}
	if sz.EncoderLayers != 3 || sz.EncoderLayer == 0 || sz.Transformer == 0 {
		t.Fatalf("footprint %+v", sz)
	}
	defer func(f func(device.Device) (int64, bool)) { deviceFreeBytes = f }(deviceFreeBytes)
	deviceFreeBytes = func(device.Device) (int64, bool) { return sz.Transformer + sz.StreamedEncoder() + planMargin, true }
	args := []string{"-device", "cpu", "-steps", "2", "-width", "64", "-height", "64"}
	defer func(r io.Reader) { imageStdin = r }(imageStdin)
	imageStdin = strings.NewReader("/seed 0\na red cube\n/seed 1\na red cube\n/q\n")
	log, err := captureStderr(t, func() error { return cmdImage(append(args, "-o", filepath.Join(dir, "s.png"), pipe)) })
	if err != nil {
		t.Fatalf("%v\n%s", err, log)
	}
	if !strings.Contains(log, "streaming the encoder's 3 layers") || strings.Count(log, "reusing prompt embeddings") != 1 {
		t.Errorf("session log:\n%s", log)
	}
	one := func(extra ...string) ([]byte, string, error) {
		out := filepath.Join(dir, "one.png")
		a := append(append(append([]string{}, args...), extra...), "-o", out, pipe, "a red cube")
		log, err := captureStderr(t, func() error { return cmdImage(a) })
		if err != nil {
			return nil, log, err
		}
		raw, err := os.ReadFile(out)
		return raw, log, err
	}
	run := func(extra ...string) []byte {
		t.Helper()
		im, log, err := one(extra...)
		if err != nil {
			t.Fatalf("%v: %v\n%s", extra, err, log)
		}
		return im
	}
	base := run("-seed", "0")
	for i, want := range [][]byte{base, run("-seed", "1")} {
		got, err := os.ReadFile(filepath.Join(dir, fmt.Sprintf("s_%03d.png", i+1)))
		if err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(got, want) {
			t.Errorf("the session's image %d differs from the one-shot one", i+1)
		}
	}
	if bytes.Equal(run("-seed", "0", "-true-cfg", "3", "-negative", "blurry"), base) {
		t.Error("-true-cfg 3 changes nothing")
	}
	const hint = "add -no-shift-terminal"
	lora := []string{"-seed", "0", "-lora", qwen21TinyLoRA(t, dir)}
	withLora, log, err := one(lora...)
	if err != nil || bytes.Equal(withLora, base) || !strings.Contains(log, hint) {
		t.Errorf("a LoRA at 2 steps: %v, same image %v\n%s", err, bytes.Equal(withLora, base), log)
	}
	noTerminal, log, err := one(append(lora, "-no-shift-terminal")...)
	if err != nil || bytes.Equal(noTerminal, withLora) || strings.Contains(log, hint) {
		t.Errorf("-no-shift-terminal: %v, same image %v\n%s", err, bytes.Equal(noTerminal, withLora), log)
	}
	conv := filepath.Join(dir, "conv")
	t.Setenv("LIGHT_CONVERTED_DIRS", conv)
	for _, c := range []string{"transformer", "text-encoder"} {
		if log, err := captureStderr(t, func() error {
			return cmdConvert([]string{"-component", c, "-o", filepath.Join(conv, c), pipe})
		}); err != nil {
			t.Fatalf("%v\n%s", err, log)
		}
	}
	fp8 := run("-seed", "0", "-fp8")
	if bytes.Equal(fp8, base) {
		t.Error("-fp8 changes nothing")
	}
	if !bytes.Equal(run("-seed", "0", "-transformer", filepath.Join(conv, "transformer"), "-text-encoder", filepath.Join(conv, "text-encoder"), "-stream-encoder"), fp8) {
		t.Error("the folders named, with a streamed encoder, give another image than -fp8")
	}
	ref := testfix.Path("../diffusion/testdata/qwenimage21-tiny/ref")
	edit := run("-seed", "0", "-output-resolution", "256", "-image", ref+"1.png")
	if bytes.Equal(edit, base) || bytes.Equal(run("-seed", "0", "-output-resolution", "256", "-image", ref+"1.png", "-image", ref+"2.png"), edit) {
		t.Error("a reference image changes nothing")
	}
	if e := run("-seed", "0", "-fp8", "-output-resolution", "256", "-image", ref+"1.png"); bytes.Equal(e, edit) || bytes.Equal(e, fp8) {
		t.Error("-fp8 with a reference image: not an edit of its own")
	}
	if i2i := run("-seed", "0", "-image", ref+"1.png", "-strength", "0.5"); bytes.Equal(i2i, base) || bytes.Equal(i2i, edit) {
		t.Error("-strength does not make the image the init image")
	}
	if _, _, err := one("-strength", "0.6", "-image", ref+"1.png", "-image", ref+"2.png"); err == nil {
		t.Error("two init images were accepted")
	}
	if _, _, err := one("-text-layers", "1,2"); err == nil {
		t.Error("-text-layers was accepted")
	}
	if _, _, err := one("-transformer", filepath.Join(dir, "none.safetensors")); err == nil {
		t.Error("a missing -transformer file was accepted")
	}
}

// light image on the tiny MiniMax-H3-Image pipeline: a session makes the
// one-shot run's image and encodes an unchanged prompt once, -fp8 finds the
// folders light convert leaves, and what the model does not take is refused.
func TestImageCommandTinyMiniMaxH3Image(t *testing.T) {
	testfix.Need(t)
	dir := testtmp.Dir(t)
	pipe, lib := filepath.Join(dir, "pipe"), filepath.Join(dir, "lib")
	copyTree(t, testfix.Path("../diffusion/testdata/minimax-h3-image-tiny/pipe"), pipe)
	t.Setenv("LIGHT_MODELS_DIR", lib)
	t.Setenv("LIGHT_CONVERTED_DIRS", filepath.Join(lib, "converted"))
	args := []string{"-device", "cpu", "-width", "96", "-height", "64", "-min-area", "1024"}
	one := func(extra ...string) (image.Image, string, error) {
		out := filepath.Join(dir, "one.png")
		a := append(append(append([]string{}, args...), extra...), "-o", out, pipe, "a red cube")
		log, err := captureStderr(t, func() error { return cmdImage(a) })
		if err != nil {
			return nil, log, err
		}
		return readPNG(t, out), log, nil
	}
	same := func(a, b image.Image) bool { return reflect.DeepEqual(a, b) }
	base, log, err := one()
	if err != nil {
		t.Fatalf("%v\n%s", err, log)
	}
	if b := base.Bounds(); b.Dx() != 96 || b.Dy() != 64 || !strings.Contains(log, "not licensed for use in the EU") || !strings.Contains(log, "step 6") {
		t.Errorf("size %v, log:\n%s", b, log)
	}
	refs := []string{"-image", testfix.Path("../diffusion/testdata/minimax-h3-image-tiny/image1.png"), "-image", testfix.Path("../diffusion/testdata/minimax-h3-image-tiny/image2.png")}
	if im, log, err := one(refs...); err != nil || same(im, base) {
		t.Errorf("-image changes nothing (%v)\n%s", err, log)
	}
	if im, log, err := one("-stream", "-stream-encoder", "-keep-loaded"); err != nil || !same(im, base) {
		t.Errorf("streamed: another image (%v)\n%s", err, log)
	}
	defer func(r io.Reader) { imageStdin = r }(imageStdin)
	imageStdin = strings.NewReader("/seed 1\na red cube\n/seed 0\na red cube\n/q\n")
	log, err = captureStderr(t, func() error { return cmdImage(append(args, "-o", filepath.Join(dir, "s.png"), pipe)) })
	if err != nil {
		t.Fatalf("%v\n%s", err, log)
	}
	if !same(readPNG(t, filepath.Join(dir, "s_002.png")), base) || same(readPNG(t, filepath.Join(dir, "s_001.png")), base) || strings.Count(log, "reusing prompt embeddings") != 1 {
		t.Errorf("session:\n%s", log)
	}
	if log, err := captureStderr(t, func() error { return cmdConvert([]string{"-component", "all", pipe}) }); err != nil {
		t.Fatalf("%v\n%s", err, log)
	}
	im, log, err := one("-fp8")
	if err != nil || strings.Count(log, "matched by source") != 2 || same(im, base) {
		t.Errorf("-fp8: %v\n%s", err, log)
	}
	for _, bad := range [][]string{{"-guidance", "3"}, {"-negative", "x"}, {"-steps", "8"}, {"-strength", "0.5"}, {"-text-layers", "3"}, {"-lora", testfix.Path("../diffusion/testdata/krea2-tiny/lora.orig.safetensors")}} {
		if _, _, err := one(bad...); err == nil {
			t.Errorf("%v was accepted", bad)
		}
	}
	if err := cmdVideo([]string{"-device", "cpu", pipe, "a red cube"}); err == nil || !strings.Contains(err.Error(), "light image") {
		t.Errorf("light video: %v", err)
	}
}

// light image on the tiny Ming-Image checkpoint: an RGBA image of the size
// asked for, a prompt from a file, a session that encodes an unchanged prompt
// once, -fp8 with the folders light convert leaves, and the refusals.
func TestImageCommandTinyMingImage(t *testing.T) {
	testfix.Need(t)
	dir := testtmp.Dir(t)
	repo, lib := filepath.Join(dir, "repo"), filepath.Join(dir, "lib")
	copyTree(t, testfix.Path("../diffusion/testdata/ming-image-tiny/repo"), repo)
	t.Setenv("LIGHT_MODELS_DIR", lib)
	t.Setenv("LIGHT_CONVERTED_DIRS", filepath.Join(lib, "converted"))
	args := []string{"-device", "cpu", "-width", "96", "-height", "32", "-steps", "2"}
	one := func(prompt string, extra ...string) (image.Image, string, error) {
		out := filepath.Join(dir, "one.png")
		a := append(append(append([]string{}, args...), extra...), "-o", out, repo, prompt)
		log, err := captureStderr(t, func() error { return cmdImage(a) })
		if err != nil {
			return nil, log, err
		}
		return readPNG(t, out), log, nil
	}
	same := func(a, b image.Image) bool { return reflect.DeepEqual(a, b) }
	const prompt = `{"title": "Focus"}`
	base, log, err := one(prompt)
	if err != nil {
		t.Fatalf("%v\n%s", err, log)
	}
	if b := base.Bounds(); b.Dx() != 96 || b.Dy() != 32 || !strings.Contains(log, "step 2") {
		t.Errorf("size %v, log:\n%s", b, log)
	}
	if _, ok := base.(*image.NRGBA); !ok {
		t.Errorf("the PNG is %T, want one with alpha", base)
	}
	file := filepath.Join(dir, "prompt.json")
	if err := os.WriteFile(file, []byte(prompt), 0o644); err != nil {
		t.Fatal(err)
	}
	defer func(r io.Reader) { imageStdin = r }(imageStdin)
	imageStdin = strings.NewReader("/seed 1\n" + prompt + "\n/seed 0\n" + file + "\n/q\n")
	log, err = captureStderr(t, func() error { return cmdImage(append(args, "-keep-loaded", "-o", filepath.Join(dir, "s.png"), repo)) })
	if err != nil {
		t.Fatalf("%v\n%s", err, log)
	}
	if !same(readPNG(t, filepath.Join(dir, "s_002.png")), base) || same(readPNG(t, filepath.Join(dir, "s_001.png")), base) || strings.Count(log, "reusing prompt embeddings") != 1 {
		t.Errorf("session:\n%s", log)
	}
	if log, err := captureStderr(t, func() error { return cmdConvert([]string{"-component", "all", repo}) }); err != nil {
		t.Fatalf("%v\n%s", err, log)
	}
	im, log, err := one(file, "-fp8")
	if err != nil || strings.Count(log, "matched by source") != 2 || same(im, base) {
		t.Errorf("-fp8: %v\n%s", err, log)
	}
	for _, bad := range [][]string{{"-image", testfix.Path("../diffusion/testdata/minimax-h3-image-tiny/image1.png")}, {"-negative", "x"}, {"-strength", "0.5"}, {"-mask", "x.png"},
		{"-text-layers", "3"}, {"-stream"}, {"-host-cache"}, {"-control", "x.png"}, {"-height", "960"},
		{"-lora", testfix.Path("../diffusion/testdata/krea2-tiny/lora.orig.safetensors")}} {
		if _, _, err := one(prompt, bad...); err == nil {
			t.Errorf("%v was accepted", bad)
		}
	}
	if err := cmdConvert([]string{"-component", "text-encoder", "-gguf", "q8_0", repo}); err == nil || !strings.Contains(err.Error(), "Ming-Image") {
		t.Errorf("-gguf: %v", err)
	}
}

// light image on the tiny Qwen-Image-Edit-2509 pipeline: two -image files
// edited with true CFG into a picture of the asked size; no -image and
// -strength are refused.
func TestImageCommandTinyQwenImageEdit(t *testing.T) {
	testfix.Need(t)
	tj, err := hub.Download("Qwen/Qwen-Image-Edit-2509", "main", "processor/tokenizer.json")
	if err != nil {
		t.Skip(err)
	}
	raw, err := os.ReadFile(tj)
	if err != nil {
		t.Fatal(err)
	}
	pipe, dir := filepath.Join(testtmp.Dir(t), "pipe"), testtmp.Dir(t)
	copyTree(t, testfix.Path("../diffusion/testdata/qwenimage-edit-tiny-pipe"), pipe)
	if err := os.WriteFile(filepath.Join(pipe, "processor", "tokenizer.json"), raw, 0o644); err != nil {
		t.Fatal(err)
	}
	out := filepath.Join(dir, "edit.png")
	base := []string{"-device", "cpu", "-steps", "2", "-width", "64", "-height", "48", "-seed", "3", "-o", out}
	ims := []string{"-image", "../diffusion/testdata/edit-a.png", "-image", "../diffusion/testdata/edit-b.png"}
	a := append(append(append([]string{}, base...), ims...), "-true-cfg", "4", pipe, "put the stripes of picture 2 on picture 1")
	if log, err := captureStderr(t, func() error { return cmdImage(a) }); err != nil {
		t.Fatalf("%v\n%s", err, log)
	}
	f, err := os.Open(out)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	img, _, err := image.Decode(f)
	if err != nil {
		t.Fatal(err)
	}
	if b := img.Bounds(); b.Dx() != 64 || b.Dy() != 48 {
		t.Errorf("edited image %v, want 64x48", b)
	}
	if err := cmdImage(append(append([]string{}, base...), pipe, "no image")); err == nil || !strings.Contains(err.Error(), "1 to 3 -image") {
		t.Errorf("no -image: %v", err)
	}
	a = append(append(append([]string{}, base...), ims[:2]...), "-strength", "0.5", pipe, "x")
	if err := cmdImage(a); err == nil || !strings.Contains(err.Error(), "-strength") {
		t.Errorf("-strength: %v", err)
	}
	// A few-step LoRA on its schedule (Lightning's recipe).
	lout := filepath.Join(dir, "lora.png")
	a = []string{"-device", "cpu", "-width", "64", "-height", "48", "-seed", "3", "-o", lout,
		"-lora", "../diffusion/testdata/qwenimage-edit-tiny-lora.safetensors", "-steps", "2", "-true-cfg", "1", "-shift", "3", "-no-shift-terminal"}
	a = append(append(a, ims...), pipe, "put the stripes of picture 2 on picture 1")
	if log, err := captureStderr(t, func() error { return cmdImage(a) }); err != nil {
		t.Fatalf("lora: %v\n%s", err, log)
	}
	if _, err := os.Stat(lout); err != nil {
		t.Errorf("lora: %v", err)
	}
	if err := cmdImage(append(append([]string{}, base...), "-shift", "3", testfix.Path("../diffusion/testdata/flux-fill-tiny-pipe"), "x")); err == nil || !strings.Contains(err.Error(), "-shift") {
		t.Errorf("-shift on another pipeline: %v", err)
	}
}
