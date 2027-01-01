package models

import (
	"encoding/json"
	"image"
	"image/png"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// The temporal upscaler on the released checkpoints against TecoGAN-
// PyTorch's own code. LIGHT_TECOGAN_REF names a folder with ref.json, which
// lists per model its weights, the Vid4 low-resolution sequences, the
// release's test-script outputs (bash test.sh, reflect padding of 5
// frames) and a teacher-forced step from scripts/verify/
// ref_tecogan_real.py stage. Bars: the step's motion within 1e-3 of its
// range and the output within 2e-3; the free run over every Vid4 frame,
// rounded to 8 bits, at least 40 dB PSNR (RGB) from the release's output
// on each frame and 45 dB over all frames. LIGHT_TECOGAN_DEVICE picks cpu
// (default), cuda or webgpu; LIGHT_TECOGAN_MODELS and LIGHT_TECOGAN_SEQS
// (comma lists) pick models and sequences; LIGHT_TECOGAN_CONV16=f16 or
// bf16 runs SetConv16 (CUDA), against the same bars. Light's frames go to
// <ref>/light/<model>/.
func TestTemporalUpscalerRealMatchesRelease(t *testing.T) {
	dir := os.Getenv("LIGHT_TECOGAN_REF")
	if dir == "" {
		t.Skip("LIGHT_TECOGAN_REF not set")
	}
	raw, err := os.ReadFile(filepath.Join(dir, "ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	var meta struct {
		Models []struct{ Name, Weights, LR, Results, Stage string }
	}
	if err := json.Unmarshal(raw, &meta); err != nil {
		t.Fatal(err)
	}
	dev := device.CPU()
	switch os.Getenv("LIGHT_TECOGAN_DEVICE") {
	case "cuda":
		if dev, err = device.CUDA(0); err != nil {
			t.Fatal(err)
		}
	case "webgpu":
		if dev, err = device.WebGPU(0); err != nil {
			t.Fatal(err)
		}
	}
	pick := func(env, name string) bool {
		v := os.Getenv(env)
		return v == "" || slices.Contains(strings.Split(v, ","), name)
	}
	for _, m := range meta.Models {
		if !pick("LIGHT_TECOGAN_MODELS", m.Name) {
			continue
		}
		t.Run(m.Name, func(t *testing.T) {
			u, err := LoadTemporalUpscaler(m.Name, m.Weights, dev)
			if err != nil {
				t.Fatal(err)
			}
			switch os.Getenv("LIGHT_TECOGAN_CONV16") {
			case "f16":
				err = u.SetConv16(dtype.F16)
			case "bf16":
				err = u.SetConv16(dtype.BF16)
			}
			if err != nil {
				t.Fatal(err)
			}
			if m.Stage != "" {
				tecoRealStage(t, u, filepath.Join(dir, m.Stage))
			}
			seqs, err := os.ReadDir(m.LR)
			if err != nil {
				t.Fatal(err)
			}
			var sumSq, n float64
			worst, frames := math.Inf(1), 0
			var took time.Duration
			for _, s := range seqs {
				if !s.IsDir() || !pick("LIGHT_TECOGAN_SEQS", s.Name()) {
					continue
				}
				names := tecoPNGs(t, filepath.Join(m.LR, s.Name()))
				// The test script names its outputs after the ground-truth
				// frames (the BI inputs are numbered differently): match by
				// position.
				outNames := tecoPNGs(t, filepath.Join(m.Results, s.Name()))
				if len(outNames) != len(names) {
					t.Fatalf("%s: %d frames in, %d from the release", s.Name(), len(names), len(outNames))
				}
				out := filepath.Join(dir, "light", m.Name, s.Name())
				if err := os.MkdirAll(out, 0o755); err != nil {
					t.Fatal(err)
				}
				u.Reset()
				order, warm := TemporalReflectPad(5, len(names))
				seqSq, seqN, seqWorst := 0.0, 0.0, math.Inf(1)
				for k, i := range order {
					img := tecoReadPNG(t, filepath.Join(m.LR, s.Name(), names[i]))
					t0 := time.Now()
					got, err := u.NextImage(img)
					if err != nil {
						t.Fatal(err)
					}
					took += time.Since(t0)
					if k < warm {
						continue
					}
					want := tecoReadPNG(t, filepath.Join(m.Results, s.Name(), outNames[i]))
					sq, cnt := tecoSqDiff(t, got, want)
					p := tecoPSNR(sq / cnt)
					seqWorst = math.Min(seqWorst, p)
					seqSq, seqN = seqSq+sq, seqN+cnt
					f, err := os.Create(filepath.Join(out, outNames[i]))
					if err != nil {
						t.Fatal(err)
					}
					if err := png.Encode(f, got); err != nil {
						t.Fatal(err)
					}
					f.Close()
				}
				t.Logf("%s: %d frames, %.2f dB over the sequence, worst frame %.2f dB", s.Name(), len(names), tecoPSNR(seqSq/seqN), seqWorst)
				sumSq, n, frames = sumSq+seqSq, n+seqN, frames+len(order)
				worst = math.Min(worst, seqWorst)
			}
			all := tecoPSNR(sumSq / n)
			t.Logf("%s on %v: all frames %.2f dB from the release's output, worst %.2f dB; %.1f ms a frame (with warm-up frames, host conversion included)",
				m.Name, dev, all, worst, float64(took.Milliseconds())/float64(frames))
			if worst < 40 || all < 45 {
				t.Errorf("%s: %.2f dB over all frames (bar 45), worst frame %.2f dB (bar 40)", m.Name, all, worst)
			}
		})
	}
}

func tecoRealStage(t *testing.T, u *TemporalUpscaler, path string) {
	ref, _, err := safetensors.LoadFiles([]string{path}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	in := func(name string) *tensor.Tensor {
		x, err := ref[name].To(u.Dev)
		if err != nil {
			t.Fatal(err)
		}
		return x
	}
	cmp := func(name string, got *tensor.Tensor, rel float64) {
		g, err := got.To(device.CPU())
		if err == nil {
			g, err = g.Contiguous()
		}
		if err != nil {
			t.Fatal(err)
		}
		if !g.Shape().Equal(ref[name].Shape()) {
			t.Fatalf("%s: shape %v, want %v", name, g.Shape(), ref[name].Shape())
		}
		gv, wv := tensor.MustSlice[float32](g), tensor.MustSlice[float32](ref[name])
		md, ma, ms := 0.0, 0.0, 0.0
		for i := range gv {
			d := math.Abs(float64(gv[i] - wv[i]))
			md, ms = math.Max(md, d), ms+d
			ma = math.Max(ma, math.Abs(float64(wv[i])))
		}
		t.Logf("teacher-forced %s: max diff %.3g, mean %.3g (max |ref| %.3g)", name, md, ms/float64(len(gv)), ma)
		if md > rel*ma {
			t.Errorf("%s differs by %.3g, bar %.3g", name, md, rel*ma)
		}
	}
	cur, prev, hrPrev := in("cur"), in("prev"), in("hr_prev")
	f, err := u.Flow(cur, prev)
	if err != nil {
		t.Fatal(err)
	}
	cmp("flow", f, 1e-3)
	hr, err := u.Step(cur, prev, hrPrev)
	if err != nil {
		t.Fatal(err)
	}
	cmp("hr", hr, 2e-3)
}

func tecoPNGs(t *testing.T, d string) []string {
	es, err := os.ReadDir(d)
	if err != nil {
		t.Fatal(err)
	}
	var out []string
	for _, e := range es {
		if strings.HasSuffix(e.Name(), ".png") {
			out = append(out, e.Name())
		}
	}
	slices.Sort(out)
	return out
}

func tecoReadPNG(t *testing.T, p string) image.Image {
	f, err := os.Open(p)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	img, err := png.Decode(f)
	if err != nil {
		t.Fatalf("%s: %v", p, err)
	}
	return img
}

// tecoSqDiff is the summed squared 8-bit RGB difference and the count.
func tecoSqDiff(t *testing.T, got *image.RGBA, want image.Image) (float64, float64) {
	b := want.Bounds()
	if got.Bounds().Dx() != b.Dx() || got.Bounds().Dy() != b.Dy() {
		t.Fatalf("output %v, release %v", got.Bounds(), b)
	}
	sq := 0.0
	for y := range b.Dy() {
		for x := range b.Dx() {
			r, g, bb, _ := want.At(b.Min.X+x, b.Min.Y+y).RGBA()
			p := got.Pix[(y*b.Dx()+x)*4:]
			for c, w := range []uint32{r >> 8, g >> 8, bb >> 8} {
				d := float64(p[c]) - float64(w)
				sq += d * d
			}
		}
	}
	return sq, float64(3 * b.Dx() * b.Dy())
}

func tecoPSNR(mse float64) float64 {
	if mse == 0 {
		return math.Inf(1)
	}
	return 10 * math.Log10(255*255/mse)
}
