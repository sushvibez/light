package models

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"image"
	_ "image/png"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/tensor"
)

// ink2RealCase is one case of scripts/verify/ref_inkling2_real.py's ref.json.
type ink2RealCase struct {
	IDs        []int64   `json:"ids"`
	Greedy     []int64   `json:"greedy"`
	GreedyText string    `json:"greedy_text"`
	Margins    []float64 `json:"margins"`
	Grid       []int     `json:"grid"`
	ImageToken int       `json:"image_token"`
}

func ink2ReadF32(t *testing.T, path string, n int) []float32 {
	t.Helper()
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if len(raw) != 4*n {
		t.Fatalf("%s: %d bytes, want %d floats", path, len(raw), n)
	}
	out := make([]float32, n)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[4*i:]))
	}
	return out
}

// ink2Top2 is the argmax of v and its margin over the runner-up.
func ink2Top2(v []float32) (int, float64) {
	b, s := 0, -1
	for i := 1; i < len(v); i++ {
		switch {
		case v[i] > v[b]:
			b, s = i, b
		case s < 0 || v[i] > v[s]:
			s = i
		}
	}
	return b, float64(v[b] - v[s])
}

func ink2Host(t *testing.T, x *tensor.Tensor) []float32 {
	t.Helper()
	h, err := x.To(device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	return tensor.MustSlice[float32](h)
}

// TestInkling2RealMatchesTransformers checks Inkling-2-Mini on its real
// weights (thinkingmachines/Inkling-2-Mini; NVFP4 / MXFP8 experts kept
// quantized) against transformers' Inkling2LoopForConditionalGeneration in
// float32 (scripts/verify/ref_inkling2_real.py; LIGHT_INKLING2_REF names its
// output folder, LIGHT_INKLING2_DIR the snapshot), on the ids transformers'
// chat template and processor made: a text question, and a photo with a
// question (Light's processor and vision tower, on the CPU, against the
// reference's pixel values and features). Per case: the prefill's logits
// at every position (relative RMS, top-1), then 32 greedy tokens through
// Inkling2Cache, each step's logits against the reference's while the
// tokens agree. On CUDA unless LIGHT_INKLING2_CPU=1.
//
// The CUDA prefill multiplies NVFP4 experts on the tensor cores with the
// activations rounded to BF16 (kernels/cuda/src/nvfp4.cu), a few percent off
// float32 in the logits of this model: with it only the greedy tokens are
// checked. LIGHT_NVFP4_GEMV_MAX=1000000 keeps every expert product in F32
// (the decode GEMV), and then the logits are held to float32 too.
func TestInkling2RealMatchesTransformers(t *testing.T) {
	refDir, dir := os.Getenv("LIGHT_INKLING2_REF"), os.Getenv("LIGHT_INKLING2_DIR")
	if refDir == "" || dir == "" {
		t.Skip("LIGHT_INKLING2_REF / LIGHT_INKLING2_DIR not set (scripts/verify/ref_inkling2_real.py)")
	}
	raw, err := os.ReadFile(filepath.Join(refDir, "ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	var ref struct {
		Steps int          `json:"steps"`
		Text  ink2RealCase `json:"text"`
		Image ink2RealCase `json:"image"`
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	dev := device.CPU()
	if os.Getenv("LIGHT_INKLING2_CPU") != "1" {
		if !device.CUDAAvailable() {
			t.Skip("no CUDA (LIGHT_INKLING2_CPU=1 runs on the CPU)")
		}
		if dev, err = device.CUDA(0); err != nil {
			t.Fatal(err)
		}
	}

	// Image features first, on the CPU (the tower is then dropped).
	var feats *tensor.Tensor
	{
		c := ref.Image
		v, err := LoadInkling2Vision(dir, device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		f, err := os.Open(filepath.Join(refDir, "image.png"))
		if err != nil {
			t.Fatal(err)
		}
		img, _, err := image.Decode(f)
		f.Close()
		if err != nil {
			t.Fatal(err)
		}
		tile := v.Cfg.Tile()
		pix, rows, cols := Inkling2ImagePixels(img, tile)
		if len(c.Grid) != 2 || rows != c.Grid[0] || cols != c.Grid[1] {
			t.Fatalf("image grid %dx%d, transformers %v", rows, cols, c.Grid)
		}
		want := ink2ReadF32(t, filepath.Join(refDir, "image_pixels.f32"), len(pix))
		md := ink2RealMaxDiff(pix, want)
		t.Logf("image %dx%d tokens: pixel values max diff %.3g over %d", rows, cols, md, len(pix))
		if !(md <= 1e-6) {
			t.Errorf("pixel values differ by %.3g", md)
		}
		pt, err := tensor.New(pix, []int{rows * cols, tile, tile, 3}, device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		t0 := time.Now()
		fc, err := v.Encode(pt, [][2]int{{rows, cols}})
		if err != nil {
			t.Fatal(err)
		}
		got := tensor.MustSlice[float32](fc)
		wf := ink2ReadF32(t, filepath.Join(refDir, "image_features.f32"), len(got))
		rr := ink2RelRMS(got, wf)
		t.Logf("vision features %v (%.1fs on the CPU): relative RMS %.3g, max diff %.3g", fc.Shape(), time.Since(t0).Seconds(), rr, ink2RealMaxDiff(got, wf))
		if !(rr <= 1e-4) {
			t.Errorf("features differ: relative RMS %.3g", rr)
		}
		// The reference's own features: the language model check below
		// then does not depend on the tower's float32 noise.
		if feats, err = tensor.New(wf, fc.Shape().Dims(), dev); err != nil {
			t.Fatal(err)
		}
	}

	t0 := time.Now()
	m, err := LoadInkling2(dir, dev)
	if err != nil {
		t.Fatal(err)
	}
	V := m.Cfg.Unpadded
	exact := !device.IsCUDA(dev)
	if n, err := strconv.Atoi(os.Getenv("LIGHT_NVFP4_GEMV_MAX")); err == nil && n >= 1<<16 {
		exact = true
	}
	tol := 1e-4
	if !exact {
		tol = math.Inf(1)
		t.Logf("NVFP4 prefill on the tensor cores (BF16 activations): logits reported, greedy tokens checked")
	}
	t.Logf("loaded on %v in %.1fs (%.2f GB of NVFP4 experts in pinned host memory)", dev, time.Since(t0).Seconds(), float64(NVFP4HostBytes.Load())/1e9)

	for _, cs := range []struct {
		name  string
		c     ink2RealCase
		feats *tensor.Tensor
	}{{"text", ref.Text, nil}, {"image", ref.Image, feats}} {
		t.Run(cs.name, func(t *testing.T) {
			c := cs.c
			N := len(c.IDs)
			pre := ink2ReadF32(t, filepath.Join(refDir, cs.name+"_prefill.f32"), N*V)
			steps := ink2ReadF32(t, filepath.Join(refDir, cs.name+"_steps.f32"), (ref.Steps-1)*V)
			cache := m.NewCache()
			fwd := func(ids []int64, feats *tensor.Tensor) []float32 {
				tok, err := tensor.New(ids, []int{1, len(ids)}, dev)
				if err != nil {
					t.Fatal(err)
				}
				var out *tensor.Tensor
				if feats != nil {
					out, err = m.ForwardWithImages(tok, cache, feats, c.ImageToken)
				} else {
					out, err = m.ForwardWithCache(tok, cache)
				}
				if err != nil {
					t.Fatal(err)
				}
				return ink2Host(t, out)
			}
			tp := time.Now()
			got := fwd(c.IDs, cs.feats)
			pt := time.Since(tp)
			worst, worstAt, top1, tieMiss := 0.0, 0, 0, 0
			for p := range N {
				g, w := got[p*V:(p+1)*V], pre[p*V:(p+1)*V]
				if r := ink2RelRMS(g, w); r > worst {
					worst, worstAt = r, p
				}
				gb, _ := ink2Top2(g)
				wb, wm := ink2Top2(w)
				switch {
				case gb == wb:
					top1++
				case wm < 1e-2:
					tieMiss++ // a near tie in the reference itself
				case !exact:
					t.Logf("position %d: top-1 %d, transformers %d (margin %.3g)", p, gb, wb, wm)
				default:
					t.Errorf("position %d: top-1 %d, transformers %d (margin %.3g)", p, gb, wb, wm)
				}
			}
			all := ink2RelRMS(got, pre)
			t.Logf("prefill %d tokens (%.1fs): relative RMS %.3g overall, worst %.3g at position %d; top-1 equal at %d of %d (%d near ties)",
				N, pt.Seconds(), all, worst, worstAt, top1, N, tieMiss)
			if !(worst <= tol) {
				t.Errorf("prefill logits: relative RMS up to %.3g", worst)
			}

			// Greedy decode with the cache.
			last := got[(N-1)*V:]
			var gen []int64
			stepWorst, compared := 0.0, 0
			td := time.Now()
			for j := range ref.Steps {
				b, _ := ink2Top2(last)
				gen = append(gen, int64(b))
				if int64(b) != c.Greedy[j] {
					t.Errorf("greedy token %d: %d, transformers %d (its margin %.3g)", j, b, c.Greedy[j], c.Margins[j])
					break
				}
				if j == ref.Steps-1 {
					break
				}
				last = fwd([]int64{int64(b)}, nil)
				r := ink2RelRMS(last, steps[j*V:(j+1)*V])
				stepWorst = math.Max(stepWorst, r)
				compared++
			}
			dt := time.Since(td)
			t.Logf("greedy %d tokens (%.2f tok/s with the cache): %v; decode logits over %d steps: relative RMS up to %.3g",
				len(gen), float64(len(gen))/dt.Seconds(), fmt.Sprint(gen), compared, stepWorst)
			if !(stepWorst <= tol) {
				t.Errorf("decode logits: relative RMS up to %.3g", stepWorst)
			}
		})
	}
}

// ink2RelRMS is ||got − want|| / ||want||.
func ink2RelRMS(got, want []float32) float64 {
	var d, w float64
	for i := range want {
		e := float64(got[i]) - float64(want[i])
		d += e * e
		w += float64(want[i]) * float64(want[i])
	}
	if w == 0 {
		return math.Sqrt(d)
	}
	return math.Sqrt(d / w)
}

func ink2RealMaxDiff(got, want []float32) float64 {
	md := 0.0
	for i := range got {
		d := math.Abs(float64(got[i] - want[i]))
		if d != d {
			return math.Inf(1)
		}
		md = math.Max(md, d)
	}
	return md
}
