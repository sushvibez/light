package models

import (
	"math"
	"path/filepath"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// The tiny random Haru of scripts/verify/ref_haru.py (the release's
// HaruModel with small sizes: a 4-layer Qwen3.5 backbone, a 12-sample
// codec frame, an 8-dim latent) and the release's own outputs in float32
// on CPU: codec encode and decode, the MeanFlow head, and two greedy
// sessions replayed with the reference's normal draws.

func haruTinyRef(t *testing.T) (*Haru, map[string][]float32) {
	t.Helper()
	dir := filepath.Join("testdata", "haru-tiny")
	m, err := LoadHaru(dir, device.CPU(), dtype.F32)
	if err != nil {
		t.Fatal(err)
	}
	raw, _, err := safetensors.LoadFiles([]string{filepath.Join(dir, "ref.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	ref := map[string][]float32{}
	for k, v := range raw {
		c, err := ops.Cast(v, dtype.F32)
		if err == nil {
			c, err = c.Contiguous()
		}
		if err != nil {
			t.Fatal(err)
		}
		ref[k] = tensor.MustSlice[float32](c)
	}
	return m, ref
}

func haruMaxDiff(a, b []float32) float64 {
	var d float64
	for i := range b {
		d = math.Max(d, math.Abs(float64(a[i])-float64(b[i])))
	}
	return d
}

func haruClose(t *testing.T, what string, got, want []float32, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: %d values, want %d", what, len(got), len(want))
	}
	d := haruMaxDiff(got, want)
	t.Logf("%s: max diff %.2e", what, d)
	if d > tol || math.IsNaN(d) {
		t.Errorf("%s: max diff %.3g > %.3g", what, d, tol)
	}
}

func TestHaruTinyMatchesRelease(t *testing.T) {
	m, ref := haruTinyRef(t)
	F := m.Cfg.FrameSamples
	mean, _, err := m.Codec.Encode(ref["codec_in"], nil)
	if err != nil {
		t.Fatal(err)
	}
	haruClose(t, "codec encode (partial last frame)", mean, ref["codec_mean"], 1e-5)
	// Frame by frame from a zero state: the same as the whole clip.
	in := ref["codec_in"][:5*F]
	st, _ := m.Codec.NewEncoderState()
	var streamed []float32
	for f := range 5 {
		var y []float32
		if y, st, err = m.Codec.Encode(in[f*F:(f+1)*F], st); err != nil {
			t.Fatal(err)
		}
		streamed = append(streamed, y...)
	}
	haruClose(t, "codec encode streamed", streamed, ref["codec_mean"][:5*m.Cfg.LatentDim], 1e-5)
	out, _, err := m.Codec.Decode(ref["dec_in"], nil)
	if err != nil {
		t.Fatal(err)
	}
	haruClose(t, "codec decode", out, ref["dec_out"], 1e-5)
	ds, _ := m.Codec.NewDecoderState()
	D := m.Cfg.LatentDim
	var dec []float32
	for f := range 5 {
		var y []float32
		if y, ds, err = m.Codec.Decode(ref["dec_in"][f*D:(f+1)*D], ds); err != nil {
			t.Fatal(err)
		}
		dec = append(dec, y...)
	}
	haruClose(t, "codec decode streamed", dec, ref["dec_out"], 1e-5)

	hid, err := tensor.New(ref["head_hidden"], []int{1, 64}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	z, err := m.SampleHead(hid, ref["head_noise"], 1.5)
	if err != nil {
		t.Fatal(err)
	}
	haruClose(t, "meanflow head", z, ref["head_out"], 1e-5)

	for _, s := range []struct {
		name  string
		first bool
	}{{"ref", false}, {"first", true}} {
		t.Run(s.name, func(t *testing.T) {
			gauss := ref[s.name+"_gauss"]
			o := DefaultHaruOptions()
			o.Temperature = 0
			o.SpeakFirst = s.first
			o.Gauss = func(n int) []float32 {
				if n > len(gauss) {
					return nil
				}
				v := gauss[:n]
				gauss = gauss[n:]
				return v
			}
			sess := m.NewSession("", ref[s.name+"_ref_audio"], o)
			user := ref[s.name+"_user"]
			fr, err := sess.Start()
			if err != nil {
				t.Fatal(err)
			}
			if want := int(ref[s.name+"_prompt_len"][0]); sess.PromptLength != want {
				t.Fatalf("prompt length %d, want %d", sess.PromptLength, want)
			}
			frames := []HaruFrame{fr}
			for i := range 8 {
				if fr, err = sess.Step(user[i*F : (i+1)*F]); err != nil {
					t.Fatal(err)
				}
				frames = append(frames, fr)
			}
			if len(gauss) != 0 {
				t.Errorf("%d normal draws left over", len(gauss))
			}
			var toks, lats, audio []float32
			for _, f := range frames {
				toks = append(toks, float32(f.Token))
				lats = append(lats, f.Latent...)
				audio = append(audio, f.Audio...)
			}
			for i, w := range ref[s.name+"_tokens"] {
				if toks[i] != w {
					t.Errorf("frame %d token %v, want %v", i, toks[i], w)
				}
			}
			haruClose(t, "latents", lats, ref[s.name+"_latents"], 1e-4)
			haruClose(t, "audio", audio, ref[s.name+"_audio"], 1e-4)
		})
	}
}

func TestHaruDRYPenalties(t *testing.T) {
	// dry_penalties on [1 2 3 1 2]: the last token 2 followed 1 2 at
	// position 1, so 3 would extend a repeat of length 2.
	p := haruDRYPenalties([]int64{1, 2, 3, 1, 2}, DefaultHaruDRY)
	if len(p) != 1 || math.Abs(p[3]-0.8*1.75) > 1e-12 {
		t.Fatalf("penalties %v", p)
	}
}

func TestHaruTopK(t *testing.T) {
	l := []float32{0.5, 2, -1, 2, 7, 0.5, 3}
	got := haruTopK(l, 4)
	want := []int{4, 6, 1, 3}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("top-4 %v, want %v", got, want)
		}
	}
	if all := haruTopK(l, 0); len(all) != len(l) || all[0] != 4 || all[6] != 2 {
		t.Fatalf("all %v", all)
	}
}
