package models

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"testing"
	"time"

	laudio "github.com/sushvibez/light/audio"
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// TestHaruRealMatchesRelease compares Light with the release's code on the
// real higurashi-ai/Haru-4B (scripts/verify/ref_haru_real.py): HARU_DIR is
// the checkpoint, HARU_REF the reference's output for HARU_DTYPE (f32 or
// bf16; the release's own run in that dtype on CUDA). Per stage: the codec
// on the voice reference, the card's tokens, every backbone pass
// teacher-forced on the release's inputs (hidden state, logits, argmax),
// the MeanFlow head on the release's hidden states and noise, the codec
// stream on the user's frames and the release's latents; then Light's own
// greedy session replaying the release's normal draws.
func TestHaruRealMatchesRelease(t *testing.T) {
	dir, refDir := os.Getenv("HARU_DIR"), os.Getenv("HARU_REF")
	if dir == "" || refDir == "" {
		t.Skip("HARU_DIR / HARU_REF not set")
	}
	which := os.Getenv("HARU_DTYPE")
	act := dtype.F32
	tol := 1e-4
	switch which {
	case "", "f32":
	case "bf16":
		act, tol = dtype.BF16, 0.06
	default:
		t.Fatalf("HARU_DTYPE %q", which)
	}
	raw, err := os.ReadFile(filepath.Join(refDir, "meta.json"))
	if err != nil {
		t.Fatal(err)
	}
	var meta struct {
		Card       string  `json:"card"`
		EmbedCalls int     `json:"embed_calls"`
		Frames     int     `json:"frames"`
		StepMS     float64 `json:"step_ms_median"`
		StartS     float64 `json:"start_s"`
		Text       string  `json:"text"`
		SpeakFirst bool    `json:"speak_first"`
	}
	if err := json.Unmarshal(raw, &meta); err != nil {
		t.Fatal(err)
	}
	st, _, err := safetensors.LoadFiles([]string{filepath.Join(refDir, "ref.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	ref := func(name string) []float32 {
		t.Helper()
		x, ok := st[name]
		if !ok {
			t.Fatalf("ref.safetensors has no %s", name)
		}
		return tensor.MustSlice[float32](x)
	}
	dev := device.CPU()
	if device.CUDAAvailable() {
		if dev, err = device.CUDA(0); err != nil {
			t.Fatal(err)
		}
	}
	t0 := time.Now()
	m, err := LoadHaru(dir, dev, act)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("loaded in %.1f s (%v, %v)", time.Since(t0).Seconds(), dev, act)
	D, F, H := m.Cfg.LatentDim, m.Cfg.FrameSamples, m.LM.Cfg.HiddenSize
	V := m.LM.Cfg.VocabSize
	check := func(t *testing.T, what string, got, want []float32, tol float64) float64 {
		t.Helper()
		if len(got) != len(want) {
			t.Errorf("%s: %d values, want %d", what, len(got), len(want))
			return math.Inf(1)
		}
		r := relRMS(got, want)
		t.Logf("%s: relative RMS %.3g", what, r)
		if !(r <= tol) {
			t.Errorf("%s: relative RMS %.3g > %g", what, r, tol)
		}
		return r
	}

	// Light's codec is F32 whatever the backbone's dtype: it is checked
	// against the release's codec in float32 on the same inputs (the *32
	// outputs); the bf16 run's own BF16 codec is only reported.
	own := func(t *testing.T, what string, got []float32, name string) {
		if act == dtype.BF16 {
			t.Logf("%s against the release's BF16 codec: relative RMS %.3g (its BF16 codec against its F32 one: %.3g)",
				what, relRMS(got, ref(name)), relRMS(ref(name), ref(name+"32")))
		}
	}
	t.Run("codec", func(t *testing.T) {
		const tolCodec = 1e-4
		mean, _, err := m.Codec.Encode(ref("ref_audio"), nil)
		if err != nil {
			t.Fatal(err)
		}
		check(t, "voice reference encode", mean, ref("ref_mean32"), tolCodec)
		own(t, "voice reference encode", mean, "ref_mean")
		out, _, err := m.Codec.Decode(ref("ref_mean32"), nil)
		if err != nil {
			t.Fatal(err)
		}
		check(t, "decode of its means", out, ref("ref_decoded32"), tolCodec)
		// The user's frames through the stream, as the session encodes them.
		in, want := ref("enc_in"), ref("enc_mean32")
		es, _ := m.Codec.NewEncoderState()
		var got []float32
		for f := 0; f < len(in)/F; f++ {
			var y []float32
			if y, es, err = m.Codec.Encode(in[f*F:(f+1)*F], es); err != nil {
				t.Fatal(err)
			}
			got = append(got, y...)
		}
		check(t, "user stream encode", got, want, tolCodec)
		own(t, "user stream encode", got, "enc_mean")
		// The release's latents decoded frame by frame.
		lat := ref("latents")
		ds, _ := m.Codec.NewDecoderState()
		got = got[:0]
		t1 := time.Now()
		for f := 0; f < len(lat)/D; f++ {
			var y []float32
			if y, ds, err = m.Codec.Decode(lat[f*D:(f+1)*D], ds); err != nil {
				t.Fatal(err)
			}
			for i, v := range y {
				y[i] = min(1, max(-1, v))
			}
			got = append(got, y...)
		}
		t.Logf("decode %.1f ms a frame", 1000*time.Since(t1).Seconds()/float64(len(lat)/D))
		check(t, "stream decode of the release's latents", got, ref("audio32"), tolCodec)
		own(t, "stream decode of the release's latents", got, "audio")
	})

	t.Run("card", func(t *testing.T) {
		ids, err := m.CardTokens(meta.Card)
		if err != nil {
			t.Fatal(err)
		}
		want := ref("card")
		same := len(ids) == len(want)
		for i := 0; same && i < len(ids); i++ {
			same = float32(ids[i]) == want[i]
		}
		if !same {
			t.Errorf("card tokens differ: %d vs %d tokens", len(ids), len(want))
		}
	})

	t.Run("teacher-forced", func(t *testing.T) {
		if meta.EmbedCalls != meta.Frames {
			t.Fatalf("%d embed calls for %d frames: a prompt over one chunk", meta.EmbedCalls, meta.Frames)
		}
		hidden, logits := ref("hidden"), ref("logits")
		hn, ho := ref("head_noise"), ref("head_out")
		cache := NewKVCache(m.LM.NumLayers())
		var gotH, gotL, gotZ []float32
		argSame, argChecked, worstMargin := 0, 0, math.Inf(1)
		for i := range meta.Frames {
			p := fmt.Sprintf("embed_%d_", i)
			tf := ref(p + "tokens")
			toks := make([]int64, len(tf))
			for j, v := range tf {
				toks[j] = int64(v)
			}
			opt := func(name string) []float32 {
				if x, ok := st[p+name]; ok {
					return tensor.MustSlice[float32](x)
				}
				return nil
			}
			mask := func(name string) []bool {
				x := opt(name)
				if x == nil {
					return nil
				}
				b := make([]bool, len(x))
				for j, v := range x {
					b[j] = v != 0
				}
				return b
			}
			emb, err := m.Embed(toks, opt("model"), opt("user"), mask("mmask"), mask("umask"))
			if err != nil {
				t.Fatal(err)
			}
			s, err := m.Forward(emb, cache)
			if err != nil {
				t.Fatal(err)
			}
			o := &iop{}
			h := o.toHost(o.cast(s.Hidden, dtype.F32))
			if o.err != nil {
				t.Fatal(o.err)
			}
			gotH = append(gotH, h...)
			gotL = append(gotL, s.Logits...)
			want := logits[i*V : (i+1)*V]
			a, b := haruTop2(want)
			if margin := want[a] - want[b]; margin > 0.5 || act == dtype.F32 {
				argChecked++
				if haruTop2First(s.Logits) == a {
					argSame++
				} else {
					t.Errorf("pass %d: argmax %d, the release's %d (margin %.3g)", i, haruTop2First(s.Logits), a, margin)
				}
			} else {
				worstMargin = math.Min(worstMargin, float64(want[a]-want[b]))
			}
			// The head on the release's hidden state and noise.
			rh, err := tensor.New(append([]float32(nil), hidden[i*H:(i+1)*H]...), []int{1, H}, dev)
			if err != nil {
				t.Fatal(err)
			}
			z, err := m.SampleHead(rh, hn[i*D:(i+1)*D], 1.5)
			if err != nil {
				t.Fatal(err)
			}
			gotZ = append(gotZ, z...)
		}
		check(t, "hidden states (every pass)", gotH, hidden, tol)
		check(t, "logits (every pass)", gotL, logits, tol)
		check(t, "meanflow head", gotZ, ho, tol)
		t.Logf("argmax equal on %d of %d passes checked (%d near ties under 0.5 skipped, smallest margin %.3g)", argSame, argChecked, meta.Frames-argChecked, worstMargin)
	})

	t.Run("session", func(t *testing.T) {
		gauss := ref("gauss")
		o := DefaultHaruOptions()
		o.Temperature = 0
		o.SpeakFirst = meta.SpeakFirst
		o.Gauss = func(n int) []float32 {
			if n > len(gauss) {
				return nil
			}
			v := gauss[:n]
			gauss = gauss[n:]
			return v
		}
		sess := m.NewSession(meta.Card, ref("ref_audio"), o)
		user := ref("user")
		t1 := time.Now()
		fr, err := sess.Start()
		if err != nil {
			t.Fatal(err)
		}
		startS := time.Since(t1).Seconds()
		frames := []HaruFrame{fr}
		var secs []float64
		for i := 1; i < meta.Frames; i++ {
			if fr, err = sess.Step(user[(i-1)*F : i*F]); err != nil {
				t.Fatal(err)
			}
			frames = append(frames, fr)
			secs = append(secs, fr.Seconds)
		}
		sort.Float64s(secs)
		wantTok := ref("tokens")
		same, first := 0, -1
		var lat, audio []float32
		text := ""
		for i, f := range frames {
			if float32(f.Token) == wantTok[i] {
				same++
			} else if first < 0 {
				first = i
			}
			lat = append(lat, f.Latent...)
			audio = append(audio, f.Audio...)
			text += f.Text
		}
		t.Logf("prompt %d positions: %.2f s (the release %.2f s); %.1f ms a frame median (the release %.1f ms)",
			sess.PromptLength, startS, meta.StartS, 1000*secs[len(secs)/2], meta.StepMS)
		t.Logf("tokens: %d of %d equal (first difference at frame %d)", same, len(frames), first)
		t.Logf("text: %q (the release: %q)", text, meta.Text)
		if same != len(frames) {
			t.Errorf("free run: %d of %d tokens differ", len(frames)-same, len(frames))
		}
		check(t, "free-run latents", lat, ref("latents"), 10*tol)
		check(t, "free-run audio", audio, ref("audio"), 10*tol)
		if out := os.Getenv("HARU_OUT"); out != "" {
			if f, err := os.Create(out); err == nil {
				_ = laudio.WriteWAV16(f, audio, m.Cfg.SampleRate)
				f.Close()
			}
		}
	})
}

func haruTop2(v []float32) (int, int) {
	a, b := 0, 1
	if v[b] > v[a] {
		a, b = b, a
	}
	for i := 2; i < len(v); i++ {
		if v[i] > v[a] {
			a, b = i, a
		} else if v[i] > v[b] {
			b = i
		}
	}
	return a, b
}

func haruTop2First(v []float32) int { a, _ := haruTop2(v); return a }
