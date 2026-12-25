package models

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"testing"
	"time"
)

// NeuTTS Mini 1 on its real q8_0 weights against the release's runtime
// (scripts/verify/ref_neutts_mini_real.py). Set LIGHT_NEUTTS_REF to the
// script's output and LIGHT_NEUTTS_DIR to the folder of the three GGUFs.
//
// Each case runs free (Light's own draws: event stream, word timings,
// audio) and teacher-forced (the runtime's events and fed-back frames from
// its dump): the events Light would draw, the frames it draws itself
// against the runtime's (per-frame relative error) and its decoder's audio
// of the runtime's frames. The runtime rounds the fed-back frames to F16 and
// runs its q8_0 matmuls on q8_0-quantized activations, where Light
// multiplies the dequantized weights in F32, so a free run may leave the
// runtime's path after a near tie. Measured: the clone's frames and
// stream equal, its latents within 1e-2; teacher-forced, no event drawn
// differently, frames within 2e-2 per frame (median) and the decoder's audio
// of the runtime's frames within 1e-2 to 2e-2.

type ntRealCase struct {
	Voice, Text, Norm, Lang string
	Seed                    uint64
	Samples                 int
	Words                   [][]any
	CutShort                int `json:"cut_short"`
	Seconds                 float64
	Dumped                  bool
}

type ntRealMeta struct {
	Cases  []ntRealCase
	Voices map[string]struct {
		Language, Transcript, Norm string
	}
	CloneText     string  `json:"clone_text"`
	CloneNorm     string  `json:"clone_norm"`
	CloneSR       int     `json:"clone_sr"`
	CloneWarnings uint32  `json:"clone_warnings"`
	CloneS        float64 `json:"clone_s"`
}

type ntDump struct {
	stream []int32
	frames int
	x, y   []float32
}

func ntReadDump(t *testing.T, p string) *ntDump {
	t.Helper()
	b, err := os.ReadFile(p)
	if err != nil {
		t.Fatal(err)
	}
	u := func(o int) int { return int(int32(binary.LittleEndian.Uint32(b[o:]))) }
	n, fr, X := u(0), u(4), u(8)
	d := &ntDump{frames: fr, stream: make([]int32, n), x: make([]float32, fr*X), y: make([]float32, fr*512)}
	o := 12
	for i := range d.stream {
		d.stream[i] = int32(u(o))
		o += 4
	}
	for _, a := range [][]float32{d.x, d.y} {
		for i := range a {
			a[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[o:]))
			o += 4
		}
	}
	if o != len(b) {
		t.Fatalf("%s: %d bytes, read %d", p, len(b), o)
	}
	return d
}

// ntFrameRel is the per-frame relative error (L2) of a against b: its
// median and largest.
func ntFrameRel(a, b []float32, X int) (med, worst float64) {
	var r []float64
	for f := 0; (f+1)*X <= len(b) && (f+1)*X <= len(a); f++ {
		rel, _ := aceRel(a[f*X:(f+1)*X], b[f*X:(f+1)*X])
		r = append(r, rel)
	}
	if len(r) == 0 {
		return 0, 0
	}
	sort.Float64s(r)
	return r[len(r)/2], r[len(r)-1]
}

func ntWordsDiff(got []NeuTTSMiniWord, want [][]any) (float64, error) {
	if len(got) != len(want) {
		return 0, fmt.Errorf("%d words, want %d", len(got), len(want))
	}
	var worst float64
	for i, w := range want {
		if got[i].Text != w[0].(string) {
			return 0, fmt.Errorf("word %d %q, want %q", i, got[i].Text, w[0])
		}
		worst = max(worst, math.Abs(got[i].Start-w[1].(float64)), math.Abs(got[i].End-w[2].(float64)))
	}
	return worst, nil
}

func TestNeuTTSMiniReal(t *testing.T) {
	ref, dir := os.Getenv("LIGHT_NEUTTS_REF"), os.Getenv("LIGHT_NEUTTS_DIR")
	if ref == "" || dir == "" {
		t.Skip("set LIGHT_NEUTTS_REF and LIGHT_NEUTTS_DIR")
	}
	b, err := os.ReadFile(filepath.Join(ref, "case.json"))
	if err != nil {
		t.Fatal(err)
	}
	var meta ntRealMeta
	if err := json.Unmarshal(b, &meta); err != nil {
		t.Fatal(err)
	}
	t0 := time.Now()
	e, err := LoadNeuTTSMiniTTS(filepath.Join(dir, NeuTTSMiniBackboneFile), filepath.Join(dir, NeuTTSMiniDecoderFile))
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("loaded in %.1f s", time.Since(t0).Seconds())
	X := e.Model.HP.XDim

	voices := map[string]*NeuTTSMiniOpenVoice{}
	open := func(name, norm string) *NeuTTSMiniOpenVoice {
		if voices[name] == nil {
			v, err := ReadNeuTTSMiniVoice(filepath.Join(ref, name+".mtv"))
			if err != nil {
				t.Fatal(err)
			}
			if voices[name], err = e.OpenVoice(v, norm); err != nil {
				t.Fatal(err)
			}
		}
		return voices[name]
	}

	if meta.CloneText != "" {
		t.Run("clone", func(t *testing.T) {
			enc, err := LoadNeuTTSMiniEncoder(filepath.Join(dir, NeuTTSMiniEncoderFile))
			if err != nil {
				t.Fatal(err)
			}
			rec, _ := aceReadF32(t, filepath.Join(ref, "clone.wav.npy"))
			if got := NeuTTSMiniNormalise(meta.CloneText, "en"); got != meta.CloneNorm {
				t.Errorf("transcript normalised %q, the runtime %q", got, meta.CloneNorm)
			}
			t1 := time.Now()
			got, warn, err := e.MakeVoice(enc, rec, meta.CloneSR, meta.CloneNorm, "en")
			if err != nil {
				t.Fatal(err)
			}
			el := time.Since(t1).Seconds()
			want, err := ReadNeuTTSMiniVoice(filepath.Join(ref, "clone.mtv"))
			if err != nil {
				t.Fatal(err)
			}
			t.Logf("%.1f s of audio cloned in %.2f s (runtime %.2f s): frames %d (want %d), warnings %d (want %d)",
				float64(len(rec))/float64(meta.CloneSR), el, meta.CloneS, got.Frames, want.Frames, warn, meta.CloneWarnings)
			if got.Frames != want.Frames || warn != meta.CloneWarnings || !slices.Equal(got.Stream, want.Stream) {
				t.Fatalf("stream %v,\nwant %v", got.Stream, want.Stream)
			}
			rel, worst := aceRel(got.Y, want.Y)
			med, fw := ntFrameRel(got.Y, want.Y, 512)
			t.Logf("latents rel %.2e (max abs %.2e), per frame median %.2e, worst %.2e", rel, worst, med, fw)
			if rel > 0.03 {
				t.Errorf("latents differ: rel %.2e", rel)
			}
		})
	}

	for k, c := range meta.Cases {
		t.Run(fmt.Sprintf("%d-%s-%s", k, c.Voice, c.Lang), func(t *testing.T) {
			var ov *NeuTTSMiniOpenVoice
			if c.Voice == "clone" {
				ov = open("clone", meta.CloneNorm)
			} else {
				ov = open(c.Voice, meta.Voices[c.Voice].Norm)
				if got := NeuTTSMiniNormalise(meta.Voices[c.Voice].Transcript, meta.Voices[c.Voice].Language); got != meta.Voices[c.Voice].Norm {
					t.Logf("transcript normalised %q, the runtime %q", got, meta.Voices[c.Voice].Norm)
				}
			}
			if got := NeuTTSMiniNormalise(c.Text, c.Lang); got != c.Norm {
				t.Errorf("text normalised %q, the runtime %q", got, c.Norm)
			}
			want, _ := aceReadF32(t, filepath.Join(ref, fmt.Sprintf("say_%d.npy", k)))
			var d *ntDump
			if c.Dumped {
				d = ntReadDump(t, filepath.Join(ref, fmt.Sprintf("dump_%d.bin", k)))
			}

			// free run
			t1 := time.Now()
			got, err := e.Synthesize(ov, c.Norm, c.Lang, c.Seed)
			if err != nil {
				t.Fatal(err)
			}
			el := time.Since(t1).Seconds()
			sec := float64(len(want)) / float64(e.Dec.SR)
			t.Logf("free: %.2f s of audio in %.2f s (RTF %.3f; the runtime %.2f s, RTF %.3f), %d samples (want %d), cut short %v (want %d)",
				sec, el, el/sec, c.Seconds, c.Seconds/sec, len(got.Samples), len(want), got.CutShort, c.CutShort)
			wd, werr := ntWordsDiff(got.Words, c.Words)
			same := d == nil || slices.Equal(got.Stream, d.stream)
			if werr != nil || wd > 1e-9 || !same {
				t.Logf("free: the run left the runtime's path: words %v (%v, max diff %.3f s)\nwant %v", got.Words, werr, wd, c.Words)
				if d != nil {
					n := 0
					for n < len(got.Stream) && n < len(d.stream) && got.Stream[n] == d.stream[n] {
						n++
					}
					t.Logf("free: streams agree for %d of %d events", n, len(d.stream))
				}
			} else if len(got.Samples) == len(want) {
				rel, worst := aceRel(got.Samples, want)
				t.Logf("free: same stream and word timings; audio rel %.2e (max abs %.2e)", rel, worst)
			}
			if d == nil {
				return
			}

			// teacher-forced
			f := &ntForce{Stream: d.stream, X: d.x}
			tf, err := e.synthesize(ov, c.Norm, c.Lang, c.Seed, f)
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(tf.Stream, d.stream) {
				t.Fatalf("forced: stream differs")
			}
			wd, werr = ntWordsDiff(tf.Words, c.Words)
			if werr != nil || wd > 1e-9 {
				t.Errorf("forced: words %v (%v, %.3f s), want %v", tf.Words, werr, wd, c.Words)
			}
			events := 0
			for _, s := range d.stream {
				if s != -1 {
					events++
				}
			}
			pause := len(d.x)/X - len(f.Own)/X
			med, fw := ntFrameRel(f.Own, d.x[pause*X:], X)
			t.Logf("forced: %d of %d steps drew another event; %d frames drawn (+%d pause stand-ins): per-frame rel median %.2e, worst %.2e",
				f.Differ, len(d.stream), len(f.Own)/X, pause, med, fw)
			ym, yw := ntFrameRel(e.Model.OutputY(d.x, d.frames), d.y, 512)
			t.Logf("forced: latents of the runtime's frames per frame median %.2e, worst %.2e", ym, yw)
			if len(tf.Samples) != len(want) {
				t.Fatalf("forced: %d samples, want %d", len(tf.Samples), len(want))
			}
			rel, worst := aceRel(tf.Samples, want)
			am, aw := ntFrameRel(tf.Samples, want, e.Dec.SPF)
			t.Logf("forced: decoder on the runtime's frames: audio rel %.2e (max abs %.2e), per frame median %.2e, worst %.2e", rel, worst, am, aw)
			if f.Differ > events/50 || med > 0.05 || ym > 1e-5 || rel > 0.03 {
				t.Errorf("forced: off (draws differ %d, frame median %.2e, latents %.2e, audio rel %.2e)", f.Differ, med, ym, rel)
			}
		})
	}
}
