package models

import (
	"encoding/json"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"testing"
	"time"
)

// TestTinyASRReal compares Light with the release's Rust library on real
// packs (scripts/verify/ref_tinyasr_real.py real): for every pack and clip
// under TINYASR_REAL_DIR, the float32 checkpoint folder against the
// library on its f32 .tzf, and the int4 runtime pack (dequantized) against
// the library's f32 path on it; every stage teacher-forced, then Light's
// own free run and stream. The library's default integer path (int8
// activations) is reported, not required: its arithmetic differs.
func TestTinyASRReal(t *testing.T) {
	root := os.Getenv("TINYASR_REAL_DIR")
	if root == "" {
		t.Skip("TINYASR_REAL_DIR not set")
	}
	metas, _ := filepath.Glob(filepath.Join(root, "*", "meta.json"))
	if len(metas) == 0 {
		t.Fatalf("no */meta.json under %s", root)
	}
	for _, mp := range metas {
		var meta struct {
			Pack   string `json:"pack"`
			Folder string `json:"folder"`
			TZFGz  string `json:"tzf_gz"`
			Clips  map[string]struct {
				Lang    string  `json:"lang"`
				Index   int     `json:"index"`
				Seconds float64 `json:"seconds"`
			} `json:"clips"`
		}
		raw, err := os.ReadFile(mp)
		if err != nil {
			t.Fatal(err)
		}
		if err := json.Unmarshal(raw, &meta); err != nil {
			t.Fatal(err)
		}
		pdir := filepath.Dir(mp)
		t.Run(meta.Pack, func(t *testing.T) {
			t0 := time.Now()
			f32, err := LoadTinyASR(meta.Folder)
			if err != nil {
				t.Fatal(err)
			}
			t.Logf("float32 folder loaded in %.2fs (TDT %v, LSTM %v, %d languages)", time.Since(t0).Seconds(), f32.IsTDT(), f32.HasLSTM(), len(f32.Langs))
			t0 = time.Now()
			q, err := LoadTinyASR(meta.TZFGz)
			if err != nil {
				t.Fatal(err)
			}
			t.Logf("%s loaded in %.2fs (%s, %d integer tensors)", filepath.Base(meta.TZFGz), time.Since(t0).Seconds(), q.Format, q.Quantized)
			names := make([]string, 0, len(meta.Clips))
			for n := range meta.Clips {
				names = append(names, n)
			}
			sort.Strings(names)
			for _, name := range names {
				c := meta.Clips[name]
				t.Run(name, func(t *testing.T) {
					audio := taReadF32(t, filepath.Join(pdir, name, "audio.f32"))
					t.Run("f32", func(t *testing.T) { checkTinyASRRef(t, f32, audio, filepath.Join(pdir, name+"-f32"), 1e-3) })
					t.Run("int4", func(t *testing.T) { checkTinyASRRef(t, q, audio, filepath.Join(pdir, name+"-q"), 1e-3) })
					ri := loadTinyASRRef(t, filepath.Join(pdir, name+"-int"))
					free := q.Full(audio, c.Index, 4)
					same := 0
					for i := range free {
						if i < len(ri.Beam) && free[i].ID == ri.Beam[i].ID {
							same++
						}
					}
					txt := TinyASRText(q.Words(free, c.Index, 0, 0, false))
					t.Logf("int4 pack, library's integer path: %d/%d leading tokens equal (Light %d tokens); texts equal: %v\n light %q\n lib   %q",
						same, len(ri.Beam), len(free), txt == ri.Text, txt, ri.Text)
					// speed: the same passes as the reference's timing (beam 4 and greedy, 1 and 4 threads)
					rf := loadTinyASRRefTiming(t, filepath.Join(pdir, name+"-q"))
					for _, th := range []int{1, 4} {
						prev := runtime.GOMAXPROCS(th)
						q.Full(audio, c.Index, 4)
						t1 := time.Now()
						q.Full(audio, c.Index, 4)
						b4 := time.Since(t1).Seconds()
						t1 = time.Now()
						q.Full(audio, c.Index, 1)
						g1 := time.Since(t1).Seconds()
						runtime.GOMAXPROCS(prev)
						r := rf[th]
						t.Logf("%d thread(s), %.1fs of audio: Light beam-4 %.3fs (%.0fx real time), greedy %.3fs; library (f32 path) beam-4 %.3fs, greedy %.3fs; library int path beam-4 %.3fs",
							th, c.Seconds, b4, c.Seconds/b4, g1, r.f32Beam, r.f32Greedy, loadTinyASRRefTiming(t, filepath.Join(pdir, name+"-int"))[th].f32Beam)
					}
				})
			}
		})
	}
}

type taTiming struct{ f32Beam, f32Greedy float64 }

func loadTinyASRRefTiming(t *testing.T, dir string) map[int]taTiming {
	raw, err := os.ReadFile(filepath.Join(dir, "ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	var r struct {
		Timing map[string]struct {
			Beam4  float64 `json:"beam4_s"`
			Greedy float64 `json:"greedy_s"`
		} `json:"timing"`
	}
	if err := json.Unmarshal(raw, &r); err != nil {
		t.Fatal(err)
	}
	return map[int]taTiming{1: {r.Timing["t1"].Beam4, r.Timing["t1"].Greedy}, 4: {r.Timing["t4"].Beam4, r.Timing["t4"].Greedy}}
}
