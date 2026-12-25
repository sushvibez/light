package audio

import (
	"crypto/sha256"
	"encoding/base64"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"
)

// cleanFixture is audio/testdata/indicf5-clean.json, written by
// scripts/verify/ref_indicf5_clean.py from pydub 0.25.1, soundfile
// (libsndfile 1.2), IndicF5's utils_infer.py and model.py, numpy and
// torchaudio's resampler source on torch.
type cleanFixture struct {
	Cases []struct {
		Name       string       `json:"name"`
		Rate       int          `json:"rate"`
		Channels   int          `json:"channels"`
		Seed       uint64       `json:"seed"`
		Pieces     [][2]int     `json:"pieces"`
		LenMs      int          `json:"len_ms"`
		RMS        int          `json:"rms"`
		DBFS       float64      `json:"dbfs"`
		Silence    [][][2]int   `json:"silence"`
		Nonsilent  [][][2]int   `json:"nonsilent"`
		Split      [][]cleanCut `json:"split"`
		Leading    []int        `json:"leading"`
		Edges      cleanCut     `json:"edges"`
		Preprocess cleanCut     `json:"preprocess"`
		RefText    string       `json:"ref_text"`
	} `json:"cases"`
	Sil   [][3]float64 `json:"sil"`
	Split [][4]float64 `json:"split"`
	Post  []struct {
		Gain   float64 `json:"gain"`
		Double bool    `json:"double"`
		Frames int     `json:"frames"`
		SHA    string  `json:"sha"`
	} `json:"post"`
	Quant []struct {
		Double bool   `json:"double"`
		X      string `json:"x"`
		Y      string `json:"y"`
	} `json:"quant"`
	Crossfade []struct {
		Lens   []int  `json:"lens"`
		Double bool   `json:"double"`
		Frames int    `json:"frames"`
		SHA    string `json:"sha"`
	} `json:"crossfade"`
	Resample []struct {
		Orig        int    `json:"orig"`
		New         int    `json:"new"`
		Width       int    `json:"width"`
		KernelShape []int  `json:"kernel_shape"`
		KernelSHA   string `json:"kernel_sha"`
		Kernel      string `json:"kernel"`
		Y           string `json:"y"`
	} `json:"resample"`
}

// cleanCut is [frames, rate, channels, sha256 of the 16-bit samples].
type cleanCut [4]any

// loadcleanFixture reads the fixture at path.
func loadcleanFixture(t testing.TB, path string) *cleanFixture {
	t.Helper()
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var f cleanFixture
	if err := json.Unmarshal(raw, &f); err != nil {
		t.Fatal(err)
	}
	return &f
}

// cleanSignal is the fixture's generator: a 64-bit LCG, each sample
// (state >> 33) % (2a+1) − a for a piece of amplitude a.
func cleanSignal(seed uint64, pieces [][2]int, channels int) []int32 {
	state := seed
	var out []int32
	for _, p := range pieces {
		for range p[0] * channels {
			state = state*6364136223846793005 + 1442695040888963407
			out = append(out, int32((state>>33)%uint64(2*p[1]+1))-int32(p[1]))
		}
	}
	return out
}

// digest is the fixture's cleanCut of s.
func digest(s Segment) string {
	b := make([]byte, 2*len(s.Samples))
	for i, v := range s.Samples {
		binary.LittleEndian.PutUint16(b[2*i:], uint16(int16(v)))
	}
	h := sha256.Sum256(b)
	return fmt.Sprintf("[%d %d %d %s]", s.Frames(), s.Rate, s.Channels, hex.EncodeToString(h[:]))
}

// cutString formats a fixture cut as digest does.
func cutString(c cleanCut) string {
	return fmt.Sprintf("[%v %v %v %v]", c[0], c[1], c[2], c[3])
}

func b64(t *testing.T, s string) []byte {
	t.Helper()
	b, err := base64.StdEncoding.DecodeString(s)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

func f32s(b []byte) []float32 {
	out := make([]float32, len(b)/4)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))
	}
	return out
}

// TestPydubSilenceMatchesReference checks pydub's silence functions,
// lengths, RMS and dBFS, sample for sample, on the fixture's six clips
// (8 to 48 kHz, one stereo, quiet noise near each threshold).
func TestPydubSilenceMatchesReference(t *testing.T) {
	f := loadcleanFixture(t, filepath.Join("testdata", "indicf5-clean.json"))
	for _, c := range f.Cases {
		seg := Segment{Samples: cleanSignal(c.Seed, c.Pieces, c.Channels), Channels: c.Channels, Rate: c.Rate, Width: 2}
		if seg.Len() != c.LenMs || seg.RMS() != c.RMS || seg.DBFS() != c.DBFS {
			t.Errorf("%s: len %d rms %d dBFS %v, want %d %d %v", c.Name, seg.Len(), seg.RMS(), seg.DBFS(), c.LenMs, c.RMS, c.DBFS)
		}
		for i, p := range f.Sil {
			m, th, st := int(p[0]), p[1], int(p[2])
			if got := DetectSilence(seg, m, th, st); !slices.Equal(got, c.Silence[i]) {
				t.Errorf("%s: detect_silence%v = %v, want %v", c.Name, p, got, c.Silence[i])
			}
			if got := DetectNonsilent(seg, m, th, st); !slices.Equal(got, c.Nonsilent[i]) {
				t.Errorf("%s: detect_nonsilent%v = %v, want %v", c.Name, p, got, c.Nonsilent[i])
			}
		}
		for i, p := range f.Split {
			got := SplitOnSilence(seg, int(p[0]), p[1], int(p[2]), int(p[3]))
			if len(got) != len(c.Split[i]) {
				t.Errorf("%s: split_on_silence%v: %d pieces, want %d", c.Name, p, len(got), len(c.Split[i]))
				continue
			}
			for j, s := range got {
				if digest(s) != cutString(c.Split[i][j]) {
					t.Errorf("%s: split_on_silence%v piece %d: %s, want %s", c.Name, p, j, digest(s), cutString(c.Split[i][j]))
				}
			}
		}
		if got := []int{DetectLeadingSilence(seg, -42, 10), DetectLeadingSilence(seg, -50, 10)}; !slices.Equal(got, c.Leading) {
			t.Errorf("%s: detect_leading_silence = %v, want %v", c.Name, got, c.Leading)
		}
	}
}

// TestSoundfilePCM16MatchesReference checks soundfile.write's float32 and
// float64 to 16-bit conversion on chosen values (halves, ±1, clipping)
// and random ones.
func TestSoundfilePCM16MatchesReference(t *testing.T) {
	f := loadcleanFixture(t, filepath.Join("testdata", "indicf5-clean.json"))
	for _, q := range f.Quant {
		x, yb := b64(t, q.X), b64(t, q.Y)
		var got []int32
		if q.Double {
			v := make([]float64, len(x)/8)
			for i := range v {
				v[i] = math.Float64frombits(binary.LittleEndian.Uint64(x[8*i:]))
			}
			got = SoundfilePCM16Double(v)
		} else {
			got = SoundfilePCM16(f32s(x))
		}
		bad := 0
		for i := range got {
			if want := int32(int16(binary.LittleEndian.Uint16(yb[2*i:]))); got[i] != want {
				if bad++; bad <= 5 {
					t.Errorf("double=%v sample %d: %d, want %d", q.Double, i, got[i], want)
				}
			}
		}
		if len(got) != len(yb)/2 || bad > 0 {
			t.Errorf("double=%v: %d of %d samples differ", q.Double, bad, len(got))
		}
	}
}

// TestResampleSincMatchesTorchaudio checks the kernel bit for bit
// against torchaudio's (its SHA-256, and the values where small) and the
// output within float32 summation order, for eight rate pairs.
func TestResampleSincMatchesTorchaudio(t *testing.T) {
	f := loadcleanFixture(t, filepath.Join("testdata", "indicf5-clean.json"))
	sig := cleanSignal(20, [][2]int{{701, 20000}}, 1)
	x := make([]float32, len(sig))
	for i, v := range sig {
		x[i] = float32(v) / 32768
	}
	for _, r := range f.Resample {
		k, rows, taps, w := SincKernel(r.Orig, r.New, 6, 0.99)
		if w != r.Width || rows != r.KernelShape[0] || taps != r.KernelShape[2] {
			t.Errorf("%d→%d: kernel %d×%d width %d, want %v width %d", r.Orig, r.New, rows, taps, w, r.KernelShape, r.Width)
			continue
		}
		kb := make([]byte, 4*len(k))
		for i, v := range k {
			binary.LittleEndian.PutUint32(kb[4*i:], math.Float32bits(v))
		}
		if h := sha256.Sum256(kb); hex.EncodeToString(h[:]) != r.KernelSHA {
			msg := ""
			if r.Kernel != "" {
				want := f32s(b64(t, r.Kernel))
				for i := range want {
					if want[i] != k[i] {
						msg += fmt.Sprintf(" [%d] %g vs %g", i, k[i], want[i])
					}
				}
			}
			t.Errorf("%d→%d: kernel differs from torchaudio's%s", r.Orig, r.New, msg)
		}
		got, err := ResampleSinc(x, r.Orig, r.New)
		if err != nil {
			t.Fatal(err)
		}
		want := f32s(b64(t, r.Y))
		if len(got) != len(want) {
			t.Errorf("%d→%d: %d samples, want %d", r.Orig, r.New, len(got), len(want))
			continue
		}
		var worst float64
		for i := range got {
			worst = max(worst, math.Abs(float64(got[i]-want[i])))
		}
		if worst > 1e-6 {
			t.Errorf("%d→%d: max |diff| %.3g", r.Orig, r.New, worst)
		}
		t.Logf("%d→%d: %d samples, max |diff| %.3g", r.Orig, r.New, len(got), worst)
	}
}
