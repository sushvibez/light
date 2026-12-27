package models

import (
	"encoding/json"
	"math"
	"os"
	"slices"
	"strconv"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/internal/testfix"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// The counter-based draws of scripts/verify/ref_glm4_voice_stream.py.
func glm4vTestSM64(x uint64) uint64 {
	x += 0x9E3779B97F4A7C15
	x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9
	x = (x ^ (x >> 27)) * 0x94D049BB133111EB
	return x ^ (x >> 31)
}

func glm4vTestU24(seed uint64, n int) []float64 {
	out := make([]float64, n)
	for i := range out {
		out[i] = float64(glm4vTestSM64(seed<<32+uint64(i))>>40) * (1.0 / (1 << 24))
	}
	return out
}

func glm4vTestNormal(seed uint64, n int) []float32 {
	u := glm4vTestU24(seed, 12*n)
	out := make([]float32, n)
	for i := range out {
		var s float64
		for _, v := range u[12*i : 12*i+12] {
			s += v
		}
		out[i] = float32(s - 6)
	}
	return out
}

func glm4vTestPhase(seed uint64, n int) []float32 {
	out := make([]float32, n)
	for i, u := range glm4vTestU24(seed, n) {
		out[i] = float32((u*2 - 1) * math.Pi)
	}
	return out
}

type glm4vStreamRef struct {
	MelOverlap     int `json:"mel_overlap_len"`
	SourceCacheLen int `json:"source_cache_len"`
	Cases          map[string]*glm4vStreamCase
	Schedule       glm4vStreamCase `json:"schedule"`
	Cumsum         struct {
		Cases []struct {
			Seed, Rows, N, Stride int
			CUDAvsCPU             float64 `json:"cuda_vs_cpu_max"`
		} `json:"cases"`
		GPU string `json:"gpu"`
	} `json:"cumsum"`
}

type glm4vStreamCase struct {
	IDs    []int64 `json:"ids"`
	Blocks []int   `json:"blocks"`
	Chunks []struct {
		Tokens   json.RawMessage `json:"tokens"` // the ids, or their count (schedule)
		Finalize bool            `json:"finalize"`
		Draws    [][]any         `json:"draws"`
	} `json:"chunks"`
}

func loadGLM4VoiceStreamRef(t *testing.T) (*glm4vStreamRef, map[string]*tensor.Tensor) {
	t.Helper()
	dir := "testdata/glm4-voice-stream-tiny/"
	raw, err := os.ReadFile(dir + "stream.json")
	if err != nil {
		t.Fatal(err)
	}
	var meta glm4vStreamRef
	if err := json.Unmarshal(raw, &meta); err != nil {
		t.Fatal(err)
	}
	var all map[string]json.RawMessage
	if err := json.Unmarshal(raw, &all); err != nil {
		t.Fatal(err)
	}
	meta.Cases = map[string]*glm4vStreamCase{}
	for _, name := range []string{"a", "b"} {
		var c glm4vStreamCase
		if err := json.Unmarshal(all[name], &c); err != nil {
			t.Fatal(err)
		}
		meta.Cases[name] = &c
	}
	ref, _, err := safetensors.LoadFiles([]string{dir + "ref.safetensors"}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	return &meta, ref
}

// glm4vChunksOf runs the chunker over a reply's ids as GenerateGLM4Voice
// does (the reply ending at <|user|>, 302 in the tiny vocabulary).
func glm4vChunksOf(t *testing.T, ids []int64, blocks []int, audio0, user int64) (chunks [][]int, final []bool) {
	t.Helper()
	ch := &glm4vChunker{blocks: blocks, on: func(c []int, f bool) error {
		chunks = append(chunks, append([]int(nil), c...))
		final = append(final, f)
		return nil
	}}
	for _, id := range ids {
		if err := ch.arrive(id == user); err != nil {
			t.Fatal(err)
		}
		if id == user {
			break
		}
		if id >= audio0 {
			ch.pending = append(ch.pending, int(id-audio0))
		}
	}
	if err := ch.end(); err != nil {
		t.Fatal(err)
	}
	return chunks, final
}

// TestGLM4VoiceStreamSchedule checks GenerateGLM4Voice's speech chunks
// against web_demo.py's loop (scripts/verify/ref_glm4_voice_stream.py) with
// its own blocks (25, 50, 100, 150, 200) over a long reply, and the tiny
// cases' blocks.
func TestGLM4VoiceStreamSchedule(t *testing.T) {
	meta, _ := loadGLM4VoiceStreamRef(t)
	cases := map[string]*glm4vStreamCase{"schedule": &meta.Schedule}
	for k, v := range meta.Cases {
		cases[k] = v
	}
	for name, c := range cases {
		chunks, final := glm4vChunksOf(t, c.IDs, c.Blocks, 200, 302)
		if len(chunks) != len(c.Chunks) {
			t.Fatalf("%s: %d chunks, want %d", name, len(chunks), len(c.Chunks))
		}
		var sizes []int
		for i, w := range c.Chunks {
			var n int
			if err := json.Unmarshal(w.Tokens, &n); err != nil {
				var ids []int
				if err := json.Unmarshal(w.Tokens, &ids); err != nil {
					t.Fatal(err)
				}
				if !slices.Equal(chunks[i], ids) {
					t.Errorf("%s chunk %d: %v, want %v", name, i, chunks[i], ids)
				}
				n = len(ids)
			}
			if len(chunks[i]) != n || final[i] != w.Finalize {
				t.Errorf("%s chunk %d: %d tokens (final %v), want %d (%v)", name, i, len(chunks[i]), final[i], n, w.Finalize)
			}
			sizes = append(sizes, n)
		}
		t.Logf("%s: chunks %v", name, sizes)
	}
	// A reply cut by the token limit, its last block just full: the rest
	// goes out at the end, final; and an empty final call when nothing is
	// left after a full block.
	ids := []int64{1, 200, 201, 202, 3, 203}
	chunks, final := glm4vChunksOf(t, ids, []int{2, 3}, 200, 302)
	if len(chunks) != 2 || len(chunks[0]) != 2 || len(chunks[1]) != 2 || final[0] || !final[1] {
		t.Errorf("cut reply: chunks %v final %v", chunks, final)
	}
	chunks, final = glm4vChunksOf(t, []int64{200, 201, 5}, []int{2}, 200, 302)
	if len(chunks) != 2 || len(chunks[0]) != 2 || len(chunks[1]) != 0 || final[0] || !final[1] {
		t.Errorf("full block then the end: chunks %v final %v", chunks, final)
	}
}

// TestGLM4VoiceStreamTinyMatchesReference decodes the tiny cases' replies
// with GLM4VoiceStream, chunk by chunk as GenerateGLM4Voice hands them out,
// against flow_inference.py's AudioDecoder.token2wav driven by web_demo.py's
// loop (scripts/verify/ref_glm4_voice_stream.py) with the same draws: each
// chunk's returned mel (the next chunk's prompt, after the fade and the
// cached frame) and its speech.
func TestGLM4VoiceStreamTinyMatchesReference(t *testing.T) {
	testfix.Need(t)
	meta, ref := loadGLM4VoiceStreamRef(t)
	d, err := LoadGLM4VoiceDecoder(testfix.Path("testdata/glm4-voice-tiny/decoder"), device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	if d.MelOverlap() != meta.MelOverlap || glm4vSourceCacheLen != meta.SourceCacheLen {
		t.Fatalf("overlap %d frames, source cache %d samples; the release %d and %d", d.MelOverlap(), glm4vSourceCacheLen, meta.MelOverlap, meta.SourceCacheLen)
	}
	cmp := func(t *testing.T, name string, got, want []float32, tol float64) {
		t.Helper()
		if len(got) != len(want) {
			t.Fatalf("%s: %d values, want %d", name, len(got), len(want))
		}
		md := 0.0
		for i := range got {
			md = math.Max(md, math.Abs(float64(got[i]-want[i])))
		}
		t.Logf("%s: max diff %.3g", name, md)
		if md > tol || math.IsNaN(md) {
			t.Errorf("%s differs by %.3g (tolerance %.3g)", name, md, tol)
		}
	}
	M := d.Flow.Cfg.OutputSize
	nh := d.HiFT.Cfg.NbHarmonics + 1
	for _, name := range []string{"a", "b"} {
		c := meta.Cases[name]
		t.Run(name, func(t *testing.T) {
			chunks, final := glm4vChunksOf(t, c.IDs, c.Blocks, 200, 302)
			if len(chunks) != len(c.Chunks) {
				t.Fatalf("%d chunks, want %d", len(chunks), len(c.Chunks))
			}
			s := d.NewStream(1)
			var all, want []float32
			for k, tok := range chunks {
				w := c.Chunks[k]
				if final[k] != w.Finalize {
					t.Fatalf("chunk %d: final %v, want %v", k, final[k], w.Finalize)
				}
				// Draws: the flow's noise, the phases, the sine noise (and
				// the source module's unused noise).
				var seeds []uint64
				var kinds []string
				for _, dr := range w.Draws {
					kinds = append(kinds, dr[0].(string))
					seeds = append(seeds, uint64(dr[1].(float64)))
				}
				if len(kinds) < 3 || kinds[0] != "normal" || kinds[1] != "phase" || kinds[2] != "normal" {
					t.Fatalf("chunk %d: draws %v", k, w.Draws)
				}
				p := name + strconv.Itoa(k) + "."
				wantMel := tensor.MustSlice[float32](ref[p+"mel"])
				wantWav := tensor.MustSlice[float32](ref[p+"wav"])
				// The flow's noise covers the prompt's frames too.
				noise := glm4vTestNormal(seeds[0], M*d.Flow.FeatLen(len(s.tokens)+len(tok)))
				// The vocoder's samples: the chunk's frames (with the
				// cached one), less the overlap held back.
				frames := len(wantMel) / M
				L := frames * d.HiFT.upsampleFactor()
				rnd := GLM4VoiceSourceNoise{Phase: glm4vTestPhase(seeds[1], nh), Noise: glm4vTestNormal(seeds[2], nh*L)}
				wav, mel, err := s.decode(tok, final[k], noise, 0, rnd)
				if err != nil {
					t.Fatal(err)
				}
				cmp(t, "chunk "+strconv.Itoa(k)+" mel ("+strconv.Itoa(len(tok))+" tokens)", mel, wantMel, 2e-4)
				cmp(t, "chunk "+strconv.Itoa(k)+" speech", wav, wantWav, 1e-4)
				all = append(all, wav...)
				want = append(want, wantWav...)
			}
			t.Logf("%.3f s streamed in %d chunks", float64(len(all))/GLM4VoiceSampleRate, len(chunks))
		})
	}
}

// TestGLM4VoicePhaseSumCUDA checks GLM4VoicePhaseSumCUDA against torch.cumsum
// on CUDA (scripts/verify/ref_glm4_voice_stream.py), bit for bit.
func TestGLM4VoicePhaseSumCUDA(t *testing.T) {
	meta, ref := loadGLM4VoiceStreamRef(t)
	if len(meta.Cumsum.Cases) == 0 {
		t.Skip("the reference was made without CUDA")
	}
	for i, c := range meta.Cumsum.Cases {
		u := glm4vTestU24(uint64(c.Seed), c.Rows*c.N)
		x := make([]float32, len(u))
		for j, v := range u {
			x[j] = float32(v * 0.125)
		}
		GLM4VoicePhaseSumCUDA(x, c.Rows, c.N)
		want := tensor.MustSlice[float32](ref["cumsum"+strconv.Itoa(i)+".cuda"])
		bad, n := 0, 0
		for r := range c.Rows {
			for j := 0; j < c.N; j += c.Stride {
				if x[r*c.N+j] != want[n] {
					if bad == 0 {
						t.Errorf("%d×%d: [%d, %d] = %.9g, want %.9g", c.Rows, c.N, r, j, x[r*c.N+j], want[n])
					}
					bad++
				}
				n++
			}
		}
		if n != len(want) {
			t.Fatalf("%d×%d: compared %d values of %d", c.Rows, c.N, n, len(want))
		}
		if bad > 0 {
			t.Errorf("%d×%d: %d of %d values differ", c.Rows, c.N, bad, n)
		}
		t.Logf("%d×%d: equal to torch's CUDA cumsum on %s (which parts from its CPU cumsum by up to %.3g)", c.Rows, c.N, meta.Cumsum.GPU, c.CUDAvsCPU)
	}
}
