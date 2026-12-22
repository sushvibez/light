package models

import (
	"encoding/json"
	"math"
	"os"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/internal/cudart"
)

// Parler-TTS's time on CUDA, by stage: the description encoder, the decoder
// steps (EOS ruled out, so every run has the same length) and DAC.
// LIGHT_PARLER_SPEED names a ref.json of scripts/verify/ref_parler_real.py
// (its ids and max_length), LIGHT_PARLER_REPO the checkpoint. Repeats
// greedy and sampled runs after a warm-up; LIGHT_PROFILE_GPU=1 adds the GPU
// time per kernel of 64 decoder steps and of DAC.
func TestParlerSpeedCUDA(t *testing.T) {
	path := os.Getenv("LIGHT_PARLER_SPEED")
	if path == "" {
		t.Skip("LIGHT_PARLER_SPEED not set")
	}
	dev, err := device.CUDA(0)
	if err != nil {
		t.Skip("no CUDA device")
	}
	repo := os.Getenv("LIGHT_PARLER_REPO")
	if repo == "" {
		repo = ParlerRepo
	}
	var ref struct {
		DescIDs   []int `json:"desc_ids"`
		PromptIDs []int `json:"prompt_ids"`
		MaxLength int   `json:"max_length"`
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	m, err := LoadParlerFromHF(repo, dev)
	if err != nil {
		t.Fatal(err)
	}
	trace := os.Getenv("LIGHT_PROFILE_GPU") != ""
	run := func(greedy, trace bool) (enc, dec, dac time.Duration, steps int, sec float64) {
		_ = cudart.DeviceSynchronize()
		t0 := time.Now()
		e, err := m.EncodeDescription(ref.DescIDs)
		if err != nil {
			t.Fatal(err)
		}
		_ = cudart.DeviceSynchronize()
		t1 := time.Now()
		eos := m.Cfg.Decoder.EosTokenID
		var tr time.Time
		var c0 cudart.Counters
		o := ParlerGenOpts{MaxLength: ref.MaxLength, Greedy: greedy, Seed: 1, Logits: func(step int, lg [][]float32) {
			steps = step + 1
			for k := range lg {
				lg[k][eos] = float32(math.Inf(-1))
			}
			if trace && step == 200 {
				_ = cudart.DeviceSynchronize()
				c0, tr = cudart.ReadCounters(), time.Now()
				cudart.StartGPUTrace()
			}
			if trace && step == 264 {
				el := time.Since(tr)
				c := cudart.ReadCounters().Sub(c0)
				g, err := cudart.StopGPUTrace()
				if err != nil {
					t.Fatal(err)
				}
				t.Logf("64 steps (200-264): %v; %d launches, %d GEMMs, %d host-to-device, %d device-to-host copies a step\n%s",
					el, c.Launches/64, c.Gemms/64, c.HtoD/64, c.DtoH/64, cudart.GPUTraceTop(g, 30))
			}
		}}
		seq, err := m.generateCodes(e, ref.PromptIDs, o)
		if err != nil {
			t.Fatal(err)
		}
		t2 := time.Now()
		if trace {
			_ = cudart.DeviceSynchronize()
			cudart.StartGPUTrace()
		}
		a, err := m.DAC.Decode(m.undelay(seq, ref.MaxLength))
		if err != nil {
			t.Fatal(err)
		}
		t3 := time.Now()
		if trace {
			g, err := cudart.StopGPUTrace()
			if err != nil {
				t.Fatal(err)
			}
			t.Logf("DAC:\n%s", cudart.GPUTraceTop(g, 20))
		}
		return t1.Sub(t0), t2.Sub(t1), t3.Sub(t2), steps, float64(len(a)) / float64(m.SampleRate())
	}
	_, dec, _, steps, _ := run(true, false)
	t.Logf("first utterance: %d steps, %.2f ms each", steps, dec.Seconds()*1e3/float64(steps))
	if trace {
		run(true, true)
	}
	for _, greedy := range []bool{true, false} {
		mode := map[bool]string{true: "greedy", false: "sampled"}[greedy]
		for range 3 {
			c0 := cudart.ReadCounters()
			enc, dec, dac, steps, sec := run(greedy, false)
			c := cudart.ReadCounters().Sub(c0)
			tot := enc + dec + dac
			t.Logf("%s: %d steps, %.2f s of audio: encode %.3f s, steps %.3f s (%.2f ms each), DAC %.3f s; total %.3f s, RTF %.2f; %d mallocs",
				mode, steps, sec, enc.Seconds(), dec.Seconds(), dec.Seconds()*1e3/float64(steps), dac.Seconds(), tot.Seconds(), tot.Seconds()/sec, c.Mallocs)
		}
	}
}
