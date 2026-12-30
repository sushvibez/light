package cli

import (
	"errors"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/sushvibez/light/audio"
	"github.com/sushvibez/light/engine"
	"github.com/sushvibez/light/models"
)

// cmdIsolate keeps the voice of recordings and drops the rest (noise, music,
// room) with Inworld's voice isolator: <out>/<name>.voice.wav and, with
// -rest, <name>.rest.wav (the input less the voice), 32-bit float WAVs at
// the input's rate and length.
func cmdIsolate(args []string) error {
	fs := flag.NewFlagSet("isolate", flag.ContinueOnError)
	model := fs.String("model", models.VoiceIsolatorRepo, "inworld/voice-isolator-v1.5, inworld/voice-isolator, a local copy, or a denoiser .safetensors file")
	policy := fs.String("policy", "foreground", "v1.5's speech policy: foreground (the main speaker) or both (everyone speaking)")
	out := fs.String("o", ".", "output folder")
	rest := fs.Bool("rest", false, "also write the rest (the input less the voice)")
	dev := fs.String("device", "", "cpu or gpu (default: CUDA when present, else cpu)")
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	if fs.NArg() == 0 {
		return errors.New("usage: light isolate [-model inworld/voice-isolator-v1.5] [-policy foreground|both] [-rest] [-o folder] <clip.wav> [...]")
	}
	d, err := engine.PickDevice(*dev)
	if err != nil {
		return err
	}
	started := time.Now()
	m, err := models.LoadVoiceIsolator(*model, d)
	if err != nil {
		return err
	}
	if len(m.Policies()) > 0 {
		if err := m.SetPolicy(*policy); err != nil {
			return err
		}
	} else if *policy != "foreground" {
		return fmt.Errorf("isolate: %s has no speech policies", *model)
	}
	fmt.Fprintf(os.Stderr, "loaded %s in %.1f s\n", *model, time.Since(started).Seconds())
	if err := os.MkdirAll(*out, 0o755); err != nil {
		return err
	}
	for _, in := range fs.Args() {
		chans, rate, err := audio.ReadWAVChannels(in)
		if err != nil {
			return fmt.Errorf("%s: %w", in, err)
		}
		mono := make([]float32, len(chans[0]))
		for _, c := range chans {
			for i, v := range c {
				mono[i] += v / float32(len(chans))
			}
		}
		t0 := time.Now()
		x, err := audio.ResampleKaiserBest(mono, rate, m.SampleRate())
		if err != nil {
			return err
		}
		voice, err := m.Isolate(x)
		if err != nil {
			return fmt.Errorf("%s: %w", in, err)
		}
		if voice, err = audio.ResampleKaiserBest(voice, m.SampleRate(), rate); err != nil {
			return err
		}
		voice = fitLength(voice, len(mono))
		base := filepath.Join(*out, strings.TrimSuffix(filepath.Base(in), filepath.Ext(in)))
		if err := writeFloatWAV(base+".voice.wav", [][]float32{voice}, rate); err != nil {
			return err
		}
		if *rest {
			other := make([]float32, len(mono))
			for i := range other {
				other[i] = mono[i] - voice[i]
			}
			if err := writeFloatWAV(base+".rest.wav", [][]float32{other}, rate); err != nil {
				return err
			}
		}
		secs := float64(len(mono)) / float64(rate)
		el := time.Since(t0).Seconds()
		fmt.Printf("%s -> %s.voice.wav (%.1f s of audio in %.1f s, %.2fx real time)\n", in, base, secs, el, secs/el)
	}
	return nil
}

// fitLength trims x to n samples or pads it with zeros.
func fitLength(x []float32, n int) []float32 {
	if len(x) >= n {
		return x[:n]
	}
	return append(x, make([]float32, n-len(x))...)
}
