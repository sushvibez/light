package cli

import (
	"bufio"
	"errors"
	"fmt"
	"os"
	"time"

	"github.com/sushvibez/light/audio"
	"github.com/sushvibez/light/engine"
)

// kimiAudioRun is `light run <Kimi-Audio> -audio clip.wav [instruction]`:
// one answer about the clip (speech recognition with an instruction such
// as "Please transcribe the audio.", or a spoken question without one),
// streamed as text; -speak out.wav also speaks the answer.
type kimiAudioRun struct {
	model, instruction, audioPath, speechOut string
	mf                                       modelFlags
	textTemp                                 float64 // the release answers greedily
	maxTokens                                int
	seed                                     uint64
	verbose                                  bool
}

func (r kimiAudioRun) run() error {
	if r.audioPath == "" {
		return errors.New("kimi-audio answers about audio: attach a clip with -audio file.wav (with an instruction, or none for a spoken question)")
	}
	samples, rate, err := audio.ReadWAV(r.audioPath)
	if err != nil {
		return err
	}
	spec := engine.Spec{ID: r.model, Repo: r.model, DType: r.mf.dtype, Device: r.mf.device}
	k, err := engine.LoadKimiAudio(spec, r.speechOut != "")
	if err != nil {
		return err
	}
	if r.verbose {
		fmt.Fprintf(os.Stderr, "[loaded in %.1f s]\n", k.LoadTime.Seconds())
	}
	out := bufio.NewWriter(os.Stdout)
	opts := engine.KimiAudioOpts{MaxTokens: r.maxTokens, TextTemperature: r.textTemp, TextTopK: 5,
		AudioTemperature: 0.8, AudioTopK: 10, Seed: int64(r.seed),
		OnText: func(delta string) {
			out.WriteString(delta)
			out.Flush()
		}}
	if r.seed == 0 {
		opts.Seed = time.Now().UnixNano()
	}
	rep, err := k.Reply(r.instruction, samples, rate, r.speechOut != "", opts)
	out.WriteString("\n")
	out.Flush()
	if err != nil {
		return err
	}
	if r.speechOut != "" {
		f, err := os.Create(r.speechOut)
		if err != nil {
			return err
		}
		if err := audio.WriteWAV16(f, rep.Speech, rep.SpeechRate); err != nil {
			f.Close()
			return err
		}
		if err := f.Close(); err != nil {
			return err
		}
		fmt.Fprintf(os.Stderr, "[speech: %s, %.1f s]\n", r.speechOut, float64(len(rep.Speech))/float64(rep.SpeechRate))
	}
	if r.verbose {
		fmt.Fprintf(os.Stderr, "[%d steps in %.1f s]\n", rep.Tokens, rep.Elapsed.Seconds())
	}
	return nil
}
