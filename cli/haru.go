package cli

import (
	"errors"
	"fmt"
	"os"
	"sort"
	"time"

	"github.com/sushvibez/light/audio"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/engine"
	"github.com/sushvibez/light/models"
)

// haruRun is `light run <Haru> -audio user.wav -speak reply.wav [-speaker
// voice.wav] [card]`: the release's offline inference (run_inference.py).
// The user's recording is played to the model frame by frame as in a live
// call, and the model's side of the call (the same length) is written to
// -speak; its text stream is printed as it comes. The prompt is the
// character card; -speaker is the voice reference (3 s to 3 min of one
// speaker, silence trimmed).
type haruRun struct {
	model, card, userPath, voicePath, out string
	mf                                    modelFlags
	temp                                  float64
	tempSet                               bool
	seed                                  uint64
	speakFirst                            bool
	verbose                               bool
}

func haruReadWAV(path string, rate int) ([]float32, error) {
	x, r, err := audio.ReadWAV(path)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	if r != rate {
		return audio.Resample(x, r, rate)
	}
	return x, nil
}

func (r haruRun) run() error {
	if r.userPath == "" || r.out == "" {
		return errors.New("Haru answers a recording: -audio user.wav (the user's side of the call) and -speak reply.wav (the model's side); -speaker voice.wav sets the voice, the prompt is the character card")
	}
	dev, err := engine.PickDevice(r.mf.device)
	if err != nil {
		return err
	}
	act := dtype.BF16
	if r.mf.dtype == "f32" {
		act = dtype.F32
	} else if r.mf.dtype != "" && r.mf.dtype != "bf16" {
		return fmt.Errorf("Haru runs in bf16 (the release's) or f32, not %s", r.mf.dtype)
	}
	t0 := time.Now()
	m, err := models.LoadHaru(r.model, dev, act)
	if err != nil {
		return err
	}
	if r.verbose {
		fmt.Fprintf(os.Stderr, "[loaded in %.1f s]\n", time.Since(t0).Seconds())
	}
	sr, F := m.Cfg.SampleRate, m.Cfg.FrameSamples
	user, err := haruReadWAV(r.userPath, sr)
	if err != nil {
		return err
	}
	var voice []float32
	if r.voicePath != "" {
		if voice, err = haruReadWAV(r.voicePath, sr); err != nil {
			return err
		}
		voice = models.HaruTrimSilence(voice, sr)
	}
	n := max(1, (len(user)+F-1)/F)
	user = append(user, make([]float32, n*F-len(user))...)
	o := models.DefaultHaruOptions()
	if r.tempSet {
		o.Temperature = r.temp
	}
	o.Seed = r.seed
	o.SpeakFirst = r.speakFirst
	sess := m.NewSession(r.card, voice, o)
	reply := make([]float32, 0, n*F)
	var secs []float64
	fr, err := sess.Start()
	if err != nil {
		return err
	}
	for i := 0; ; i++ {
		reply = append(reply, fr.Audio...)
		fmt.Print(fr.Text)
		if i > 0 {
			secs = append(secs, fr.Seconds)
		}
		if i == n-1 { // the last user frame needs no step
			break
		}
		if fr, err = sess.Step(user[i*F : (i+1)*F]); err != nil {
			return err
		}
	}
	fmt.Println()
	f, err := os.Create(r.out)
	if err != nil {
		return err
	}
	if err := audio.WriteWAV16(f, reply, sr); err != nil {
		f.Close()
		return err
	}
	if err := f.Close(); err != nil {
		return err
	}
	ms := 0.0
	if len(secs) > 0 {
		sort.Float64s(secs)
		ms = 1000 * secs[len(secs)/2]
	}
	fmt.Fprintf(os.Stderr, "[%d frames (%.1f s), %.1f ms a frame -> %s]\n", n, float64(n*F)/float64(sr), ms, r.out)
	return nil
}
